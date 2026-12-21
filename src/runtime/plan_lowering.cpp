/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "plan_lowering.hpp"

#include "concrete_operator_blueprints.hpp"
#include "exchange_blueprints.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/codegen/access_plan.hpp>
#include <dbcompiler/compression/materialization_plan.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/filter.hpp>
#include <dbcompiler/llvm/group_join.hpp>
#include <dbcompiler/llvm/groupby.hpp>
#include <dbcompiler/llvm/join.hpp>
#include <dbcompiler/llvm/project.hpp>
#include <dbcompiler/llvm/reduce.hpp>
#include <dbcompiler/llvm/row_hash.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/anti_join.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/plan/concatenate.hpp>
#include <dbcompiler/plan/exchange.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/filter.hpp>
#include <dbcompiler/plan/group_join.hpp>
#include <dbcompiler/plan/inner_join.hpp>
#include <dbcompiler/plan/left_outer_join.hpp>
#include <dbcompiler/plan/materialize.hpp>
#include <dbcompiler/plan/project.hpp>
#include <dbcompiler/plan/reusable_materialize.hpp>
#include <dbcompiler/plan/semi_join.hpp>
#include <dbcompiler/plan/singleton_join.hpp>
#include <dbcompiler/plan/sort.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/table/pos_list.hpp>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace dbcompiler {

namespace {

/**
 * @brief Validates every ColumnRefExpression in an expression tree against an input schema.
 *
 * A column reference addresses a column of the schema its plan node consumes, so the schema to
 * check against is whatever the node's input produces. Two checks per reference: the index must be
 * a position within that schema, and the expression's declared DataType must equal the input
 * column's type exactly -- including nullability and, for decimals, the scale -- since the emitted
 * code reads the column with the declared layout.
 */
class ColumnRefValidator : public RecursiveExpressionVisitor {
 public:
  using RecursiveExpressionVisitor::visit;

  explicit ColumnRefValidator(std::vector<DataType> const& input_column_types)
    : input_column_types_{input_column_types}
  {
  }

  void visit(ColumnRefExpression const& column_ref) override
  {
    DBCOMPILER_EXPECTS(column_ref.input_side() == ExpressionInputSide::unscoped,
                       "compile_plan: a side-scoped column reference is only valid in a join "
                       "residual predicate");
    if (column_ref.column_idx() >= input_column_types_.size()) {
      throw LogicError{"compile_plan: column reference index " +
                       std::to_string(column_ref.column_idx()) +
                       " is out of range of its input schema (" +
                       std::to_string(input_column_types_.size()) + " columns)"};
    }
    if (column_ref.type() != input_column_types_[column_ref.column_idx()]) {
      throw LogicError{"compile_plan: column reference at input index " +
                       std::to_string(column_ref.column_idx()) +
                       " does not match the input column type"};
    }
  }

 private:
  std::vector<DataType> const& input_column_types_;
};

/**
 * @brief Validates a join residual whose references explicitly select either logical input.
 */
class JoinColumnRefValidator : public RecursiveExpressionVisitor {
 public:
  using RecursiveExpressionVisitor::visit;

  JoinColumnRefValidator(std::vector<DataType> const& left_column_types,
                         std::vector<DataType> const& right_column_types)
    : left_column_types_{left_column_types}, right_column_types_{right_column_types}
  {
  }

  void visit(ColumnRefExpression const& column_ref) override
  {
    DBCOMPILER_EXPECTS(column_ref.input_side() != ExpressionInputSide::unscoped,
                       "compile_plan: join residual column references must explicitly select "
                       "left or right");
    bool const reads_left = column_ref.input_side() == ExpressionInputSide::left;
    std::vector<DataType> const& input_types =
      reads_left ? left_column_types_ : right_column_types_;
    char const* const side = reads_left ? "left" : "right";
    if (column_ref.column_idx() >= input_types.size()) {
      throw LogicError{"compile_plan: join residual " + std::string{side} +
                       " column reference index " + std::to_string(column_ref.column_idx()) +
                       " is out of range of its input schema (" +
                       std::to_string(input_types.size()) + " columns)"};
    }
    if (column_ref.type() != input_types[column_ref.column_idx()]) {
      throw LogicError{
        "compile_plan: join residual " + std::string{side} + " column reference at input index " +
        std::to_string(column_ref.column_idx()) + " does not match the input column type"};
    }
  }

 private:
  std::vector<DataType> const& left_column_types_;
  std::vector<DataType> const& right_column_types_;
};

/// Collects the columns read from one input side of one or more expressions.
class ColumnRefCollector : public RecursiveExpressionVisitor {
 public:
  using RecursiveExpressionVisitor::visit;

  void collect(Expression const* expression,
               ExpressionInputSide side = ExpressionInputSide::unscoped)
  {
    if (expression == nullptr) { return; }
    side_ = side;
    expression->accept(*this);
  }

  void collect(std::vector<std::shared_ptr<Expression const>> const& expressions,
               ExpressionInputSide side = ExpressionInputSide::unscoped)
  {
    for (std::shared_ptr<Expression const> const& expression : expressions) {
      collect(expression.get(), side);
    }
  }

  void visit(ColumnRefExpression const& column_ref) override
  {
    if (column_ref.input_side() != side_) { return; }
    if (std::find(column_indices_.begin(), column_indices_.end(), column_ref.column_idx()) ==
        column_indices_.end()) {
      column_indices_.push_back(column_ref.column_idx());
    }
  }

  [[nodiscard]] std::vector<SizeType> const& column_indices() const { return column_indices_; }

  void exclude(SizeType column_idx)
  {
    column_indices_.erase(std::remove(column_indices_.begin(), column_indices_.end(), column_idx),
                          column_indices_.end());
  }

 private:
  ExpressionInputSide side_ = ExpressionInputSide::unscoped;
  std::vector<SizeType> column_indices_;
};

/**
 * @brief Decides how a project produces one computed column.
 *
 * A non-STRING result is a fixed-width column the row kernel completes. A STRING result must be a
 * column reference or a chain of substrings over one: it is an inline string when a substring in
 * the chain bounds every value to the inline capacity, and otherwise a view string that points into
 * that column's bytes until the operator copies them.
 *
 * @throw NotImplementedError for nullable types other than FLOAT64 or for unsupported STRING
 * expressions.
 */
[[nodiscard]] ComputedColumnPlan classify_computed_column(Expression const& expression)
{
  DataType const type = expression.type();
  DBCOMPILER_EXPECTS(!type.nullable() || type.type_id() == DataType::FLOAT64,
                     "compile_plan: nullable computed projections require FLOAT64",
                     NotImplementedError);
  if (type.type_id() != DataType::STRING) {
    return ComputedColumnPlan{type, ComputedColumnPlan::Kind::fixed_width, std::nullopt};
  }
  Expression const* node = &expression;
  bool always_inline     = false;
  while (SubstringExpression const* substring = dynamic_cast<SubstringExpression const*>(node)) {
    always_inline = always_inline || substring->result_always_inline();
    node          = &substring->child();
  }
  ColumnRefExpression const* column = dynamic_cast<ColumnRefExpression const*>(node);
  DBCOMPILER_EXPECTS(column != nullptr && column->type().type_id() == DataType::STRING,
                     "compile_plan: a computed STRING projection must be a substring of an input "
                     "STRING column",
                     NotImplementedError);
  if (always_inline) {
    return ComputedColumnPlan{type, ComputedColumnPlan::Kind::inline_string, std::nullopt};
  }
  return ComputedColumnPlan{type, ComputedColumnPlan::Kind::view_string, column->column_idx()};
}

/**
 * @brief Describes columns an operator writes out as plain, un-indirected buffers.
 *
 * The groupby and reduce extracts build their output that way whatever their input looked like, so
 * a column's type is all there is left to say about it here.
 */
[[nodiscard]] std::vector<ColumnDescriptor> plain_descriptors(std::vector<DataType> const& types)
{
  std::vector<ColumnDescriptor> descriptors;
  descriptors.reserve(types.size());
  for (DataType type : types) {
    descriptors.push_back(ColumnDescriptor{type});
  }
  return descriptors;
}

/**
 * @brief Resolves the scan's projected column names to schema indices and column descriptors.
 *
 * The descriptors are the registered schema's own type and encoding, in the scan's projection
 * order. Whether a consumer can read a shape is checked where that consumer is lowered, not here: a
 * query may project a column no fragment could to_string as long as nothing reads it.
 *
 * Throws LogicError for a name missing from the registered schema.
 */
void resolve_projection(TableScanNode const& scan,
                        std::vector<CatalogColumnSchema> const& schema,
                        std::vector<SizeType>& projection,
                        std::vector<ColumnDescriptor>& projected_columns)
{
  projection.reserve(scan.column_names().size());
  projected_columns.reserve(scan.column_names().size());
  for (std::string const& column_name : scan.column_names()) {
    SizeType schema_idx = 0;
    for (; schema_idx < schema.size(); ++schema_idx) {
      if (schema[schema_idx].name == column_name) { break; }
    }
    if (schema_idx == schema.size()) {
      throw LogicError{"compile_plan: column '" + column_name + "' is not part of table '" +
                       scan.table_name() + "'"};
    }
    projection.push_back(schema_idx);
    projected_columns.push_back(
      make_column_descriptor(schema[schema_idx].type, schema[schema_idx].encoding));
  }
}

[[nodiscard]] std::vector<BufferMask> resolve_cached_buffers(TableScanNode const& scan)
{
  if (scan.cached_columns().empty()) { return {}; }

  std::vector<std::string> const& column_names = scan.column_names();
  std::vector<BufferMask> resolved(column_names.size(), static_cast<BufferMask>(0));
  for (TableScanNode::CachedColumn const& cached : scan.cached_columns()) {
    auto const name_it = std::find(column_names.begin(), column_names.end(), cached.name);
    DBCOMPILER_EXPECTS(name_it != column_names.end(),
                       "compile_plan: cached column '" + cached.name +
                         "' is not scanned by the table scan that declares it");
    SizeType const column_idx = static_cast<SizeType>(std::distance(column_names.begin(), name_it));
    resolved[column_idx]      = cached.buffers;
  }
  return resolved;
}

/**
 * @brief Assembles physical pipelines and validates their dependency metadata.
 *
 * Pipeline IDs are stable topological indices. A dependency must name a pipeline with a smaller
 * ID, although multiple pipelines may remain open while a binary plan node lowers both inputs.
 * Stage scheduling may run independent higher-ID pipelines before lower-ID pipelines.
 *
 * As blueprints are appended, the builder collects and deduplicates the earlier endpoints or input
 * storage they require through pipeline completion. `finish()` records storage retained by the
 * completed sink separately because that dependency survives pipeline completion.
 */
class PhysicalPipelineBuilder {
 public:
  [[nodiscard]] PipelineId start(std::unique_ptr<OperatorBlueprint> source,
                                 PipelineWidth width,
                                 bool requires_global_barrier_before = false)
  {
    DBCOMPILER_EXPECTS(source != nullptr, "compile_plan: pipeline source must not be null");
    DBCOMPILER_EXPECTS(!source->is_pipeline_sink(),
                       "compile_plan: a pipeline source cannot also be its sink");
    PipelineId const pipeline_id = static_cast<PipelineId>(pipelines_.size());
    pipelines_.emplace_back();
    pipelines_.back().width                          = width;
    pipelines_.back().requires_global_barrier_before = requires_global_barrier_before;
    record_execution_dependencies(pipeline_id, *source);
    pipelines_.back().operators.push_back(std::move(source));
    complete_.push_back(false);
    return pipeline_id;
  }

  void append(PipelineId pipeline_id, std::unique_ptr<OperatorBlueprint> blueprint)
  {
    validate_open(pipeline_id);
    DBCOMPILER_EXPECTS(blueprint != nullptr, "compile_plan: pipeline operator must not be null");
    DBCOMPILER_EXPECTS(!blueprint->is_pipeline_sink(),
                       "compile_plan: use finish() to append a pipeline sink");
    record_execution_dependencies(pipeline_id, *blueprint);
    pipelines_[pipeline_id].operators.push_back(std::move(blueprint));
  }

  void finish(PipelineId pipeline_id,
              std::unique_ptr<OperatorBlueprint> sink,
              std::vector<PipelineId> retained_provenance)
  {
    validate_open(pipeline_id);
    DBCOMPILER_EXPECTS(sink != nullptr && sink->is_pipeline_sink(),
                       "compile_plan: a pipeline must finish with a sink");
    record_execution_dependencies(pipeline_id, *sink);
    normalize_dependencies(pipeline_id, retained_provenance);
    // An owner may occur in both lists: the sink reads its buffers before completion and keeps
    // views afterwards. Deduplicate within each lifetime, never across the two lifetimes.
    pipelines_[pipeline_id].retained_provenance_dependencies = std::move(retained_provenance);
    pipelines_[pipeline_id].operators.push_back(std::move(sink));
    complete_[pipeline_id] = true;
  }

  [[nodiscard]] PipelineId continue_from_result(PipelineId input_pipeline_id,
                                                std::vector<PipelineId> input_storage_dependencies)
  {
    validate_complete(input_pipeline_id);
    DBCOMPILER_EXPECTS(pipelines_[input_pipeline_id].operators.back()->is_result_sink(),
                       "compile_plan: this pipeline endpoint has no table result to continue");
    return start(
      std::make_unique<ResultEmitterBlueprint>(
        input_pipeline_id, ResultEmission::transfer, std::move(input_storage_dependencies)),
      width(input_pipeline_id));
  }

  [[nodiscard]] PipelineId replay_from_result(PipelineId input_pipeline_id)
  {
    validate_complete(input_pipeline_id);
    DBCOMPILER_EXPECTS(
      pipelines_[input_pipeline_id].operators.back()->is_borrowable_result_sink(),
      "compile_plan: this pipeline endpoint has no borrowable table result to replay");
    // The reusable sink has detached its result from upstream operators. Borrowed views therefore
    // depend only on that sink, which ResultEmitterBlueprint already reports.
    return start(std::make_unique<ResultEmitterBlueprint>(
                   input_pipeline_id, ResultEmission::borrow, std::vector<PipelineId>{}),
                 width(input_pipeline_id));
  }

  [[nodiscard]] PipelineWidth width(PipelineId pipeline_id) const
  { return pipelines_[pipeline_id].width; }

  [[nodiscard]] bool is_complete(PipelineId pipeline_id) const
  {
    DBCOMPILER_EXPECTS(pipeline_id < complete_.size(), "compile_plan: invalid pipeline ID");
    return complete_[pipeline_id];
  }

  [[nodiscard]] std::vector<Pipeline> release_pipelines()
  {
    for (PipelineId pipeline_id = 0; pipeline_id < complete_.size(); ++pipeline_id) {
      validate_complete(pipeline_id);
    }
    return std::move(pipelines_);
  }

 private:
  static void append_unique(std::vector<PipelineId>& dependencies, PipelineId dependency)
  {
    if (std::find(dependencies.begin(), dependencies.end(), dependency) == dependencies.end()) {
      dependencies.push_back(dependency);
    }
  }

  void validate_dependency(PipelineId pipeline_id, PipelineId dependency) const
  {
    DBCOMPILER_EXPECTS(dependency < pipeline_id,
                       "compile_plan: a pipeline dependency must refer to an earlier pipeline");
    validate_complete(dependency);
  }

  void normalize_dependencies(PipelineId pipeline_id, std::vector<PipelineId>& dependencies) const
  {
    std::vector<PipelineId> normalized;
    normalized.reserve(dependencies.size());
    for (PipelineId const dependency : dependencies) {
      validate_dependency(pipeline_id, dependency);
      if (std::find(normalized.begin(), normalized.end(), dependency) == normalized.end()) {
        normalized.push_back(dependency);
      }
    }
    dependencies = std::move(normalized);
  }

  void record_execution_dependencies(PipelineId pipeline_id, OperatorBlueprint const& blueprint)
  {
    for (PipelineId const dependency : blueprint.execution_dependencies()) {
      validate_dependency(pipeline_id, dependency);
      append_unique(pipelines_[pipeline_id].execution_dependencies, dependency);
    }
  }

  void validate_open(PipelineId pipeline_id) const
  {
    DBCOMPILER_EXPECTS(pipeline_id < complete_.size(), "compile_plan: invalid pipeline ID");
    DBCOMPILER_EXPECTS(!complete_[pipeline_id], "compile_plan: pipeline is already complete");
  }

  void validate_complete(PipelineId pipeline_id) const
  {
    DBCOMPILER_EXPECTS(pipeline_id < complete_.size(), "compile_plan: invalid pipeline ID");
    DBCOMPILER_EXPECTS(complete_[pipeline_id], "compile_plan: pipeline has no terminal sink");
  }

  std::vector<Pipeline> pipelines_;
  std::vector<bool> complete_;
};

/// Cached scan buffers still reachable.
struct CachedBufferOrigin {
  TableScanBlueprint* scan_blueprint;
  SizeType column_idx;
  BufferMask buffers;
};

struct LoweredPlan {
  PipelineId pipeline_id;
  std::vector<ColumnDescriptor> columns;
  /// For each column, which pipeline owns the storage or cache pins referenced by this column?
  std::vector<std::vector<PipelineId>> column_provenance;
  /// Scanned name of each column, carried only so errors can name the column a query wrote. Empty
  /// for a computed column, and empty as a whole where no name reached this point.
  std::vector<std::string> column_names;
  /// Per-column cache provenance. An empty outer vector means none.
  std::vector<std::vector<CachedBufferOrigin>> cached_buffer_provenance;
};

struct ReusableMaterialization {
  PipelineId sink_pipeline_id;
  std::vector<ColumnDescriptor> columns;
  std::vector<std::string> column_names;
};

/// Identifies a column in an error message, by the name it was scanned under where one is known.
[[nodiscard]] std::string describe_column(LoweredPlan const& plan, SizeType column_idx)
{
  std::string description = "column " + std::to_string(column_idx);
  if (column_idx < plan.column_names.size() && !plan.column_names[column_idx].empty()) {
    description += " ('" + plan.column_names[column_idx] + "')";
  }
  return description;
}

/// Projects tracked names alongside a column projection, tolerating a plan that has none.
[[nodiscard]] std::vector<std::string> select_column_names(
  std::vector<std::string> const& names, std::vector<SizeType> const& column_indices)
{
  if (names.empty()) { return {}; }
  std::vector<std::string> selected;
  selected.reserve(column_indices.size());
  for (SizeType const column_idx : column_indices) {
    selected.push_back(column_idx < names.size() ? names[column_idx] : std::string{});
  }
  return selected;
}

/// Names who reads which column, for the message a rejected materialization carries.
[[nodiscard]] std::string read_context(LoweredPlan const& plan,
                                       SizeType column_idx,
                                       std::string_view consumer)
{ return "compile_plan: " + std::string{consumer} + " reads " + describe_column(plan, column_idx); }

/// Refuses nullable value encodings and compressed position lists before code generation. A plain
/// position list is supported because validity reads resolve it to the physical mask row.
void validate_nullable_encoding_read(LoweredPlan const& plan,
                                     SizeType column_idx,
                                     std::string_view consumer)
{
  ColumnDescriptor const& column = plan.columns[column_idx];
  ColumnEncoding const encoding  = column.encoding();
  bool const supported_nullable_shape =
    column.value_spec->is_plain() && (!column.has_pos_list || column.pos_list_spec->is_plain());
  DBCOMPILER_EXPECTS(!column.type.nullable() || supported_nullable_shape,
                     "compile_plan: " + std::string{consumer} + " cannot read nullable encoded " +
                       describe_column(plan, column_idx) + " (" + encoding.describe() + ")",
                     NotImplementedError);
}

/// Predicts the descriptor produced by materializing a column to `target`.
[[nodiscard]] ColumnDescriptor predict_materialized_shape(ColumnDescriptor const& column,
                                                          MaterializationTarget target,
                                                          std::string_view consumer)
{
  return make_column_descriptor(
    column.type, plan_materialization(column.type, column.encoding(), target, consumer).result);
}

/// Demand of a consumer whose generated code reads the column at the current row.
[[nodiscard]] MaterializationTarget codegen_read_target(ColumnDescriptor const& column,
                                                        std::string_view consumer)
{
  MaterializationTarget const random_target{
    AccessClass::random, column.has_pos_list ? RowLayout::positioned : RowLayout::dense};
  return is_directly_readable(predict_materialized_shape(column, random_target, consumer))
           ? random_target
           : MaterializationTarget{AccessClass::plain, RowLayout::dense};
}

void validate_tma_preload(LoweredPlan const& plan,
                          TmaPreloadConfig const& preload,
                          std::vector<SizeType> const& read_columns,
                          std::string_view consumer)
{
  DBCOMPILER_EXPECTS(is_valid_preload_tile_rows(preload.tile_rows),
                     "compile_plan: " + std::string{consumer} +
                       " tile_rows must be a positive "
                       "multiple of " +
                       std::to_string(preload_tile_row_alignment) + ", but is " +
                       std::to_string(preload.tile_rows));
  for (SizeType position = 0; position < preload.columns.size(); ++position) {
    SizeType const column_idx = preload.columns[position];
    DBCOMPILER_EXPECTS(column_idx < plan.columns.size(),
                       "compile_plan: " + std::string{consumer} + " cannot stage input column " +
                         std::to_string(column_idx) +
                         ", which is out of range of its input schema (" +
                         std::to_string(plan.columns.size()) + " columns)");
    std::string const refusal =
      std::string{consumer} + " cannot stage " + describe_column(plan, column_idx);
    DBCOMPILER_EXPECTS(
      std::find(preload.columns.begin(), preload.columns.begin() + position, column_idx) ==
        preload.columns.begin() + position,
      "compile_plan: " + refusal + " twice");
    DBCOMPILER_EXPECTS(
      std::find(read_columns.begin(), read_columns.end(), column_idx) != read_columns.end(),
      "compile_plan: " + refusal + ", which it does not read");
    ColumnDescriptor const& column = plan.columns[column_idx];
    DBCOMPILER_EXPECTS(!column.type.nullable(),
                       "compile_plan: " + refusal +
                         ", because it is nullable and a tile carries "
                         "no validity mask",
                       NotImplementedError);
    std::string const unstageable = unstageable_reason(column);
    DBCOMPILER_EXPECTS(unstageable.empty(),
                       "compile_plan: " + refusal + ", which has " + unstageable,
                       NotImplementedError);
  }
}

void reject_tma_preload(TmaPreloadConfig const& preload,
                        std::string_view consumer,
                        std::string_view reason)
{
  DBCOMPILER_EXPECTS(preload.columns.empty(),
                     "compile_plan: " + std::string{consumer} +
                       " cannot stage a shared-memory tile because " + std::string{reason},
                     NotImplementedError);
}

[[nodiscard]] std::vector<SizeType> union_columns(std::vector<SizeType> const& first,
                                                  std::vector<SizeType> const& second)
{
  std::vector<SizeType> combined = first;
  for (SizeType const column_idx : second) {
    if (std::find(combined.begin(), combined.end(), column_idx) == combined.end()) {
      combined.push_back(column_idx);
    }
  }
  return combined;
}

/**
 * @brief Run-values encoding a run-oriented probe could read this key as, or nothing.
 *
 * Eligible is a whole-column INT64 RLE key whose searchable shape is reachable without unrolling
 * the runs into a row-by-row run-index map -- the rewrite that would undo what the probe exploits.
 * Delta run values are restored in place, so the kernel reads them as plain.
 *
 * This mirrors what `plan_materialization` does for a `searchable` target; the caller checks the
 * shape that actually came out before compiling a kernel against it.
 */
[[nodiscard]] std::optional<CodecKind> rle_probe_run_values_codec(ColumnDescriptor const& key)
{
  if (key.type != DataType{DataType::INT64} || key.has_pos_list) { return std::nullopt; }
  if (key.value_spec->kind() != CodecKind::rle) { return std::nullopt; }
  RleSpec const& runs = std::get<RleSpec>(key.value_spec->node());
  if (!runs.run_ends->is_plain() && runs.run_ends->kind() != CodecKind::delta_bitpack) {
    return std::nullopt;
  }
  switch (runs.run_values->kind()) {
    case CodecKind::plain:
    case CodecKind::for_bitpack:
    case CodecKind::linear: return runs.run_values->kind();
    case CodecKind::delta_bitpack: return CodecKind::plain;
    default: return std::nullopt;
  }
}

[[nodiscard]] std::vector<std::vector<PipelineId>> empty_column_provenance(SizeType num_columns)
{ return std::vector<std::vector<PipelineId>>(num_columns); }

[[nodiscard]] BufferMask intersect_buffer_masks(BufferMask lhs, BufferMask rhs)
{ return static_cast<BufferMask>(static_cast<std::uint8_t>(lhs) & static_cast<std::uint8_t>(rhs)); }

[[nodiscard]] BufferMask subtract_buffer_masks(BufferMask lhs, BufferMask rhs)
{
  return static_cast<BufferMask>(static_cast<std::uint8_t>(lhs) &
                                 static_cast<std::uint8_t>(~static_cast<std::uint8_t>(rhs)));
}

/// Keeps only the buffers selected by `retained_buffers`.
void retain_cached_buffers(std::vector<CachedBufferOrigin>& origins, BufferMask retained_buffers)
{
  for (CachedBufferOrigin& origin : origins) {
    origin.buffers = intersect_buffer_masks(origin.buffers, retained_buffers);
  }
  std::erase_if(origins, [](CachedBufferOrigin const& origin) { return origin.buffers == 0; });
}

void remove_cached_buffers(std::vector<CachedBufferOrigin>& origins, BufferMask removed_buffers)
{
  for (CachedBufferOrigin& origin : origins) {
    origin.buffers = subtract_buffer_masks(origin.buffers, removed_buffers);
  }
  std::erase_if(origins, [](CachedBufferOrigin const& origin) { return origin.buffers == 0; });
}

/// Propagates a required lifetime back to every originating cached scan.
void promote_cached_buffers(std::vector<CachedBufferOrigin> const& origins,
                            CachedBufferReleaseClass release_class)
{
  for (CachedBufferOrigin const& origin : origins) {
    origin.scan_blueprint->promote_cached_buffers(origin.column_idx, origin.buffers, release_class);
  }
}

void promote_cached_buffers(LoweredPlan const& plan, CachedBufferReleaseClass release_class)
{
  if (plan.cached_buffer_provenance.empty()) { return; }
  DBCOMPILER_EXPECTS(plan.cached_buffer_provenance.size() == plan.columns.size(),
                     "compile_plan: cached buffer provenance must parallel the physical schema");
  for (std::vector<CachedBufferOrigin> const& origins : plan.cached_buffer_provenance) {
    promote_cached_buffers(origins, release_class);
  }
}

/// Applies a blueprint's retention policy to cached input buffers.
void observe_input_retention(LoweredPlan const& input, OperatorBlueprint const& blueprint)
{
  if (input.cached_buffer_provenance.empty()) { return; }
  DBCOMPILER_EXPECTS(input.cached_buffer_provenance.size() == input.columns.size(),
                     "compile_plan: cached buffer provenance must parallel the physical schema");
  for (SizeType column_idx = 0; column_idx < input.columns.size(); ++column_idx) {
    if (blueprint.input_retention(column_idx) == InputRetention::until_finalize) {
      promote_cached_buffers(input.cached_buffer_provenance[column_idx],
                             CachedBufferReleaseClass::pipeline_retained);
    }
  }
}

[[nodiscard]] std::vector<PipelineId> collect_provenance(LoweredPlan const& plan)
{
  DBCOMPILER_EXPECTS(plan.column_provenance.size() == plan.columns.size(),
                     "compile_plan: column provenance must parallel the physical schema");
  std::vector<PipelineId> dependencies;
  for (std::vector<PipelineId> const& column_dependencies : plan.column_provenance) {
    for (PipelineId const dependency : column_dependencies) {
      if (std::find(dependencies.begin(), dependencies.end(), dependency) == dependencies.end()) {
        dependencies.push_back(dependency);
      }
    }
  }
  return dependencies;
}

/**
 * @brief Collects input-storage dependencies on earlier pipelines.
 *
 * Does not include the current pipeline itself. Including itself as a dependency would create a
 * cycle causing it to never be freed.
 */
[[nodiscard]] std::vector<PipelineId> collect_input_dependencies(LoweredPlan const& plan)
{
  std::vector<PipelineId> dependencies = collect_provenance(plan);
  std::erase(dependencies, plan.pipeline_id);
  return dependencies;
}

/// Whether a column borrows storage owned by a pipeline other than the current pipeline.
[[nodiscard]] bool borrows_foreign_storage(LoweredPlan const& plan, SizeType column_idx)
{
  std::vector<PipelineId> const& owners = plan.column_provenance[column_idx];
  return std::any_of(owners.begin(), owners.end(), [&plan](PipelineId const owner) {
    return owner != plan.pipeline_id;
  });
}

/// Updates descriptors to the shape `Column::materialize()` actually leaves behind.
void update_materialized_descriptors(LoweredPlan& plan,
                                     std::vector<MaterializeRequest> const& requests,
                                     std::string_view consumer)
{
  DBCOMPILER_EXPECTS(plan.column_provenance.size() == plan.columns.size(),
                     "compile_plan: column provenance must parallel the physical schema");
  DBCOMPILER_EXPECTS(plan.cached_buffer_provenance.empty() ||
                       plan.cached_buffer_provenance.size() == plan.columns.size(),
                     "compile_plan: cached buffer provenance must parallel the physical schema");
  for (MaterializeRequest const& request : requests) {
    ColumnDescriptor& column         = plan.columns[request.column_idx];
    ColumnDescriptor const rewritten = predict_materialized_shape(
      column, request.target, read_context(plan, request.column_idx, consumer));

    // A full gather replaces data and validity; restoring a dense stream replaces only data.
    bool const gathered_to_dense    = column.has_pos_list && !rewritten.has_pos_list;
    bool const decoded_dense_values = !column.has_pos_list && !rewritten.has_pos_list &&
                                      !column.value_spec->is_plain() &&
                                      rewritten.value_spec->is_plain() && !column.type.nullable();
    // Gathering fixed-width StringView words does not copy the varlen bytes they reference, so a
    // STRING conservatively retains its whole-column provenance.
    bool const is_string = column.type.type_id() == DataType::STRING;
    if ((gathered_to_dense || decoded_dense_values) && !is_string) {
      plan.column_provenance[request.column_idx].clear();
    }
    if ((gathered_to_dense || decoded_dense_values) && !plan.cached_buffer_provenance.empty()) {
      std::vector<CachedBufferOrigin>& cached_origins =
        plan.cached_buffer_provenance[request.column_idx];
      if (is_string) {
        // String materialization preserves varlen bytes until an explicit gather. All other buffers
        // are cleared.
        retain_cached_buffers(cached_origins, varlen_buffer);
      } else {
        cached_origins.clear();
      }
    }
    column = rewritten;
  }
}

[[nodiscard]] std::vector<DataType> column_types(std::vector<ColumnDescriptor> const& descriptors)
{
  std::vector<DataType> types;
  types.reserve(descriptors.size());
  for (ColumnDescriptor const& descriptor : descriptors) {
    types.push_back(descriptor.type);
  }
  return types;
}

/// The columns an optional projection selects, or every column in order when there is none.
[[nodiscard]] std::vector<SizeType> projection_or_all_columns(
  std::vector<SizeType> const* column_indices, SizeType num_columns)
{
  if (column_indices != nullptr) { return *column_indices; }
  std::vector<SizeType> all(num_columns);
  std::iota(all.begin(), all.end(), SizeType{0});
  return all;
}

/// Run-oriented probe key indices and run-values encoding.
struct RleProbePlan {
  SizeType build_key_idx;
  SizeType probe_key_idx;
  CodecKind run_values_codec;
};

/// Probe blueprint and matching build-side hasher.
struct BuildLeftProbeLowering {
  std::unique_ptr<OperatorBlueprint> probe_blueprint;
  NvvmSource build_hasher_source;
};

/**
 * @brief Accumulates physical pipelines while recursively lowering one logical plan root.
 *
 * Each recursive `lower()` call returns the pipeline currently producing that subtree together
 * with its physical column descriptors and per-column storage provenance. The context uses that
 * information to validate parent nodes, insert materialization and continuation operators, and
 * record dependencies between the pipelines it builds.
 *
 * Reusable materialization nodes are memoized by address so multiple references to the same plan
 * node share one materialized result. A context is intended for one complete lowering operation:
 * lower the root, validate its final provenance, and then transfer the accumulated pipelines with
 * `release_pipelines()`.
 */
class LoweringContext {
 public:
  /**
   * @brief Creates an empty lowering context for plans compiled against `catalog`.
   *
   * @param[in] catalog Catalog whose registered schemas are used while lowering table scans; must
   *                    outlive this context.
   */
  LoweringContext(Catalog const& catalog, bool multi_node);

  /**
   * @brief Recursively lowers a plan subtree.
   *
   * @param[in] node Root of the subtree to lower.
   * @return Current output pipeline, physical schema, and storage provenance for the subtree.
   *
   * @throw LogicError if the plan is inconsistent with its input schemas or pipeline state.
   * @throw NotImplementedError if the plan uses a shape, encoding, or tuning option that lowering
   *        does not support.
   */
  [[nodiscard]] LoweredPlan lower(PlanNode const& node);

  /**
   * @brief Reports whether a lowered subtree ends in a sink.
   *
   * A subtree that does not end in a sink only streams chunks, so it has no table to return.
   *
   * @param[in] plan Subtree returned by `lower()`.
   */
  [[nodiscard]] bool ends_in_sink(LoweredPlan const& plan) const;

  /**
   * @brief Transfers the completed pipelines out of this context.
   *
   * Call this once, after lowering the complete root plan.
   *
   * @return Pipelines in stable topological order.
   *
   * @throw LogicError if any accumulated pipeline has no terminal sink.
   */
  [[nodiscard]] std::vector<Pipeline> release_pipelines();

 private:
  // ensure_open() guarantees that the returned LoweredPlan points to a pipeline that can accept
  // more operator blueprints.
  // If its pipeline is still open, it returns unchanged.
  // If the pipeline already ends in a result sink, it creates a continuation pipeline starting with
  // a ResultEmitter.
  // It preserves the output schema and column provenance, changing only pipeline_id.
  [[nodiscard]] LoweredPlan ensure_open(LoweredPlan input);

  // append_operator() adds a non-sink operator blueprint to the current open physical pipeline.
  void append_operator(LoweredPlan const& input, std::unique_ptr<OperatorBlueprint> blueprint);

  // finish_pipeline() appends a sink as the pipeline’s final operator and marks that physical
  // pipeline complete.
  // `retained_provenance` is the earlier pipeline storage that the completed sink endpoint
  // continues to borrow.
  void finish_pipeline(LoweredPlan const& input,
                       std::unique_ptr<OperatorBlueprint> sink,
                       std::vector<PipelineId> retained_provenance);

  static void validate_expression(Expression const& expression,
                                  std::vector<ColumnDescriptor> const& input_columns);
  static void validate_column_refs(AggregationNode const& aggregation,
                                   std::vector<ColumnDescriptor> const& input_columns);

  [[nodiscard]] LoweredPlan lower_table_scan(TableScanNode const& scan);
  [[nodiscard]] LoweredPlan lower_broadcast_or_gather(PlanNode const& input,
                                                      BroadcastGatherMode mode);
  [[nodiscard]] LoweredPlan lower_shuffle(ShuffleNode const& shuffle);
  [[nodiscard]] LoweredPlan lower_concatenate(ConcatenateNode const& concatenate);
  void materialize_if_needed(LoweredPlan& input,
                             std::vector<MaterializeRequest> const& requests,
                             std::string_view consumer,
                             std::vector<BufferRelocationRequest> relocation_requests = {});

  // prepare_columns_for_codegen() ensures selected columns have physical layouts that generated
  // row-at-a-time code can read by:
  // - Keep or transform it for O(1) random access when codegen supports that shape.
  // - Otherwise fully materialize it to plain storage.
  // The transformation is done by inserting MaterializeBlueprint.
  void prepare_columns_for_codegen(LoweredPlan& input,
                                   std::vector<SizeType> const& column_indices,
                                   std::string_view consumer);

  [[nodiscard]] LoweredPlan lower_filter(FilterNode const& filter);
  [[nodiscard]] LoweredPlan lower_materialize(MaterializeNode const& materialize);
  [[nodiscard]] LoweredPlan replay_reusable(ReusableMaterialization const& reusable);
  [[nodiscard]] LoweredPlan lower_reusable_materialize(
    ReusableMaterializeNode const& reusable_node);
  static void validate_projection(std::vector<SizeType> const& column_indices,
                                  SizeType num_input_columns);
  [[nodiscard]] static bool is_identity_projection(std::vector<SizeType> const& column_indices,
                                                   SizeType num_input_columns);
  // select_columns() constructs and returns a new LoweredPlan metadata based on the input metadata,
  // and a column projection. It preserves the same pipeline_id.
  [[nodiscard]] static LoweredPlan select_columns(LoweredPlan input,
                                                  std::vector<SizeType> const& column_indices);
  [[nodiscard]] LoweredPlan lower_project(ProjectNode const& project);
  [[nodiscard]] LoweredPlan lower_string_id_mapping(StringIdMappingNode const& node);

  // Join validation, materialization, and lowering.
  static SizeType key_column_index(std::shared_ptr<Expression const> const& key,
                                   char const* join_name,
                                   char const* side);
  static void validate_join_inputs(EqualityJoinNode const& join,
                                   LoweredPlan const& left,
                                   LoweredPlan const& right);
  void materialize_join_keys(LoweredPlan& input,
                             std::vector<std::shared_ptr<Expression const>> const& keys,
                             char const* join_name,
                             char const* side);
  void normalize_concatenated_build_columns(LoweredPlan& right, std::string_view consumer);
  [[nodiscard]] static std::optional<RleProbePlan> choose_rle_probe_plan(
    EqualityJoinNode const& join,
    LoweredPlan const& probe,
    JoinProbeSide probe_side,
    char const* join_name);
  void prepare_rle_probe_key(LoweredPlan& probe,
                             RleProbePlan const& rle_probe_plan,
                             std::string_view probe_name);
  [[nodiscard]] BuildLeftProbeLowering lower_rle_probe_side(LoweredPlan& right,
                                                            RleProbePlan const& rle_probe_plan,
                                                            EqualityJoinNode const& join,
                                                            LoweredPlan const& left,
                                                            std::string_view right_name);
  [[nodiscard]] LoweredPlan lower_build_left_selection_join(
    EqualityJoinNode const& join,
    bool anti,
    std::vector<SizeType> const* projected_column_indices = nullptr);
  [[nodiscard]] LoweredPlan lower_build_right_selection_join(EqualityJoinNode const& join,
                                                             bool anti);
  [[nodiscard]] LoweredPlan lower_semi_join(SemiJoinNode const& semi_join);
  [[nodiscard]] LoweredPlan lower_anti_join(AntiJoinNode const& anti_join);
  [[nodiscard]] LoweredPlan lower_inner_join(
    InnerJoinNode const& inner_join,
    std::vector<SizeType> const* projected_column_indices = nullptr);
  [[nodiscard]] LoweredPlan lower_left_outer_join(
    LeftOuterJoinNode const& outer_join,
    std::vector<SizeType> const* projected_column_indices = nullptr);
  [[nodiscard]] LoweredPlan lower_preaggregated_group_join(
    DistinctBuildKeyGroupJoinNode const& group_join);
  [[nodiscard]] LoweredPlan lower_group_join(DistinctBuildKeyGroupJoinNode const& group_join);
  [[nodiscard]] LoweredPlan lower_singleton_join(SingletonJoinNode const& join);

  // Aggregation and sort lowering.
  static void validate_groupby_tuning(AggregationNode const& aggregation,
                                      AggregationNode::Tuning const& tuning,
                                      LoweredPlan const& input);
  [[nodiscard]] static std::optional<SizeType> choose_rle_global_groupby_key(
    AggregationNode const& aggregation,
    AggregationNode::Tuning const& tuning,
    LoweredPlan const& input);
  void prepare_rle_groupby_key(LoweredPlan& input, SizeType key_column_idx);
  [[nodiscard]] SizeType resolve_groupby_cardinality_upper_bound(
    AggregationNode::Tuning const& tuning) const;
  [[nodiscard]] LoweredPlan lower_two_phase_groupby(AggregationNode const& aggregation,
                                                    LoweredPlan input,
                                                    AggregationNode::Tuning const& tuning);
  [[nodiscard]] LoweredPlan lower_global_only_groupby(AggregationNode const& aggregation,
                                                      LoweredPlan input,
                                                      AggregationNode::Tuning const& tuning,
                                                      GlobalGroupbyInputMode input_mode);
  [[nodiscard]] LoweredPlan lower_aggregation(AggregationNode const& aggregation);
  [[nodiscard]] LoweredPlan lower_run_aggregation(AggregationNode const& aggregation,
                                                  LoweredPlan input);
  [[nodiscard]] LoweredPlan lower_sort(SortNode const& sort);

  Catalog const& catalog_;
  bool multi_node_;
  PhysicalPipelineBuilder pipeline_builder_;
  std::unordered_map<ReusableMaterializeNode const*, ReusableMaterialization>
    reusable_materializations_;
};

LoweringContext::LoweringContext(Catalog const& catalog, bool multi_node)
  : catalog_{catalog}, multi_node_{multi_node}
{
}

LoweredPlan LoweringContext::lower(PlanNode const& node)
{
  if (BroadcastNode const* broadcast = dynamic_cast<BroadcastNode const*>(&node)) {
    return lower_broadcast_or_gather(broadcast->input(), BroadcastGatherMode::broadcast);
  }
  if (GatherNode const* gather = dynamic_cast<GatherNode const*>(&node)) {
    return lower_broadcast_or_gather(gather->input(), BroadcastGatherMode::gather);
  }
  if (ShuffleNode const* shuffle = dynamic_cast<ShuffleNode const*>(&node)) {
    return lower_shuffle(*shuffle);
  }
  if (ConcatenateNode const* concatenate = dynamic_cast<ConcatenateNode const*>(&node)) {
    return lower_concatenate(*concatenate);
  }
  if (auto const* mapping = dynamic_cast<StringIdMappingNode const*>(&node)) {
    return lower_string_id_mapping(*mapping);
  }
  if (TableScanNode const* scan = dynamic_cast<TableScanNode const*>(&node)) {
    return lower_table_scan(*scan);
  }
  if (FilterNode const* filter = dynamic_cast<FilterNode const*>(&node)) {
    return lower_filter(*filter);
  }
  if (MaterializeNode const* materialize = dynamic_cast<MaterializeNode const*>(&node)) {
    return lower_materialize(*materialize);
  }
  if (ReusableMaterializeNode const* reusable =
        dynamic_cast<ReusableMaterializeNode const*>(&node)) {
    return lower_reusable_materialize(*reusable);
  }
  if (ProjectNode const* project = dynamic_cast<ProjectNode const*>(&node)) {
    return lower_project(*project);
  }
  if (SemiJoinNode const* semi_join = dynamic_cast<SemiJoinNode const*>(&node)) {
    return lower_semi_join(*semi_join);
  }
  if (AntiJoinNode const* anti_join = dynamic_cast<AntiJoinNode const*>(&node)) {
    return lower_anti_join(*anti_join);
  }
  if (InnerJoinNode const* inner_join = dynamic_cast<InnerJoinNode const*>(&node)) {
    return lower_inner_join(*inner_join);
  }
  if (LeftOuterJoinNode const* outer_join = dynamic_cast<LeftOuterJoinNode const*>(&node)) {
    return lower_left_outer_join(*outer_join);
  }
  if (DistinctBuildKeyGroupJoinNode const* group_join =
        dynamic_cast<DistinctBuildKeyGroupJoinNode const*>(&node)) {
    return lower_group_join(*group_join);
  }
  if (SingletonJoinNode const* singleton_join = dynamic_cast<SingletonJoinNode const*>(&node)) {
    return lower_singleton_join(*singleton_join);
  }
  if (AggregationNode const* aggregation = dynamic_cast<AggregationNode const*>(&node)) {
    return lower_aggregation(*aggregation);
  }
  if (SortNode const* sort = dynamic_cast<SortNode const*>(&node)) { return lower_sort(*sort); }
  throw NotImplementedError{"compile_plan: the driver cannot lower this plan node type"};
}

bool LoweringContext::ends_in_sink(LoweredPlan const& plan) const
{ return pipeline_builder_.is_complete(plan.pipeline_id); }

std::vector<Pipeline> LoweringContext::release_pipelines()
{ return pipeline_builder_.release_pipelines(); }

LoweredPlan LoweringContext::ensure_open(LoweredPlan input)
{
  if (pipeline_builder_.is_complete(input.pipeline_id)) {
    // Endpoint results extend the lifetime of any cached buffers they still reference.
    promote_cached_buffers(input, CachedBufferReleaseClass::escaping);
    // Transferring the result removes it from the direct input endpoint, but its columns may still
    // borrow buffers from older endpoints. Keep those owners through the continuation pipeline.
    input.pipeline_id =
      pipeline_builder_.continue_from_result(input.pipeline_id, collect_provenance(input));
  }
  return input;
}

void LoweringContext::append_operator(LoweredPlan const& input,
                                      std::unique_ptr<OperatorBlueprint> blueprint)
{
  observe_input_retention(input, *blueprint);
  pipeline_builder_.append(input.pipeline_id, std::move(blueprint));
}

void LoweringContext::finish_pipeline(LoweredPlan const& input,
                                      std::unique_ptr<OperatorBlueprint> sink,
                                      std::vector<PipelineId> retained_provenance)
{
  observe_input_retention(input, *sink);
  pipeline_builder_.finish(input.pipeline_id, std::move(sink), std::move(retained_provenance));
}

void LoweringContext::validate_expression(Expression const& expression,
                                          std::vector<ColumnDescriptor> const& input_columns)
{
  std::vector<DataType> const input_types = column_types(input_columns);
  ColumnRefValidator validator{input_types};
  expression.accept(validator);
}

void LoweringContext::validate_column_refs(AggregationNode const& aggregation,
                                           std::vector<ColumnDescriptor> const& input_columns)
{
  std::vector<DataType> const input_types = column_types(input_columns);
  ColumnRefValidator validator{input_types};
  if (aggregation.predicate() != nullptr) { aggregation.predicate()->accept(validator); }
  for (std::shared_ptr<Expression const> const& key : aggregation.key_expressions()) {
    key->accept(validator);
  }
  for (AggregationNode::Aggregate const& aggregate : aggregation.aggregates()) {
    if (aggregate.expression_ != nullptr) { aggregate.expression_->accept(validator); }
  }
}

LoweredPlan LoweringContext::lower_table_scan(TableScanNode const& scan)
{
  std::vector<SizeType> projection;
  std::vector<ColumnDescriptor> projected_columns;
  resolve_projection(scan, catalog_.get_schema(scan.table_name()), projection, projected_columns);
  std::vector<BufferMask> const cached_buffers = resolve_cached_buffers(scan);
  DBCOMPILER_EXPECTS(
    cached_buffers.empty() || !catalog_.is_file_backed(scan.table_name()),
    "compile_plan: cannot cache input columns in device memory of the file-backed table '" +
      scan.table_name() + "'; the streaming parquet scan has no catalog partitions to cache",
    NotImplementedError);
  std::unique_ptr<TableScanBlueprint> scan_blueprint =
    std::make_unique<TableScanBlueprint>(scan.table_name(), std::move(projection), cached_buffers);
  TableScanBlueprint* const scan_blueprint_ptr = scan_blueprint.get();
  PipelineId const pipeline_id =
    pipeline_builder_.start(std::move(scan_blueprint), PipelineWidth::parallel);

  // Record the scan pipeline as owner so downstream borrowers extend the cache-pin lifetime.
  SizeType const num_columns                      = projected_columns.size();
  std::vector<std::vector<PipelineId>> provenance = empty_column_provenance(num_columns);
  std::vector<std::vector<CachedBufferOrigin>> cached_buffer_provenance;
  if (!cached_buffers.empty()) { cached_buffer_provenance.resize(num_columns); }
  for (SizeType column_idx = 0; column_idx < cached_buffers.size(); ++column_idx) {
    BufferMask const buffers = cached_buffers[column_idx];
    if (buffers == static_cast<BufferMask>(0)) { continue; }

    provenance[column_idx].push_back(pipeline_id);
    cached_buffer_provenance[column_idx].push_back(
      CachedBufferOrigin{scan_blueprint_ptr, column_idx, buffers});
  }
  return LoweredPlan{pipeline_id,
                     std::move(projected_columns),
                     std::move(provenance),
                     scan.column_names(),
                     std::move(cached_buffer_provenance)};
}

LoweredPlan LoweringContext::lower_broadcast_or_gather(PlanNode const& child,
                                                       BroadcastGatherMode mode)
{
  LoweredPlan input = ensure_open(lower(child));
  // A position list can index storage that every chunk shares, such as a join's whole build
  // table, and a copying receiver would copy that storage once per chunk. Resolving the lists
  // here lets each chunk carry only its own rows. It must happen in lowering rather than in the
  // exchange because receivers' kernels are compiled for the shape recorded below. Compressed
  // values without a position list stay encoded within one process. Remote exchanges need plain
  // values, so multi-node lowering decodes those streams too.
  std::vector<MaterializeRequest> requests;
  for (SizeType column_idx = 0; column_idx < input.columns.size(); ++column_idx) {
    if (!multi_node_ && !input.columns[column_idx].has_pos_list) { continue; }
    requests.push_back(MaterializeRequest{
      column_idx,
      MaterializationTarget{multi_node_ ? AccessClass::plain : AccessClass::sequential,
                            RowLayout::dense}});
  }
  materialize_if_needed(
    input, requests, mode == BroadcastGatherMode::broadcast ? "broadcast" : "gather");
  PipelineId const producer            = input.pipeline_id;
  std::vector<PipelineId> const owners = collect_input_dependencies(input);
  // The sink retains whole chunks, including borrowed cache buffers. Receiving views depend on this
  // endpoint to keep the upstream storage owners alive.
  promote_cached_buffers(input, CachedBufferReleaseClass::escaping);
  finish_pipeline(input, std::make_unique<BroadcastGatherSinkBlueprint>(mode, owners), owners);
  PipelineWidth const scope =
    mode == BroadcastGatherMode::gather ? PipelineWidth::single : PipelineWidth::parallel;
  input.pipeline_id = pipeline_builder_.start(std::make_unique<ExchangeSourceBlueprint>(producer),
                                              scope,
                                              /*requires_global_barrier_before=*/true);
  input.column_provenance.assign(input.columns.size(), std::vector<PipelineId>{producer});
  input.cached_buffer_provenance.clear();
  return input;
}

LoweredPlan LoweringContext::lower_shuffle(ShuffleNode const& shuffle)
{
  LoweredPlan input         = ensure_open(lower(shuffle.input()));
  PipelineId const producer = input.pipeline_id;
  std::unique_ptr<OperatorBlueprint> sink;
  std::vector<PipelineId> retained_owners;
  if (auto const* hash = std::get_if<HashPartitioner>(&shuffle.partitioner())) {
    ColumnRefCollector key_reads;
    for (std::shared_ptr<Expression const> const& key : hash->keys()) {
      validate_expression(*key, input.columns);
      key_reads.collect(key.get());
    }
    prepare_columns_for_codegen(input, key_reads.column_indices(), "shuffle hash key");
    validate_tma_preload(input, hash->preload(), key_reads.column_indices(), "hash shuffle");
    std::vector<PipelineId> const owners = collect_input_dependencies(input);
    sink                                 = std::make_unique<HashShuffleSinkBlueprint>(
      emit_row_hash_bitcode(hash->keys(), input.columns, hash->preload().columns),
      hash->preload().tile_rows,
      owners);
  } else if (std::holds_alternative<SplitPartitioner>(shuffle.partitioner())) {
    retained_owners = collect_input_dependencies(input);
    promote_cached_buffers(input, CachedBufferReleaseClass::escaping);
    sink = std::make_unique<SplitShuffleSinkBlueprint>(retained_owners);
  } else {
    throw NotImplementedError{"Unsupported shuffle partitioner"};
  }

  // Split can borrow plain dense ranges, so their upstream owners and cache pins must survive
  // downstream reads. Hash outputs own all storage and retain no input provenance.
  finish_pipeline(input, std::move(sink), retained_owners);
  input.pipeline_id = pipeline_builder_.start(std::make_unique<ExchangeSourceBlueprint>(producer),
                                              PipelineWidth::parallel,
                                              /*requires_global_barrier_before=*/true);
  input.columns     = plain_descriptors(column_types(input.columns));
  input.column_provenance.assign(input.columns.size(), std::vector<PipelineId>{producer});
  input.cached_buffer_provenance.clear();
  return input;
}

LoweredPlan LoweringContext::lower_concatenate(ConcatenateNode const& concatenate)
{
  LoweredPlan input = ensure_open(lower(concatenate.input()));
  // The collector needs plain input and owns the concatenated values and string characters.
  normalize_concatenated_build_columns(input, "concatenate");
  std::vector<DataType> const types = column_types(input.columns);
  finish_pipeline(input,
                  std::make_unique<CollectBlueprint>(types, collect_input_dependencies(input)),
                  /*retained_provenance=*/{});
  input.columns           = plain_descriptors(types);
  input.column_provenance = empty_column_provenance(types.size());
  input.cached_buffer_provenance.clear();
  return input;
}

void LoweringContext::materialize_if_needed(
  LoweredPlan& input,
  std::vector<MaterializeRequest> const& requests,
  std::string_view consumer,
  std::vector<BufferRelocationRequest> relocation_requests)
{
  std::vector<MaterializeRequest> required;
  for (MaterializeRequest const& request : requests) {
    DBCOMPILER_EXPECTS(request.column_idx < input.columns.size(),
                       "compile_plan: materialization request names a column outside the input "
                       "schema");
    validate_nullable_encoding_read(input, request.column_idx, consumer);
    ColumnDescriptor const& column = input.columns[request.column_idx];
    DBCOMPILER_EXPECTS(!request.gather_varlen || column.type.type_id() == DataType::STRING,
                       "compile_plan: " + std::string{consumer} +
                         " can compact only STRING columns, not " +
                         describe_column(input, request.column_idx));
    if (!request.gather_varlen && column.encoding().satisfies(request.target)) { continue; }
    auto const existing =
      std::find_if(required.begin(), required.end(), [&request](MaterializeRequest const& pending) {
        return pending.column_idx == request.column_idx;
      });
    if (existing == required.end()) {
      required.push_back(request);
    } else {
      existing->target.codec_access =
        std::min(existing->target.codec_access, request.target.codec_access);
      DBCOMPILER_EXPECTS(existing->target.row_layout == request.target.row_layout,
                         "compile_plan: one materialization cannot produce two exact row layouts");
      existing->gather_varlen = existing->gather_varlen || request.gather_varlen;
    }
  }
  // Relocation is independent of layout and must survive even when nothing needs decoding.
  if (required.empty() && relocation_requests.empty()) { return; }
  // Record the current owners before updating output provenance. Materialization may detach the
  // output columns, but the gather still reads the original buffers during this pipeline.
  append_operator(input,
                  std::make_unique<MaterializeBlueprint>(
                    required, collect_input_dependencies(input), std::move(relocation_requests)));
  update_materialized_descriptors(input, required, consumer);
  // The gathered words, characters and optional validity mask are now independent of the input.
  for (MaterializeRequest const& request : required) {
    if (!request.gather_varlen) { continue; }
    input.column_provenance[request.column_idx].clear();
    if (!input.cached_buffer_provenance.empty()) {
      input.cached_buffer_provenance[request.column_idx].clear();
    }
  }
}

void LoweringContext::prepare_columns_for_codegen(LoweredPlan& input,
                                                  std::vector<SizeType> const& column_indices,
                                                  std::string_view consumer)
{
  std::vector<MaterializeRequest> requests;
  requests.reserve(column_indices.size());
  for (SizeType const column_idx : column_indices) {
    DBCOMPILER_EXPECTS(column_idx < input.columns.size(),
                       "compile_plan: codegen column index is outside the input schema");
    validate_nullable_encoding_read(input, column_idx, consumer);
    requests.push_back(MaterializeRequest{
      column_idx,
      codegen_read_target(input.columns[column_idx], read_context(input, column_idx, consumer))});
  }
  materialize_if_needed(input, requests, consumer);
}

LoweredPlan LoweringContext::lower_filter(FilterNode const& filter)
{
  LoweredPlan input = ensure_open(lower(filter.input()));
  validate_expression(filter.predicate(), input.columns);
  ColumnRefCollector predicate_reads;
  predicate_reads.collect(&filter.predicate());
  prepare_columns_for_codegen(input, predicate_reads.column_indices(), "filter predicate");
  TmaPreloadConfig const& preload = filter.preload();
  validate_tma_preload(input, preload, predicate_reads.column_indices(), "filter");
  append_operator(input,
                  std::make_unique<FilterBlueprint>(
                    emit_filter_bitcode(filter.predicate(), input.columns, preload.columns),
                    collect_input_dependencies(input),
                    preload.tile_rows));
  for (ColumnDescriptor& column : input.columns) {
    column.has_pos_list  = true;
    column.pos_list_spec = plain_spec();
  }
  if (!input.cached_buffer_provenance.empty()) {
    for (std::vector<CachedBufferOrigin>& origins : input.cached_buffer_provenance) {
      // The filter creates a new plain position list for its output, so the previous cached
      // position list is no longer reachable.
      remove_cached_buffers(origins, pos_list_buffer);
    }
  }
  return input;
}

LoweredPlan LoweringContext::lower_materialize(MaterializeNode const& materialize)
{
  LoweredPlan input = ensure_open(lower(materialize.input()));
  for (SizeType const column_idx : materialize.column_indices()) {
    DBCOMPILER_EXPECTS(column_idx < input.columns.size(),
                       "compile_plan: materialize column index " + std::to_string(column_idx) +
                         " is out of range of its input schema (" +
                         std::to_string(input.columns.size()) + " columns)");
  }
  std::vector<BufferRelocationRequest> relocations;
  for (SizeType const column_idx : materialize.relocate_column_indices()) {
    DBCOMPILER_EXPECTS(column_idx < input.columns.size(),
                       "compile_plan: relocate column index " + std::to_string(column_idx) +
                         " is out of range of its input schema (" +
                         std::to_string(input.columns.size()) + " columns)");
    relocations.push_back(BufferRelocationRequest{column_idx, all_buffers});
  }
  MaterializationTarget const plain_dense{AccessClass::plain, RowLayout::dense};
  std::vector<MaterializeRequest> requests =
    build_materialize_requests(materialize.column_indices(), plain_dense);
  for (SizeType const column_idx : materialize.compact_column_indices()) {
    DBCOMPILER_EXPECTS(column_idx < input.columns.size(),
                       "compile_plan: compact column index " + std::to_string(column_idx) +
                         " is out of range of its input schema (" +
                         std::to_string(input.columns.size()) + " columns)");
    requests.push_back(MaterializeRequest{column_idx, plain_dense, /*gather_varlen=*/true});
  }
  materialize_if_needed(input, requests, "materialization", std::move(relocations));
  return input;
}

LoweredPlan LoweringContext::replay_reusable(ReusableMaterialization const& reusable)
{
  PipelineId const pipeline_id = pipeline_builder_.replay_from_result(reusable.sink_pipeline_id);
  std::vector<std::vector<PipelineId>> provenance(reusable.columns.size());
  for (std::vector<PipelineId>& column_provenance : provenance) {
    column_provenance.push_back(reusable.sink_pipeline_id);
  }
  return LoweredPlan{pipeline_id, reusable.columns, std::move(provenance), reusable.column_names};
}

LoweredPlan LoweringContext::lower_reusable_materialize(
  ReusableMaterializeNode const& reusable_node)
{
  auto const existing_it = reusable_materializations_.find(&reusable_node);
  if (existing_it != reusable_materializations_.end()) {
    return replay_reusable(existing_it->second);
  }

  LoweredPlan input = ensure_open(lower(reusable_node.input()));
  std::vector<MaterializeRequest> materialize_requests;
  materialize_requests.reserve(input.columns.size());
  for (SizeType column_idx = 0; column_idx < input.columns.size(); ++column_idx) {
    materialize_requests.push_back(
      MaterializeRequest{column_idx, MaterializationTarget{AccessClass::plain, RowLayout::dense}});
  }
  // Record the current owners before materialization detaches the output columns, because the
  // gather still reads the original buffers during this pipeline.
  std::vector<PipelineId> source_provenance = collect_input_dependencies(input);
  update_materialized_descriptors(input, materialize_requests, "reusable materialization");

  // The reusable sink stores chunks that later pipelines borrow. Detach those chunks from storage
  // owned by earlier pipelines so those owners can be released after this pipeline completes.
  std::vector<SizeType> string_columns;
  for (SizeType column_idx = 0; column_idx < input.columns.size(); ++column_idx) {
    if (input.columns[column_idx].type.type_id() == DataType::STRING) {
      string_columns.push_back(column_idx);
      continue;
    }
    // Replays retain this pipeline's endpoint, but not storage owned by an earlier pipeline.
    DBCOMPILER_EXPECTS(!borrows_foreign_storage(input, column_idx),
                       "compile_plan: reusable materialization cannot store " +
                         describe_column(input, column_idx) +
                         ", which still borrows the buffers of an earlier pipeline",
                       NotImplementedError);
  }

  // Gathered strings no longer borrow cached varlen bytes. Other cached buffers cross the pipeline
  // boundary through the reusable endpoint.
  // Note that this is not a contradiction with empty `retained_provenance` in `finish_pipeline`.
  // Empty retained_provenance: the sink borrows no storage from earlier pipelines.
  // escaping promotion: the sink still borrows cached storage pinned by its own pipeline slot.
  if (!input.cached_buffer_provenance.empty()) {
    for (SizeType const string_column_idx : string_columns) {
      input.cached_buffer_provenance[string_column_idx].clear();
    }
  }
  promote_cached_buffers(input, CachedBufferReleaseClass::escaping);

  PipelineId const sink_pipeline_id = input.pipeline_id;
  finish_pipeline(input,
                  std::make_unique<ReusableMaterializeBlueprint>(
                    input.columns.size(), std::move(string_columns), std::move(source_provenance)),
                  /*retained_provenance=*/{});
  ReusableMaterialization materialization{
    sink_pipeline_id, std::move(input.columns), std::move(input.column_names)};
  auto const [materialization_it, did_insert] =
    reusable_materializations_.emplace(&reusable_node, std::move(materialization));
  DBCOMPILER_EXPECTS(did_insert,
                     "compile_plan: reusable materialization was registered more than once");
  return replay_reusable(materialization_it->second);
}

void LoweringContext::validate_projection(std::vector<SizeType> const& column_indices,
                                          SizeType num_input_columns)
{
  for (SizeType const column_idx : column_indices) {
    DBCOMPILER_EXPECTS(column_idx < num_input_columns,
                       "compile_plan: project column index " + std::to_string(column_idx) +
                         " is out of range of its input schema (" +
                         std::to_string(num_input_columns) + " columns)");
  }
}

bool LoweringContext::is_identity_projection(std::vector<SizeType> const& column_indices,
                                             SizeType num_input_columns)
{
  if (column_indices.size() != num_input_columns) { return false; }
  for (SizeType column_idx = 0; column_idx < num_input_columns; ++column_idx) {
    if (column_indices[column_idx] != column_idx) { return false; }
  }
  return true;
}

LoweredPlan LoweringContext::select_columns(LoweredPlan input,
                                            std::vector<SizeType> const& column_indices)
{
  validate_projection(column_indices, input.columns.size());
  DBCOMPILER_EXPECTS(input.column_provenance.size() == input.columns.size(),
                     "compile_plan: column provenance must parallel the physical schema");
  DBCOMPILER_EXPECTS(input.cached_buffer_provenance.empty() ||
                       input.cached_buffer_provenance.size() == input.columns.size(),
                     "compile_plan: cached buffer provenance must parallel the physical schema");
  std::vector<ColumnDescriptor> output_columns;
  std::vector<std::vector<PipelineId>> output_provenance;
  std::vector<std::vector<CachedBufferOrigin>> output_cached_buffer_provenance;
  output_columns.reserve(column_indices.size());
  output_provenance.reserve(column_indices.size());
  if (!input.cached_buffer_provenance.empty()) {
    output_cached_buffer_provenance.reserve(column_indices.size());
  }
  for (SizeType const column_idx : column_indices) {
    output_columns.push_back(input.columns[column_idx]);
    output_provenance.push_back(input.column_provenance[column_idx]);
    if (!input.cached_buffer_provenance.empty()) {
      output_cached_buffer_provenance.push_back(input.cached_buffer_provenance[column_idx]);
    }
  }
  return LoweredPlan{input.pipeline_id,
                     std::move(output_columns),
                     std::move(output_provenance),
                     select_column_names(input.column_names, column_indices),
                     std::move(output_cached_buffer_provenance)};
}

namespace {
std::pair<std::string, std::string> string_id_mapping_origin(PlanNode const& node,
                                                             SizeType column_idx)
{
  if (auto const* scan = dynamic_cast<TableScanNode const*>(&node)) {
    DBCOMPILER_EXPECTS(column_idx < scan->column_names().size(), "Dictionary column out of range");
    return {scan->table_name(), scan->column_names()[column_idx]};
  }
  if (auto const* filter = dynamic_cast<FilterNode const*>(&node)) {
    return string_id_mapping_origin(filter->input(), column_idx);
  }
  if (auto const* project = dynamic_cast<ProjectNode const*>(&node)) {
    DBCOMPILER_EXPECTS(column_idx < project->projections().size(),
                       "Dictionary column out of range");
    auto const* source_idx = std::get_if<SizeType>(&project->projections()[column_idx]);
    DBCOMPILER_EXPECTS(source_idx != nullptr,
                       "Cannot extract codes from a computed expression",
                       NotImplementedError);
    return string_id_mapping_origin(project->input(), *source_idx);
  }
  throw NotImplementedError{"StringToIdNode must follow scans, filters, or index projections"};
}
}  // namespace
LoweredPlan LoweringContext::lower_string_id_mapping(StringIdMappingNode const& node)
{
  LoweredPlan input = ensure_open(lower(node.input()));
  std::vector<SizeType> indices;
  std::vector<Column const*> dictionaries;
  for (StringIdMappingColumn const& column : node.columns()) {
    DBCOMPILER_EXPECTS(column.column_idx < input.columns.size(), "Dictionary column out of range");
    DBCOMPILER_EXPECTS(
      std::find(indices.begin(), indices.end(), column.column_idx) == indices.end(),
      "Duplicate dictionary conversion column");
    indices.push_back(column.column_idx);
    auto const& schema = catalog_.get_schema(column.table_name);
    auto source_column = std::find_if(schema.begin(), schema.end(), [&](auto const& candidate) {
      return candidate.name == column.column_name;
    });
    DBCOMPILER_EXPECTS(source_column != schema.end(), "Unknown dictionary column");
    DBCOMPILER_EXPECTS(source_column->dict_is_global,
                       "Run global dictionary maintenance before compiling this plan");
    auto const& partitions = catalog_.get_partitions(column.table_name);
    DBCOMPILER_EXPECTS(!partitions.empty(), "Dictionary conversion requires a loaded partition");
    SizeType const source_idx = std::distance(schema.begin(), source_column);
    dictionaries.push_back(partitions.front()->column(source_idx));
    ColumnDescriptor const& descriptor = input.columns[column.column_idx];
    if (node.to_string()) {
      DBCOMPILER_EXPECTS(descriptor.type == DataType{DataType::INT32},
                         "IdToStringNode requires non-nullable INT32");
    } else {
      DBCOMPILER_EXPECTS(descriptor.type == DataType{DataType::STRING} && descriptor.has_pos_list,
                         "StringToIdNode requires a non-nullable dictionary string column");
      auto const origin = string_id_mapping_origin(node.input(), column.column_idx);
      DBCOMPILER_EXPECTS(origin.first == column.table_name && origin.second == column.column_name,
                         "StringToIdNode references the wrong catalog dictionary");
    }
  }
  append_operator(
    input,
    std::make_unique<StringIdMappingBlueprint>(node.columns(), node.to_string(), dictionaries));
  for (SizeType column_idx : indices) {
    input.columns[column_idx] =
      ColumnDescriptor{.type = DataType{node.to_string() ? DataType::STRING : DataType::INT32},
                       .has_pos_list = node.to_string()};
    input.column_provenance[column_idx].clear();
    if (!input.cached_buffer_provenance.empty()) {
      input.cached_buffer_provenance[column_idx].clear();
    }
  }
  return input;
}

LoweredPlan LoweringContext::lower_project(ProjectNode const& project)
{
  if (project.is_index_only()) {
    reject_tma_preload(project.preload(),
                       "project",
                       "it only selects input columns and evaluates no expression per row");
    std::vector<SizeType> column_indices;
    column_indices.reserve(project.projections().size());
    for (ProjectNode::Projection const& projection : project.projections()) {
      column_indices.push_back(std::get<SizeType>(projection));
    }

    // These join lowerings could use lower(project.input()) for correctness, but that would lower
    // the join as though every logical output column were required, which means the join build sink
    // would retain unused output columns in the endpoint.
    if (InnerJoinNode const* inner_join = dynamic_cast<InnerJoinNode const*>(&project.input())) {
      return lower_inner_join(*inner_join, &column_indices);
    }
    if (LeftOuterJoinNode const* outer_join =
          dynamic_cast<LeftOuterJoinNode const*>(&project.input())) {
      return lower_left_outer_join(*outer_join, &column_indices);
    }
    if (SemiJoinNode const* semi_join = dynamic_cast<SemiJoinNode const*>(&project.input());
        semi_join != nullptr && semi_join->build_strategy() == JoinBuildStrategy::build_left) {
      return lower_build_left_selection_join(*semi_join, /*anti=*/false, &column_indices);
    }
    if (AntiJoinNode const* anti_join = dynamic_cast<AntiJoinNode const*>(&project.input());
        anti_join != nullptr && anti_join->build_strategy() == JoinBuildStrategy::build_left) {
      return lower_build_left_selection_join(*anti_join, /*anti=*/true, &column_indices);
    }

    LoweredPlan input = ensure_open(lower(project.input()));
    validate_projection(column_indices, input.columns.size());
    append_operator(input, std::make_unique<ProjectBlueprint>(column_indices));
    return select_columns(std::move(input), column_indices);
  }

  LoweredPlan input = ensure_open(lower(project.input()));
  DBCOMPILER_EXPECTS(input.column_provenance.size() == input.columns.size(),
                     "compile_plan: column provenance must parallel the physical schema");
  DBCOMPILER_EXPECTS(input.cached_buffer_provenance.empty() ||
                       input.cached_buffer_provenance.size() == input.columns.size(),
                     "compile_plan: cached buffer provenance must parallel the physical schema");

  ColumnRefCollector expression_reads;
  for (ProjectNode::Projection const& projection : project.projections()) {
    if (auto const* expression = std::get_if<std::shared_ptr<Expression const>>(&projection)) {
      validate_expression(**expression, input.columns);
      expression_reads.collect(expression->get());
    }
  }
  prepare_columns_for_codegen(input, expression_reads.column_indices(), "project expression");
  TmaPreloadConfig const& preload = project.preload();
  validate_tma_preload(input, preload, expression_reads.column_indices(), "project");

  std::vector<ProjectColumn> project_columns;
  std::vector<std::shared_ptr<Expression const>> expressions;
  std::vector<ColumnDescriptor> output_columns;
  std::vector<std::vector<PipelineId>> output_provenance;
  std::vector<std::vector<CachedBufferOrigin>> output_cached_buffer_provenance;
  std::vector<std::string> output_names;
  project_columns.reserve(project.projections().size());
  output_columns.reserve(project.projections().size());
  output_provenance.reserve(project.projections().size());
  output_names.reserve(project.projections().size());

  output_cached_buffer_provenance.reserve(project.projections().size());
  for (ProjectNode::Projection const& projection : project.projections()) {
    if (SizeType const* input_column_idx = std::get_if<SizeType>(&projection)) {
      validate_projection({*input_column_idx}, input.columns.size());
      project_columns.push_back(MovedInputColumn{*input_column_idx});
      output_columns.push_back(input.columns[*input_column_idx]);
      output_provenance.push_back(input.column_provenance[*input_column_idx]);
      if (input.cached_buffer_provenance.empty()) {
        output_cached_buffer_provenance.emplace_back();
      } else {
        output_cached_buffer_provenance.push_back(
          input.cached_buffer_provenance[*input_column_idx]);
      }
      output_names.push_back(*input_column_idx < input.column_names.size()
                               ? input.column_names[*input_column_idx]
                               : std::string{});
      continue;
    }

    std::shared_ptr<Expression const> const& expression =
      std::get<std::shared_ptr<Expression const>>(projection);
    // A computed column owns its bytes: the operator copies out-of-line string results from the
    // source column after evaluating them, so no provenance is recorded for it.
    project_columns.push_back(classify_computed_column(*expression));
    expressions.push_back(expression);
    output_columns.push_back(ColumnDescriptor{expression->type()});
    output_provenance.emplace_back();
    output_cached_buffer_provenance.emplace_back();
    output_names.emplace_back();
  }

  append_operator(input,
                  std::make_unique<ProjectBlueprint>(
                    emit_project_bitcode(expressions, input.columns, preload.columns),
                    std::move(project_columns),
                    preload.tile_rows));
  return LoweredPlan{input.pipeline_id,
                     std::move(output_columns),
                     std::move(output_provenance),
                     std::move(output_names),
                     std::move(output_cached_buffer_provenance)};
}

SizeType LoweringContext::key_column_index(std::shared_ptr<Expression const> const& key,
                                           char const* join_name,
                                           char const* side)
{
  ColumnRefExpression const* const column = dynamic_cast<ColumnRefExpression const*>(key.get());
  if (column == nullptr) {
    throw NotImplementedError{std::string{"compile_plan: "} + join_name + " " + side +
                              " key must be a bare column reference (v1)"};
  }
  return column->column_idx();
}

void LoweringContext::validate_join_inputs(EqualityJoinNode const& join,
                                           LoweredPlan const& left,
                                           LoweredPlan const& right)
{
  for (std::shared_ptr<Expression const> const& key : join.left_keys()) {
    validate_expression(*key, left.columns);
  }
  for (std::shared_ptr<Expression const> const& key : join.right_keys()) {
    validate_expression(*key, right.columns);
  }
  if (join.residual_predicate() != nullptr) {
    std::vector<DataType> const left_types  = column_types(left.columns);
    std::vector<DataType> const right_types = column_types(right.columns);
    JoinColumnRefValidator validator{left_types, right_types};
    join.residual_predicate()->accept(validator);
  }
}

void LoweringContext::materialize_join_keys(
  LoweredPlan& input,
  std::vector<std::shared_ptr<Expression const>> const& keys,
  char const* join_name,
  char const* side)
{
  std::vector<SizeType> key_columns;
  key_columns.reserve(keys.size());
  for (std::shared_ptr<Expression const> const& key : keys) {
    key_columns.push_back(key_column_index(key, join_name, side));
  }
  materialize_if_needed(input,
                        build_materialize_requests(
                          key_columns, MaterializationTarget{AccessClass::plain, RowLayout::dense}),
                        std::string{join_name} + " " + side + " build key");
}

void LoweringContext::normalize_concatenated_build_columns(LoweredPlan& right,
                                                           std::string_view consumer)
{
  // The build sink merges its buffered chunks with `concatenate`. Each column in the output is
  // dense, plain, and owning.
  //
  // `concatenate` gathers plain position lists itself but cannot decode codecs, so any
  // encoded column, whether used by the join or not, is decoded by a materialization ahead of the
  // sink. This is because the sink concatenates every column.
  std::vector<SizeType> decode_columns;
  for (SizeType column_idx = 0; column_idx < right.columns.size(); ++column_idx) {
    ColumnDescriptor const& column = right.columns[column_idx];
    if (!column.value_spec->is_plain() || !column.pos_list_spec->is_plain()) {
      decode_columns.push_back(column_idx);
    }
  }
  materialize_if_needed(
    right,
    build_materialize_requests(decode_columns,
                               MaterializationTarget{AccessClass::plain, RowLayout::dense}),
    consumer);

  // The generated code addresses the concatenated table, not the buffered chunks, so every
  // descriptor drops its position list to match the shape the kernels will see. Provenance is
  // unchanged since the buffered chunks still borrow their producers' buffers until `concatenate`
  // in the sink's finalize gathers them.
  for (ColumnDescriptor& column : right.columns) {
    column.has_pos_list  = false;
    column.pos_list_spec = plain_spec();
  }
}

std::optional<RleProbePlan> LoweringContext::choose_rle_probe_plan(EqualityJoinNode const& join,
                                                                   LoweredPlan const& probe,
                                                                   JoinProbeSide probe_side,
                                                                   char const* join_name)
{
  bool const probe_is_left = probe_side == JoinProbeSide::left;
  std::vector<std::shared_ptr<Expression const>> const& probe_keys =
    probe_is_left ? join.left_keys() : join.right_keys();
  std::vector<std::shared_ptr<Expression const>> const& build_keys =
    probe_is_left ? join.right_keys() : join.left_keys();
  // One run value stands for one key, so a composite key has nothing to hash per run.
  if (probe_keys.size() != 1) { return std::nullopt; }
  char const* const probe_side_name = probe_is_left ? "left" : "right";
  char const* const build_side_name = probe_is_left ? "right" : "left";
  SizeType const probe_key_idx = key_column_index(probe_keys.front(), join_name, probe_side_name);
  std::optional<CodecKind> const run_values_codec =
    rle_probe_run_values_codec(probe.columns[probe_key_idx]);
  if (!run_values_codec.has_value()) { return std::nullopt; }
  return RleProbePlan{key_column_index(build_keys.front(), join_name, build_side_name),
                      probe_key_idx,
                      *run_values_codec};
}

void LoweringContext::prepare_rle_probe_key(LoweredPlan& probe,
                                            RleProbePlan const& rle_probe_plan,
                                            std::string_view probe_name)
{
  // The runs have to stand before the probe runs, and nothing weaker than `searchable` restores
  // boundaries the kernel reads as a dense array.
  materialize_if_needed(
    probe,
    {MaterializeRequest{rle_probe_plan.probe_key_idx,
                        MaterializationTarget{AccessClass::searchable, RowLayout::dense}}},
    probe_name);

  // The kernel is compiled for one run-values encoding, so the shape lowering predicted has to be
  // the shape it asks for.
  ColumnDescriptor const& key = probe.columns[rle_probe_plan.probe_key_idx];
  DBCOMPILER_EXPECTS(!key.has_pos_list && key.value_spec->kind() == CodecKind::rle,
                     "compile_plan: the run-oriented probe key lost its runs while being prepared");
  RleSpec const& runs = std::get<RleSpec>(key.value_spec->node());
  DBCOMPILER_EXPECTS(
    runs.run_ends->is_plain() && runs.run_values->kind() == rle_probe_plan.run_values_codec,
    "compile_plan: the run-oriented probe key was prepared into a shape no probe "
    "kernel was compiled for");
}

BuildLeftProbeLowering LoweringContext::lower_rle_probe_side(LoweredPlan& right,
                                                             RleProbePlan const& rle_probe_plan,
                                                             EqualityJoinNode const& join,
                                                             LoweredPlan const& left,
                                                             std::string_view right_name)
{
  prepare_rle_probe_key(right, rle_probe_plan, right_name);

  RleJoinBitcode bitcode = emit_rle_semi_join(join.left_keys().front(),
                                              join.right_keys().front(),
                                              join.residual_predicate(),
                                              left.columns,
                                              right.columns);
  return BuildLeftProbeLowering{
    std::make_unique<RleSemiJoinBuildLeftProbeBlueprint>(std::move(bitcode.probe_hash_source),
                                                         std::move(bitcode.residual_source),
                                                         rle_probe_plan.run_values_codec,
                                                         rle_probe_plan.build_key_idx,
                                                         rle_probe_plan.probe_key_idx,
                                                         left.pipeline_id,
                                                         collect_input_dependencies(right)),
    std::move(bitcode.build_hasher_source)};
}

LoweredPlan LoweringContext::lower_build_left_selection_join(
  EqualityJoinNode const& join, bool anti, std::vector<SizeType> const* projected_column_indices)
{
  SemiJoinNode const* semi      = dynamic_cast<SemiJoinNode const*>(&join);
  AntiJoinNode const* anti_join = dynamic_cast<AntiJoinNode const*>(&join);
  bool const merge_match_masks =
    semi != nullptr ? semi->replicated_build() : anti_join->replicated_build();
  if (merge_match_masks) {
    DBCOMPILER_EXPECTS(dynamic_cast<BroadcastNode const*>(&join.left()) != nullptr,
                       "Match mask merging requires an immediate broadcast left input",
                       NotImplementedError);
  }
  LoweredPlan left  = ensure_open(lower(join.left()));
  LoweredPlan right = ensure_open(lower(join.right()));
  if (merge_match_masks) {
    // A single-width probe binds every replica to instance 0, whose mask follows instance 0's
    // build chunk order, so the other replicas would attach those masks to the wrong rows.
    DBCOMPILER_EXPECTS(pipeline_builder_.width(right.pipeline_id) == PipelineWidth::parallel,
                       "Match mask merging requires a parallel right input",
                       NotImplementedError);
  }
  validate_join_inputs(join, left, right);
  if (projected_column_indices != nullptr) {
    validate_projection(*projected_column_indices, left.columns.size());
  }
  // Columns carried from the build side to the emit stage.
  std::vector<SizeType> output_column_indices =
    projection_or_all_columns(projected_column_indices, left.columns.size());
  char const* const join_name  = anti ? "anti join" : "semi join";
  std::string const left_name  = std::string{join_name} + " left input";
  std::string const right_name = std::string{join_name} + " right input";
  reject_tma_preload(
    join.left_preload(), join_name, "build_left buffers the left input instead of probing with it");
  materialize_join_keys(left, join.left_keys(), join_name, "left");

  // Whether the probe side takes the run-oriented path. This is decided before the probe key is
  // prepared for a row-by-row read, because that preparation is what would decode the runs away.
  std::optional<RleProbePlan> const rle_probe_plan =
    choose_rle_probe_plan(join, right, JoinProbeSide::right, join_name);

  ColumnRefCollector right_reads;
  right_reads.collect(join.residual_predicate(), ExpressionInputSide::right);
  if (rle_probe_plan.has_value()) {
    // The run-oriented residual receives this key as the current run value, so it must remain RLE.
    right_reads.exclude(rle_probe_plan->probe_key_idx);
  } else {
    right_reads.collect(join.right_keys());
  }
  prepare_columns_for_codegen(right, right_reads.column_indices(), right_name);
  ColumnRefCollector left_reads;
  left_reads.collect(join.residual_predicate(), ExpressionInputSide::left);
  prepare_columns_for_codegen(left, left_reads.column_indices(), left_name);

  TmaPreloadConfig const& preload = join.right_preload();
  BuildLeftProbeLowering probe;
  if (rle_probe_plan.has_value()) {
    reject_tma_preload(
      preload, join_name, "the right input's runs are probed run by run rather than row by row");
    probe = lower_rle_probe_side(right, *rle_probe_plan, join, left, right_name);
  } else {
    validate_tma_preload(right, preload, right_reads.column_indices(), right_name);
    EqualityJoinBitcode bitcode = emit_equality_join(join.left_keys(),
                                                     join.right_keys(),
                                                     join.residual_predicate(),
                                                     left.columns,
                                                     right.columns,
                                                     JoinProbeSide::right,
                                                     preload.columns);
    probe                       = BuildLeftProbeLowering{
      std::make_unique<SemiJoinBuildLeftProbeBlueprint>(std::move(bitcode.probe_hasher_source),
                                                        std::move(bitcode.predicate_source),
                                                        left.pipeline_id,
                                                        collect_input_dependencies(right),
                                                        preload.tile_rows),
      std::move(bitcode.build_hasher_source)};
  }

  std::vector<ColumnDescriptor> output_columns;
  output_columns.reserve(output_column_indices.size());
  for (SizeType const column_idx : output_column_indices) {
    output_columns.push_back(left.columns[column_idx]);
  }
  std::vector<DataType> output_column_types = column_types(output_columns);
  std::vector<std::string> output_names =
    select_column_names(left.column_names, output_column_indices);

  // The completed build sink retains borrowed rows, so their storage owners and cache pins must
  // remain until the endpoint is released.
  promote_cached_buffers(left, CachedBufferReleaseClass::escaping);
  std::vector<PipelineId> const left_provenance = collect_input_dependencies(left);
  finish_pipeline(left,
                  std::make_unique<JoinBuildBlueprint>(std::move(probe.build_hasher_source),
                                                       JoinBuildBlueprint::Layout::multi_chunk,
                                                       std::move(output_column_indices),
                                                       std::move(output_column_types),
                                                       left_provenance),
                  /*retained_provenance=*/left_provenance);
  finish_pipeline(right, std::move(probe.probe_blueprint), /*retained_provenance=*/{});

  std::optional<PipelineId> mask_exchange;
  if (merge_match_masks) {
    mask_exchange = pipeline_builder_.start(
      std::make_unique<SemiJoinMatchMaskSourceBlueprint>(left.pipeline_id, right.pipeline_id),
      pipeline_builder_.width(left.pipeline_id));
    pipeline_builder_.finish(
      *mask_exchange,
      std::make_unique<SplitShuffleSinkBlueprint>(std::vector<PipelineId>{right.pipeline_id}),
      /*retained_provenance=*/{right.pipeline_id});
  }
  std::unique_ptr<OperatorBlueprint> emit_blueprint;
  if (anti) {
    emit_blueprint = std::make_unique<AntiJoinBuildLeftEmitBlueprint>(
      left.pipeline_id, right.pipeline_id, mask_exchange);
  } else {
    emit_blueprint = std::make_unique<SemiJoinBuildLeftEmitBlueprint>(
      left.pipeline_id, right.pipeline_id, mask_exchange);
  }
  PipelineId const emit_pipeline_id =
    pipeline_builder_.start(std::move(emit_blueprint),
                            pipeline_builder_.width(left.pipeline_id),
                            /*requires_global_barrier_before=*/merge_match_masks);
  for (ColumnDescriptor& column : output_columns) {
    column.has_pos_list  = true;
    column.pos_list_spec = plain_spec();
  }
  std::vector<std::vector<PipelineId>> output_provenance(output_columns.size(),
                                                         std::vector<PipelineId>{left.pipeline_id});
  return LoweredPlan{emit_pipeline_id,
                     std::move(output_columns),
                     std::move(output_provenance),
                     std::move(output_names)};
}

LoweredPlan LoweringContext::lower_build_right_selection_join(EqualityJoinNode const& join,
                                                              bool anti)
{
  // Dependencies must point to smaller pipeline IDs, so lower the build side first even though it
  // is the logical right input.
  LoweredPlan right = ensure_open(lower(join.right()));
  LoweredPlan left  = ensure_open(lower(join.left()));
  validate_join_inputs(join, left, right);
  char const* const join_name  = anti ? "anti join" : "semi join";
  std::string const left_name  = std::string{join_name} + " left input";
  std::string const right_name = std::string{join_name} + " right input";
  materialize_join_keys(right, join.right_keys(), join_name, "right");
  ColumnRefCollector left_reads;
  left_reads.collect(join.left_keys());
  left_reads.collect(join.residual_predicate(), ExpressionInputSide::left);
  prepare_columns_for_codegen(left, left_reads.column_indices(), left_name);
  ColumnRefCollector right_reads;
  right_reads.collect(join.residual_predicate(), ExpressionInputSide::right);
  prepare_columns_for_codegen(right, right_reads.column_indices(), right_name);
  reject_tma_preload(join.right_preload(),
                     join_name,
                     "build_right buffers the right input instead of probing with it");
  TmaPreloadConfig const& preload = join.left_preload();
  validate_tma_preload(left, preload, left_reads.column_indices(), left_name);

  EqualityJoinBitcode bitcode                    = emit_equality_join(join.left_keys(),
                                                                      join.right_keys(),
                                                                      join.residual_predicate(),
                                                                      left.columns,
                                                                      right.columns,
                                                                      JoinProbeSide::left,
                                                                      preload.columns);
  std::vector<PipelineId> const right_provenance = collect_input_dependencies(right);
  // The build endpoint retains its input rows for probing.
  promote_cached_buffers(right, CachedBufferReleaseClass::escaping);
  finish_pipeline(right,
                  std::make_unique<JoinBuildBlueprint>(std::move(bitcode.build_hasher_source),
                                                       JoinBuildBlueprint::Layout::multi_chunk,
                                                       std::vector<SizeType>{},
                                                       std::vector<DataType>{},
                                                       right_provenance),
                  /*retained_provenance=*/right_provenance);
  if (anti) {
    append_operator(
      left,
      std::make_unique<AntiJoinBuildRightProbeBlueprint>(std::move(bitcode.probe_hasher_source),
                                                         std::move(bitcode.predicate_source),
                                                         right.pipeline_id,
                                                         collect_input_dependencies(left),
                                                         preload.tile_rows));
  } else {
    append_operator(
      left,
      std::make_unique<SemiJoinBuildRightProbeBlueprint>(std::move(bitcode.probe_hasher_source),
                                                         std::move(bitcode.predicate_source),
                                                         right.pipeline_id,
                                                         collect_input_dependencies(left),
                                                         preload.tile_rows));
  }
  for (ColumnDescriptor& column : left.columns) {
    column.has_pos_list  = true;
    column.pos_list_spec = plain_spec();
  }
  if (!left.cached_buffer_provenance.empty()) {
    for (std::vector<CachedBufferOrigin>& origins : left.cached_buffer_provenance) {
      // The probe creates a new selection position list and composes it with any existing position
      // list. The old cached position list is read during composition, but the output column
      // references only the newly composed, owning position list afterward.
      remove_cached_buffers(origins, pos_list_buffer);
    }
  }
  return left;
}

LoweredPlan LoweringContext::lower_semi_join(SemiJoinNode const& semi_join)
{
  if (semi_join.build_strategy() == JoinBuildStrategy::build_right) {
    DBCOMPILER_EXPECTS(!semi_join.replicated_build(),
                       "Replicated-build semi join requires build-left strategy",
                       NotImplementedError);
    return lower_build_right_selection_join(semi_join, /*anti=*/false);
  }
  return lower_build_left_selection_join(semi_join, /*anti=*/false);
}

LoweredPlan LoweringContext::lower_anti_join(AntiJoinNode const& anti_join)
{
  if (anti_join.build_strategy() == JoinBuildStrategy::build_right) {
    DBCOMPILER_EXPECTS(!anti_join.replicated_build(),
                       "Replicated-build anti join requires build-left strategy",
                       NotImplementedError);
    return lower_build_right_selection_join(anti_join, /*anti=*/true);
  }
  return lower_build_left_selection_join(anti_join, /*anti=*/true);
}

LoweredPlan LoweringContext::lower_singleton_join(SingletonJoinNode const& join)
{
  // Dependencies must point to smaller pipeline IDs, so lower the right (build) side first.
  LoweredPlan right = ensure_open(lower(join.right()));
  LoweredPlan left  = ensure_open(lower(join.left()));
  {
    std::vector<DataType> const left_types  = column_types(left.columns);
    std::vector<DataType> const right_types = column_types(right.columns);
    JoinColumnRefValidator validator{left_types, right_types};
    join.predicate().accept(validator);
  }
  std::string const left_name = "singleton join left input";
  ColumnRefCollector left_reads;
  left_reads.collect(&join.predicate(), ExpressionInputSide::left);
  prepare_columns_for_codegen(left, left_reads.column_indices(), left_name);
  // The sink rebuilds the row with `concatenate`, which cannot decode codecs, so decode every
  // encoded right column ahead of it and describe the dense layout the predicate will read.
  normalize_concatenated_build_columns(right, "singleton join build");
  TmaPreloadConfig const& preload = join.left_preload();
  validate_tma_preload(left, preload, left_reads.column_indices(), left_name);

  NvvmSource predicate =
    emit_singleton_join_predicate(join.predicate(), left.columns, right.columns, preload.columns);
  // The upstream storage owners are execution dependencies: they must live while the sink buffers
  // borrowed chunks and while its finalize rebuilds them. No retained provenance is needed: the
  // rebuilt row owns every buffer.
  finish_pipeline(right,
                  std::make_unique<SingletonBuildBlueprint>(collect_input_dependencies(right)),
                  /*retained_provenance=*/{});
  append_operator(left,
                  std::make_unique<SingletonJoinProbeBlueprint>(std::move(predicate),
                                                                right.pipeline_id,
                                                                collect_input_dependencies(left),
                                                                preload.tile_rows));
  for (ColumnDescriptor& column : left.columns) {
    column.has_pos_list  = true;
    column.pos_list_spec = plain_spec();
  }
  if (!left.cached_buffer_provenance.empty()) {
    for (std::vector<CachedBufferOrigin>& origins : left.cached_buffer_provenance) {
      // The probe creates a new selection position list and composes it with any existing position
      // list, after which the output references only the newly composed, owning position list.
      remove_cached_buffers(origins, pos_list_buffer);
    }
  }
  return left;
}

LoweredPlan LoweringContext::lower_inner_join(InnerJoinNode const& inner_join,
                                              std::vector<SizeType> const* projected_column_indices)
{
  LoweredPlan right = ensure_open(lower(inner_join.right()));
  LoweredPlan left  = ensure_open(lower(inner_join.left()));
  validate_join_inputs(inner_join, left, right);
  SizeType const num_left_columns  = left.columns.size();
  SizeType const num_right_columns = right.columns.size();
  SizeType const num_join_columns  = num_left_columns + num_right_columns;
  std::vector<SizeType> logical_projection;
  if (projected_column_indices == nullptr) {
    logical_projection.reserve(num_join_columns);
    for (SizeType column_idx = 0; column_idx < num_join_columns; ++column_idx) {
      logical_projection.push_back(column_idx);
    }
  } else {
    validate_projection(*projected_column_indices, num_join_columns);
    logical_projection = *projected_column_indices;
  }

  std::vector<SizeType> right_output_indices;
  for (SizeType const logical_column_idx : logical_projection) {
    if (logical_column_idx < num_left_columns) { continue; }
    right_output_indices.push_back(logical_column_idx - num_left_columns);
  }
  // `concatenate` cannot decode codecs, so normalize every encoded build column and update the
  // descriptors to the dense layout the sink produces.
  normalize_concatenated_build_columns(right, "inner join build");

  reject_tma_preload(inner_join.right_preload(),
                     "inner join",
                     "it always builds from the right input instead of probing with it");
  TmaPreloadConfig const& preload = inner_join.left_preload();

  std::optional<RleProbePlan> const rle_probe_plan =
    inner_join.strategy() == InnerJoinStrategy::distinct_right_keys && preload.columns.empty()
      ? choose_rle_probe_plan(inner_join, left, JoinProbeSide::left, "inner join")
      : std::nullopt;

  ColumnRefCollector left_reads;
  left_reads.collect(inner_join.residual_predicate(), ExpressionInputSide::left);
  if (rle_probe_plan.has_value()) {
    // The run-oriented residual receives this key as the current run value, so it must remain RLE.
    left_reads.exclude(rle_probe_plan->probe_key_idx);
  } else {
    left_reads.collect(inner_join.left_keys());
  }
  prepare_columns_for_codegen(left, left_reads.column_indices(), "inner join left input");

  NvvmSource build_hasher_source;
  std::unique_ptr<OperatorBlueprint> probe_blueprint;
  if (rle_probe_plan.has_value()) {
    prepare_rle_probe_key(left, *rle_probe_plan, "inner join left input");
    RleJoinBitcode bitcode = emit_rle_distinct_inner_join(inner_join.right_keys().front(),
                                                          inner_join.left_keys().front(),
                                                          inner_join.residual_predicate(),
                                                          right.columns,
                                                          left.columns);
    build_hasher_source    = std::move(bitcode.build_hasher_source);
    probe_blueprint        = std::make_unique<RleDistinctKeyInnerJoinProbeBlueprint>(
      std::move(bitcode.probe_hash_source),
      std::move(bitcode.residual_source),
      rle_probe_plan->run_values_codec,
      rle_probe_plan->build_key_idx,
      rle_probe_plan->probe_key_idx,
      inner_join.residual_predicate() != nullptr,
      right.pipeline_id,
      collect_input_dependencies(left));
  } else {
    validate_tma_preload(left, preload, left_reads.column_indices(), "inner join left input");
    EqualityJoinBitcode bitcode = emit_equality_join(inner_join.left_keys(),
                                                     inner_join.right_keys(),
                                                     inner_join.residual_predicate(),
                                                     left.columns,
                                                     right.columns,
                                                     JoinProbeSide::left,
                                                     preload.columns);
    build_hasher_source         = std::move(bitcode.build_hasher_source);
    probe_blueprint =
      std::make_unique<InnerJoinProbeBlueprint>(std::move(bitcode.probe_hasher_source),
                                                std::move(bitcode.predicate_source),
                                                right.pipeline_id,
                                                inner_join.strategy(),
                                                collect_input_dependencies(left),
                                                preload.tile_rows);
  }
  std::vector<SizeType> output_column_indices;
  std::vector<DataType> output_column_types;
  output_column_indices = right_output_indices;
  output_column_types.reserve(right_output_indices.size());
  for (SizeType const column_idx : right_output_indices) {
    output_column_types.push_back(right.columns[column_idx].type);
  }
  // The upstream storage owners are execution dependencies: they must live while the sink buffers
  // borrowed chunks and while its finalize concatenates them. No retained provenance is needed: the
  // concatenated build table owns every buffer.
  std::vector<PipelineId> const right_provenance = collect_input_dependencies(right);
  finish_pipeline(right,
                  std::make_unique<JoinBuildBlueprint>(std::move(build_hasher_source),
                                                       JoinBuildBlueprint::Layout::concatenate,
                                                       std::move(output_column_indices),
                                                       std::move(output_column_types),
                                                       right_provenance),
                  /*retained_provenance=*/{});

  append_operator(left, std::move(probe_blueprint));

  for (ColumnDescriptor& column : left.columns) {
    column.has_pos_list  = true;
    column.pos_list_spec = plain_spec();
  }
  if (!left.cached_buffer_provenance.empty()) {
    for (std::vector<CachedBufferOrigin>& origins : left.cached_buffer_provenance) {
      remove_cached_buffers(origins, pos_list_buffer);
    }
  }
  std::vector<ColumnDescriptor> physical_columns = std::move(left.columns);
  physical_columns.reserve(num_left_columns + right_output_indices.size());
  for (SizeType const column_idx : right_output_indices) {
    ColumnDescriptor column = right.columns[column_idx];
    column.has_pos_list     = true;
    column.pos_list_spec    = plain_spec();
    physical_columns.push_back(std::move(column));
  }
  std::vector<std::vector<PipelineId>> output_provenance = std::move(left.column_provenance);
  output_provenance.insert(output_provenance.end(),
                           right_output_indices.size(),
                           std::vector<PipelineId>{right.pipeline_id});
  std::vector<std::vector<CachedBufferOrigin>> output_cached_buffer_provenance;
  if (!left.cached_buffer_provenance.empty()) {
    output_cached_buffer_provenance = std::move(left.cached_buffer_provenance);
    // For JoinBuildBlueprint::Layout::concatenate, the build sink copies selected right-side
    // columns into a new concatenated table that owns all its buffers. Therefore, right-side join
    // outputs reference the build pipeline’s owning table, not the original cached scan buffers.
    output_cached_buffer_provenance.insert(output_cached_buffer_provenance.end(),
                                           right_output_indices.size(),
                                           std::vector<CachedBufferOrigin>{});
  }
  std::vector<std::string> output_names = std::move(left.column_names);
  output_names.resize(num_left_columns);
  std::vector<std::string> const right_names =
    select_column_names(right.column_names, right_output_indices);
  output_names.insert(output_names.end(), right_names.begin(), right_names.end());
  output_names.resize(physical_columns.size());
  LoweredPlan physical_output{left.pipeline_id,
                              std::move(physical_columns),
                              std::move(output_provenance),
                              std::move(output_names),
                              std::move(output_cached_buffer_provenance)};

  std::vector<SizeType> physical_projection;
  physical_projection.reserve(logical_projection.size());
  for (SizeType const logical_column_idx : logical_projection) {
    if (logical_column_idx < num_left_columns) {
      physical_projection.push_back(logical_column_idx);
      continue;
    }
    SizeType const right_column_idx = logical_column_idx - num_left_columns;
    auto const found =
      std::find(right_output_indices.begin(), right_output_indices.end(), right_column_idx);
    DBCOMPILER_EXPECTS(found != right_output_indices.end(),
                       "compile_plan: projected inner-join column was not built");
    SizeType const physical_right_column_idx =
      static_cast<SizeType>(std::distance(right_output_indices.begin(), found));
    physical_projection.push_back(num_left_columns + physical_right_column_idx);
  }
  if (is_identity_projection(physical_projection, physical_output.columns.size())) {
    return physical_output;
  }
  append_operator(physical_output, std::make_unique<ProjectBlueprint>(physical_projection));
  return select_columns(std::move(physical_output), physical_projection);
}

LoweredPlan LoweringContext::lower_left_outer_join(
  LeftOuterJoinNode const& outer_join, std::vector<SizeType> const* projected_column_indices)
{
  JoinBuildStrategy const build_strategy = outer_join.resolved_build_strategy();
  bool const build_is_left               = build_strategy == JoinBuildStrategy::build_left;
  bool const probe_is_left               = !build_is_left;
  bool const preserve_probe              = probe_is_left;

  // Dependencies must point to smaller pipeline IDs, so lower the chosen build before the probe.
  std::optional<LoweredPlan> left_storage;
  std::optional<LoweredPlan> right_storage;
  if (build_is_left) {
    left_storage.emplace(ensure_open(lower(outer_join.left())));
    right_storage.emplace(ensure_open(lower(outer_join.right())));
  } else {
    right_storage.emplace(ensure_open(lower(outer_join.right())));
    left_storage.emplace(ensure_open(lower(outer_join.left())));
  }
  LoweredPlan left  = std::move(*left_storage);
  LoweredPlan right = std::move(*right_storage);
  validate_join_inputs(outer_join, left, right);

  SizeType const num_left_columns  = left.columns.size();
  SizeType const num_right_columns = right.columns.size();
  SizeType const num_join_columns  = num_left_columns + num_right_columns;
  std::vector<SizeType> logical_projection;
  if (projected_column_indices == nullptr) {
    logical_projection.resize(num_join_columns);
    std::iota(logical_projection.begin(), logical_projection.end(), SizeType{0});
  } else {
    validate_projection(*projected_column_indices, num_join_columns);
    logical_projection = *projected_column_indices;
  }

  LoweredPlan& build = build_is_left ? left : right;
  LoweredPlan& probe = probe_is_left ? left : right;
  std::vector<SizeType> build_output_indices;
  for (SizeType const logical_column_idx : logical_projection) {
    bool const column_is_left = logical_column_idx < num_left_columns;
    if (column_is_left != build_is_left) { continue; }
    build_output_indices.push_back(column_is_left ? logical_column_idx
                                                  : logical_column_idx - num_left_columns);
  }

  normalize_concatenated_build_columns(build, "outer join build");
  if (!preserve_probe) {
    // The non-preserved probe side becomes nullable in the output. Existing compressed column
    // representations reject nullable metadata, so make every carried probe column dense first.
    std::vector<SizeType> probe_column_indices(probe.columns.size());
    std::iota(probe_column_indices.begin(), probe_column_indices.end(), SizeType{0});
    materialize_if_needed(
      probe,
      build_materialize_requests(probe_column_indices,
                                 MaterializationTarget{AccessClass::plain, RowLayout::dense}),
      "outer join nullable probe output");
  }

  ColumnRefCollector probe_reads;
  probe_reads.collect(probe_is_left ? outer_join.left_keys() : outer_join.right_keys());
  probe_reads.collect(outer_join.residual_predicate(),
                      probe_is_left ? ExpressionInputSide::left : ExpressionInputSide::right);
  prepare_columns_for_codegen(probe, probe_reads.column_indices(), "outer join probe input");

  TmaPreloadConfig const& build_preload =
    build_is_left ? outer_join.left_preload() : outer_join.right_preload();
  TmaPreloadConfig const& probe_preload =
    probe_is_left ? outer_join.left_preload() : outer_join.right_preload();
  reject_tma_preload(
    build_preload, "outer join", "the configured side is buffered instead of probed");
  validate_tma_preload(
    probe, probe_preload, probe_reads.column_indices(), "outer join probe input");

  EqualityJoinBitcode bitcode =
    emit_equality_join(outer_join.left_keys(),
                       outer_join.right_keys(),
                       outer_join.residual_predicate(),
                       left.columns,
                       right.columns,
                       probe_is_left ? JoinProbeSide::left : JoinProbeSide::right,
                       probe_preload.columns);
  std::vector<DataType> build_output_types;
  build_output_types.reserve(build_output_indices.size());
  for (SizeType const column_idx : build_output_indices) {
    build_output_types.push_back(build.columns[column_idx].type);
  }
  std::vector<PipelineId> const build_provenance = collect_input_dependencies(build);
  finish_pipeline(build,
                  std::make_unique<JoinBuildBlueprint>(std::move(bitcode.build_hasher_source),
                                                       JoinBuildBlueprint::Layout::concatenate,
                                                       build_output_indices,
                                                       build_output_types,
                                                       build_provenance,
                                                       /*append_null_output_row=*/preserve_probe),
                  /*retained_provenance=*/{});

  std::vector<DataType> const probe_output_types   = column_types(probe.columns);
  std::vector<PipelineId> const probe_dependencies = collect_input_dependencies(probe);
  std::unique_ptr<OperatorBlueprint> probe_blueprint =
    std::make_unique<OuterJoinProbeBlueprint>(std::move(bitcode.probe_hasher_source),
                                              std::move(bitcode.predicate_source),
                                              build.pipeline_id,
                                              preserve_probe,
                                              outer_join.strategy(),
                                              probe_output_types,
                                              probe_dependencies,
                                              probe_preload.tile_rows);

  append_operator(probe, std::move(probe_blueprint));
  PipelineId const output_pipeline_id = probe.pipeline_id;

  std::vector<ColumnDescriptor> physical_columns = std::move(probe.columns);
  for (ColumnDescriptor& column : physical_columns) {
    column.has_pos_list  = true;
    column.pos_list_spec = plain_spec();
    if (!preserve_probe) { column.type = column.type.with_nullability(true); }
  }
  SizeType const num_probe_columns = physical_columns.size();
  physical_columns.reserve(num_probe_columns + build_output_indices.size());
  for (SizeType const column_idx : build_output_indices) {
    ColumnDescriptor column = build.columns[column_idx];
    column.has_pos_list     = true;
    column.pos_list_spec    = plain_spec();
    if (preserve_probe) { column.type = column.type.with_nullability(true); }
    physical_columns.push_back(std::move(column));
  }

  std::vector<std::vector<PipelineId>> output_provenance = std::move(probe.column_provenance);
  output_provenance.insert(output_provenance.end(),
                           build_output_indices.size(),
                           std::vector<PipelineId>{build.pipeline_id});

  std::vector<std::vector<CachedBufferOrigin>> output_cached_buffer_provenance =
    std::move(probe.cached_buffer_provenance);
  if (!output_cached_buffer_provenance.empty()) {
    for (std::vector<CachedBufferOrigin>& origins : output_cached_buffer_provenance) {
      remove_cached_buffers(origins, pos_list_buffer);
    }
    output_cached_buffer_provenance.insert(output_cached_buffer_provenance.end(),
                                           build_output_indices.size(),
                                           std::vector<CachedBufferOrigin>{});
  }

  std::vector<std::string> physical_names = std::move(probe.column_names);
  physical_names.resize(num_probe_columns);
  std::vector<std::string> const build_names =
    select_column_names(build.column_names, build_output_indices);
  physical_names.insert(physical_names.end(), build_names.begin(), build_names.end());

  LoweredPlan physical_output{output_pipeline_id,
                              std::move(physical_columns),
                              std::move(output_provenance),
                              std::move(physical_names),
                              std::move(output_cached_buffer_provenance)};

  std::vector<SizeType> physical_projection;
  physical_projection.reserve(logical_projection.size());
  for (SizeType const logical_column_idx : logical_projection) {
    bool const column_is_left = logical_column_idx < num_left_columns;
    SizeType const side_column_idx =
      column_is_left ? logical_column_idx : logical_column_idx - num_left_columns;
    if (column_is_left == probe_is_left) {
      physical_projection.push_back(side_column_idx);
      continue;
    }
    auto const found =
      std::find(build_output_indices.begin(), build_output_indices.end(), side_column_idx);
    DBCOMPILER_EXPECTS(found != build_output_indices.end(),
                       "compile_plan: projected outer-join column was not built");
    physical_projection.push_back(num_probe_columns + static_cast<SizeType>(std::distance(
                                                        build_output_indices.begin(), found)));
  }
  if (is_identity_projection(physical_projection, physical_output.columns.size())) {
    return physical_output;
  }
  append_operator(physical_output, std::make_unique<ProjectBlueprint>(physical_projection));
  return select_columns(std::move(physical_output), physical_projection);
}

void LoweringContext::validate_groupby_tuning(AggregationNode const& aggregation,
                                              AggregationNode::Tuning const& tuning,
                                              LoweredPlan const& input)
{
  if (tuning.strategy == AggregationNode::GroupbyStrategy::global_only) {
    DBCOMPILER_EXPECTS(aggregation.predicate() == nullptr,
                       "compile_plan cannot fuse a predicate into a global_only groupby yet: "
                       "the precompiled global accumulate kernel has no filter hook",
                       NotImplementedError);
  }
  if (tuning.hash_function == AggregationNode::HashFunction::identity) {
    DBCOMPILER_EXPECTS(aggregation.key_expressions().size() == 1 &&
                         aggregation.key_expressions().front()->type().is_fixed_width(),
                       "identity groupby hashing requires exactly one fixed-width key",
                       NotImplementedError);
  }
  if (!tuning.use_dict_preagg) { return; }
  DBCOMPILER_EXPECTS(
    tuning.strategy == AggregationNode::GroupbyStrategy::local_preagg_then_global,
    "use_dict_preagg requires the local_preagg_then_global strategy, because a chunk the dict "
    "fast path cannot handle falls back to the generic preaggregation kernels");
  // The fast path groups on dictionary codes instead of hashing values, so each key must reach its
  // values through a position list that the kernel can read as the group id.
  for (std::shared_ptr<Expression const> const& key : aggregation.key_expressions()) {
    ColumnRefExpression const* const key_column =
      dynamic_cast<ColumnRefExpression const*>(key.get());
    DBCOMPILER_EXPECTS(key_column != nullptr,
                       "compile_plan: use_dict_preagg needs every group-by key to be a bare "
                       "reference to a dictionary-encoded column",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(
      input.columns[key_column->column_idx()].has_pos_list,
      "compile_plan: use_dict_preagg needs dictionary-encoded group-by keys, but " +
        describe_column(input, key_column->column_idx()) + " has no position list",
      NotImplementedError);
  }
}

std::optional<SizeType> LoweringContext::choose_rle_global_groupby_key(
  AggregationNode const& aggregation,
  AggregationNode::Tuning const& tuning,
  LoweredPlan const& input)
{
  if ((tuning.algorithm != AggregationNode::Algorithm::rle_run &&
       tuning.strategy != AggregationNode::GroupbyStrategy::global_only) ||
      aggregation.key_expressions().size() != 1) {
    return std::nullopt;
  }
  ColumnRefExpression const* const key =
    dynamic_cast<ColumnRefExpression const*>(aggregation.key_expressions().front().get());
  if (key == nullptr || input.columns[key->column_idx()].value_spec->kind() != CodecKind::rle) {
    return std::nullopt;
  }

  SizeType const key_column_idx      = key->column_idx();
  ColumnDescriptor const& key_column = input.columns[key_column_idx];
  if (!key_column.type.is_fixed_width() || key_column.has_pos_list) { return std::nullopt; }
  for (AggregationNode::Aggregate const& aggregate : aggregation.aggregates()) {
    ColumnRefCollector aggregate_reads;
    aggregate_reads.collect(aggregate.expression_.get());
    if (std::find(aggregate_reads.column_indices().begin(),
                  aggregate_reads.column_indices().end(),
                  key_column_idx) != aggregate_reads.column_indices().end()) {
      return std::nullopt;
    }
  }
  return key_column_idx;
}

void LoweringContext::prepare_rle_groupby_key(LoweredPlan& input, SizeType key_column_idx)
{
  materialize_if_needed(
    input,
    {MaterializeRequest{key_column_idx,
                        MaterializationTarget{AccessClass::searchable, RowLayout::dense}}},
    "RLE global groupby key");
}

SizeType LoweringContext::resolve_groupby_cardinality_upper_bound(
  AggregationNode::Tuning const& tuning) const
{
  if (!tuning.cardinality_upper_bound_table.has_value()) { return 0; }

  std::uint64_t const row_count = catalog_.num_rows(*tuning.cardinality_upper_bound_table);
  DBCOMPILER_EXPECTS(row_count <= std::numeric_limits<SizeType>::max(),
                     "compile_plan: groupby cardinality upper-bound table row count exceeds "
                     "SizeType");
  return static_cast<SizeType>(row_count);
}

// Lower the aggregation node into a local groupby followed by a global groupby.
// `use_preagg` decides whether the local phase links the shared-memory preaggregation fast path.
LoweredPlan LoweringContext::lower_two_phase_groupby(AggregationNode const& aggregation,
                                                     LoweredPlan input,
                                                     AggregationNode::Tuning const& tuning)
{
  LocalGroupbyBitcode local_bitcode = emit_local_groupby(aggregation.predicate(),
                                                         aggregation.key_expressions(),
                                                         aggregation.aggregates(),
                                                         input.columns,
                                                         tuning.mapping_preload_columns,
                                                         tuning.aggregate_preload_columns,
                                                         tuning.hash_function);
  // The global phase consumes the local phase's output, so it groups on that table's key
  // positions rather than on the input columns the aggregation was written against.
  // describe_local_output remaps the keys to the local output's leading columns. In
  // merge_partials mode, emit_global_groupby adapts its update layout to combine the trailing
  // partial columns.
  LocalOutputInterface const local_output =
    describe_local_output(local_bitcode.key_column_types, local_bitcode.partial_column_types);
  std::vector<std::vector<CachedBufferOrigin>> local_cached_buffer_provenance;
  if (!input.cached_buffer_provenance.empty()) {
    local_cached_buffer_provenance.resize(local_output.columns.size());
    for (SizeType key_output_idx = 0; key_output_idx < local_bitcode.key_column_types.size();
         ++key_output_idx) {
      if (local_bitcode.key_column_types[key_output_idx].type_id() != DataType::STRING) {
        continue;
      }
      SizeType const input_column_idx = local_bitcode.key_input_column_indices[key_output_idx];
      DBCOMPILER_EXPECTS(input_column_idx < input.cached_buffer_provenance.size(),
                         "compile_plan: local string key has no backing input column");
      local_cached_buffer_provenance[key_output_idx] =
        input.cached_buffer_provenance[input_column_idx];
      retain_cached_buffers(local_cached_buffer_provenance[key_output_idx], varlen_buffer);
    }
  }
  GlobalGroupbyBitcode global_bitcode = emit_global_groupby(local_output.keys,
                                                            aggregation.aggregates(),
                                                            local_output.columns,
                                                            {},
                                                            GlobalGroupbyInputMode::merge_partials,
                                                            tuning.hash_function);

  std::vector<DataType> output_types = global_bitcode.key_column_types;
  output_types.insert(output_types.end(),
                      global_bitcode.final_column_types.begin(),
                      global_bitcode.final_column_types.end());
  bool const use_preagg =
    tuning.strategy == AggregationNode::GroupbyStrategy::local_preagg_then_global;
  append_operator(input,
                  std::make_unique<LocalGroupbyBlueprint>(std::move(local_bitcode),
                                                          use_preagg,
                                                          tuning.use_dict_preagg,
                                                          collect_input_dependencies(input),
                                                          tuning.preload_tile_rows));
  // Local and global groupby run in the same pipeline. The local blueprint already records the
  // original input owners as pipeline execution dependencies, so this synthetic local output does
  // not need to redeclare normal provenance. Cached varlen provenance remains for pin promotion.
  LoweredPlan const local_output_plan{input.pipeline_id,
                                      local_output.columns,
                                      empty_column_provenance(local_output.columns.size()),
                                      {},
                                      std::move(local_cached_buffer_provenance)};
  finish_pipeline(
    local_output_plan,
    std::make_unique<GlobalGroupbyBlueprint>(std::move(global_bitcode),
                                             std::vector<PipelineId>{},
                                             resolve_groupby_cardinality_upper_bound(tuning),
                                             tuning.preload_tile_rows),
    /*retained_provenance=*/{});
  // The global groupby output is self-contained: its finalize gathers long-string key bytes into a
  // buffer it owns, so no result column references cached varlen bytes.
  return LoweredPlan{input.pipeline_id,
                     plain_descriptors(output_types),
                     empty_column_provenance(output_types.size())};
}

// Lower the aggregation node into a single global groupby operator.
LoweredPlan LoweringContext::lower_global_only_groupby(AggregationNode const& aggregation,
                                                       LoweredPlan input,
                                                       AggregationNode::Tuning const& tuning,
                                                       GlobalGroupbyInputMode input_mode)
{
  GlobalGroupbyBitcode bitcode = emit_global_groupby(
    aggregation.key_expressions(),
    aggregation.aggregates(),
    input.columns,
    union_columns(tuning.mapping_preload_columns, tuning.aggregate_preload_columns),
    input_mode,
    tuning.hash_function);
  std::vector<DataType> output_types = bitcode.key_column_types;
  output_types.insert(
    output_types.end(), bitcode.final_column_types.begin(), bitcode.final_column_types.end());
  finish_pipeline(
    input,
    std::make_unique<GlobalGroupbyBlueprint>(std::move(bitcode),
                                             collect_input_dependencies(input),
                                             resolve_groupby_cardinality_upper_bound(tuning),
                                             tuning.preload_tile_rows),
    /*retained_provenance=*/{});
  return LoweredPlan{input.pipeline_id,
                     plain_descriptors(output_types),
                     empty_column_provenance(output_types.size())};
}

[[nodiscard]] std::vector<SizeType> collect_mapping_columns(AggregationNode const& aggregation)
{
  ColumnRefCollector collector;
  collector.collect(aggregation.predicate());
  collector.collect(aggregation.key_expressions());
  return collector.column_indices();
}

[[nodiscard]] std::vector<SizeType> collect_aggregate_columns(AggregationNode const& aggregation)
{
  ColumnRefCollector collector;
  for (AggregationNode::Aggregate const& aggregate : aggregation.aggregates()) {
    collector.collect(aggregate.expression_.get());
  }
  return collector.column_indices();
}

LoweredPlan LoweringContext::lower_preaggregated_group_join(
  DistinctBuildKeyGroupJoinNode const& group_join)
{
  DBCOMPILER_EXPECTS(group_join.residual_predicate() == nullptr,
                     "preaggregated GroupJoin does not support a residual predicate",
                     NotImplementedError);
  DBCOMPILER_EXPECTS(
    group_join.aggregates().size() == 1 &&
      group_join.aggregates().front().function_ == AggregationNode::AggregateFunction::COUNT,
    "preaggregated GroupJoin supports one COUNT aggregate only",
    NotImplementedError);

  // Lower the right aggregation input first so its retained packed table is finalized before the
  // preserved left-side probe pipeline is constructed.
  LoweredPlan right = ensure_open(lower(group_join.right()));
  LoweredPlan left  = ensure_open(lower(group_join.left()));
  validate_join_inputs(group_join, left, right);

  LoweredPlan& preserved                                               = left;
  LoweredPlan& preaggregation_input                                    = right;
  std::vector<std::shared_ptr<Expression const>> const& preserved_keys = group_join.left_keys();
  std::vector<std::shared_ptr<Expression const>> const& preaggregation_keys =
    group_join.right_keys();

  std::vector<SizeType> preserved_key_indices;
  preserved_key_indices.reserve(group_join.group_keys().size());
  DBCOMPILER_EXPECTS(group_join.group_keys().size() == preserved_keys.size(),
                     "preaggregated GroupJoin group keys must match the preserved join keys");
  for (SizeType key_idx = 0; key_idx < static_cast<SizeType>(preserved_keys.size()); ++key_idx) {
    std::shared_ptr<Expression const> const& group_key = group_join.group_keys()[key_idx];
    validate_expression(*group_key, preserved.columns);
    SizeType const group_column_idx =
      key_column_index(group_key, "preaggregated group-join", "group");
    SizeType const join_column_idx =
      key_column_index(preserved_keys[key_idx], "preaggregated group-join", "preserved");
    DBCOMPILER_EXPECTS(
      group_column_idx == join_column_idx && group_key->type() == preserved_keys[key_idx]->type(),
      "preaggregated GroupJoin group keys must equal the preserved join keys in "
      "order");
    DBCOMPILER_EXPECTS(!group_key->type().nullable() && group_key->type().is_fixed_width(),
                       "preaggregated GroupJoin keys must be non-nullable fixed-width columns",
                       NotImplementedError);
    preserved_key_indices.push_back(group_column_idx);
  }

  AggregationNode::Aggregate const& aggregate = group_join.aggregates().front();
  if (aggregate.expression_ != nullptr) {
    validate_expression(*aggregate.expression_, preaggregation_input.columns);
  }
  std::vector<SizeType> preaggregation_read_columns;
  {
    ColumnRefCollector collector;
    collector.collect(preaggregation_keys);
    // COUNT of a non-nullable column contributes one without reading its value.
    if (aggregate.expression_ != nullptr && aggregate.expression_->type().nullable()) {
      collector.collect(aggregate.expression_.get());
    }
    preaggregation_read_columns = collector.column_indices();
  }
  prepare_columns_for_codegen(
    preaggregation_input, preaggregation_read_columns, "preaggregated group-join aggregation");
  prepare_columns_for_codegen(preserved, preserved_key_indices, "preaggregated group-join probe");

  TmaPreloadConfig const& preaggregation_preload = group_join.right_preload();
  validate_tma_preload(preaggregation_input,
                       preaggregation_preload,
                       preaggregation_read_columns,
                       "preaggregated group-join aggregation");
  TmaPreloadConfig const& preserved_preload = group_join.left_preload();
  validate_tma_preload(
    preserved, preserved_preload, preserved_key_indices, "preaggregated group-join probe");

  std::vector<AggregationNode::Aggregate> preaggregated_aggregates = group_join.aggregates();
  if (aggregate.expression_ != nullptr && !aggregate.expression_->type().nullable()) {
    // COUNT(non-nullable column) is COUNT(*) and must not keep a dead column read in the generated
    // global-groupby update.
    preaggregated_aggregates.front().expression_.reset();
  }
  GroupJoinTuning const& tuning          = group_join.tuning();
  GlobalGroupbyBitcode aggregate_bitcode = emit_global_groupby(preaggregation_keys,
                                                               preaggregated_aggregates,
                                                               preaggregation_input.columns,
                                                               preaggregation_preload.columns,
                                                               GlobalGroupbyInputMode::fold_rows,
                                                               tuning.preaggregate_hash_function);
  DBCOMPILER_EXPECTS(
    aggregate_bitcode.has_row_pack && aggregate_bitcode.state_size == sizeof(int64_t) &&
      aggregate_bitcode.final_column_types == std::vector<DataType>{DataType{DataType::INT64}},
    "preaggregated GroupJoin requires one packed key and one INT64 COUNT state",
    NotImplementedError);

  SizeType cardinality_upper_bound = 0;
  if (tuning.preaggregate_cardinality_upper_bound_table.has_value()) {
    std::uint64_t const row_count =
      catalog_.num_rows(*tuning.preaggregate_cardinality_upper_bound_table);
    DBCOMPILER_EXPECTS(row_count <= std::numeric_limits<SizeType>::max(),
                       "preaggregated GroupJoin cardinality upper bound exceeds SizeType");
    cardinality_upper_bound = static_cast<SizeType>(row_count);
  }
  std::vector<PipelineId> const preaggregation_dependencies =
    collect_input_dependencies(preaggregation_input);
  finish_pipeline(
    preaggregation_input,
    std::make_unique<GlobalGroupbyBlueprint>(std::move(aggregate_bitcode),
                                             preaggregation_dependencies,
                                             cardinality_upper_bound,
                                             preaggregation_preload.tile_rows,
                                             GlobalGroupbyOutputMode::retain_packed_table),
    /*retained_provenance=*/{});

  PackedGroupbyKeyBitcode probe_bitcode =
    emit_packed_groupby_keys(preserved_keys,
                             preserved.columns,
                             preserved_preload.columns,
                             tuning.preaggregate_hash_function);
  std::vector<DataType> const expected_key_types = [&] {
    std::vector<DataType> types;
    types.reserve(preaggregation_keys.size());
    for (std::shared_ptr<Expression const> const& key : preaggregation_keys) {
      types.push_back(key->type());
    }
    return types;
  }();
  DBCOMPILER_EXPECTS(probe_bitcode.key_column_types == expected_key_types,
                     "preaggregated GroupJoin packed key types do not match");

  std::vector<PipelineId> const preserved_dependencies = collect_input_dependencies(preserved);
  append_operator(
    preserved,
    std::make_unique<PreaggregatedGroupJoinProbeBlueprint>(std::move(probe_bitcode),
                                                           preaggregation_input.pipeline_id,
                                                           preserved_key_indices,
                                                           preserved_dependencies,
                                                           preserved_preload.tile_rows));

  std::vector<ColumnDescriptor> output_columns;
  std::vector<std::vector<PipelineId>> output_provenance;
  std::vector<std::vector<CachedBufferOrigin>> output_cached_buffer_provenance;
  output_columns.reserve(preserved_key_indices.size() + 1);
  output_provenance.reserve(preserved_key_indices.size() + 1);
  if (!preserved.cached_buffer_provenance.empty()) {
    output_cached_buffer_provenance.reserve(preserved_key_indices.size() + 1);
  }
  for (SizeType const column_idx : preserved_key_indices) {
    output_columns.push_back(preserved.columns[column_idx]);
    output_provenance.push_back(preserved.column_provenance[column_idx]);
    if (!preserved.cached_buffer_provenance.empty()) {
      output_cached_buffer_provenance.push_back(preserved.cached_buffer_provenance[column_idx]);
    }
  }
  output_columns.push_back(ColumnDescriptor{DataType{DataType::INT64}});
  output_provenance.emplace_back();
  if (!preserved.cached_buffer_provenance.empty()) {
    output_cached_buffer_provenance.emplace_back();
  }
  return LoweredPlan{preserved.pipeline_id,
                     std::move(output_columns),
                     std::move(output_provenance),
                     {},
                     std::move(output_cached_buffer_provenance)};
}

LoweredPlan LoweringContext::lower_group_join(DistinctBuildKeyGroupJoinNode const& group_join)
{
  if (group_join.strategy() == GroupJoinStrategy::preaggregate) {
    return lower_preaggregated_group_join(group_join);
  }

  // The generic strategy builds the preserved left side for direct build-row state indexing. Build
  // first so its finalized hash table is available when the right probe pipeline is constructed.
  LoweredPlan left  = ensure_open(lower(group_join.left()));
  LoweredPlan right = ensure_open(lower(group_join.right()));
  validate_join_inputs(group_join, left, right);

  LoweredPlan& build = left;
  LoweredPlan& probe = right;
  normalize_concatenated_build_columns(build, "group-join build");

  std::vector<std::shared_ptr<Expression const>> const& build_join_keys = group_join.left_keys();
  DBCOMPILER_EXPECTS(group_join.group_keys().size() == build_join_keys.size(),
                     "compile_plan: GroupJoin group keys must match the build join keys");
  for (SizeType key_idx = 0; key_idx < static_cast<SizeType>(build_join_keys.size()); ++key_idx) {
    std::shared_ptr<Expression const> const& group_key = group_join.group_keys()[key_idx];
    validate_expression(*group_key, build.columns);
    SizeType const group_column_idx = key_column_index(group_key, "group-join", "group");
    SizeType const join_column_idx =
      key_column_index(build_join_keys[key_idx], "group-join", "build");
    DBCOMPILER_EXPECTS(
      group_column_idx == join_column_idx && group_key->type() == build_join_keys[key_idx]->type(),
      "compile_plan: GroupJoin group keys must equal the build join keys in order");
    DBCOMPILER_EXPECTS(
      !group_key->type().nullable() && group_key->type().is_fixed_width(),
      "compile_plan: GroupJoin group keys must be non-nullable fixed-width columns",
      NotImplementedError);
  }

  std::vector<SizeType> probe_aggregate_columns;
  probe_aggregate_columns.reserve(group_join.aggregates().size());
  for (AggregationNode::Aggregate const& aggregate : group_join.aggregates()) {
    DBCOMPILER_EXPECTS(aggregate.function_ == AggregationNode::AggregateFunction::COUNT,
                       "compile_plan: GroupJoin supports COUNT aggregates only",
                       NotImplementedError);
    if (aggregate.expression_ == nullptr) { continue; }
    validate_expression(*aggregate.expression_, probe.columns);
    probe_aggregate_columns.push_back(
      key_column_index(aggregate.expression_, "group-join", "COUNT input"));
  }

  ColumnRefCollector join_probe_reads;
  join_probe_reads.collect(group_join.right_keys());
  join_probe_reads.collect(group_join.residual_predicate(), ExpressionInputSide::right);
  std::vector<SizeType> count_read_columns;
  for (SizeType const probe_column_idx : probe_aggregate_columns) {
    // COUNT of a non-nullable probe column contributes one for every join match. Its generated
    // validity test is constant true, so preparing or materializing that column would be dead work.
    if (probe.columns[probe_column_idx].type.nullable() &&
        std::find(count_read_columns.begin(), count_read_columns.end(), probe_column_idx) ==
          count_read_columns.end()) {
      count_read_columns.push_back(probe_column_idx);
    }
  }
  std::vector<SizeType> const probe_read_columns =
    union_columns(join_probe_reads.column_indices(), count_read_columns);
  prepare_columns_for_codegen(probe, probe_read_columns, "group-join probe input");

  TmaPreloadConfig const& build_preload = group_join.left_preload();
  TmaPreloadConfig const& probe_preload = group_join.right_preload();
  reject_tma_preload(
    build_preload, "group-join", "the configured side is buffered instead of probed");
  validate_tma_preload(
    probe, probe_preload, join_probe_reads.column_indices(), "group-join probe input");

  EqualityJoinBitcode join_bitcode   = emit_equality_join(group_join.left_keys(),
                                                          group_join.right_keys(),
                                                          group_join.residual_predicate(),
                                                          left.columns,
                                                          right.columns,
                                                          JoinProbeSide::right,
                                                          probe_preload.columns);
  GroupJoinBitcode aggregate_bitcode = emit_group_join(group_join.group_keys(),
                                                       group_join.aggregates(),
                                                       build.columns,
                                                       probe.columns,
                                                       probe_preload.columns);
  std::vector<DataType> output_types = aggregate_bitcode.key_column_types;
  output_types.insert(output_types.end(),
                      aggregate_bitcode.output_aggregate_column_types.begin(),
                      aggregate_bitcode.output_aggregate_column_types.end());

  std::vector<PipelineId> const build_dependencies = collect_input_dependencies(build);
  finish_pipeline(build,
                  std::make_unique<JoinBuildBlueprint>(std::move(join_bitcode.build_hasher_source),
                                                       JoinBuildBlueprint::Layout::concatenate,
                                                       std::vector<SizeType>{},
                                                       std::vector<DataType>{},
                                                       build_dependencies,
                                                       /*append_null_output_row=*/false),
                  /*retained_provenance=*/{});

  std::vector<PipelineId> const probe_dependencies = collect_input_dependencies(probe);
  finish_pipeline(probe,
                  std::make_unique<GroupJoinBlueprint>(std::move(join_bitcode.probe_hasher_source),
                                                       std::move(join_bitcode.predicate_source),
                                                       std::move(aggregate_bitcode),
                                                       build.pipeline_id,
                                                       column_types(probe.columns),
                                                       probe_dependencies,
                                                       probe_preload.tile_rows),
                  /*retained_provenance=*/{});

  return LoweredPlan{probe.pipeline_id,
                     plain_descriptors(output_types),
                     empty_column_provenance(output_types.size())};
}

LoweredPlan LoweringContext::lower_aggregation(AggregationNode const& aggregation)
{
  if (aggregation.aggregates().empty()) {
    DBCOMPILER_EXPECTS(!aggregation.key_expressions().empty(),
                       "An aggregation requires at least one key or aggregate",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(
      aggregation.tuning().algorithm == AggregationNode::Algorithm::hash,
      "Key-only grouping requires hash aggregation to merge equal keys across runs",
      NotImplementedError);
  }
  LoweredPlan input = ensure_open(lower(aggregation.input()));
  validate_column_refs(aggregation, input.columns);

  std::vector<SizeType> const mapping_columns   = collect_mapping_columns(aggregation);
  std::vector<SizeType> const aggregate_columns = collect_aggregate_columns(aggregation);
  std::vector<SizeType> const aggregation_columns =
    union_columns(mapping_columns, aggregate_columns);

  // Decoding is only worth an operator pass for a shape no fragment can read at a row, which is
  // why a dense FOR-bitpacked column reaches the emitter still packed.
  bool const is_reduce           = aggregation.key_expressions().empty();
  AggregationNode::Tuning tuning = aggregation.tuning();
  std::string const consumer     = is_reduce ? "reduce" : "group-by";
  std::optional<SizeType> const rle_key_column_idx =
    is_reduce ? std::nullopt : choose_rle_global_groupby_key(aggregation, tuning, input);
  std::vector<SizeType> codegen_columns = aggregation_columns;
  if (rle_key_column_idx.has_value()) {
    // TODO: A run-indexed tile could stage the dense RLE run-values stream for mapping. The
    // current column-root preload layout cannot select that child stream.
    tuning.mapping_preload_columns.clear();
    tuning.aggregate_preload_columns.clear();
    prepare_rle_groupby_key(input, *rle_key_column_idx);
    std::erase(codegen_columns, *rle_key_column_idx);
  }
  prepare_columns_for_codegen(input, codegen_columns, is_reduce ? "reduce" : "group-by");
  validate_tma_preload(input,
                       TmaPreloadConfig{tuning.mapping_preload_columns, tuning.preload_tile_rows},
                       mapping_columns,
                       consumer + " mapping");
  validate_tma_preload(input,
                       TmaPreloadConfig{tuning.aggregate_preload_columns, tuning.preload_tile_rows},
                       aggregate_columns,
                       consumer + " aggregates");

  if (is_reduce) {
    ReduceBitcode bitcode =
      emit_reduce(aggregation.predicate(),
                  aggregation.aggregates(),
                  input.columns,
                  union_columns(tuning.mapping_preload_columns, tuning.aggregate_preload_columns));
    std::vector<DataType> output_types = bitcode.output_column_types;
    finish_pipeline(
      input,
      std::make_unique<ReduceBlueprint>(
        std::move(bitcode), collect_input_dependencies(input), tuning.preload_tile_rows),
      /*retained_provenance=*/{});
    return LoweredPlan{input.pipeline_id,
                       plain_descriptors(output_types),
                       empty_column_provenance(output_types.size())};
  }

  if (tuning.algorithm == AggregationNode::Algorithm::rle_run) {
    DBCOMPILER_EXPECTS(
      rle_key_column_idx.has_value() && !input.columns[*rle_key_column_idx].type.nullable(),
      "RLE run aggregation requires a supported dense non-nullable RLE key",
      NotImplementedError);
    return lower_run_aggregation(aggregation, std::move(input));
  }
  validate_groupby_tuning(aggregation, tuning, input);
  if (tuning.strategy == AggregationNode::GroupbyStrategy::global_only) {
    GlobalGroupbyInputMode const input_mode = rle_key_column_idx.has_value()
                                                ? GlobalGroupbyInputMode::fold_rle_runs
                                                : GlobalGroupbyInputMode::fold_rows;
    return lower_global_only_groupby(aggregation, std::move(input), tuning, input_mode);
  }
  return lower_two_phase_groupby(aggregation, std::move(input), tuning);
}

LoweredPlan LoweringContext::lower_run_aggregation(AggregationNode const& aggregation,
                                                   LoweredPlan input)
{
  GlobalGroupbyBitcode bitcode =
    emit_rle_run_aggregate(aggregation.key_expressions(), aggregation.aggregates(), input.columns);
  std::vector<DataType> output_types = bitcode.key_column_types;
  output_types.insert(
    output_types.end(), bitcode.final_column_types.begin(), bitcode.final_column_types.end());
  append_operator(input,
                  std::make_unique<RleRunAggregateBlueprint>(std::move(bitcode),
                                                             collect_input_dependencies(input)));
  return LoweredPlan{input.pipeline_id,
                     plain_descriptors(output_types),
                     empty_column_provenance(output_types.size())};
}

LoweredPlan LoweringContext::lower_sort(SortNode const& sort)
{
  LoweredPlan input = ensure_open(lower(sort.input()));
  // The precompiled sort compares key buffers as dense elements and concatenates every column of a
  // multi-chunk input, so no column may carry a codec into it.
  std::vector<MaterializeRequest> materialize_requests;
  for (SizeType column_idx = 0; column_idx < input.columns.size(); ++column_idx) {
    ColumnDescriptor const& column = input.columns[column_idx];
    if (column.value_spec->is_plain() && column.pos_list_spec->is_plain()) { continue; }
    MaterializationTarget const target =
      column.has_pos_list && column.value_spec->is_plain()
        ? MaterializationTarget{AccessClass::plain, RowLayout::positioned}
        : MaterializationTarget{AccessClass::plain, RowLayout::dense};
    materialize_requests.push_back(MaterializeRequest{column_idx, target});
  }
  materialize_if_needed(input, materialize_requests, "sort");
  std::vector<PipelineId> const input_provenance = collect_input_dependencies(input);
  std::vector<SortKey> keys;
  keys.reserve(sort.keys().size());
  for (SortNode::Key const& key : sort.keys()) {
    DBCOMPILER_EXPECTS(key.column_idx < input.columns.size(),
                       "compile_plan: sort key column index " + std::to_string(key.column_idx) +
                         " is out of range of its input schema (" +
                         std::to_string(input.columns.size()) + " columns)");
    keys.push_back({key.column_idx, key.ascending, key.nulls_first});
  }

  // The sink concatenates its buffered chunks into one table that owns every buffer, so the sorted
  // result is safe to hand to the caller after the input pipelines are torn down. The input owners
  // only need to live until sort finalization reads the buffered chunks, which the execution
  // dependencies provide.
  finish_pipeline(input,
                  std::make_unique<PrecompiledGlobalSortBlueprint>(
                    std::move(keys), input_provenance, sort.limit()),
                  /*retained_provenance=*/{});
  for (SizeType column_idx = 0; column_idx < input.columns.size(); ++column_idx) {
    ColumnDescriptor& column = input.columns[column_idx];
    column.has_pos_list      = true;
    column.pos_list_spec     = plain_spec();
    input.column_provenance[column_idx].clear();
  }
  input.cached_buffer_provenance.clear();
  return input;
}

}  // namespace

PlanLowering::PlanLowering(Catalog const& catalog, bool multi_node)
  : catalog_{catalog}, multi_node_{multi_node}
{
}

std::vector<Pipeline> PlanLowering::lower(PlanNode const& root) const
{
  LoweringContext lowering{catalog_, multi_node_};
  LoweredPlan output = lowering.lower(root);
  DBCOMPILER_EXPECTS(lowering.ends_in_sink(output),
                     "compile_plan: the root of the plan streams chunks and returns no table. "
                     "Wrap the root in a ConcatenateNode to return its rows as one table.");
  promote_cached_buffers(output, CachedBufferReleaseClass::escaping);
  DBCOMPILER_EXPECTS(collect_provenance(output).empty(),
                     "compile_plan: the final result still references operator-owned storage");
  return lowering.release_pipelines();
}

void require_node_local_dependencies(std::span<Pipeline const> pipelines)
{
  for (PipelineId pipeline_id = 0; pipeline_id < pipelines.size(); ++pipeline_id) {
    Pipeline const& pipeline = pipelines[pipeline_id];
    std::vector<PipelineId> exchange_producers;
    for (auto const& blueprint : pipeline.operators) {
      for (PipelineId producer : blueprint->exchange_dependencies()) {
        exchange_producers.push_back(producer);
      }
    }
    auto const check = [&](std::span<PipelineId const> dependencies) {
      for (PipelineId producer : dependencies) {
        bool const crosses_widths = pipelines[producer].width != pipeline.width;
        bool const through_exchange =
          std::find(exchange_producers.begin(), exchange_producers.end(), producer) !=
          exchange_producers.end();
        DBCOMPILER_EXPECTS(!crosses_widths || through_exchange,
                           "Pipeline " + std::to_string(pipeline_id) + " uses pipeline " +
                             std::to_string(producer) +
                             ", which has a different instance width, without an exchange. A "
                             "multi-node run needs a broadcast or gather between them.",
                           NotImplementedError);
      }
    };
    check(pipeline.execution_dependencies);
    check(pipeline.retained_provenance_dependencies);
  }
}

void reject_dictionary_id_conversions(std::span<Pipeline const> pipelines)
{
  for (Pipeline const& pipeline : pipelines) {
    for (auto const& blueprint : pipeline.operators) {
      auto const* mapping = dynamic_cast<StringIdMappingBlueprint const*>(blueprint.get());
      if (mapping == nullptr) { continue; }
      std::string column_names;
      for (StringIdMappingColumn const& column : mapping->columns()) {
        if (!column_names.empty()) { column_names += ", "; }
        column_names += column.table_name + "." + column.column_name;
      }
      throw NotImplementedError{
        "A multi-node run cannot convert " + column_names +
        " between strings and dictionary IDs. Each rank maintains its own global dictionaries, "
        "so the same string can have different IDs on different ranks."};
    }
  }
}

}  // namespace dbcompiler
