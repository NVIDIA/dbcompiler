/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved. SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 */

#include "plan_lowering.hpp"

#include "concrete_operator_blueprints.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/codegen/access_plan.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/filter.hpp>
#include <dbcompiler/llvm/groupby.hpp>
#include <dbcompiler/llvm/join.hpp>
#include <dbcompiler/llvm/project.hpp>
#include <dbcompiler/llvm/reduce.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/anti_join.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/filter.hpp>
#include <dbcompiler/plan/inner_join.hpp>
#include <dbcompiler/plan/materialize.hpp>
#include <dbcompiler/plan/project.hpp>
#include <dbcompiler/plan/reusable_materialize.hpp>
#include <dbcompiler/plan/semi_join.hpp>
#include <dbcompiler/plan/sort.hpp>
#include <dbcompiler/plan/table_scan.hpp>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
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

/**
 * @brief Collects the columns read from one side of a validated join residual.
 */
class JoinColumnRefCollector : public RecursiveExpressionVisitor {
 public:
  using RecursiveExpressionVisitor::visit;

  explicit JoinColumnRefCollector(ExpressionInputSide input_side) : input_side_{input_side} {}

  void visit(ColumnRefExpression const& column_ref) override
  {
    if (column_ref.input_side() != input_side_) { return; }
    if (std::find(column_indices_.begin(), column_indices_.end(), column_ref.column_idx()) ==
        column_indices_.end()) {
      column_indices_.push_back(column_ref.column_idx());
    }
  }

  [[nodiscard]] std::vector<SizeType> const& column_indices() const { return column_indices_; }

 private:
  ExpressionInputSide input_side_;
  std::vector<SizeType> column_indices_;
};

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
 * query may project a column no fragment could decode as long as nothing reads it.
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

/**
 * @brief Assembles physical pipelines and validates their dependency metadata.
 *
 * Pipeline IDs are stable execution-order indices. A dependency must name a completed pipeline with
 * a smaller ID, although multiple pipelines may remain open while a binary plan node lowers both
 * inputs.
 *
 * As blueprints are appended, the builder collects and deduplicates the earlier endpoints or input
 * storage they require through pipeline completion. `finish()` records storage retained by the
 * completed sink separately because that dependency survives pipeline completion.
 */
class PhysicalPipelineBuilder {
 public:
  [[nodiscard]] PipelineId start(std::unique_ptr<OperatorBlueprint> source)
  {
    DBCOMPILER_EXPECTS(source != nullptr, "compile_plan: pipeline source must not be null");
    DBCOMPILER_EXPECTS(!source->is_pipeline_sink(),
                       "compile_plan: a pipeline source cannot also be its sink");
    PipelineId const pipeline_id = static_cast<PipelineId>(pipelines_.size());
    pipelines_.emplace_back();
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
    return start(std::make_unique<ResultEmitterBlueprint>(
      input_pipeline_id, ResultEmission::transfer, std::move(input_storage_dependencies)));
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
      input_pipeline_id, ResultEmission::borrow, std::vector<PipelineId>{}));
  }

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

struct LoweredPlan {
  PipelineId pipeline_id;
  std::vector<ColumnDescriptor> columns;
  /// Per-column pipeline endpoints whose storage is referenced in place.
  std::vector<std::vector<PipelineId>> column_provenance;
  /// Scanned name of each column, carried only so errors can name the column a query wrote. Empty
  /// for a computed column, and empty as a whole where no name reached this point.
  std::vector<std::string> column_names;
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

/*
 * Consumer capability gates.
 *
 * An operator asks one of these about its input before lowering commits to code that reads it, so
 * an unsupported encoding fails with an error naming the column and the operator, rather than
 * during JIT compilation or not at all -- a precompiled kernel would read packed bits as elements
 * and answer wrongly. There are three gates because the limits come from unrelated mechanisms:
 *
 *   - `expect_column_readable` asks whether code generation can emit a read of the column at a row.
 *     Both sides of a join qualify: a hasher fragment addresses each side, a residual the probe
 * side.
 *   - `expect_dense_buffers` asks whether whole buffers can be moved or compared as dense elements,
 *     which is what concatenation, the join build's chunk store and the precompiled sort do.
 *   - `expect_dense_pos_list` asks whether the column's existing position list can be folded into
 *     the one an operator emits for its selected rows.
 *
 * The later sets are contained in the first today, but each moves as its own mechanism gains
 * codecs, so they stay separate rules instead of levels of one. Where lowering can decode a column
 * instead of refusing it, it asks `is_directly_readable` and inserts a materialization.
 */

/// Rejects a column the consumer's generated code cannot read at the current row.
void expect_column_readable(LoweredPlan const& plan, SizeType column_idx, std::string_view consumer)
{
  expect_directly_readable(
    plan.columns[column_idx],
    "compile_plan: " + std::string{consumer} + " reads " + describe_column(plan, column_idx));
}

/// Rejects every column of an input the consumer generates reads for.
void expect_columns_readable(LoweredPlan const& plan, std::string_view consumer)
{
  for (SizeType column_idx = 0; column_idx < plan.columns.size(); ++column_idx) {
    expect_column_readable(plan, column_idx, consumer);
  }
}

/**
 * @brief Rejects a column whose buffers a consumer moves or compares but cannot decode.
 *
 * A dense position list is still fine: these consumers follow one, they just cannot unpack a codec
 * behind or within it.
 */
void expect_dense_buffers(LoweredPlan const& plan, SizeType column_idx, std::string_view consumer)
{
  ColumnDescriptor const& column = plan.columns[column_idx];
  DBCOMPILER_EXPECTS(column.value_spec->is_plain() && column.pos_list_spec->is_plain(),
                     "compile_plan: " + std::string{consumer} + " needs uncompressed buffers for " +
                       describe_column(plan, column_idx) + ", which holds " +
                       column.encoding().describe(),
                     NotImplementedError);
}

/**
 * @brief Rejects a column whose existing position list a consumer folds but cannot decode.
 *
 * An operator that selects rows emits them as a position list over its input, and
 * `compose_table_pos_list` folds that into whatever position list each column already had. The fold
 * reads the existing entries as dense elements, which is a narrower rule than reading the column:
 * generated code reaches a value behind FOR-bitpacked dictionary codes through a decoder, so
 * `expect_column_readable` alone would let such a column reach an operator that then fails while
 * assembling its output.
 *
 * A column with no position list carries the plain spec and so passes trivially.
 */
void expect_dense_pos_list(LoweredPlan const& plan, SizeType column_idx, std::string_view consumer)
{
  ColumnDescriptor const& column = plan.columns[column_idx];
  DBCOMPILER_EXPECTS(column.pos_list_spec->is_plain(),
                     "compile_plan: " + std::string{consumer} + " composes the " +
                       column.pos_list_spec->serialize() + " position list of " +
                       describe_column(plan, column_idx) +
                       ", which is not supported; materialize the column first",
                     NotImplementedError);
}

/// Rejects every column of an input whose rows the consumer selects into a new position list.
void expect_dense_pos_lists(LoweredPlan const& plan, std::string_view consumer)
{
  for (SizeType column_idx = 0; column_idx < plan.columns.size(); ++column_idx) {
    expect_dense_pos_list(plan, column_idx, consumer);
  }
}

[[nodiscard]] std::vector<std::vector<PipelineId>> empty_column_provenance(SizeType num_columns)
{ return std::vector<std::vector<PipelineId>>(num_columns); }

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
 * @brief Updates descriptors to the shape `Column::materialize()` actually leaves behind.
 *
 * Successful materialization produces plain values; unsupported shapes are rejected here, naming
 * `consumer` as the caller that wanted them.
 */
void mark_materialized(LoweredPlan& plan,
                       std::vector<SizeType> const& column_indices,
                       std::string_view consumer)
{
  DBCOMPILER_EXPECTS(plan.column_provenance.size() == plan.columns.size(),
                     "compile_plan: column provenance must parallel the physical schema");
  for (SizeType const column_idx : column_indices) {
    ColumnDescriptor& column = plan.columns[column_idx];
    if (column.has_pos_list) {
      DBCOMPILER_EXPECTS(
        column.pos_list_spec->is_plain() || column.pos_list_spec->kind() == CodecKind::for_bitpack,
        "compile_plan: " + std::string{consumer} + " cannot follow the " +
          column.pos_list_spec->serialize() + " position list of " +
          describe_column(plan, column_idx),
        NotImplementedError);
      DBCOMPILER_EXPECTS(column.pos_list_spec->is_plain() || column.value_spec->is_plain(),
                         "compile_plan: " + std::string{consumer} + " cannot gather " +
                           column.value_spec->serialize() +
                           " values through the compressed position list of " +
                           describe_column(plan, column_idx),
                         NotImplementedError);
      DBCOMPILER_EXPECTS(column.value_spec->is_plain() || !column.type.nullable(),
                         "compile_plan: " + std::string{consumer} +
                           " cannot decode-gather the nullable " + column.value_spec->serialize() +
                           " value stream of " + describe_column(plan, column_idx),
                         NotImplementedError);
      // Gathering fixed-width StringView words does not copy the varlen bytes they reference, so a
      // STRING conservatively retains its whole-column provenance. Fixed-width columns become
      // independent when their position list is gathered into owning data and validity buffers.
      if (column.type.type_id() != DataType::STRING) { plan.column_provenance[column_idx].clear(); }
      column.has_pos_list  = false;
      column.value_spec    = plain_spec();
      column.pos_list_spec = plain_spec();
      continue;
    }
    CodecKind const value_kind = column.value_spec->kind();
    DBCOMPILER_EXPECTS(value_kind != CodecKind::rle,
                       "compile_plan: " + std::string{consumer} +
                         " cannot restore the dense RLE values of " +
                         describe_column(plan, column_idx),
                       NotImplementedError);
    if (!column.value_spec->is_plain()) {
      column.value_spec = plain_spec();
      // The decoded values land in a fresh buffer, but a validity mask is left borrowed.
      if (!column.type.nullable()) { plan.column_provenance[column_idx].clear(); }
    }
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
  explicit LoweringContext(Catalog const& catalog);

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
   * @brief Transfers the completed pipelines out of this context.
   *
   * Call this once, after lowering the complete root plan.
   *
   * @return Pipelines in execution order.
   *
   * @throw LogicError if any accumulated pipeline has no terminal sink.
   */
  [[nodiscard]] std::vector<Pipeline> release_pipelines();

 private:
  // General recursion, validation, and pipeline-boundary helpers.

  // ensure_open() guarantees that the returned LoweredPlan points to a pipeline that can accept
  // more operator blueprints.
  // If its pipeline is still open, it returns unchanged.
  // If the pipeline already ends in a result sink, it creates a continuation pipeline starting with
  // a ResultEmitter.
  // It preserves the output schema and column provenance, changing only pipeline_id.
  [[nodiscard]] LoweredPlan ensure_open(LoweredPlan input);
  static void validate_expression(Expression const& expression,
                                  std::vector<ColumnDescriptor> const& input_columns);
  static void validate_column_refs(AggregationNode const& aggregation,
                                   std::vector<ColumnDescriptor> const& input_columns);

  // Scan, filtering, materialization, and projection lowering.
  [[nodiscard]] LoweredPlan lower_table_scan(TableScanNode const& scan);
  void append_materialize(LoweredPlan& input, std::vector<SizeType> const& resolve_columns);
  [[nodiscard]] LoweredPlan lower_filter(FilterNode const& filter);
  [[nodiscard]] LoweredPlan lower_materialize(MaterializeNode const& materialize);
  [[nodiscard]] LoweredPlan replay_reusable(ReusableMaterialization const& reusable);
  [[nodiscard]] LoweredPlan lower_reusable_materialize(
    ReusableMaterializeNode const& reusable_node);
  static void validate_projection(std::vector<SizeType> const& column_indices,
                                  SizeType num_input_columns);
  [[nodiscard]] static bool is_identity_projection(std::vector<SizeType> const& column_indices,
                                                   SizeType num_input_columns);
  [[nodiscard]] static LoweredPlan select_columns(LoweredPlan input,
                                                  std::vector<SizeType> const& column_indices);
  [[nodiscard]] LoweredPlan lower_project(ProjectNode const& project);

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
  void materialize_inner_build_columns(LoweredPlan& right,
                                       InnerJoinNode const& inner_join,
                                       std::vector<SizeType> const& right_output_indices);
  static void describe_all_columns(std::vector<ColumnDescriptor> const& columns,
                                   std::vector<SizeType>& column_indices,
                                   std::vector<DataType>& column_types);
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

  // Aggregation and sort lowering.
  static void validate_groupby_tuning(AggregationNode const& aggregation,
                                      AggregationNode::Tuning const& tuning,
                                      LoweredPlan const& input);
  [[nodiscard]] SizeType resolve_groupby_cardinality_upper_bound(
    AggregationNode::Tuning const& tuning) const;
  [[nodiscard]] LoweredPlan lower_two_phase_groupby(AggregationNode const& aggregation,
                                                    LoweredPlan input,
                                                    AggregationNode::Tuning const& tuning);
  [[nodiscard]] LoweredPlan lower_global_only_groupby(AggregationNode const& aggregation,
                                                      LoweredPlan input,
                                                      AggregationNode::Tuning const& tuning);
  // Decodes the columns no fragment can read in place, leaving the rest to direct reads.
  void materialize_unreadable(LoweredPlan& input);
  [[nodiscard]] LoweredPlan lower_aggregation(AggregationNode const& aggregation);
  [[nodiscard]] LoweredPlan lower_sort(SortNode const& sort);

  Catalog const& catalog_;
  PhysicalPipelineBuilder pipeline_builder_;
  std::unordered_map<ReusableMaterializeNode const*, ReusableMaterialization>
    reusable_materializations_;
};

LoweringContext::LoweringContext(Catalog const& catalog) : catalog_{catalog} {}

LoweredPlan LoweringContext::lower(PlanNode const& node)
{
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
  if (AggregationNode const* aggregation = dynamic_cast<AggregationNode const*>(&node)) {
    return lower_aggregation(*aggregation);
  }
  if (SortNode const* sort = dynamic_cast<SortNode const*>(&node)) { return lower_sort(*sort); }
  throw NotImplementedError{"compile_plan: the driver cannot lower this plan node type"};
}

std::vector<Pipeline> LoweringContext::release_pipelines()
{ return pipeline_builder_.release_pipelines(); }

LoweredPlan LoweringContext::ensure_open(LoweredPlan input)
{
  if (pipeline_builder_.is_complete(input.pipeline_id)) {
    // Transferring the result removes it from the direct input endpoint, but its columns may still
    // borrow buffers from older endpoints. Keep those owners through the continuation pipeline.
    input.pipeline_id =
      pipeline_builder_.continue_from_result(input.pipeline_id, collect_provenance(input));
  }
  return input;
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
  PipelineId const pipeline_id = pipeline_builder_.start(
    std::make_unique<TableScanBlueprint>(scan.table_name(), std::move(projection)));
  SizeType const num_columns = projected_columns.size();
  return LoweredPlan{pipeline_id,
                     std::move(projected_columns),
                     empty_column_provenance(num_columns),
                     scan.column_names()};
}

void LoweringContext::append_materialize(LoweredPlan& input,
                                         std::vector<SizeType> const& resolve_columns)
{
  // Record the current owners before updating output provenance. Materialization may detach the
  // output columns, but the gather still reads the original buffers during this pipeline.
  pipeline_builder_.append(
    input.pipeline_id,
    std::make_unique<MaterializeBlueprint>(resolve_columns, collect_provenance(input)));
  mark_materialized(input, resolve_columns, "materialization");
}

LoweredPlan LoweringContext::lower_filter(FilterNode const& filter)
{
  LoweredPlan input = ensure_open(lower(filter.input()));
  validate_expression(filter.predicate(), input.columns);
  expect_columns_readable(input, "filter");
  expect_dense_pos_lists(input, "filter");
  pipeline_builder_.append(
    input.pipeline_id,
    std::make_unique<FilterBlueprint>(emit_filter_bitcode(filter.predicate(), input.columns),
                                      collect_provenance(input)));
  for (ColumnDescriptor& column : input.columns) {
    column.has_pos_list  = true;
    column.pos_list_spec = plain_spec();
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
  append_materialize(input, materialize.column_indices());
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
  std::vector<SizeType> resolve_columns(input.columns.size());
  std::iota(resolve_columns.begin(), resolve_columns.end(), SizeType{0});
  // Record the current owners before materialization detaches the output columns, because the
  // gather still reads the original buffers during this pipeline.
  std::vector<PipelineId> source_provenance = collect_provenance(input);
  mark_materialized(input, resolve_columns, "reusable materialization");

  // Reusable materialization must store chunks that later pipelines can safely borrow after the
  // input pipeline is destroyed. Resolving a string column only gathers fixed-width StringView
  // words; long strings still reference bytes in the original variable-length buffer. The
  // string-column indices tell MaterializeOperator which columns need the additional
  // `gather_varlen`.
  std::vector<SizeType> string_columns;
  for (SizeType column_idx = 0; column_idx < input.columns.size(); ++column_idx) {
    if (input.columns[column_idx].type.type_id() == DataType::STRING) {
      string_columns.push_back(column_idx);
      continue;
    }
    DBCOMPILER_EXPECTS(input.column_provenance[column_idx].empty(),
                       "compile_plan: reusable materialization cannot store " +
                         describe_column(input, column_idx) +
                         ", which still borrows the buffers of an earlier pipeline",
                       NotImplementedError);
  }

  PipelineId const sink_pipeline_id = input.pipeline_id;
  pipeline_builder_.finish(
    sink_pipeline_id,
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
  std::vector<ColumnDescriptor> output_columns;
  std::vector<std::vector<PipelineId>> output_provenance;
  output_columns.reserve(column_indices.size());
  output_provenance.reserve(column_indices.size());
  for (SizeType const column_idx : column_indices) {
    output_columns.push_back(input.columns[column_idx]);
    output_provenance.push_back(input.column_provenance[column_idx]);
  }
  return LoweredPlan{input.pipeline_id,
                     std::move(output_columns),
                     std::move(output_provenance),
                     select_column_names(input.column_names, column_indices)};
}

LoweredPlan LoweringContext::lower_project(ProjectNode const& project)
{
  if (project.is_index_only()) {
    std::vector<SizeType> column_indices;
    column_indices.reserve(project.projections().size());
    for (ProjectNode::Projection const& projection : project.projections()) {
      column_indices.push_back(std::get<SizeType>(projection));
    }

    // These join lowerings could use lower(project.input()) for correctness, but that would lower
    // the join as though every logical output column were required and discard columns afterward.
    // Keep pushing index-only projects into joins; expressions need the complete logical schema.
    if (InnerJoinNode const* inner_join = dynamic_cast<InnerJoinNode const*>(&project.input())) {
      return lower_inner_join(*inner_join, &column_indices);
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
    pipeline_builder_.append(input.pipeline_id, std::make_unique<ProjectBlueprint>(column_indices));
    return select_columns(std::move(input), column_indices);
  }

  LoweredPlan input = ensure_open(lower(project.input()));
  DBCOMPILER_EXPECTS(input.column_provenance.size() == input.columns.size(),
                     "compile_plan: column provenance must parallel the physical schema");

  expect_columns_readable(input, "project");

  std::vector<ProjectColumn> output_mappings;
  std::vector<std::shared_ptr<Expression const>> expressions;
  std::vector<DataType> computed_column_types;
  std::vector<ColumnDescriptor> output_columns;
  std::vector<std::vector<PipelineId>> output_provenance;
  std::vector<std::string> output_names;
  output_mappings.reserve(project.projections().size());
  output_columns.reserve(project.projections().size());
  output_provenance.reserve(project.projections().size());
  output_names.reserve(project.projections().size());

  for (ProjectNode::Projection const& projection : project.projections()) {
    if (SizeType const* input_column_idx = std::get_if<SizeType>(&projection)) {
      validate_projection({*input_column_idx}, input.columns.size());
      output_mappings.push_back(
        ProjectColumn{ProjectColumn::Source::input_column, *input_column_idx});
      output_columns.push_back(input.columns[*input_column_idx]);
      output_provenance.push_back(input.column_provenance[*input_column_idx]);
      output_names.push_back(*input_column_idx < input.column_names.size()
                               ? input.column_names[*input_column_idx]
                               : std::string{});
      continue;
    }

    std::shared_ptr<Expression const> const& expression =
      std::get<std::shared_ptr<Expression const>>(projection);
    validate_expression(*expression, input.columns);
    DataType const output_type = expression->type();
    DBCOMPILER_EXPECTS(!output_type.nullable(),
                       "compile_plan: project expressions cannot produce nullable columns",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(
      output_type.type_id() != DataType::STRING,
      "compile_plan: project expressions cannot produce STRING columns; select an input index "
      "to preserve a STRING column",
      NotImplementedError);

    SizeType const computed_column_idx = static_cast<SizeType>(expressions.size());
    output_mappings.push_back(
      ProjectColumn{ProjectColumn::Source::computed_column, computed_column_idx});
    expressions.push_back(expression);
    computed_column_types.push_back(output_type);
    output_columns.push_back(ColumnDescriptor{output_type});
    output_provenance.emplace_back();
    output_names.emplace_back();
  }

  pipeline_builder_.append(
    input.pipeline_id,
    std::make_unique<ProjectBlueprint>(emit_project_bitcode(expressions, input.columns),
                                       std::move(output_mappings),
                                       std::move(computed_column_types)));
  return LoweredPlan{input.pipeline_id,
                     std::move(output_columns),
                     std::move(output_provenance),
                     std::move(output_names)};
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
  std::vector<SizeType> materialized_keys;
  key_columns.reserve(keys.size());
  materialized_keys.reserve(keys.size());
  for (std::shared_ptr<Expression const> const& key : keys) {
    SizeType const column_idx        = key_column_index(key, join_name, side);
    ColumnDescriptor const& column   = input.columns[column_idx];
    bool const needs_materialization = column.has_pos_list || !column.value_spec->is_plain();
    key_columns.push_back(column_idx);
    if (needs_materialization &&
        std::find(materialized_keys.begin(), materialized_keys.end(), column_idx) ==
          materialized_keys.end()) {
      materialized_keys.push_back(column_idx);
    }
  }
  if (!materialized_keys.empty()) { append_materialize(input, materialized_keys); }
  // Join build stores keys as dense elements, so verify that materialization produced plain data.
  std::string const consumer = std::string{join_name} + " " + side + " build key";
  for (SizeType const column_idx : key_columns) {
    expect_dense_buffers(input, column_idx, consumer);
  }
}

void LoweringContext::materialize_inner_build_columns(
  LoweredPlan& right,
  InnerJoinNode const& inner_join,
  std::vector<SizeType> const& right_output_indices)
{
  std::vector<SizeType> accessed_columns;
  for (std::shared_ptr<Expression const> const& key : inner_join.right_keys()) {
    accessed_columns.push_back(key_column_index(key, "inner join", "right"));
  }
  if (inner_join.residual_predicate() != nullptr) {
    JoinColumnRefCollector collector{ExpressionInputSide::right};
    inner_join.residual_predicate()->accept(collector);
    accessed_columns.insert(
      accessed_columns.end(), collector.column_indices().begin(), collector.column_indices().end());
  }
  accessed_columns.insert(
    accessed_columns.end(), right_output_indices.begin(), right_output_indices.end());

  std::vector<SizeType> resolve_columns;
  for (SizeType const column_idx : accessed_columns) {
    ColumnDescriptor const& column   = right.columns[column_idx];
    bool const needs_materialization = column.has_pos_list || !column.value_spec->is_plain();
    bool const not_selected =
      std::find(resolve_columns.begin(), resolve_columns.end(), column_idx) ==
      resolve_columns.end();
    if (needs_materialization && not_selected) { resolve_columns.push_back(column_idx); }
  }
  if (!resolve_columns.empty()) { append_materialize(right, resolve_columns); }
  // The build side concatenates its chunks, which reads every buffer it merges as dense elements.
  for (SizeType const column_idx : accessed_columns) {
    expect_dense_buffers(right, column_idx, "inner join build");
  }
}

void LoweringContext::describe_all_columns(std::vector<ColumnDescriptor> const& columns,
                                           std::vector<SizeType>& column_indices,
                                           std::vector<DataType>& column_types)
{
  column_indices.reserve(columns.size());
  column_types.reserve(columns.size());
  for (SizeType column_idx = 0; column_idx < columns.size(); ++column_idx) {
    column_indices.push_back(column_idx);
    column_types.push_back(columns[column_idx].type);
  }
}

LoweredPlan LoweringContext::lower_build_left_selection_join(
  EqualityJoinNode const& join, bool anti, std::vector<SizeType> const* projected_column_indices)
{
  LoweredPlan left  = ensure_open(lower(join.left()));
  LoweredPlan right = ensure_open(lower(join.right()));
  validate_join_inputs(join, left, right);
  if (projected_column_indices != nullptr) {
    validate_projection(*projected_column_indices, left.columns.size());
  }
  char const* const join_name = anti ? "anti join" : "semi join";
  materialize_join_keys(left, join.left_keys(), join_name, "left");
  expect_columns_readable(left, std::string{join_name} + " left input");
  expect_columns_readable(right, std::string{join_name} + " right input");
  expect_dense_pos_lists(left, std::string{join_name} + " left input");

  EqualityJoinBitcode bitcode = emit_equality_join(
    join.left_keys(), join.right_keys(), join.residual_predicate(), left.columns, right.columns);
  std::vector<SizeType> output_column_indices;
  std::vector<DataType> output_column_types;
  if (projected_column_indices == nullptr) {
    describe_all_columns(left.columns, output_column_indices, output_column_types);
  } else {
    output_column_indices = *projected_column_indices;
    output_column_types.reserve(output_column_indices.size());
    for (SizeType const column_idx : output_column_indices) {
      output_column_types.push_back(left.columns[column_idx].type);
    }
  }
  // Borrowed rows require their owners during hash-table construction and remain referenced by the
  // completed build sink. The same IDs therefore have execution and retained-provenance lifetimes.
  std::vector<PipelineId> const left_provenance = collect_provenance(left);
  pipeline_builder_.finish(
    left.pipeline_id,
    std::make_unique<JoinBuildBlueprint>(std::move(bitcode.left_hasher_source),
                                         JoinBuildSide::left,
                                         JoinBuildBlueprint::Layout::multi_chunk,
                                         std::move(output_column_indices),
                                         std::move(output_column_types),
                                         left_provenance),
    /*retained_provenance=*/left_provenance);
  pipeline_builder_.finish(
    right.pipeline_id,
    std::make_unique<SemiJoinBuildLeftProbeBlueprint>(std::move(bitcode.right_hasher_source),
                                                      std::move(bitcode.predicate_source),
                                                      left.pipeline_id,
                                                      collect_provenance(right)),
    /*retained_provenance=*/{});

  std::unique_ptr<OperatorBlueprint> emit_blueprint;
  if (anti) {
    emit_blueprint =
      std::make_unique<AntiJoinBuildLeftEmitBlueprint>(left.pipeline_id, right.pipeline_id);
  } else {
    emit_blueprint =
      std::make_unique<SemiJoinBuildLeftEmitBlueprint>(left.pipeline_id, right.pipeline_id);
  }
  PipelineId const emit_pipeline_id = pipeline_builder_.start(std::move(emit_blueprint));
  std::vector<ColumnDescriptor> output_columns;
  if (projected_column_indices == nullptr) {
    output_columns = std::move(left.columns);
  } else {
    output_columns.reserve(projected_column_indices->size());
    for (SizeType const column_idx : *projected_column_indices) {
      output_columns.push_back(left.columns[column_idx]);
    }
  }
  for (ColumnDescriptor& column : output_columns) {
    column.has_pos_list  = true;
    column.pos_list_spec = plain_spec();
  }
  std::vector<std::string> output_names = left.column_names;
  if (projected_column_indices != nullptr) {
    output_names = select_column_names(left.column_names, *projected_column_indices);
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
  // The builder assigns execution order from pipeline IDs, so lower the build side first even
  // though it is the logical right input.
  LoweredPlan right = ensure_open(lower(join.right()));
  LoweredPlan left  = ensure_open(lower(join.left()));
  validate_join_inputs(join, left, right);
  char const* const join_name = anti ? "anti join" : "semi join";
  materialize_join_keys(right, join.right_keys(), join_name, "right");
  expect_columns_readable(left, std::string{join_name} + " left input");
  expect_columns_readable(right, std::string{join_name} + " right input");
  expect_dense_pos_lists(left, std::string{join_name} + " left input");

  EqualityJoinBitcode bitcode = emit_equality_join(
    join.left_keys(), join.right_keys(), join.residual_predicate(), left.columns, right.columns);
  std::vector<PipelineId> const right_provenance = collect_provenance(right);
  pipeline_builder_.finish(
    right.pipeline_id,
    std::make_unique<JoinBuildBlueprint>(std::move(bitcode.right_hasher_source),
                                         JoinBuildSide::right,
                                         JoinBuildBlueprint::Layout::multi_chunk,
                                         std::vector<SizeType>{},
                                         std::vector<DataType>{},
                                         right_provenance),
    /*retained_provenance=*/right_provenance);
  if (anti) {
    pipeline_builder_.append(
      left.pipeline_id,
      std::make_unique<AntiJoinBuildRightProbeBlueprint>(std::move(bitcode.left_hasher_source),
                                                         std::move(bitcode.predicate_source),
                                                         right.pipeline_id,
                                                         collect_provenance(left)));
  } else {
    pipeline_builder_.append(
      left.pipeline_id,
      std::make_unique<SemiJoinBuildRightProbeBlueprint>(std::move(bitcode.left_hasher_source),
                                                         std::move(bitcode.predicate_source),
                                                         right.pipeline_id,
                                                         collect_provenance(left)));
  }
  for (ColumnDescriptor& column : left.columns) {
    column.has_pos_list  = true;
    column.pos_list_spec = plain_spec();
  }
  return left;
}

LoweredPlan LoweringContext::lower_semi_join(SemiJoinNode const& semi_join)
{
  if (semi_join.build_strategy() == JoinBuildStrategy::build_right) {
    return lower_build_right_selection_join(semi_join, /*anti=*/false);
  }
  return lower_build_left_selection_join(semi_join, /*anti=*/false);
}

LoweredPlan LoweringContext::lower_anti_join(AntiJoinNode const& anti_join)
{
  if (anti_join.build_strategy() == JoinBuildStrategy::build_right) {
    return lower_build_right_selection_join(anti_join, /*anti=*/true);
  }
  return lower_build_left_selection_join(anti_join, /*anti=*/true);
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
  // Concatenate preserves a single chunk as-is but resolves columns when it merges multiple
  // chunks. Normalize every build column generated code or output may access so its descriptor
  // is correct for both runtime paths. Unused columns may safely retain their original layout.
  materialize_inner_build_columns(right, inner_join, right_output_indices);
  expect_columns_readable(left, "inner join left input");
  expect_columns_readable(right, "inner join right input");
  expect_dense_pos_lists(left, "inner join left input");

  EqualityJoinBitcode bitcode = emit_equality_join(inner_join.left_keys(),
                                                   inner_join.right_keys(),
                                                   inner_join.residual_predicate(),
                                                   left.columns,
                                                   right.columns);
  std::vector<SizeType> output_column_indices;
  std::vector<DataType> output_column_types;
  output_column_indices = right_output_indices;
  output_column_types.reserve(right_output_indices.size());
  for (SizeType const column_idx : right_output_indices) {
    output_column_types.push_back(right.columns[column_idx].type);
  }
  std::vector<PipelineId> const right_provenance = collect_provenance(right);
  pipeline_builder_.finish(
    right.pipeline_id,
    std::make_unique<JoinBuildBlueprint>(std::move(bitcode.right_hasher_source),
                                         JoinBuildSide::right,
                                         JoinBuildBlueprint::Layout::concatenate,
                                         std::move(output_column_indices),
                                         std::move(output_column_types),
                                         right_provenance),
    /*retained_provenance=*/right_provenance);

  pipeline_builder_.append(
    left.pipeline_id,
    std::make_unique<InnerJoinProbeBlueprint>(std::move(bitcode.left_hasher_source),
                                              std::move(bitcode.predicate_source),
                                              right.pipeline_id,
                                              inner_join.strategy(),
                                              collect_provenance(left)));

  for (ColumnDescriptor& column : left.columns) {
    column.has_pos_list  = true;
    column.pos_list_spec = plain_spec();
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
  std::vector<std::string> output_names = std::move(left.column_names);
  output_names.resize(num_left_columns);
  std::vector<std::string> const right_names =
    select_column_names(right.column_names, right_output_indices);
  output_names.insert(output_names.end(), right_names.begin(), right_names.end());
  output_names.resize(physical_columns.size());
  LoweredPlan physical_output{left.pipeline_id,
                              std::move(physical_columns),
                              std::move(output_provenance),
                              std::move(output_names)};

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
  pipeline_builder_.append(physical_output.pipeline_id,
                           std::make_unique<ProjectBlueprint>(physical_projection));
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
                                                         {},
                                                         {},
                                                         tuning.hash_function);
  // The global phase consumes the local phase's output, so it groups on that table's key
  // positions rather than on the input columns the aggregation was written against.
  // describe_local_output remaps the keys to the local output's leading columns. In
  // merge_partials mode, emit_global_groupby adapts its update layout to combine the trailing
  // partial columns.
  LocalOutputInterface const local_output =
    describe_local_output(local_bitcode.key_column_types, local_bitcode.partial_column_types);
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
  pipeline_builder_.append(
    input.pipeline_id,
    std::make_unique<LocalGroupbyBlueprint>(
      std::move(local_bitcode), use_preagg, tuning.use_dict_preagg, collect_provenance(input)));
  // The local blueprint already keeps the original input owners alive for this entire pipeline.
  // Its partial output flows directly into the global sink, so the sink adds no second declaration.
  pipeline_builder_.finish(
    input.pipeline_id,
    std::make_unique<GlobalGroupbyBlueprint>(std::move(global_bitcode),
                                             std::vector<PipelineId>{},
                                             resolve_groupby_cardinality_upper_bound(tuning)),
    /*retained_provenance=*/{});
  return LoweredPlan{input.pipeline_id,
                     plain_descriptors(output_types),
                     empty_column_provenance(output_types.size())};
}

// Lower the aggregation node into a single global groupby operator.
LoweredPlan LoweringContext::lower_global_only_groupby(AggregationNode const& aggregation,
                                                       LoweredPlan input,
                                                       AggregationNode::Tuning const& tuning)
{
  GlobalGroupbyBitcode bitcode       = emit_global_groupby(aggregation.key_expressions(),
                                                           aggregation.aggregates(),
                                                           input.columns,
                                                           {},
                                                           GlobalGroupbyInputMode::fold_rows,
                                                           tuning.hash_function);
  std::vector<DataType> output_types = bitcode.key_column_types;
  output_types.insert(
    output_types.end(), bitcode.final_column_types.begin(), bitcode.final_column_types.end());
  pipeline_builder_.finish(
    input.pipeline_id,
    std::make_unique<GlobalGroupbyBlueprint>(std::move(bitcode),
                                             collect_provenance(input),
                                             resolve_groupby_cardinality_upper_bound(tuning)),
    /*retained_provenance=*/{});
  return LoweredPlan{input.pipeline_id,
                     plain_descriptors(output_types),
                     empty_column_provenance(output_types.size())};
}

void LoweringContext::materialize_unreadable(LoweredPlan& input)
{
  std::vector<SizeType> resolve_columns;
  resolve_columns.reserve(input.columns.size());
  for (SizeType column_idx = 0; column_idx < input.columns.size(); ++column_idx) {
    if (!is_directly_readable(input.columns[column_idx])) { resolve_columns.push_back(column_idx); }
  }
  if (resolve_columns.empty()) { return; }
  append_materialize(input, resolve_columns);
}

LoweredPlan LoweringContext::lower_aggregation(AggregationNode const& aggregation)
{
  DBCOMPILER_EXPECTS(!aggregation.aggregates().empty(),
                     "compile_plan cannot lower an aggregation without aggregates yet",
                     NotImplementedError);
  LoweredPlan input = ensure_open(lower(aggregation.input()));
  validate_column_refs(aggregation, input.columns);

  if (aggregation.key_expressions().empty()) {
    // Decoding is only worth an operator pass for a shape no fragment can read at a row, which is
    // why a dense FOR-bitpacked column reaches the emitter still packed.
    materialize_unreadable(input);
    expect_columns_readable(input, "reduce");
    ReduceBitcode bitcode =
      emit_reduce(aggregation.predicate(), aggregation.aggregates(), input.columns);
    std::vector<DataType> output_types = bitcode.output_column_types;
    pipeline_builder_.finish(
      input.pipeline_id,
      std::make_unique<ReduceBlueprint>(std::move(bitcode), collect_provenance(input)),
      /*retained_provenance=*/{});
    return LoweredPlan{input.pipeline_id,
                       plain_descriptors(output_types),
                       empty_column_provenance(output_types.size())};
  }

  AggregationNode::Tuning const& tuning = aggregation.tuning();
  validate_groupby_tuning(aggregation, tuning, input);
  materialize_unreadable(input);
  expect_columns_readable(input, "group-by");
  if (tuning.strategy == AggregationNode::GroupbyStrategy::global_only) {
    return lower_global_only_groupby(aggregation, std::move(input), tuning);
  }
  return lower_two_phase_groupby(aggregation, std::move(input), tuning);
}

LoweredPlan LoweringContext::lower_sort(SortNode const& sort)
{
  LoweredPlan input                              = ensure_open(lower(sort.input()));
  std::vector<PipelineId> const input_provenance = collect_provenance(input);
  // The precompiled sort compares key buffers as dense elements and concatenates every column of a
  // multi-chunk input, so no column may carry a codec into it.
  for (SizeType column_idx = 0; column_idx < input.columns.size(); ++column_idx) {
    expect_dense_buffers(input, column_idx, "sort");
  }
  std::vector<SortKey> keys;
  keys.reserve(sort.keys().size());
  for (SortNode::Key const& key : sort.keys()) {
    DBCOMPILER_EXPECTS(key.column_idx < input.columns.size(),
                       "compile_plan: sort key column index " + std::to_string(key.column_idx) +
                         " is out of range of its input schema (" +
                         std::to_string(input.columns.size()) + " columns)");
    keys.push_back({key.column_idx, key.ascending, key.nulls_first});
  }

  // Concatenating multiple chunks creates owning buffers, but the single-chunk path passes its
  // table through. Configure only that zero-copy path to detach operator-owned columns, and retain
  // their owners as execution dependencies until sort finalization performs the gather.
  std::vector<SizeType> single_chunk_resolve_columns;
  std::vector<SizeType> single_chunk_gather_varlen_columns;
  for (SizeType column_idx = 0; column_idx < input.columns.size(); ++column_idx) {
    if (input.column_provenance[column_idx].empty()) { continue; }
    ColumnDescriptor const& column = input.columns[column_idx];
    bool const is_string           = column.type.type_id() == DataType::STRING;
    DBCOMPILER_EXPECTS(column.has_pos_list || is_string,
                       "compile_plan: cannot detach a dense non-owning fixed-width column from "
                       "operator state with MaterializeOperator",
                       NotImplementedError);
    single_chunk_resolve_columns.push_back(column_idx);
    if (is_string) { single_chunk_gather_varlen_columns.push_back(column_idx); }
  }

  pipeline_builder_.finish(
    input.pipeline_id,
    std::make_unique<PrecompiledGlobalSortBlueprint>(std::move(keys),
                                                     std::move(single_chunk_resolve_columns),
                                                     std::move(single_chunk_gather_varlen_columns),
                                                     input_provenance),
    /*retained_provenance=*/{});
  for (SizeType column_idx = 0; column_idx < input.columns.size(); ++column_idx) {
    ColumnDescriptor& column = input.columns[column_idx];
    column.has_pos_list      = true;
    column.pos_list_spec     = plain_spec();
    input.column_provenance[column_idx].clear();
  }
  return input;
}

}  // namespace

PlanLowering::PlanLowering(Catalog const& catalog) : catalog_{catalog} {}

std::vector<Pipeline> PlanLowering::lower(PlanNode const& root) const
{
  LoweringContext lowering{catalog_};
  LoweredPlan const output = lowering.lower(root);
  DBCOMPILER_EXPECTS(collect_provenance(output).empty(),
                     "compile_plan: the final result still references operator-owned storage");
  return lowering.release_pipelines();
}

}  // namespace dbcompiler
