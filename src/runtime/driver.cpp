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

#include "operator_blueprint.hpp"

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/llvm/groupby.hpp>
#include <dbcompiler/llvm/reduce.hpp>
#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/operator/reduce.hpp>
#include <dbcompiler/operator/table_scan.hpp>
#include <dbcompiler/plan/aggregate.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>
#include <dbcompiler/plan/expression.hpp>
#include <dbcompiler/plan/table_scan.hpp>
#include <dbcompiler/runtime/compile.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/execute.hpp>

#include <memory>
#include <string>
#include <utility>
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
class ColumnRefValidator : public ExpressionVisitor {
 public:
  explicit ColumnRefValidator(std::vector<DataType> const& input_column_types)
    : input_column_types_{input_column_types}
  {
  }

  void visit(LiteralExpression const&) override {}

  void visit(ColumnRefExpression const& column_ref) override
  {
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

  void visit(BinaryExpression const& binary) override
  {
    binary.left().accept(*this);
    binary.right().accept(*this);
  }

  void visit(UnaryExpression const& unary) override { unary.child().accept(*this); }

 private:
  std::vector<DataType> const& input_column_types_;
};

/**
 * @brief Describes columns the driver has already established are plain and un-indirected.
 *
 * `resolve_projection` rejects every other encoding, and the local groupby writes its output as
 * plain buffers, so a column's type is all there is left to say about it here.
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
 * @brief Resolves the scan's projected column names to schema indices and their registered types.
 *
 * Throws LogicError for a name missing from the registered schema and NotImplementedError for a
 * column whose encoding the driver cannot lower yet (the emitters would need the encoded-column
 * metadata that the driver does not plumb through).
 */
void resolve_projection(TableScanNode const& scan,
                        std::vector<CatalogColumnSchema> const& schema,
                        std::vector<SizeType>& projection,
                        std::vector<DataType>& projected_types)
{
  projection.reserve(scan.column_names().size());
  projected_types.reserve(scan.column_names().size());
  for (std::string const& column_name : scan.column_names()) {
    SizeType schema_idx = 0;
    for (; schema_idx < schema.size(); ++schema_idx) {
      if (schema[schema_idx].name == column_name) { break; }
    }
    if (schema_idx == schema.size()) {
      throw LogicError{"compile_plan: column '" + column_name + "' is not part of table '" +
                       scan.table_name() + "'"};
    }
    CatalogColumnSchema const& column_schema = schema[schema_idx];
    DBCOMPILER_EXPECTS(column_schema.value_spec->is_plain() && !column_schema.has_pos_list,
                       "compile_plan does not support encoded scan columns yet",
                       NotImplementedError);
    projection.push_back(schema_idx);
    projected_types.push_back(schema[schema_idx].type);
  }
}

/**
 * @brief Reads a table's columns and feeds them into the pipeline.
 *
 * Alone among the operators here it needs no generated code, because reading stored columns is the
 * same work whatever the query asks of them afterwards.
 */
class TableScanBlueprint : public OperatorBlueprint {
 public:
  TableScanBlueprint(std::string table_name, std::vector<SizeType> projection)
    : table_name_{std::move(table_name)}, projection_{std::move(projection)}
  {
  }

  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override
  {
    return std::make_unique<TableScanOperator>(
      context.catalog, table_name_, projection_, context.chunk_size);
  }

 private:
  std::string table_name_;
  std::vector<SizeType> projection_;
};

class LocalGroupbyBlueprint : public OperatorBlueprint {
 public:
  LocalGroupbyBlueprint(LocalGroupbyBitcode bitcode, bool use_preagg, bool use_dict_preagg)
    : state_size_{bitcode.state_size},
      key_input_column_indices_{std::move(bitcode.key_input_column_indices)},
      key_column_types_{std::move(bitcode.key_column_types)},
      partial_column_types_{std::move(bitcode.partial_column_types)}
  {
    if (bitcode.has_filter) {
      code_ = std::make_unique<LocalGroupbyCodeContainer>(std::move(bitcode.hasher_source),
                                                          std::move(bitcode.comparator_source),
                                                          std::move(bitcode.init_source),
                                                          std::move(bitcode.update_source),
                                                          std::move(bitcode.extract_source),
                                                          std::move(bitcode.filter_source),
                                                          use_preagg,
                                                          use_dict_preagg);
    } else {
      code_ = std::make_unique<LocalGroupbyCodeContainer>(std::move(bitcode.hasher_source),
                                                          std::move(bitcode.comparator_source),
                                                          std::move(bitcode.init_source),
                                                          std::move(bitcode.update_source),
                                                          std::move(bitcode.extract_source),
                                                          use_preagg,
                                                          use_dict_preagg);
    }
  }

  [[nodiscard]] CodeContainer* code_container() override { return code_.get(); }

  [[nodiscard]] std::unique_ptr<Operator> make_operator(
    RunContext const& /* context */) const override
  {
    return std::make_unique<LocalGroupbyOperator>(code_.get(),
                                                  state_size_,
                                                  key_input_column_indices_,
                                                  key_column_types_,
                                                  partial_column_types_);
  }

 private:
  std::unique_ptr<LocalGroupbyCodeContainer> code_;
  SizeType state_size_;
  std::vector<SizeType> key_input_column_indices_;
  std::vector<DataType> key_column_types_;
  std::vector<DataType> partial_column_types_;
};

class GlobalGroupbyBlueprint : public OperatorBlueprint {
 public:
  explicit GlobalGroupbyBlueprint(GlobalGroupbyBitcode bitcode)
    : state_size_{bitcode.state_size},
      key_input_column_indices_{std::move(bitcode.key_input_column_indices)},
      key_column_types_{std::move(bitcode.key_column_types)},
      final_column_types_{std::move(bitcode.final_column_types)},
      code_{std::make_unique<GlobalGroupbyCodeContainer>(std::move(bitcode.hasher_source),
                                                         std::move(bitcode.comparator_source),
                                                         std::move(bitcode.init_source),
                                                         std::move(bitcode.update_source),
                                                         std::move(bitcode.extract_source))}
  {
  }

  [[nodiscard]] CodeContainer* code_container() override { return code_.get(); }

  [[nodiscard]] std::unique_ptr<Operator> make_operator(
    RunContext const& /* context */) const override
  {
    return std::make_unique<GlobalGroupbyOperator>(
      code_.get(), state_size_, key_input_column_indices_, key_column_types_, final_column_types_);
  }

 private:
  SizeType state_size_;
  std::vector<SizeType> key_input_column_indices_;
  std::vector<DataType> key_column_types_;
  std::vector<DataType> final_column_types_;
  std::unique_ptr<GlobalGroupbyCodeContainer> code_;
};

class ReduceBlueprint : public OperatorBlueprint {
 public:
  explicit ReduceBlueprint(ReduceBitcode bitcode)
    : state_size_{bitcode.state_size}, output_column_types_{std::move(bitcode.output_column_types)}
  {
    if (bitcode.filter_source.bitcode.empty()) {
      code_ = std::make_unique<ReduceCodeContainer>(std::move(bitcode.aggregate_source));
    } else {
      code_ = std::make_unique<ReduceCodeContainer>(std::move(bitcode.aggregate_source),
                                                    std::move(bitcode.filter_source));
    }
  }

  [[nodiscard]] CodeContainer* code_container() override { return code_.get(); }

  [[nodiscard]] std::unique_ptr<Operator> make_operator(RunContext const& context) const override
  {
    return std::make_unique<ReduceOperator>(
      code_.get(), state_size_, output_column_types_, context.stream, context.mr);
  }

 private:
  SizeType state_size_;
  std::vector<DataType> output_column_types_;
  std::unique_ptr<ReduceCodeContainer> code_;
};

/**
 * @brief Turns a plan into the pipelines that carry it out.
 *
 * A plan says what the query means; this decides how to run it. Each kind of plan node gets its
 * own small rule, and a rule only has to know about its own node: it asks for its inputs to be
 * translated first, then adds the operators that do its work. Because a rule reports the columns
 * its node produces, the rule above it can check the expressions it was given without caring where
 * those columns came from -- from a scan, an aggregation, or anything added later.
 *
 * Supporting a new plan node is therefore a self-contained job: write its rule, and list it in
 * `lower`. Anything with no rule is refused rather than approximated.
 */
class PlanLowering {
 public:
  explicit PlanLowering(Catalog const& catalog) : catalog_{catalog} {}

  /**
   * @brief Translates `node` and everything feeding it, returning the columns `node` produces.
   *
   * @throw NotImplementedError if there is no rule for this kind of node yet.
   */
  [[nodiscard]] std::vector<DataType> lower(PlanNode const& node)
  {
    if (auto const* scan = dynamic_cast<TableScanNode const*>(&node)) {
      return lower_table_scan(*scan);
    }
    if (auto const* aggregation = dynamic_cast<AggregationNode const*>(&node)) {
      return lower_aggregation(*aggregation);
    }
    throw NotImplementedError{"compile_plan: the driver cannot lower this plan node type"};
  }

  [[nodiscard]] std::vector<Pipeline> release_pipelines() { return std::move(pipelines_); }

 private:
  /// Appends an operator to the pipeline under construction.
  void append(std::unique_ptr<OperatorBlueprint> blueprint)
  { pipelines_.back().operators.push_back(std::move(blueprint)); }

  /// Checks every column reference an aggregation makes against the schema it consumes.
  static void validate_column_refs(AggregationNode const& aggregation,
                                   std::vector<DataType> const& input_column_types)
  {
    ColumnRefValidator validator{input_column_types};
    if (aggregation.predicate() != nullptr) { aggregation.predicate()->accept(validator); }
    for (std::shared_ptr<Expression const> const& key : aggregation.key_expressions()) {
      key->accept(validator);
    }
    for (AggregationNode::Aggregate const& aggregate : aggregation.aggregates()) {
      // COUNT(*) carries no expression.
      if (aggregate.expression_ != nullptr) { aggregate.expression_->accept(validator); }
    }
  }

  /// A scan reads data, and reading data is what starts a pipeline, so this opens a new one.
  [[nodiscard]] std::vector<DataType> lower_table_scan(TableScanNode const& scan)
  {
    std::vector<SizeType> projection;
    std::vector<DataType> projected_types;
    resolve_projection(scan, catalog_.get_schema(scan.table_name()), projection, projected_types);

    pipelines_.emplace_back();
    append(std::make_unique<TableScanBlueprint>(scan.table_name(), std::move(projection)));
    return projected_types;
  }

  /**
   * @brief Rejects tuning this driver cannot honour.
   *
   * Checked while lowering so an unsupported combination surfaces against the plan the caller
   * wrote, rather than as a missing kernel or a wrong answer once the query runs.
   */
  static void validate_groupby_tuning(AggregationNode const& aggregation,
                                      AggregationNode::Tuning const& tuning)
  {
    if (tuning.strategy == AggregationNode::GroupbyStrategy::global_only) {
      DBCOMPILER_EXPECTS(aggregation.predicate() == nullptr,
                         "compile_plan cannot fuse a predicate into a global_only groupby yet: "
                         "the precompiled global accumulate kernel has no filter hook",
                         NotImplementedError);
    }
    if (tuning.use_dict_preagg) {
      DBCOMPILER_EXPECTS(
        tuning.strategy == AggregationNode::GroupbyStrategy::local_preagg_then_global,
        "use_dict_preagg requires the local_preagg_then_global strategy, because a chunk the dict "
        "fast path cannot handle falls back to the generic preaggregation kernels");
      // Turning the dict path on over a plain key reads that key's values as dictionary codes and
      // quietly returns wrong groups, so it is offered only for keys the driver can show are
      // dictionary-encoded. `resolve_projection` lowers every scan column as plain, so today no
      // plan reaching here can clear that bar.
      throw NotImplementedError{
        "use_dict_preagg needs dictionary-encoded group-by key columns, but compile_plan lowers "
        "every scan column as plain (see resolve_projection)"};
    }
  }

  // Lower the aggregation node into a local groupby followed by a global groupby.
  // `use_preagg` decides whether the local phase links the shared-memory preaggregation fast path.
  [[nodiscard]] std::vector<DataType> lower_two_phase_groupby(
    AggregationNode const& aggregation,
    std::vector<DataType> const& input_column_types,
    AggregationNode::Tuning const& tuning)
  {
    LocalGroupbyBitcode local_bitcode = emit_local_groupby(aggregation.predicate(),
                                                           aggregation.key_expressions(),
                                                           aggregation.aggregates(),
                                                           plain_descriptors(input_column_types),
                                                           {},
                                                           {});
    // The global phase consumes the local phase's output, so it groups on that table's key
    // positions rather than on the input columns the aggregation was written against.
    // describe_local_output remaps the keys to the local output's leading columns. In
    // merge_partials mode, emit_global_groupby adapts its update layout to combine the trailing
    // partial columns.
    LocalOutputInterface const local_output =
      describe_local_output(local_bitcode.key_column_types, local_bitcode.partial_column_types);
    GlobalGroupbyBitcode global_bitcode =
      emit_global_groupby(local_output.keys,
                          aggregation.aggregates(),
                          local_output.columns,
                          {},
                          GlobalGroupbyInputMode::merge_partials);

    std::vector<DataType> output_column_types = global_bitcode.key_column_types;
    output_column_types.insert(output_column_types.end(),
                               global_bitcode.final_column_types.begin(),
                               global_bitcode.final_column_types.end());

    bool const use_preagg =
      tuning.strategy == AggregationNode::GroupbyStrategy::local_preagg_then_global;
    append(std::make_unique<LocalGroupbyBlueprint>(
      std::move(local_bitcode), use_preagg, tuning.use_dict_preagg));
    append(std::make_unique<GlobalGroupbyBlueprint>(std::move(global_bitcode)));
    return output_column_types;
  }

  // Lower the aggregation node into a single global groupby operator.
  [[nodiscard]] std::vector<DataType> lower_global_only_groupby(
    AggregationNode const& aggregation, std::vector<DataType> const& input_column_types)
  {
    GlobalGroupbyBitcode bitcode = emit_global_groupby(aggregation.key_expressions(),
                                                       aggregation.aggregates(),
                                                       plain_descriptors(input_column_types),
                                                       {},
                                                       GlobalGroupbyInputMode::fold_rows);
    std::vector<DataType> output_column_types = bitcode.key_column_types;
    output_column_types.insert(output_column_types.end(),
                               bitcode.final_column_types.begin(),
                               bitcode.final_column_types.end());
    append(std::make_unique<GlobalGroupbyBlueprint>(std::move(bitcode)));
    return output_column_types;
  }

  /**
   * @brief Carries out an aggregation (groupby or reduce).
   *
   * Without keys there are no groups to build, so a single reduce operator folds every chunk into
   * one state and emits the one-row answer; the node's tuning has nothing to say about that shape
   * and is ignored.
   *
   * With keys, the node's `GroupbyStrategy` picks how the work is split. Both two-phase strategies
   * group each chunk on its own and then merge the partials, differing only in whether the local
   * phase preaggregates; `global_only` drops the local phase entirely. They differ in cost, not in
   * the answer they produce.
   */
  [[nodiscard]] std::vector<DataType> lower_aggregation(AggregationNode const& aggregation)
  {
    // An aggregation with no aggregates lays out a zero-byte state, which the aggregate operators
    // reject once they are constructed. Rejecting it here keeps the failure at the plan the caller
    // wrote instead of surfacing as an operator invariant at execution time.
    DBCOMPILER_EXPECTS(!aggregation.aggregates().empty(),
                       "compile_plan cannot lower an aggregation without aggregates yet",
                       NotImplementedError);

    std::vector<DataType> const input_column_types = lower(aggregation.input());
    validate_column_refs(aggregation, input_column_types);

    if (aggregation.key_expressions().empty()) {
      // Plain access for every input column: no columns are staged into shared memory yet (physical
      // tuning such as TMA preload is a follow-up).
      ReduceBitcode bitcode =
        emit_reduce(aggregation.predicate(), aggregation.aggregates(), input_column_types);
      std::vector<DataType> output_column_types = bitcode.output_column_types;
      append(std::make_unique<ReduceBlueprint>(std::move(bitcode)));
      return output_column_types;
    }

    AggregationNode::Tuning const& tuning = aggregation.tuning();
    validate_groupby_tuning(aggregation, tuning);
    if (tuning.strategy == AggregationNode::GroupbyStrategy::global_only) {
      return lower_global_only_groupby(aggregation, input_column_types);
    }
    return lower_two_phase_groupby(aggregation, input_column_types, tuning);
  }

  Catalog const& catalog_;
  std::vector<Pipeline> pipelines_;
};

}  // namespace

CompiledQuery::CompiledQuery(CompiledQuery&&) noexcept            = default;
CompiledQuery& CompiledQuery::operator=(CompiledQuery&&) noexcept = default;
CompiledQuery::~CompiledQuery()                                   = default;

std::unique_ptr<Table> CompiledQuery::execute(Catalog const& catalog,
                                              rmm::cuda_stream_view stream,
                                              rmm::device_async_resource_ref mr,
                                              ExecuteOptions const& options) const
{
  RunContext const context{&catalog, options.chunk_size, stream, mr};

  // Operators are kept until the whole run ends, because results computed by one pipeline can
  // point at data another pipeline still owns. Releasing them earlier means knowing exactly who
  // depends on whom, which docs/runtime.md works out; holding everything is the safe answer until
  // then.
  std::vector<std::vector<std::unique_ptr<Operator>>> live_operators;
  live_operators.reserve(pipelines_.size());

  for (Pipeline const& pipeline : pipelines_) {
    std::vector<std::unique_ptr<Operator>> operators;
    std::vector<Operator*> pipeline_ops;
    operators.reserve(pipeline.operators.size());
    pipeline_ops.reserve(pipeline.operators.size());
    for (std::unique_ptr<OperatorBlueprint> const& blueprint : pipeline.operators) {
      operators.push_back(blueprint->make_operator(context));
      pipeline_ops.push_back(operators.back().get());
    }
    execute_single_thread(pipeline_ops, stream, mr);
    live_operators.push_back(std::move(operators));
  }

  // Whatever the query's last operator collected is the query's answer.
  auto* const sink = dynamic_cast<ResultSink*>(live_operators.back().back().get());
  DBCOMPILER_EXPECTS(sink != nullptr,
                     "CompiledQuery: the query's last operator collects no result");
  return sink->release_result();
}

CompiledQuery compile_plan(PlanNode const& root, Catalog const& catalog)
{
  initialize_jit_compiler();

  PlanLowering lowering{catalog};
  // The plan's own output columns are only needed while translating it, to check the expressions
  // each node is given against the columns beneath it.
  static_cast<void>(lowering.lower(root));

  CompiledQuery query;
  query.pipelines_ = lowering.release_pipelines();

  // Catch a malformed pipeline while compiling, where the message can still point at the plan,
  // rather than when it is about to run.
  DBCOMPILER_EXPECTS(!query.pipelines_.empty(), "compile_plan: the plan produced no pipeline");
  for (Pipeline const& pipeline : query.pipelines_) {
    DBCOMPILER_EXPECTS(pipeline.operators.size() >= 2,
                       "compile_plan: a pipeline needs something to read from and something to "
                       "collect into");
  }

  // Compiling everything together lets the whole query's code build in parallel.
  std::vector<CodeContainer*> containers;
  for (Pipeline const& pipeline : query.pipelines_) {
    for (std::unique_ptr<OperatorBlueprint> const& blueprint : pipeline.operators) {
      CodeContainer* const container = blueprint->code_container();
      if (container != nullptr) { containers.push_back(container); }
    }
  }
  compile_in_parallel(containers);

  return query;
}

}  // namespace dbcompiler
