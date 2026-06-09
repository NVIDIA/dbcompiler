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

#pragma once

#include <dbcompiler/ltoir_module.hpp>    // NvvmSource (returned by emit_fused_aggregate)
#include <dbcompiler/plan/aggregate.hpp>  // AggregationNode::Aggregate
#include <dbcompiler/types.hpp>           // SizeType

// std::unique_ptr<llvm::Module> requires the complete llvm::Module type at the call site
// (default_delete<Module> must see the destructor). Including the LLVM header here keeps the
// API ergonomic at the cost of pulling LLVM headers into every translation unit that
// #includes this file. Acceptable for now because only src/plan/llvm_emitter.cpp,
// src/operator/filter/filter.cpp, and the LLVM emitter tests will include it.
#include <llvm/IR/Function.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief Adds an `@filter_predicate` function compiled from `root` to `module`.
 *
 * The emitted function has the signature
 *
 * @code
 *   i1 @filter_predicate(ptr %columns, i32 %row_idx)
 * @endcode
 *
 * matching the `extern "C" __device__ bool filter_predicate(...)` declaration in
 * filter_kernel.cu. The body is built by walking `root` with `ExpressionCompiler`; the
 * AST root must have BOOL type so the compiled result already matches the i1 return type.
 *
 * @param[in,out] module Module to add the function to. Must have its target triple, data
 *                       layout, and NVVM IR version metadata already configured.
 * @param[in] root       Root expression of the predicate AST.
 * @return The created function in `module`.
 */
llvm::Function* generate_filter_predicate(llvm::Module& module, Expression const& root);

/**
 * @brief Adds an `@sort_less` function compiled from `sort_keys` to `module`.
 *
 * The emitted function has the signature
 *
 * @code
 *   i1 @sort_less(ptr %columns, i32 %lhs_row_idx, i32 %rhs_row_idx)
 * @endcode
 *
 * matching the `extern "C" __device__ bool sort_less(...)` declaration in sort_kernel.cu.
 * The body evaluates `sort_keys` at both row indices using `ExpressionCompiler` and returns
 * `lhs_keys < rhs_keys`.
 *
 * @param[in,out] module    Module to add the function to. Must have its target triple, data
 *                          layout, and NVVM IR version metadata already configured.
 * @param[in] sort_keys     Expressions that produce the sort keys from a row, and whether ascending/descending.
 * @return The created function in `module`.
 */
llvm::Function* generate_sort_less(llvm::Module& module, const std::vector<std::pair<Expression const&, bool>>& sort_keys);

/**
 * @brief Emits a libNVVM-compatible LLVM module containing a `filter_predicate` function.
 *
 * Sets up the NVPTX target triple, data layout, and `!nvvmir.version` metadata that
 * libNVVM expects, then delegates the function body to `generate_filter_predicate`.
 *
 * The emitter is stateless; each `emit` call builds a fresh module on the caller-provided
 * LLVMContext. The context must outlive the returned module.
 */
class LlvmIrEmitter {
 public:
  /**
   * @brief Emits the filter_predicate module for `root`.
   *
   * @param[in] root    Root expression of the predicate AST.
   * @param[in] context LLVMContext that owns the returned module's types and constants. Must
   *                    outlive the returned module.
   * @return Module containing the emitted function.
   */
  [[nodiscard]] std::unique_ptr<llvm::Module> emit(Expression const& root,
                                                   llvm::LLVMContext& context) const;

  /**
   * @brief Emits the filter_predicate module for `root` and serializes it to LLVM bitcode bytes
   * ready to feed into libNVVM.
   *
   * This is the entry point for callers that lower an Expression AST and hand the resulting bitcode
   * to FilterCodeContainer as an NvvmSource. An LLVMContext is created and destroyed internally;
   * the caller never sees LLVM types.
   *
   * @param[in] root Root expression of the predicate AST.
   * @return LLVM bitcode bytes.
   */
  [[nodiscard]] std::vector<char> emit_bitcode(Expression const& root) const;

  /**
   * @brief Emits a libNVVM-compatible LLVM bitcode buffer containing a `sort_less` function
   * for `sort_keys`, ready to feed into SortCodeContainer as an NvvmSource.
   *
   * Sets up the NVPTX target triple, data layout, and NVVM IR version metadata, then
   * delegates the function body to `generate_sort_less`. An LLVMContext is created and
   * destroyed internally; the caller never sees LLVM types.
   *
   * @param[in] sort_keys Expressions that produce the sort keys from a row.
   * @return LLVM bitcode bytes.
   */
  [[nodiscard]] std::vector<char> emit_sort_bitcode(const std::vector<std::pair<Expression const&, bool>>& sort_keys) const;

  /**
   * @brief Output of emit_aggregate: one libNVVM bitcode buffer holding the four
   * `aggregate_*` symbols, plus the byte size and output column types of the aggregate
   * state. Feeds directly into ReduceCodeContainer's unfiltered NVVM ctor.
   *
   * The state size and output column types are reported alongside the bitcode so the
   * caller never has to mirror the emitter's SUM-output rule (INT32 -> INT64,
   * DECIMAL64(s) -> DECIMAL64(s)).
   */
  struct AggregateBitcode {
    NvvmSource aggregate_source;
    SizeType state_size;
    std::vector<DataType> output_column_types;
  };

  /**
   * @brief Output of emit_fused_aggregate: extends AggregateBitcode with a filter bitcode
   * buffer, ready to feed into ReduceCodeContainer's filtered NVVM ctor.
   */
  struct FusedAggregateBitcode {
    NvvmSource aggregate_source;
    NvvmSource filter_source;
    SizeType state_size;
    std::vector<DataType> output_column_types;
  };

  /**
   * @brief Emits an aggregate bitcode (four `aggregate_*` symbols) from a list of
   * aggregates, for use without filter fusion.
   *
   * The aggregate bitcode is built by walking each aggregate's input expression with
   * `ExpressionCompiler` to generate the per-row update body.
   *
   * v1 limitations (shared with emit_fused_aggregate; will lift in follow-up commits):
   *   - exactly one `Aggregate` (multi-aggregate layout is deferred).
   *   - `function_ == AggregateFunction::SUM`.
   *   - input type is INT32 (accumulator INT64) or DECIMAL64(s) (accumulator
   *     DECIMAL64(s) -- SUM preserves the scale).
   *   - input expression must be non-nullable (NULL handling is deferred).
   *
   * @param[in] aggregates  List of aggregates to lower. v1 requires size() == 1.
   * @return Bitcode buffer and state size as an AggregateBitcode triple.
   */
  [[nodiscard]] AggregateBitcode emit_aggregate(
    std::vector<AggregationNode::Aggregate> const& aggregates) const;

  /**
   * @brief Emits an aggregate bitcode (four `aggregate_*` symbols) and a filter bitcode
   * (one `filter_predicate` symbol) from a predicate AST and a list of aggregates.
   *
   * Convenience composition of `emit_aggregate` and `emit_bitcode`. Both bitcodes target
   * the filtered ReduceCodeContainer ctor. The filter bitcode goes through the same path
   * as `emit_bitcode`.
   *
   * The emitted aggregate functions use `atomicrmw add` with device-scope monotonic
   * ordering for both the per-row update and the block-to-global merge. The `add`
   * matches v1's SUM-only scope; extensions to MIN / MAX would swap in `atomicrmw min`
   * or `max` (the monotonic / device-scope choice still applies because every single-
   * slot commutative reduction is fine with monotonic under our stream-sync extract
   * model). Multi-aggregate state will pick its own atomicrmw per slot.
   *
   * @param[in] predicate   Root of the filter predicate AST. Must have BOOL type.
   * @param[in] aggregates  List of aggregates to lower. v1 requires size() == 1.
   * @return Bitcode buffers and state size as a FusedAggregateBitcode quadruple.
   */
  [[nodiscard]] FusedAggregateBitcode emit_fused_aggregate(
    Expression const& predicate, std::vector<AggregationNode::Aggregate> const& aggregates) const;

  /**
   * @brief Output of emit_groupby_local_aggregate: one libNVVM bitcode buffer with the local
   * groupby `aggregate_init` and `aggregate_update` symbols, the shared-state byte size, and the
   * partial output column types (the local phase emits one column per shared partial).
   *
   * NOTE: this is the local-phase *aggregate* portion only (init + update over the shared partial
   * state). The grouping `row_hash` / `row_equal` and the key-aware `aggregate_extract` are emitted
   * by the full groupby emitter once key codegen lands; until then this bitcode is not yet
   * complete enough to feed LocalGroupbyCodeContainer (which needs all five symbols).
   */
  struct GroupbyLocalAggregateBitcode {
    NvvmSource aggregate_source;
    SizeType state_size;
    std::vector<DataType> partial_column_types;
  };

  /**
   * @brief Emits the local groupby `aggregate_init` + `aggregate_update` into a fresh module.
   *
   * Uses the shared-state layout from `build_aggregate_layout`: each unique partial is one i64
   * slot, `aggregate_init` zeroes them, and `aggregate_update` folds one raw input row into every
   * partial (SUM partials evaluate their input expression via `ExpressionCompiler` and atomically
   * add; the COUNT partial atomically adds one). The emitted functions use the groupby ABI
   * `aggregate_update(state, columns, row_idx)` -- note the state-first parameter order, which
   * differs from the reduce ABI.
   *
   * @param[in] aggregates Aggregates to lower (SUM / COUNT / AVG).
   * @param[in] context    LLVMContext that owns the returned module. Must outlive the module.
   */
  [[nodiscard]] std::unique_ptr<llvm::Module> emit_groupby_local_aggregate_module(
    std::vector<AggregationNode::Aggregate> const& aggregates, llvm::LLVMContext& context) const;

  /**
   * @brief Serializes emit_groupby_local_aggregate_module to bitcode plus state size and partial
   * column types. The LLVMContext is created and destroyed internally.
   */
  [[nodiscard]] GroupbyLocalAggregateBitcode emit_groupby_local_aggregate(
    std::vector<AggregationNode::Aggregate> const& aggregates) const;

  /**
   * @brief Output of emit_groupby_global_aggregate: one libNVVM bitcode buffer with the global
   * groupby `aggregate_init` and `aggregate_update` symbols, the shared-state byte size, and the
   * partial column types the global update consumes (identical to the local phase's partial
   * output columns).
   *
   * NOTE: like the local variant, this is the *aggregate* portion only -- it does not yet include
   * `row_hash` / `row_equal` or the key-aware `aggregate_extract`, so it is not yet complete enough
   * to feed GlobalGroupbyCodeContainer.
   */
  struct GroupbyGlobalAggregateBitcode {
    NvvmSource aggregate_source;
    SizeType state_size;
    std::vector<DataType> partial_column_types;
  };

  /**
   * @brief Emits the global groupby `aggregate_init` + `aggregate_update` into a fresh module.
   *
   * `aggregate_init` zeroes the shared partial state (same as the local phase). `aggregate_update`
   * merges one local partial-output row: each partial slot reads its partial input column -- at
   * `num_key_columns + slot`, because the local output is laid out as key columns followed by the
   * partials in layout order -- and atomically adds it. SUM and COUNT partials are merged
   * identically (both are i64 partial columns). The groupby ABI `aggregate_update(state, columns,
   * row_idx)` is used.
   *
   * @param[in] aggregates      Aggregates to lower; must match the aggregates used for the local
   *                            phase so the partial layout (and thus the partial column order)
   *                            agrees on both sides.
   * @param[in] num_key_columns Number of grouping key columns that precede the partials in the
   *                            local output table.
   * @param[in] context         LLVMContext that owns the returned module. Must outlive the module.
   */
  [[nodiscard]] std::unique_ptr<llvm::Module> emit_groupby_global_aggregate_module(
    std::vector<AggregationNode::Aggregate> const& aggregates,
    SizeType num_key_columns,
    llvm::LLVMContext& context) const;

  /**
   * @brief Serializes emit_groupby_global_aggregate_module to bitcode plus state size and partial
   * column types. The LLVMContext is created and destroyed internally.
   */
  [[nodiscard]] GroupbyGlobalAggregateBitcode emit_groupby_global_aggregate(
    std::vector<AggregationNode::Aggregate> const& aggregates, SizeType num_key_columns) const;

  /**
   * @brief Emits the groupby `row_equal` comparator into a fresh module.
   *
   * Signature `bool row_equal(ptr lhs_columns, i32 lhs_row, ptr rhs_columns, i32 rhs_row)`: two
   * rows are equal iff every key column compares equal. lhs/rhs use distinct column-pointer arrays
   * so the comparator works across chunks (global groupby). v1 supports bare, non-nullable
   * ColumnRef keys of fixed-width type (INT32/INT64/DATE/DECIMAL64) and STRING; derived or nullable
   * keys throw NotImplementedError. String keys compare via an internal helper (short strings as a
   * masked StringView word, long strings as a varlen 4-byte-word loop).
   *
   * @param[in] keys    Grouping key expressions (each a non-nullable ColumnRef).
   * @param[in] context LLVMContext that owns the returned module. Must outlive the module.
   */
  [[nodiscard]] std::unique_ptr<llvm::Module> emit_groupby_row_equal_module(
    std::vector<std::shared_ptr<Expression const>> const& keys, llvm::LLVMContext& context) const;

  /**
   * @brief Emits the groupby `row_hash` hasher into a fresh module.
   *
   * Signature `uint32_t row_hash(ptr columns, i32 row_idx)`: folds every key column through an
   * xxHash32-based hash (emitted inline as IR), chaining with the running hash as the next seed.
   * The hash need not match any other hasher -- equal keys hash equally and `row_equal` decides
   * group identity. v1 supports bare, non-nullable ColumnRef keys of fixed-width type and STRING
   * (short strings hash the masked word; long strings fold varlen 4-byte words); derived or
   * nullable keys throw NotImplementedError.
   *
   * @param[in] keys    Grouping key expressions (each a non-nullable ColumnRef).
   * @param[in] context LLVMContext that owns the returned module. Must outlive the module.
   */
  [[nodiscard]] std::unique_ptr<llvm::Module> emit_groupby_row_hash_module(
    std::vector<std::shared_ptr<Expression const>> const& keys, llvm::LLVMContext& context) const;

  /**
   * @brief Emits the LOCAL-phase `aggregate_extract` into a fresh module.
   *
   * Signature `void aggregate_extract(ptr input_columns, i32 input_row_idx, ptr state,
   * ptr output_columns, i32 output_row_idx, i16 chunk_idx)`. Writes one output row per group: the
   * key columns (copied verbatim from the representative row -- STRING keys copy the StringView
   * word, which the operator later compacts) followed by every shared partial slot in layout order.
   * This partial output is what the global phase consumes.
   *
   * @param[in] keys       Grouping key expressions (each a non-nullable ColumnRef).
   * @param[in] aggregates Aggregates (define the shared partial layout; must match the update
   * phase).
   * @param[in] context    LLVMContext that owns the returned module. Must outlive the module.
   */
  [[nodiscard]] std::unique_ptr<llvm::Module> emit_groupby_local_extract_module(
    std::vector<std::shared_ptr<Expression const>> const& keys,
    std::vector<AggregationNode::Aggregate> const& aggregates,
    llvm::LLVMContext& context) const;

  /**
   * @brief Emits the GLOBAL-phase `aggregate_extract` into a fresh module.
   *
   * Same signature as the local variant, but writes final values: STRING keys are written as a
   * (chunk_idx | row_idx<<16) reference (resolved later by the varlen gather), SUM/COUNT outputs
   * read their partial slot directly, and AVG outputs are sum / count truncated toward zero
   * (== floor for non-negative operands).
   *
   * @param[in] keys       Grouping key expressions (each a non-nullable ColumnRef).
   * @param[in] aggregates Aggregates (define the partial layout and the output ordering/functions).
   * @param[in] context    LLVMContext that owns the returned module. Must outlive the module.
   */
  [[nodiscard]] std::unique_ptr<llvm::Module> emit_groupby_global_extract_module(
    std::vector<std::shared_ptr<Expression const>> const& keys,
    std::vector<AggregationNode::Aggregate> const& aggregates,
    llvm::LLVMContext& context) const;

  /**
   * @brief Assembled LOCAL-phase groupby code + the metadata LocalGroupbyOperator needs.
   *
   * `groupby_source` holds the five groupby symbols (`row_hash`, `row_equal`, `aggregate_init`,
   * local `aggregate_update`, local `aggregate_extract`) in one module. When the aggregation has a
   * predicate it is fused: `filter_source` carries `filter_predicate` as a separate module and
   * `has_filter` is true (feed both to the filtered container ctor); otherwise `has_filter` is
   * false and `filter_source` is empty. `partial_column_types` are the local output's aggregate
   * columns (one per shared partial); the key columns are described by `key_input_column_indices`
   * (input column backing each output key) and `key_column_types`.
   */
  struct GroupbyLocalBitcode {
    NvvmSource groupby_source;
    NvvmSource filter_source;
    bool has_filter;
    SizeType state_size;
    std::vector<SizeType> key_input_column_indices;
    std::vector<DataType> key_column_types;
    std::vector<DataType> partial_column_types;
  };

  /**
   * @brief Assembled GLOBAL-phase groupby code + metadata. Same shape as the local variant but the
   * `aggregate_update` merges partials, `aggregate_extract` writes finals, and there is no filter.
   * `final_column_types` are the final output's aggregate columns (one per output aggregate).
   */
  struct GroupbyGlobalBitcode {
    NvvmSource groupby_source;
    SizeType state_size;
    std::vector<SizeType> key_input_column_indices;
    std::vector<DataType> key_column_types;
    std::vector<DataType> final_column_types;
  };

  /**
   * @brief Emits the five LOCAL groupby symbols into one fresh module (no filter; for testing).
   */
  [[nodiscard]] std::unique_ptr<llvm::Module> emit_local_groupby_module(
    std::vector<std::shared_ptr<Expression const>> const& keys,
    std::vector<AggregationNode::Aggregate> const& aggregates,
    llvm::LLVMContext& context) const;

  /**
   * @brief Assembles the LOCAL-phase groupby bitcode and metadata from a (possibly null) predicate,
   * the grouping keys, and the aggregates. A non-null predicate is lowered to a fused filter.
   */
  [[nodiscard]] GroupbyLocalBitcode emit_local_groupby(
    Expression const* predicate,
    std::vector<std::shared_ptr<Expression const>> const& keys,
    std::vector<AggregationNode::Aggregate> const& aggregates) const;

  /**
   * @brief Emits the five GLOBAL groupby symbols into one fresh module (for testing).
   */
  [[nodiscard]] std::unique_ptr<llvm::Module> emit_global_groupby_module(
    std::vector<std::shared_ptr<Expression const>> const& keys,
    std::vector<AggregationNode::Aggregate> const& aggregates,
    llvm::LLVMContext& context) const;

  /**
   * @brief Assembles the GLOBAL-phase groupby bitcode and metadata from the keys and aggregates.
   */
  [[nodiscard]] GroupbyGlobalBitcode emit_global_groupby(
    std::vector<std::shared_ptr<Expression const>> const& keys,
    std::vector<AggregationNode::Aggregate> const& aggregates) const;
};

}  // namespace dbcompiler
