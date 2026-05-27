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
};

}  // namespace dbcompiler
