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
   * @brief Emits the filter_predicate module for @p root.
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
};

}  // namespace dbcompiler
