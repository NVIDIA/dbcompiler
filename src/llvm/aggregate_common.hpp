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

#include <dbcompiler/llvm/aggregate_layout.hpp>
#include <dbcompiler/types.hpp>

#include <llvm/IR/IRBuilder.h>

namespace llvm {
class LLVMContext;
class Module;
class Type;
class Value;
}  // namespace llvm

namespace dbcompiler {

class DualIndexAccess;

/**
 * @brief Returns a pointer to the `idx`-th i64 partial slot in an aggregate state buffer.
 */
[[nodiscard]] llvm::Value* aggregate_partial_slot_ptr(llvm::IRBuilder<>& builder,
                                                      llvm::Value* state,
                                                      SizeType idx);

/**
 * @brief Atomically adds an i64 value into a state slot with device-scope monotonic ordering.
 *
 * Device scope covers every writer an aggregate state can have: threads of other blocks in the
 * same launch, and kernels launched on other streams.
 */
void aggregate_atomic_add_i64(llvm::IRBuilder<>& builder,
                              llvm::LLVMContext& context,
                              llvm::Value* slot_ptr,
                              llvm::Value* value_i64);

/**
 * @brief Atomically takes the signed minimum of an i64 state slot and a value.
 */
void aggregate_atomic_min_i64(llvm::IRBuilder<>& builder,
                              llvm::LLVMContext& context,
                              llvm::Value* slot_ptr,
                              llvm::Value* value_i64);

/**
 * @brief Atomically takes the signed maximum of an i64 state slot and a value.
 */
void aggregate_atomic_max_i64(llvm::IRBuilder<>& builder,
                              llvm::LLVMContext& context,
                              llvm::Value* slot_ptr,
                              llvm::Value* value_i64);

/**
 * @brief Checks that a SUM partial's input type is supported.
 */
void expect_supported_sum_partial(PartialAccumulator const& partial);

/**
 * @brief Emits `void aggregate_init(ptr state)` using the identity value for every partial slot.
 */
void emit_aggregate_init(llvm::Module& module, AggregateLayout const& layout);

/**
 * @brief Compiles a sum partial's per-row input expression and widens the result to i64.
 */
[[nodiscard]] llvm::Value* emit_sum_partial_value(llvm::IRBuilder<>& builder,
                                                  DualIndexAccess const& access,
                                                  PartialAccumulator const& partial,
                                                  llvm::Type* i64_ty);

/**
 * @brief Compiles a DECIMAL64 MIN/MAX partial's per-row input expression as i64.
 */
[[nodiscard]] llvm::Value* emit_extremum_partial_value(llvm::IRBuilder<>& builder,
                                                       DualIndexAccess const& access,
                                                       PartialAccumulator const& partial);

/**
 * @brief Emits the final i64 value of one output aggregate from the state's partial slots.
 */
[[nodiscard]] llvm::Value* emit_aggregate_output_value(llvm::IRBuilder<>& builder,
                                                       llvm::Value* state,
                                                       llvm::Type* i64_ty,
                                                       AggregateOutput const& output);

}  // namespace dbcompiler
