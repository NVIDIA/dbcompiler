/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/llvm/aggregate_layout.hpp>
#include <dbcompiler/types.hpp>

#include <llvm/ADT/STLFunctionalExtras.h>
#include <llvm/IR/IRBuilder.h>

namespace llvm {
class Module;
class Type;
class Value;
}  // namespace llvm

namespace dbcompiler {

class DualIndexAccess;

/** Reconstructs an i128 from its low and high i64 halves. */
inline llvm::Value* combine_i128(llvm::IRBuilder<>& builder, llvm::Value* low, llvm::Value* high)
{
  llvm::Type* wide_type = llvm::Type::getInt128Ty(builder.getContext());
  return builder.CreateOr(builder.CreateZExt(low, wide_type),
                          builder.CreateShl(builder.CreateSExt(high, wide_type), 64));
}

/**
 * @brief Returns the address of the value of `partial` in the aggregate state at `state`.
 */
[[nodiscard]] llvm::Value* aggregate_partial_ptr(llvm::IRBuilder<>& builder,
                                                 llvm::Value* state,
                                                 PartialAccumulator const& partial);

/**
 * @brief Emits IR that reads the value of `partial` stored at `address`.
 *
 * The read is not atomic, so no other thread may write the value at the same time.
 *
 * @return An `i128` for a 128-bit partial, or an `i64` otherwise.
 */
[[nodiscard]] llvm::Value* aggregate_load_partial(llvm::IRBuilder<>& builder,
                                                  PartialAccumulator const& partial,
                                                  llvm::Value* address);

/**
 * @brief Emits IR that replaces the value of `partial` stored at `address` with `value`.
 *
 * The write is not atomic, so no other thread may read or write the value at the same time.
 * `value` is an `i128` for a 128-bit partial, or an `i64` otherwise.
 */
void aggregate_store_partial(llvm::IRBuilder<>& builder,
                             PartialAccumulator const& partial,
                             llvm::Value* address,
                             llvm::Value* value);

/**
 * @brief Emits IR that folds `value` into the value of `partial` stored at `address`.
 *
 * @param[in,out] builder IR builder at the insertion point for the update.
 * @param[in]     partial Accumulator that decides the operation and the width of the value.
 * @param[in]     address Address of the stored value.
 * @param[in]     value   Value to fold in, an `i128` for a 128-bit partial or an `i64` otherwise.
 * @param[in]     atomic  `true` if multiple threads may update the value concurrently, or `false`
 *                        if it is private to the calling thread.
 *
 * @pre `address` is 16-byte aligned for a 128-bit minimum or maximum, and 8-byte aligned
 *      otherwise.
 */
void aggregate_fold_partial(llvm::IRBuilder<>& builder,
                            PartialAccumulator const& partial,
                            llvm::Value* address,
                            llvm::Value* value,
                            bool atomic);

/**
 * Adds to an i64 slot and returns its previous value for carry detection.
 * Atomic updates cover writers across blocks and streams on the device.
 */
llvm::Value* aggregate_add_i64(llvm::IRBuilder<>& builder,
                               llvm::Value* slot,
                               llvm::Value* value,
                               bool atomic);

/** Adds a signed 128-bit value to adjacent low/high slots, including unsigned carry. */
void aggregate_add_i128(llvm::IRBuilder<>& builder,
                        llvm::Value* low_slot,
                        llvm::Value* high_slot,
                        llvm::Value* low,
                        llvm::Value* high,
                        bool atomic);

/**
 * @brief Emits IR that updates a signed 64-bit MIN or MAX partial slot.
 *
 * When `atomic` is `true`, the generated IR reads `slot` with a device-scope relaxed 64-bit load
 * first and issues a device-scope monotonic atomic min or max only when `value` improves on the
 * observed value. A row that does not improve on the current extremum performs no write. When
 * `atomic` is `false`, the slot is updated with an ordinary load, select, and store.
 *
 * @param[in,out] builder IR builder at the insertion point for the update.
 * @param[in]     slot    Pointer to the 8-byte aligned `i64` partial slot to update.
 * @param[in]     value   Signed `i64` candidate value to fold into `slot`.
 * @param[in]     kind    Extremum direction, either `PartialAccumulator::Kind::min` or
 *                        `PartialAccumulator::Kind::max`.
 * @param[in]     atomic  `true` if multiple threads may update `slot` concurrently, or `false` if
 *                        `slot` is private to the calling thread.
 *
 * @pre `slot` is 8-byte aligned.
 * @pre When `atomic` is `false`, no other thread concurrently reads or writes `slot`.
 */
void aggregate_min_max_i64(llvm::IRBuilder<>& builder,
                           llvm::Value* slot,
                           llvm::Value* value,
                           PartialAccumulator::Kind kind,
                           bool atomic);

/**
 * @brief Emits IR that updates a signed 128-bit MIN or MAX partial.
 *
 * When `atomic` is `true`, the generated IR reads the current 128-bit value with a single
 * device-scope relaxed 128-bit load and retries a device-scope monotonic compare-and-swap while
 * `value` still improves on the observed extremum. A row that does not improve on the current
 * extremum performs no write. The 128-bit atomic load and compare-and-swap instructions require a
 * Hopper or newer GPU. When `atomic` is `false`, the partial is updated with a plain 16-byte
 * aligned load, select, and store.
 *
 * @param[in,out] builder  IR builder at the insertion point for the update.
 * @param[in]     extremum Pointer to the 128-bit extremum.
 * @param[in]     value    Signed `i128` candidate value to fold into `extremum`.
 * @param[in]     kind     Extremum direction, either `PartialAccumulator::Kind::min` or
 *                         `PartialAccumulator::Kind::max`.
 * @param[in]     atomic   `true` if multiple threads may update `extremum` concurrently, or `false`
 *                         if `extremum` is private to the calling thread.
 *
 * @pre `extremum` is 16-byte aligned.
 * @pre When `atomic` is `false`, no other thread concurrently reads or writes `extremum`.
 */
void aggregate_min_max_i128(llvm::IRBuilder<>& builder,
                            llvm::Value* extremum,
                            llvm::Value* value,
                            PartialAccumulator::Kind kind,
                            bool atomic);

/**
 * @brief Returns the LLVM integer constant that initializes a partial accumulator before folding.
 *
 * @param[in] builder IR builder supplying the LLVM context and integer types for the constant.
 * @param[in] partial Partial accumulator to initialize.
 *
 * @return An `i128` constant for a 128-bit partial, or an `i64` constant otherwise.
 */
[[nodiscard]] llvm::Value* aggregate_initial_value(llvm::IRBuilder<>& builder,
                                                   PartialAccumulator const& partial);

/**
 * @brief Emits IR that folds one input row into every partial accumulator in `layout`.
 *
 * Evaluates each partial's input expression against the current row in `access` and folds the
 * result into the partial's stored value. The `destination` callback maps each partial index to
 * the address of that value.
 *
 * @param[in,out] builder     IR builder at the insertion point for the row update.
 * @param[in]     access      Column accessor bound to the input row being folded.
 * @param[in]     layout      Deduplicated partial accumulator layout describing the state and
 *                            inputs.
 * @param[in]     destination Callback mapping a partial index in `layout.partials` to the address
 *                            of the value to update.
 * @param[in]     atomic      `true` to emit device-scope atomic updates for shared destinations
 *                            or `false` to emit plain updates for thread-private destinations.
 *
 * @pre For every 128-bit minimum or maximum, `destination(partial_idx)` is 16-byte aligned.
 * @pre When `atomic` is `false`, no other thread concurrently reads or writes the destinations.
 */
void emit_aggregate_update(llvm::IRBuilder<>& builder,
                           DualIndexAccess const& access,
                           AggregateLayout const& layout,
                           llvm::function_ref<llvm::Value*(SizeType)> destination,
                           bool atomic);

/**
 * @brief Emits `void aggregate_init(ptr state)`, which stores the initial value of every partial.
 */
void emit_aggregate_init(llvm::Module& module, AggregateLayout const& layout);

/**
 * @brief Emits the final value of `output`, one of `layout.outputs`, from the partials in `state`.
 */
[[nodiscard]] llvm::Value* emit_aggregate_output_value(llvm::IRBuilder<>& builder,
                                                       llvm::Value* state,
                                                       AggregateLayout const& layout,
                                                       AggregateOutput const& output);

}  // namespace dbcompiler
