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

#include <llvm/IR/IRBuilder.h>

namespace llvm {
class Function;
class LLVMContext;
class Module;
class Value;
}  // namespace llvm

namespace dbcompiler {

/**
 * @brief Emits xxHash32 for a fixed-width 32-bit or 64-bit value with a 32-bit seed.
 *
 * The value's LLVM type selects the 32-bit or 64-bit path. 64-bit values are processed as two
 * 32-bit halves, low then high.
 *
 * @param[in,out] builder IR builder positioned at the insertion point for the hash.
 * @param[in] context LLVM context for i32 constants.
 * @param[in] value Fixed-width value to hash.
 * @param[in] seed 32-bit seed.
 *
 * @return xxHash32 value.
 */
[[nodiscard]] llvm::Value* emit_xxhash32_value(llvm::IRBuilder<>& builder,
                                               llvm::LLVMContext& context,
                                               llvm::Value* value,
                                               llvm::Value* seed);

/**
 * @brief Defines or returns the internal string-key hash helper.
 *
 * The helper has signature
 * `uint32_t dbc_string_key_hash(i64 string_word, ptr varlen_slot_ptr, i32 seed)`. The caller
 * resolves the StringView word and varlen slot address through the column access plan before
 * calling the helper. Short strings hash their masked word as a u64 without loading the varlen
 * slot; long strings load it and fold ceil(len / 4) zero-padded 32-bit words through the xxHash32
 * small-input round, then mix in the length and avalanche. Mixing in the length is important as it
 * distinguishes strings whose zero-padded words could otherwise match.
 *
 * @param[in,out] module Module that owns the helper function.
 *
 * @return Existing or newly emitted helper function.
 */
[[nodiscard]] llvm::Function* emit_string_key_hash_helper(llvm::Module& module);

}  // namespace dbcompiler
