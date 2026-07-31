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
class LLVMContext;
class Value;
}  // namespace llvm

namespace dbcompiler {

/**
 * @brief Emits an i64 mask covering a short string's meaningful StringView bits.
 *
 * The mask covers the 2-byte length field plus `length_i64` inline character bytes. At length 6
 * all 64 bits are significant, so the shift is guarded.
 *
 * @param[in,out] builder IR builder positioned at the insertion point for the mask.
 * @param[in] context LLVM context for i64 constants.
 * @param[in] length_i64 Runtime short-string length.
 *
 * @return i64 mask value.
 */
[[nodiscard]] llvm::Value* emit_short_string_mask(llvm::IRBuilder<>& builder,
                                                  llvm::LLVMContext& context,
                                                  llvm::Value* length_i64);

}  // namespace dbcompiler
