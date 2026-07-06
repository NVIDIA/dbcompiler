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

#include <dbcompiler/llvm/column_access.hpp>
#include <dbcompiler/types.hpp>

#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief Emits the filter_predicate module for `root` and serializes it to LLVM bitcode bytes
 * ready to feed into libNVVM.
 *
 * This is the entry point for callers that lower an Expression AST and hand the resulting bitcode
 * to FilterCodeContainer as an NvvmSource. An LLVMContext is created and destroyed internally;
 * the caller never sees LLVM types.
 *
 * @param[in] root Root expression of the predicate AST.
 *
 * @return LLVM bitcode bytes.
 */
[[nodiscard]] std::vector<char> emit_filter_bitcode(Expression const& root);

/**
 * @brief Emits the dual-index filter_predicate module for `root` and serializes it to LLVM bitcode
 * bytes ready to feed into libNVVM.
 *
 * Dual-index ABI: `(cols, shared_base, local_idx, global_idx) -> i1`.
 *
 * @param[in] root Root expression of the predicate AST.
 * @param[in] access_info Per-column routing descriptors.
 *
 * @return LLVM bitcode bytes.
 */
[[nodiscard]] std::vector<char> emit_dual_index_filter_bitcode(
  Expression const& root, std::vector<ColumnAccessInfo> const& access_info);

}  // namespace dbcompiler
