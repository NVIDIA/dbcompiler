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

#include <dbcompiler/plan/column_descriptor.hpp>

#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief Emits the dual-index filter_predicate module for `root` and serializes it to LLVM bitcode
 * bytes ready to feed into libNVVM.
 *
 * Dual-index ABI: `(cols, shared_base, local_idx, global_idx) -> i32`, returning zero or one.
 *
 * This is the entry point for callers that lower an Expression AST and hand the resulting bitcode
 * to FilterCodeContainer (or the fused reduce/groupby containers) as an NvvmSource.
 *
 * @param[in] root Root expression of the predicate AST.
 * @param[in] input_columns Input-column descriptors.
 * @param[in] preload_columns Input columns whose buffers are staged in shared memory by the filter
 * kernel.
 *
 * @return LLVM bitcode bytes.
 */
[[nodiscard]] std::vector<char> emit_filter_bitcode(
  Expression const& root,
  std::vector<ColumnDescriptor> const& input_columns,
  std::vector<SizeType> const& preload_columns = {});

}  // namespace dbcompiler
