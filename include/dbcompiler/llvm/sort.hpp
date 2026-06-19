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

#include <utility>
#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief Emits a libNVVM-compatible LLVM bitcode buffer containing a `sort_less` function
 * for `sort_keys`, ready to feed into SortCodeContainer as an NvvmSource.
 *
 * Sets up the NVPTX target triple, data layout, and NVVM IR version metadata, then
 * delegates the function body to the sort comparator emitter. An LLVMContext is created and
 * destroyed internally; the caller never sees LLVM types.
 *
 * @param[in] sort_keys Expressions that produce the sort keys from a row.
 * @return LLVM bitcode bytes.
 */
[[nodiscard]] std::vector<char> emit_sort_bitcode(
  const std::vector<std::pair<Expression const&, bool>>& sort_keys);

}  // namespace dbcompiler
