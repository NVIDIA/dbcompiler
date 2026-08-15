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

#include <memory>
#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief Emits the device row function used by an expression project.
 *
 * The generated module defines
 * @code
 * extern "C" __device__ void project_row(
 *     ColumnLayout const* cols, void const* shared_base,
 *     SizeType local_idx, SizeType global_idx, void* const* output_columns);
 * @endcode
 * Each expression is evaluated against the same input row and stored densely in its corresponding
 * output column. STRING and nullable expression outputs are not supported.
 *
 * @param[in] expressions Expressions to evaluate, in computed-column order.
 * @param[in] input_columns Physical input-column descriptors.
 * @param[in] preload_columns Input columns whose buffers are staged in the shared memory by the
 * project kernel.
 *
 * @return LLVM bitcode bytes ready to compile through libNVVM.
 */
[[nodiscard]] std::vector<char> emit_project_bitcode(
  std::vector<std::shared_ptr<Expression const>> const& expressions,
  std::vector<ColumnDescriptor> const& input_columns,
  std::vector<SizeType> const& preload_columns = {});

}  // namespace dbcompiler
