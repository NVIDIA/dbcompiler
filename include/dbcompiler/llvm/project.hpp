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

#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief Emits the device row function used by an expression project for ProjectCodeContainer.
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
 * Columns named in `preload_columns` are compiled to read from the shared-memory tile at
 * `local_idx`; all other columns read global memory at `global_idx`. The returned source records
 * that set.
 *
 * @param[in] expressions Expressions to evaluate, in computed-column order.
 * @param[in] input_columns Physical input-column descriptors.
 * @param[in] preload_columns Input columns to read from the staged shared-memory tile.
 *
 * @return LLVM bitcode wrapped as an NvvmSource, with the preload set recorded.
 */
[[nodiscard]] NvvmSource emit_project_bitcode(
  std::vector<std::shared_ptr<Expression const>> const& expressions,
  std::vector<ColumnDescriptor> const& input_columns,
  std::vector<SizeType> const& preload_columns = {});

}  // namespace dbcompiler
