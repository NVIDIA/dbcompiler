/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/plan/column_descriptor.hpp>

#include <vector>

namespace dbcompiler {

class Expression;

/**
 * @brief Emits the filter_predicate module for `root` used for FilterCodeContainer.
 *
 * Dual-index ABI: `(cols, shared_base, local_idx, global_idx) -> i32`, returning zero or one.
 *
 * Columns named in `preload_columns` are compiled to read from the shared-memory tile at
 * `local_idx`; all other columns read global memory at `global_idx`. The returned source records
 * that set.
 *
 * @param[in] root Root expression of the predicate AST.
 * @param[in] input_columns Input-column descriptors.
 * @param[in] preload_columns Input columns to read from the staged shared-memory tile.
 *
 * @return LLVM bitcode wrapped as an NvvmSource, with the preload set recorded.
 */
[[nodiscard]] NvvmSource emit_filter_bitcode(Expression const& root,
                                             std::vector<ColumnDescriptor> const& input_columns,
                                             std::vector<SizeType> const& preload_columns = {});

}  // namespace dbcompiler
