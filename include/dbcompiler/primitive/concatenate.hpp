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

#include <dbcompiler/table/table.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {

/**
 * @brief Concatenates multiple tables into a single contiguous table, in input order.
 *
 * All input tables must have the same number of columns, and each column must have an
 * identical DataType across tables (type_id, nullability, and decimal scale). When more than
 * one table is concatenated, columns carrying a position list are gathered through it into
 * the contiguous result. A single input table is returned unchanged and may keep its position
 * list; being position-list-free is an implementation detail of the multi-input path, not a
 * guarantee. A column's output validity mask is materialized iff at least one input chunk has
 * a materialized mask.
 *
 * @throw LogicError if column counts or column types do not match across tables.
 * @throw NotImplementedError if a fixed-width element size is unsupported by the gather path.
 *
 * @param[in] tables Tables to concatenate (consumed by the call).
 * @param[in] stream CUDA stream for async kernels and copies.
 * @param[in] mr     Device memory resource used for all output allocations.
 *
 * @return A table containing all rows from the inputs in order.
 */
std::unique_ptr<Table> concatenate(std::vector<std::unique_ptr<Table>> tables,
                                   rmm::cuda_stream_view stream,
                                   rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
