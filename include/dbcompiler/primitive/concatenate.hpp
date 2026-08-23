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
 * All input tables must have the same number of columns, and each column must have an identical
 * DataType across tables (type_id, nullability, and decimal scale).
 *
 * The result is always in canonical dense form so code generation can rely on its shape:
 *   - No column carries a position list; input position lists are resolved by gathering.
 *   - Every value stream is plain (uncompressed).
 *   - Every buffer is owned by the result, including a STRING column's varlen bytes, so the result
 *     outlives its inputs.
 *   - A column's validity mask is materialized iff at least one input chunk has a materialized
 *     mask; chunks without a mask contribute all-valid entries. A nullable column can therefore
 *     still come back mask-less, which readers treat as all-valid.
 *
 * The rebuild is per column: an input's column already in canonical form moves into the result
 * with its buffers untouched, and only columns that violate the contract are gathered or copied
 * into fresh owning buffers. Multiple chunks always rebuild every column.
 *
 * Does not support compressed inputs. Callers must decode such columns first. Zero-row chunks are
 * exempt from that check because they contribute no reads, so schema-preserving empty chunks pass
 * through it; a lone zero-row compressed chunk normalizes to an empty plain column.
 *
 * @throw LogicError if column counts or column types do not match across tables.
 * @throw NotImplementedError if a non-empty chunk has a compressed data buffer or a compressed
 * position list, or if a fixed-width element size is unsupported by the gather path.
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
