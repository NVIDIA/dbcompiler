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

#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>

namespace dbcompiler {

class Table;

/**
 * @brief Composes a position list by gathering through an existing position list.
 *
 * Produces a new position list where `output[i] = existing[map[i]]`.
 *
 * @param[in] existing Previous position list (must not be nullptr)
 * @param[in] map      New index map (e.g. from a filter or join)
 * @param[in] stream   CUDA stream for the gather kernel
 * @param[in] mr       Device memory resource used to allocate the result
 *
 * @return Composed position list
 */
std::shared_ptr<rmm::device_uvector<SizeType>> compose_pos_list(
  rmm::device_uvector<SizeType> const* existing,
  rmm::device_uvector<SizeType> const* map,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref());

/**
 * @brief Composes the position list for all columns in a table using a new index map.
 *
 * The input table is consumed. For each column, if a position list already exists, it is composed
 * with `new_indices` via `compose_pos_list`; otherwise `new_indices` is attached directly.
 *
 * Columns that share the same position-list buffer are composed only once.
 *
 * Owning columns transfer their storage to the output. Non-owning columns produce non-owning
 * output columns referencing the same device memory.
 *
 * @param[in] input        Input table to consume
 * @param[in] new_indices  New index map to attach/compose with each column's position list
 * @param[in] stream       CUDA stream for gather kernels
 * @param[in] mr           Device memory resource used for newly composed position-list buffers
 *
 * @return A new table with composed position lists and row count equal to `new_indices->size()`
 */
std::unique_ptr<Table> compose_table_pos_list(
  std::unique_ptr<Table> input,
  std::shared_ptr<rmm::device_uvector<SizeType>> const& new_indices,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref());

}  // namespace dbcompiler
