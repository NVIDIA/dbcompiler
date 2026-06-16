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

#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>

namespace dbcompiler {

class Table;

/**
 * @brief Class representing a position list.
 *
 * The indices are held in a `Buffer`, so they may be owning or non-owning. The element type is
 * always `SizeType`.
 *
 * Position lists are shared across columns through `std::shared_ptr<PositionList>`. The inner
 * `Buffer` decides ownership of the bytes. For a non-owning position list the caller must ensure
 * the pointed-to memory outlives every column that references it.
 */
class PositionList {
 public:
  /**
   * @brief Creates a position list from an owning device vector, taking over its storage.
   *
   * @param[in] indices Index vector to consume.
   *
   * @return A shared owning position list over `indices`' storage.
   */
  [[nodiscard]] static std::shared_ptr<PositionList> from_device_uvector(
    rmm::device_uvector<SizeType> indices);

  /**
   * @brief Creates a non-owning position list over externally owned indices.
   *
   * The caller must ensure the pointed-to memory outlives every column that references the
   * returned position list.
   *
   * @param[in] data  Device pointer to the indices.
   * @param[in] count Number of indices.
   *
   * @return A shared non-owning position list.
   */
  [[nodiscard]] static std::shared_ptr<PositionList> borrow(SizeType const* data, SizeType count);

  /**
   * @brief Returns a device pointer to the indices.
   */
  [[nodiscard]] SizeType const* data() const { return static_cast<SizeType const*>(data_.data()); }

  /**
   * @brief Returns the number of indices.
   */
  [[nodiscard]] SizeType size() const { return count_; }

  /**
   * @brief Returns whether this position list owns its index bytes.
   */
  [[nodiscard]] bool owns() const { return data_.owns(); }

 private:
  /**
   * @brief Construct from index bytes and their element count.
   *
   * @param[in] data  Index bytes (owning or non-owning). Its size must be at least
   *                  `count * sizeof(SizeType)`.
   * @param[in] count Number of indices.
   */
  PositionList(Buffer data, SizeType count);

  Buffer data_;
  SizeType count_ = 0;
};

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
std::shared_ptr<PositionList> compose_pos_list(
  PositionList const* existing,
  PositionList const* map,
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
  std::shared_ptr<PositionList> const& new_indices,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref());

}  // namespace dbcompiler
