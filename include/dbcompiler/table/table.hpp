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

#include <dbcompiler/table/column.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {

/**
 * @brief A GPU table owning a collection of columns.
 */
class Table {
 public:
  /**
   * @brief Construct a table from a row count and a vector of columns.
   *
   * Every column must be non-null and have `num_rows() == num_rows`.
   *
   * @param[in] num_rows Number of rows in the table
   * @param[in] columns  Columns to take ownership of
   */
  Table(SizeType num_rows, std::vector<std::unique_ptr<Column>> columns);

  /**
   * @brief Returns the number of rows.
   */
  [[nodiscard]] SizeType num_rows() const { return num_rows_; }

  /**
   * @brief Returns the number of columns.
   */
  [[nodiscard]] SizeType num_columns() const { return static_cast<SizeType>(columns_.size()); }

  /**
   * @brief Returns a mutable pointer to the column at the given index.
   */
  [[nodiscard]] Column* column(SizeType column_idx) { return columns_[column_idx].get(); }

  /**
   * @brief Returns a const pointer to the column at the given index.
   */
  [[nodiscard]] Column const* column(SizeType column_idx) const
  { return columns_[column_idx].get(); }

  /**
   * @brief Copies column data pointers to a device vector.
   *
   * Returns an interleaved `rmm::device_uvector` with 4N entries for N columns: entry `4 * i` is
   * the data pointer, entry `4 * i + 1` is the varlen pointer, entry `4 * i + 2` is the dictionary
   * indices pointer (or nullptr), and entry `4 * i + 3` is the validity pointer (or nullptr).
   * Useful for passing column pointers to CUDA kernels.
   *
   * @param[in] stream CUDA stream for the async memcpy
   * @return Device vector of column data pointers
   */
  [[nodiscard]] std::unique_ptr<rmm::device_uvector<void const*>> column_device_ptrs(
    rmm::cuda_stream_view stream) const;

  /**
   * @brief Copies mutable column pointers to a device vector.
   *
   * Returns an interleaved `rmm::device_uvector` with 4N entries for N columns:
   * entry `4 * i` is the mutable data pointer, entry `4 * i + 1` is the mutable varlen
   * pointer, entry `4 * i + 2` is nullptr (output columns are never dictionary-encoded),
   * and entry `4 * i + 3` is the mutable validity pointer (or nullptr).
   *
   * @param[in] stream CUDA stream for the async memcpy
   * @return Device vector of mutable interleaved column pointers
   */
  [[nodiscard]] std::unique_ptr<rmm::device_uvector<void*>> mutable_column_device_ptrs(
    rmm::cuda_stream_view stream);

  /**
   * @brief Creates a non-owning view of this table.
   *
   * Each column in the returned table holds raw device pointers to the same data,
   * varlen, and validity buffers as the original, without taking ownership. The
   * caller must ensure this table outlives the returned view.
   *
   * @return A new table with non-owning columns
   */
  [[nodiscard]] std::unique_ptr<Table> view() const;

  /**
   * @brief Releases all columns from this table.
   *
   * After this call the table is in a moved-from state.
   *
   * @return The vector of columns
   */
  std::vector<std::unique_ptr<Column>> release() { return std::move(columns_); }

 private:
  SizeType num_rows_;
  std::vector<std::unique_ptr<Column>> columns_;
};

}  // namespace dbcompiler
