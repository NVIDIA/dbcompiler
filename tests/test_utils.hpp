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

#include <dbcompiler/error.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

namespace dbcompiler::test {

template <typename T>
std::unique_ptr<rmm::device_buffer> copy_host_to_device(std::vector<T> const& host_data,
                                                        rmm::cuda_stream_view stream)
{
  if (host_data.empty()) { return std::make_unique<rmm::device_buffer>(0, stream); }
  return std::make_unique<rmm::device_buffer>(
    host_data.data(), host_data.size() * sizeof(T), stream);
}

/// Builds an owning int32 Column from a host vector.
inline std::unique_ptr<Column> make_int32_column(std::vector<int32_t> const& host_data,
                                                 rmm::cuda_stream_view stream)
{
  std::unique_ptr<rmm::device_buffer> buffer = copy_host_to_device(host_data, stream);
  stream.synchronize();
  return std::make_unique<Column>(
    DataType{DataType::INT32}, static_cast<SizeType>(host_data.size()), std::move(buffer));
}

/// Builds an owning int64 Column from a host vector.
inline std::unique_ptr<Column> make_int64_column(std::vector<int64_t> const& host_data,
                                                 rmm::cuda_stream_view stream)
{
  std::unique_ptr<rmm::device_buffer> buffer = copy_host_to_device(host_data, stream);
  stream.synchronize();
  return std::make_unique<Column>(
    DataType{DataType::INT64}, static_cast<SizeType>(host_data.size()), std::move(buffer));
}

/// Builds an owning nullable int32 Column with a materialized validity mask.
inline std::unique_ptr<Column> make_int32_column_with_validity(
  std::vector<int32_t> const& host_data,
  std::vector<uint8_t> const& host_validity,
  rmm::cuda_stream_view stream)
{
  std::unique_ptr<rmm::device_buffer> data_buf     = copy_host_to_device(host_data, stream);
  std::unique_ptr<rmm::device_buffer> validity_buf = copy_host_to_device(host_validity, stream);
  stream.synchronize();
  return std::make_unique<Column>(DataType{DataType::INT32, /*nullable=*/true},
                                  static_cast<SizeType>(host_data.size()),
                                  Buffer{std::move(data_buf)},
                                  Buffer{std::move(validity_buf)});
}

/// Builds an owning int32 Column with a nullable schema but no materialized validity mask.
inline std::unique_ptr<Column> make_int32_column_nullable_no_mask(
  std::vector<int32_t> const& host_data, rmm::cuda_stream_view stream)
{
  std::unique_ptr<rmm::device_buffer> data_buf = copy_host_to_device(host_data, stream);
  stream.synchronize();
  return std::make_unique<Column>(DataType{DataType::INT32, /*nullable=*/true},
                                  static_cast<SizeType>(host_data.size()),
                                  Buffer{std::move(data_buf)});
}

/// Builds a single-column int32 input table.
inline std::unique_ptr<Table> make_int32_table(std::vector<int32_t> const& host_data,
                                               rmm::cuda_stream_view stream)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.push_back(make_int32_column(host_data, stream));
  return std::make_unique<Table>(static_cast<SizeType>(host_data.size()), std::move(columns));
}

/// Builds a single-column int32 partition of `num_rows` rows whose values run
/// `start..start + num_rows - 1`.
inline std::unique_ptr<Table> make_int32_partition(SizeType start,
                                                   SizeType num_rows,
                                                   rmm::cuda_stream_view stream)
{
  std::vector<int32_t> data(num_rows);
  std::iota(data.begin(), data.end(), static_cast<int32_t>(start));
  return make_int32_table(data, stream);
}

template <typename T>
std::vector<T> read_column(Column const* column, SizeType num_rows, rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return {}; }
  std::vector<T> host_data(num_rows);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(host_data.data(),
                                      column->data(),
                                      num_rows * sizeof(T),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
  stream.synchronize();
  return host_data;
}

inline std::vector<int32_t> read_int32_column(Column const* column,
                                              SizeType num_rows,
                                              rmm::cuda_stream_view stream)
{ return read_column<int32_t>(column, num_rows, stream); }

inline std::vector<uint8_t> read_validity(Column const* column,
                                          SizeType num_rows,
                                          rmm::cuda_stream_view stream)
{
  if (num_rows == 0 || !column->has_validity_mask()) { return {}; }
  std::vector<uint8_t> host_validity(num_rows);
  DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(
    host_validity.data(), column->validity(), num_rows, cudaMemcpyDeviceToHost, stream.value()));
  stream.synchronize();
  return host_validity;
}

class TestWithRmm : public ::testing::Test {
 protected:
  rmm::cuda_stream_view stream() const { return rmm::cuda_stream_default; }
  rmm::device_async_resource_ref mr() const { return rmm::mr::get_current_device_resource_ref(); }
};

}  // namespace dbcompiler::test
