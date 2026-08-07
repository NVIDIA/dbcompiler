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

#include "helper.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/nvrtc/row_comparator.cuh>
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/primitive/concatenate.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/device/device_merge_sort.cuh>

#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

/// Everything the device comparator needs to evaluate one sort key.
struct SortKeyDescriptor {
  void const* data;               ///< Fixed-width values, or 8-byte StringView words for STRING.
  char const* varlen;             ///< Long-string bytes; nullptr unless STRING.
  SizeType const* pos_list;       ///< Logical-to-physical row indirection; nullptr if none.
  unsigned char const* validity;  ///< One byte per physical row, 1 = valid; nullptr if maskless.
  DataType::TypeId type_id;
  bool ascending;
  bool nulls_first;
};

/// Three-way comparison of two totally ordered values.
template <typename T>
__device__ int compare_values(T lhs, T rhs)
{
  if (lhs < rhs) { return -1; }
  if (rhs < lhs) { return 1; }
  return 0;
}

/// Three-way comparison of two floating-point values with NaN totally ordered after all non-NaN
/// values. NaN never compares less-than, so plain operator< would break the strict weak ordering
/// cub::DeviceMergeSort requires.
template <typename T>
__device__ int compare_floating_values(T lhs, T rhs)
{
  bool const lhs_nan = isnan(lhs);
  bool const rhs_nan = isnan(rhs);
  if (lhs_nan || rhs_nan) { return lhs_nan == rhs_nan ? 0 : (lhs_nan ? 1 : -1); }
  return compare_values(lhs, rhs);
}

/// Three-way comparison of one key column's values at two physical rows, dispatching on the
/// column's element type at runtime.
__device__ int compare_key_values(SortKeyDescriptor const& key,
                                  SizeType lhs_row_idx,
                                  SizeType rhs_row_idx)
{
  switch (key.type_id) {
    case DataType::BOOL: {
      auto const* values = static_cast<unsigned char const*>(key.data);
      return compare_values(values[lhs_row_idx], values[rhs_row_idx]);
    }
    case DataType::INT32:
    case DataType::DATE: {
      auto const* values = static_cast<int32_t const*>(key.data);
      return compare_values(values[lhs_row_idx], values[rhs_row_idx]);
    }
    case DataType::INT64:
    case DataType::DECIMAL64: {
      auto const* values = static_cast<int64_t const*>(key.data);
      return compare_values(values[lhs_row_idx], values[rhs_row_idx]);
    }
    case DataType::FLOAT32: {
      auto const* values = static_cast<float const*>(key.data);
      return compare_floating_values(values[lhs_row_idx], values[rhs_row_idx]);
    }
    case DataType::FLOAT64: {
      auto const* values = static_cast<double const*>(key.data);
      return compare_floating_values(values[lhs_row_idx], values[rhs_row_idx]);
    }
    case DataType::STRING: {
      auto const* views = static_cast<unsigned long long const*>(key.data);
      return string_view_compare(views[lhs_row_idx], key.varlen, views[rhs_row_idx], key.varlen);
    }
  }
  __trap();
  return 0;  // Unreachable; satisfies the return type.
}

/// Less-than comparator evaluating the sort keys in order of significance. The descriptors live in
/// a device buffer rather than inside the functor since cub::DeviceMergeSort copies the comparator
/// by value through its call chain, so an embedded descriptor array would put a multi-KB
/// local-memory stack frame on every thread.
///
/// `has_nulls` selects the null-aware instantiation. execute() dispatches on whether any key
/// column carries a validity mask. Rows that tie on every key appear in unspecified order.
template <bool has_nulls>
struct RowLessComparator {
  SortKeyDescriptor const* keys;
  int num_keys;

  __device__ bool operator()(SizeType lhs_row_idx, SizeType rhs_row_idx) const
  {
    if (lhs_row_idx == rhs_row_idx) { return false; }

    for (int key_idx = 0; key_idx < num_keys; ++key_idx) {
      SortKeyDescriptor const& key = keys[key_idx];

      // Validity and data are indexed by physical row: resolve the position list first.
      SizeType const lhs_physical_idx =
        key.pos_list != nullptr ? key.pos_list[lhs_row_idx] : lhs_row_idx;
      SizeType const rhs_physical_idx =
        key.pos_list != nullptr ? key.pos_list[rhs_row_idx] : rhs_row_idx;

      if constexpr (has_nulls) {
        if (key.validity != nullptr) {
          bool const lhs_valid = key.validity[lhs_physical_idx] != 0;
          bool const rhs_valid = key.validity[rhs_physical_idx] != 0;
          if (!lhs_valid || !rhs_valid) {
            if (lhs_valid == rhs_valid) { continue; }  // Both null: tie on this key.
            // nulls_first places nulls before all non-null keys independently of `ascending`.
            return !lhs_valid == key.nulls_first;
          }
        }
      }

      int const cmp = compare_key_values(key, lhs_physical_idx, rhs_physical_idx);
      if (cmp != 0) { return key.ascending ? cmp < 0 : cmp > 0; }
    }
    return false;
  }
};

/// Device descriptor buffer and host-side metadata derived while constructing it.
struct DeviceKeyDescriptors {
  std::unique_ptr<rmm::device_uvector<SortKeyDescriptor>> descriptors;
  bool any_validity_mask;
};

/// Validates the sort keys, constructs their descriptors, and copies them to device memory.
DeviceKeyDescriptors make_device_key_descriptors(Table const& input,
                                                 std::vector<SortKey> const& keys,
                                                 rmm::cuda_stream_view stream,
                                                 rmm::device_async_resource_ref mr)
{
  std::vector<SortKeyDescriptor> host_descriptors(keys.size());
  bool any_validity_mask = false;
  for (std::size_t key_idx = 0; key_idx < keys.size(); ++key_idx) {
    SortKey const& key = keys[key_idx];
    DBCOMPILER_EXPECTS(key.column_idx < input.num_columns(),
                       "PrecompiledSortOperator: sort key column index out of range");
    Column const* column = input.column(key.column_idx);
    DBCOMPILER_EXPECTS(!column->is_data_compressed(),
                       "PrecompiledSortOperator: compressed key columns are not supported",
                       NotImplementedError);
    std::shared_ptr<PositionList> const& pos_list = column->pos_list();
    DBCOMPILER_EXPECTS(pos_list == nullptr || !pos_list->is_compressed(),
                       "PrecompiledSortOperator: compressed key position lists are not supported",
                       NotImplementedError);

    SortKeyDescriptor& descriptor = host_descriptors[key_idx];
    descriptor.data               = column->data();
    descriptor.varlen             = static_cast<char const*>(column->varlen());
    descriptor.pos_list           = pos_list != nullptr ? pos_list->indices() : nullptr;
    descriptor.validity           = static_cast<unsigned char const*>(column->validity());
    descriptor.type_id            = column->type().type_id();
    descriptor.ascending          = key.ascending;
    descriptor.nulls_first        = key.nulls_first;
    any_validity_mask |= descriptor.validity != nullptr;
  }
  return {copy_to_device(host_descriptors, stream, mr), any_validity_mask};
}

/// Sorts `row_indices` in place with cub::DeviceMergeSort, sizing and allocating the temporary
/// storage from `mr`. `device_descriptors` must point to `num_keys` descriptors in device memory.
template <bool has_nulls>
void run_merge_sort(SortKeyDescriptor const* device_descriptors,
                    int num_keys,
                    SizeType* row_indices,
                    SizeType num_rows,
                    rmm::cuda_stream_view stream,
                    rmm::device_async_resource_ref mr)
{
  RowLessComparator<has_nulls> const comparator{device_descriptors, num_keys};

  std::size_t temp_storage_bytes = 0;
  DBCOMPILER_CUDA_TRY(cub::DeviceMergeSort::SortKeys(
    nullptr, temp_storage_bytes, row_indices, num_rows, comparator, stream.value()));
  rmm::device_buffer temp_storage(temp_storage_bytes, stream, mr);
  DBCOMPILER_CUDA_TRY(cub::DeviceMergeSort::SortKeys(
    temp_storage.data(), temp_storage_bytes, row_indices, num_rows, comparator, stream.value()));
}

void validate_sort_keys(std::vector<SortKey> const& keys)
{ DBCOMPILER_EXPECTS(!keys.empty(), "Precompiled sort requires at least one sort key"); }

}  // namespace

PrecompiledSortOperator::PrecompiledSortOperator(std::vector<SortKey> keys) : keys_{std::move(keys)}
{ validate_sort_keys(keys_); }

OperatorState PrecompiledSortOperator::execute(std::unique_ptr<Table> input,
                                               std::unique_ptr<Table>& output,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  SizeType const num_rows = input->num_rows();
  rmm::device_uvector<SizeType> output_indices(num_rows, stream, mr);

  if (num_rows > 0) {
    // Passing pad_n_rows == num_rows yields the identity permutation; the sentinel is unused.
    launch_init_indices(output_indices.data(), num_rows, num_rows, num_rows, stream);

    DeviceKeyDescriptors device_key_descriptors =
      make_device_key_descriptors(*input, keys_, stream, mr);
    SortKeyDescriptor const* descriptors = device_key_descriptors.descriptors->data();
    int const num_keys                   = static_cast<int>(keys_.size());

    // The null-aware comparator instantiation is only needed when a key column carries a
    // validity mask; maskless key columns are null-free by convention, see SortKey.
    if (device_key_descriptors.any_validity_mask) {
      run_merge_sort<true>(descriptors, num_keys, output_indices.data(), num_rows, stream, mr);
    } else {
      run_merge_sort<false>(descriptors, num_keys, output_indices.data(), num_rows, stream, mr);
    }
  }

  output = compose_table_pos_list(
    std::move(input), PositionList::from_device_uvector(std::move(output_indices)), stream, mr);
  return OperatorState::finished;
}

PrecompiledGlobalSortOperator::PrecompiledGlobalSortOperator(
  std::vector<SortKey> keys,
  std::vector<SizeType> single_chunk_resolve_columns,
  std::vector<SizeType> single_chunk_gather_varlen_columns)
  : keys_{std::move(keys)}
{
  validate_sort_keys(keys_);
  if (!single_chunk_resolve_columns.empty() || !single_chunk_gather_varlen_columns.empty()) {
    single_chunk_materializer_ =
      std::make_unique<MaterializeOperator>(std::vector<PreloadSpec>{},
                                            std::move(single_chunk_resolve_columns),
                                            std::move(single_chunk_gather_varlen_columns));
  }
}

OperatorState PrecompiledGlobalSortOperator::execute(
  std::unique_ptr<Table> input,
  std::unique_ptr<Table>& output,
  [[maybe_unused]] rmm::cuda_stream_view stream,
  [[maybe_unused]] rmm::device_async_resource_ref mr)
{
  // All device work is deferred to finalize(). execute() only buffers the chunk. output is always
  // null because this is a sink operator.
  output = nullptr;

  // execute() may run concurrently on multiple worker threads, so the chunk list and the
  // finalized_ check are guarded by the mutex.
  std::lock_guard<std::mutex> lock(chunks_mutex_);
  DBCOMPILER_EXPECTS(!finalized_, "PrecompiledGlobalSortOperator::execute called after finalize()");
  if (input != nullptr) { chunks_.push_back(std::move(input)); }
  return OperatorState::finished;
}

void PrecompiledGlobalSortOperator::finalize(rmm::cuda_stream_view stream,
                                             rmm::device_async_resource_ref mr)
{
  // Take the buffered chunks under the lock.
  std::vector<std::unique_ptr<Table>> buffered;
  {
    std::lock_guard<std::mutex> lock(chunks_mutex_);
    DBCOMPILER_EXPECTS(!finalized_, "PrecompiledGlobalSortOperator::finalize already called");
    buffered = std::move(chunks_);
    chunks_.clear();
  }

  // No chunk ever arrived: leave result_ null so release_result() returns nullptr.
  if (buffered.empty()) {
    finalized_ = true;
    return;
  }

  bool const single_chunk             = buffered.size() == 1;
  std::unique_ptr<Table> concatenated = concatenate(std::move(buffered), stream, mr);
  if (single_chunk && single_chunk_materializer_ != nullptr) {
    std::unique_ptr<Table> materialized;
    single_chunk_materializer_->execute(std::move(concatenated), materialized, stream, mr);
    concatenated = std::move(materialized);
  }
  PrecompiledSortOperator sort_op(keys_);
  sort_op.execute(std::move(concatenated), result_, stream, mr);

  stream.synchronize();
  finalized_ = true;
}

std::unique_ptr<Table> PrecompiledGlobalSortOperator::release_result()
{
  DBCOMPILER_EXPECTS(finalized_,
                     "PrecompiledGlobalSortOperator::release_result called before finalize()");
  return std::move(result_);
}

}  // namespace dbcompiler
