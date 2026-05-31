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
#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

namespace dbcompiler::groupby {

namespace {

[[noreturn]] void throw_key_mapping_error(std::string const& operator_name, char const* reason)
{ throw LogicError{operator_name + ": " + reason}; }

}  // namespace

void validate_key_input_column_indices(std::vector<SizeType> const& key_input_column_indices,
                                       std::vector<DataType> const& key_column_types,
                                       Table const& input,
                                       std::string const& operator_name)
{
  for (SizeType key_col_idx = 0; key_col_idx < key_input_column_indices.size(); ++key_col_idx) {
    SizeType const input_col_idx = key_input_column_indices[key_col_idx];
    if (input_col_idx >= input.num_columns()) {
      throw_key_mapping_error(operator_name, "key input column index out of range");
    }

    DataType const source_type = input.column(input_col_idx)->type();
    if (source_type != key_column_types[key_col_idx]) {
      throw_key_mapping_error(operator_name,
                              "mapped key input column type must match output key column type");
    }
  }
}

std::unique_ptr<Table> make_output_table(std::vector<DataType> const& key_column_types,
                                         std::vector<DataType> const& output_agg_column_types,
                                         SizeType num_rows,
                                         rmm::cuda_stream_view stream,
                                         rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.reserve(key_column_types.size() + output_agg_column_types.size());

  auto const append_columns = [&](std::vector<DataType> const& types) {
    for (DataType const type : types) {
      auto data_buffer = std::make_unique<rmm::device_buffer>(
        static_cast<std::size_t>(num_rows) * fixed_element_size(type.type_id()), stream, mr);
      Buffer validity;
      if (type.nullable()) {
        validity =
          std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(num_rows), stream, mr);
      }
      columns.push_back(std::make_unique<Column>(
        type, num_rows, Buffer{std::move(data_buffer)}, std::move(validity)));
    }
  };

  append_columns(key_column_types);
  append_columns(output_agg_column_types);
  return std::make_unique<Table>(num_rows, std::move(columns));
}

std::unique_ptr<rmm::device_uvector<Slot>> alloc_init_hash_map(SizeType capacity,
                                                               rmm::cuda_stream_view stream,
                                                               rmm::device_async_resource_ref mr)
{
  static_assert(empty_slot.hash_value == 0xFFFFu && empty_slot.chunk_idx == 0xFFFFu &&
                  empty_slot.row_idx == 0xFFFFFFFFu,
                "groupby::empty_slot must remain all-ones for memset initialization");
  auto slots = std::make_unique<rmm::device_uvector<Slot>>(capacity, stream, mr);
  DBCOMPILER_CUDA_TRY(
    cudaMemsetAsync(slots->data(), 0xFF, capacity * sizeof(Slot), stream.value()));
  return slots;
}

std::unique_ptr<rmm::device_buffer> alloc_init_agg_states(CUfunction init_kernel,
                                                          SizeType capacity,
                                                          SizeType agg_state_size,
                                                          rmm::cuda_stream_view stream,
                                                          rmm::device_async_resource_ref mr)
{
  auto agg_states = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(capacity) * agg_state_size, stream, mr);

  // The init kernel is a grid-stride loop, so launching one block per `block_size` slots covers
  // the whole state array without needing a grid-size cap.
  constexpr SizeType block_size = 128;
  SizeType const grid_size      = divide_round_up(capacity, block_size);
  void* agg_ptr                 = agg_states->data();
  SizeType capacity_arg         = capacity;
  SizeType state_size_arg       = agg_state_size;
  void* args[]                  = {&agg_ptr, &capacity_arg, &state_size_arg};
  DBCOMPILER_CU_TRY(cuLaunchKernel(
    init_kernel, grid_size, 1, 1, block_size, 1, 1, 0, stream.value(), args, nullptr));
  return agg_states;
}

}  // namespace dbcompiler::groupby
