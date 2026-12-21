/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "helper.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace dbcompiler::groupby {

namespace {

[[noreturn]] void throw_key_mapping_error(std::string const& operator_name,
                                          std::string const& reason)
{ throw LogicError{operator_name + ": " + reason}; }

}  // namespace

void validate_key_mapping(std::vector<SizeType> const& key_input_column_indices,
                          std::vector<DataType> const& key_column_types,
                          std::string const& operator_name)
{
  if (key_input_column_indices.size() != key_column_types.size()) {
    throw_key_mapping_error(operator_name,
                            "key_input_column_indices size must match key column count");
  }
  for (auto key = key_input_column_indices.begin(); key != key_input_column_indices.end(); ++key) {
    if (*key == no_key_input_column) { continue; }
    if (std::find(key_input_column_indices.begin(), key, *key) != key) {
      throw_key_mapping_error(operator_name,
                              "duplicate group-by key column index " + std::to_string(*key));
    }
  }
}

void validate_state_alignment(SizeType agg_state_size,
                              SizeType agg_state_alignment,
                              std::string const& operator_name)
{
  if (agg_state_alignment != 8 && agg_state_alignment != 16) {
    throw LogicError{operator_name + ": agg_state_alignment must be 8 or 16"};
  }
  if (agg_state_alignment == 16 && agg_state_size % 16 != 0) {
    throw LogicError{operator_name +
                     ": a 16-byte aligned aggregate state needs a size that is a multiple of 16"};
  }
}

void validate_key_input_column_indices(std::vector<SizeType> const& key_input_column_indices,
                                       std::vector<DataType> const& key_column_types,
                                       Table const& input,
                                       std::string const& operator_name)
{
  for (SizeType key_col_idx = 0; key_col_idx < key_input_column_indices.size(); ++key_col_idx) {
    SizeType const input_col_idx = key_input_column_indices[key_col_idx];
    if (input_col_idx == no_key_input_column) {
      if (key_column_types[key_col_idx].type_id() == DataType::STRING) {
        throw_key_mapping_error(operator_name, "a STRING key must have a backing input column");
      }
      continue;
    }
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
                                         cuda::stream_ref stream,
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

std::unique_ptr<rmm::device_buffer> alloc_init_agg_states(CUfunction init_kernel,
                                                          SizeType capacity,
                                                          SizeType agg_state_size,
                                                          SizeType agg_state_alignment,
                                                          cuda::stream_ref stream,
                                                          rmm::device_async_resource_ref mr)
{
  if (agg_state_size == 0) { return std::make_unique<rmm::device_buffer>(); }
  DBCOMPILER_EXPECTS(init_kernel != nullptr, "Nonempty aggregate states require an init kernel");
  // Device allocations are aligned to at least 16 bytes, so the stride alone keeps every state on
  // its alignment.
  auto agg_states = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(capacity) * agg_state_size, stream, mr);

  // The init kernel is a grid-stride loop, so launching one block per `block_size` slots covers
  // the whole state array without needing a grid-size cap.
  constexpr SizeType block_size = 128;
  SizeType const grid_size      = divide_round_up(capacity, block_size);
  void* agg_ptr                 = agg_states->data();
  SizeType capacity_arg         = capacity;
  SizeType state_size_arg       = agg_state_size;
  SizeType state_alignment_arg  = agg_state_alignment;
  void* args[]                  = {&agg_ptr, &capacity_arg, &state_size_arg, &state_alignment_arg};
  DBCOMPILER_CU_TRY(
    cuLaunchKernel(init_kernel, grid_size, 1, 1, block_size, 1, 1, 0, stream.get(), args, nullptr));
  return agg_states;
}

}  // namespace dbcompiler::groupby
