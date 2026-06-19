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

#include "reduce_config.hpp"

#include <dbcompiler/compression/codec_host.hpp>
#include <dbcompiler/compression/compression.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/operator/reduce.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

ReduceCodeContainer::ReduceCodeContainer(NvrtcSource init_source,
                                         NvrtcSource update_source,
                                         NvrtcSource merge_source,
                                         NvrtcSource extract_source)
  : ltoir_module_{{std::move(init_source),
                   std::move(update_source),
                   std::move(merge_source),
                   std::move(extract_source)},
                  {},
                  {KernelObject{REDUCE_UNFILTERED_KERNEL_LTOIR_PATH, "reduce_unfiltered_kernel"}}},
    init_kernel_{ltoir_module_.get_function("reduce_init_kernel")},
    accumulate_kernel_{ltoir_module_.get_function("reduce_accumulate_kernel")},
    extract_kernel_{ltoir_module_.get_function("reduce_extract_kernel")}
{
}

ReduceCodeContainer::ReduceCodeContainer(NvvmSource source)
  : ltoir_module_{{},
                  {std::move(source)},
                  {KernelObject{REDUCE_UNFILTERED_KERNEL_LTOIR_PATH, "reduce_unfiltered_kernel"}}},
    init_kernel_{ltoir_module_.get_function("reduce_init_kernel")},
    accumulate_kernel_{ltoir_module_.get_function("reduce_accumulate_kernel")},
    extract_kernel_{ltoir_module_.get_function("reduce_extract_kernel")}
{
}

ReduceCodeContainer::ReduceCodeContainer(NvrtcSource init_source,
                                         NvrtcSource update_source,
                                         NvrtcSource merge_source,
                                         NvrtcSource extract_source,
                                         NvrtcSource filter_source)
  : ltoir_module_{{std::move(init_source),
                   std::move(update_source),
                   std::move(merge_source),
                   std::move(extract_source),
                   std::move(filter_source)},
                  {},
                  {KernelObject{REDUCE_FILTERED_KERNEL_LTOIR_PATH, "reduce_filtered_kernel"}}},
    init_kernel_{ltoir_module_.get_function("reduce_init_kernel")},
    accumulate_kernel_{ltoir_module_.get_function("reduce_accumulate_kernel")},
    extract_kernel_{ltoir_module_.get_function("reduce_extract_kernel")}
{
}

ReduceCodeContainer::ReduceCodeContainer(NvvmSource agg_source, NvvmSource filter_source)
  : ltoir_module_{{},
                  {std::move(agg_source), std::move(filter_source)},
                  {KernelObject{REDUCE_FILTERED_KERNEL_LTOIR_PATH, "reduce_filtered_kernel"}}},
    init_kernel_{ltoir_module_.get_function("reduce_init_kernel")},
    accumulate_kernel_{ltoir_module_.get_function("reduce_accumulate_kernel")},
    extract_kernel_{ltoir_module_.get_function("reduce_extract_kernel")}
{
}

JitTimings const& ReduceCodeContainer::jit_timings() const { return ltoir_module_.jit_timings(); }

CUfunction ReduceCodeContainer::init_kernel() const { return init_kernel_; }
CUfunction ReduceCodeContainer::accumulate_kernel() const { return accumulate_kernel_; }
CUfunction ReduceCodeContainer::extract_kernel() const { return extract_kernel_; }

static_assert(default_preload_tile_rows % 128 == 0,
              "default_preload_tile_rows must be a multiple of 128 for 16B TMA alignment");

ReduceOperator::ReduceOperator(ReduceCodeContainer const* code,
                               SizeType agg_state_size,
                               std::vector<DataType> output_column_types,
                               rmm::cuda_stream_view stream,
                               rmm::device_async_resource_ref mr,
                               std::vector<SizeType> preload_columns,
                               SizeType preload_tile_rows,
                               SizeType block_size)
  : code_{code},
    agg_state_size_{agg_state_size},
    output_column_types_{std::move(output_column_types)},
    global_state_{static_cast<std::size_t>(agg_state_size_), stream, mr},
    preload_columns_{std::move(preload_columns)},
    preload_tile_rows_{preload_tile_rows},
    block_size_{block_size}
{
  DBCOMPILER_EXPECTS(agg_state_size_ > 0, "ReduceOperator: agg_state_size must be positive");
  // Each thread owns a private shared agg slot, so cap per-thread state to keep that region small.
  DBCOMPILER_EXPECTS(
    agg_state_size_ <= static_cast<SizeType>(reduce_internal::max_private_state_bytes),
    "ReduceOperator: agg_state_size exceeds the per-thread private-state cap "
    "(reduce_internal::max_private_state_bytes)");
  DBCOMPILER_EXPECTS(preload_tile_rows_ > 0 && preload_tile_rows_ % 128 == 0,
                     "ReduceOperator: preload_tile_rows must be a positive multiple of 128");
  // Power-of-two for the tree reduction.
  DBCOMPILER_EXPECTS(
    block_size_ >= 32 && block_size_ % 32 == 0 && (block_size_ & (block_size_ - 1)) == 0,
    "ReduceOperator: block_size must be a power of two and a multiple of 32");
  // Tile >= block so no thread idles (each block folds one tile, grid-striding over its rows).
  DBCOMPILER_EXPECTS(preload_tile_rows_ >= block_size_,
                     "ReduceOperator: preload_tile_rows must be >= block_size so each tile fills "
                     "the block");

  // Initialize the global aggregate state via the JIT-linked aggregate_init fragment.
  auto state_ptr = global_state_.data();
  void* args[]   = {&state_ptr};
  DBCOMPILER_CU_TRY(
    cuLaunchKernel(code_->init_kernel(), 1, 1, 1, 1, 1, 1, 0, stream.value(), args, nullptr));
  stream.synchronize();
}

OperatorState ReduceOperator::execute(std::unique_ptr<Table> input,
                                      std::unique_ptr<Table>& output,
                                      rmm::cuda_stream_view stream,
                                      rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(!finalized_, "ReduceOperator::execute called after finalize()");
  output = nullptr;
  if (input == nullptr || input->num_rows() == 0) { return OperatorState::finished; }

  SizeType const num_rows = input->num_rows();
  launch(std::move(input), num_rows, stream, mr);
  return OperatorState::finished;
}

void ReduceOperator::launch(std::unique_ptr<Table> input,
                            SizeType num_rows,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr)
{
  SizeType const num_cols = input->num_columns();
  DBCOMPILER_EXPECTS(
    num_cols <= static_cast<SizeType>(column_layout_max_columns),
    "ReduceOperator: preload path supports at most column_layout_max_columns input columns",
    NotImplementedError);

  // Build the per-launch descriptor passed to the kernel as a __grid_constant__ parameter so it is
  // located in the constant memory. Each launch is self-describing, so concurrent streams never
  // alias it.
  ColumnLayout cols{};

  // Validate each staged column.
  std::vector<char> staged(num_cols, 0);
  for (SizeType const col : preload_columns_) {
    DBCOMPILER_EXPECTS(col < num_cols, "ReduceOperator: preload column index out of range");
    Column const* column = input->column(col);
    DBCOMPILER_EXPECTS(column->type().type_id() != DataType::STRING,
                       "ReduceOperator: preloading variable-length columns is not yet supported",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(column->pos_list() == nullptr,
                       "ReduceOperator: preloading position-list-backed columns is not yet "
                       "supported",
                       NotImplementedError);
    DBCOMPILER_EXPECTS(!column->has_validity_mask(),
                       "ReduceOperator: preloading columns with a validity mask is not yet "
                       "supported",
                       NotImplementedError);
    std::size_t const elem_size = fixed_element_size(column->type().type_id());
    DBCOMPILER_EXPECTS(elem_size > 0 && elem_size <= 8,
                       "ReduceOperator: preloaded columns must be fixed-width and at most 8 bytes",
                       NotImplementedError);
    staged[col] = 1;
  }

  // Fill the descriptor per column.
  for (SizeType col = 0; col < num_cols; ++col) {
    Column const* column          = input->column(col);
    Compression const compression = column->data_compression();
    std::size_t const elem_size   = fixed_element_size(column->type().type_id());

    CompressionMetadata const meta =
      codec_read_column_meta(compression, column->data(), elem_size, stream);
    cols.comp_metadata[4 * col]  = meta;
    cols.buffer_ptr[4 * col + 0] = codec_packed_base(compression, column->data());
    cols.buffer_ptr[4 * col + 1] = column->varlen();
    cols.buffer_ptr[4 * col + 2] = nullptr;  // position lists unsupported on the preload path
    cols.buffer_ptr[4 * col + 3] = column->validity();
    cols.shared_offset[4 * col]  = column_layout_not_preloaded;
  }

  // Reserve a per-column shared tile slice for each staged column and record its offset. The
  // reservation is deduced from bit_width: one tile's packed bytes, padded to cp.async.bulk's 16B
  // granularity, plus 16B of buffer so that word-sized loads stay within that column’s allocated
  // shared-memory region instead of spilling into the next column’s tile buffer.
  unsigned int running_offset   = 0;
  std::size_t tile_buffer_bytes = 0;  // total bytes of the per-column tile buffers
  for (SizeType col = 0; col < num_cols; ++col) {
    if (staged[col] == 0) { continue; }
    std::size_t const packed_bits =
      static_cast<std::size_t>(preload_tile_rows_) * cols.comp_metadata[4 * col].bit_width;
    std::size_t const packed_bytes = divide_round_up(packed_bits, std::size_t{8});
    std::size_t const reservation  = ((packed_bytes + 15) & ~std::size_t{15}) + 16;
    cols.shared_offset[4 * col]    = running_offset;
    running_offset += static_cast<unsigned int>(reservation);
    tile_buffer_bytes += reservation;
  }

  // Dynamic shared memory holds only the per-thread aggregate slots and the per-column tile
  // buffers.
  std::size_t const smem_bytes =
    align_up(static_cast<std::size_t>(block_size_) * agg_state_size_, std::size_t{16}) +
    tile_buffer_bytes;

  int const smem_optin = max_shared_memory_per_block_optin();
  DBCOMPILER_EXPECTS(
    smem_bytes <= static_cast<std::size_t>(smem_optin),
    "ReduceOperator: preload tile exceeds the per-block shared-memory limit; stage fewer/narrower "
    "columns or use a smaller preload_tile_rows",
    NotImplementedError);

  // Opt in to >48KB dynamic shared memory for this kernel before launching with that much.
  DBCOMPILER_CU_TRY(cuFuncSetAttribute(code_->accumulate_kernel(),
                                       CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                       static_cast<int>(smem_bytes)));

  // Grid-stride over staging tiles (`preload_tile_rows_` rows each); cap high so small tiles still
  // feed every SM.
  SizeType const grid_size =
    std::min(divide_round_up(num_rows, preload_tile_rows_), reduce_internal::max_preload_grid_size);

  // The descriptor is passed by value; the driver copies it into the launch's constant-bank
  // parameter space, so it only needs to outlive this launch call. The per-launch scalars follow as
  // ordinary arguments.
  auto num_cols_arg   = num_cols;
  auto num_rows_arg   = num_rows;
  auto tile_rows_arg  = preload_tile_rows_;
  auto state_ptr      = global_state_.data();
  auto state_size_arg = agg_state_size_;
  void* args[] = {&cols, &num_cols_arg, &num_rows_arg, &tile_rows_arg, &state_ptr, &state_size_arg};

  DBCOMPILER_CU_TRY(cuLaunchKernel(code_->accumulate_kernel(),
                                   grid_size,
                                   1,
                                   1,
                                   static_cast<unsigned int>(block_size_),
                                   1,
                                   1,
                                   static_cast<unsigned int>(smem_bytes),
                                   stream.value(),
                                   args,
                                   nullptr));
  stream.synchronize();
}

void ReduceOperator::finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(!finalized_, "ReduceOperator::finalize already called");

  // Allocate the one-row owning output table.
  std::vector<std::unique_ptr<Column>> columns;
  columns.reserve(output_column_types_.size());
  for (auto const type : output_column_types_) {
    columns.push_back(Column::create_fixed_width_column(type, SizeType{1}, stream, mr));
  }
  auto output_table    = std::make_unique<Table>(SizeType{1}, std::move(columns));
  auto output_mut_ptrs = output_table->mutable_column_device_ptrs(stream, mr);

  void const* state_ptr = global_state_.data();
  auto cols_ptr         = output_mut_ptrs->data();
  void* args[]          = {&state_ptr, &cols_ptr};

  DBCOMPILER_CU_TRY(
    cuLaunchKernel(code_->extract_kernel(), 1, 1, 1, 1, 1, 1, 0, stream.value(), args, nullptr));
  stream.synchronize();

  finalized_ = true;
  result_    = std::move(output_table);
}

std::unique_ptr<Table> ReduceOperator::release_result()
{
  DBCOMPILER_EXPECTS(finalized_, "ReduceOperator::release_result called before finalize()");
  DBCOMPILER_EXPECTS(result_ != nullptr, "ReduceOperator::release_result already called");
  return std::move(result_);
}

}  // namespace dbcompiler
