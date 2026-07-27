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

#include "filter_config.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/filter.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace dbcompiler {

FilterCodeContainer::FilterCodeContainer(NvrtcSource source)
{
  add_link_unit({std::move(source)},
                {},
                {KernelObject{FILTER_KERNEL_LTOIR_PATH, FILTER_KERNEL_RELOC_PATH, "filter_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

FilterCodeContainer::FilterCodeContainer(NvvmSource source)
{
  add_link_unit({},
                {std::move(source)},
                {KernelObject{FILTER_KERNEL_LTOIR_PATH, FILTER_KERNEL_RELOC_PATH, "filter_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void FilterCodeContainer::resolve_kernels(LTOIRModule const& module)
{
  filter_kernel_ = module.get_function("filter_kernel");
  // Opt the kernel into its max dynamic shared memory once, at compilation, so execute() never
  // mutates the (shared) function attribute (a data race across concurrent operators).
  max_dynamic_smem_bytes_ = static_cast<SizeType>(set_max_dynamic_shared_memory(filter_kernel_));
}

CUfunction FilterCodeContainer::filter_kernel() const { return filter_kernel_; }

SizeType FilterCodeContainer::max_dynamic_smem_bytes() const { return max_dynamic_smem_bytes_; }

FilterOperator::FilterOperator(FilterCodeContainer const* code,
                               std::vector<SizeType> preload_columns,
                               SizeType tile_rows)
  : code_{code}, preload_columns_{std::move(preload_columns)}, tile_rows_{tile_rows}
{
  // TMA bulk copies need 16B-aligned source offsets and 16B-sized transfers. Requiring
  // tile_rows to be a multiple of 128 makes each bitpacked tile start at a 16B boundary.
  DBCOMPILER_EXPECTS(tile_rows_ > 0 && tile_rows_ % 128 == 0,
                     "FilterOperator: tile_rows must be a positive multiple of 128");
  // Tile >= block so no thread idles (each block filters one tile, grid-striding over its rows).
  DBCOMPILER_EXPECTS(tile_rows_ >= static_cast<SizeType>(filter_internal::block_size),
                     "FilterOperator: tile_rows must be >= the kernel block size so each tile "
                     "fills the block");
}

OperatorState FilterOperator::execute(std::unique_ptr<Table> input,
                                      std::unique_ptr<Table>& output,
                                      rmm::cuda_stream_view stream,
                                      rmm::device_async_resource_ref mr)
{
  SizeType const num_rows   = input->num_rows();
  SizeType const num_cols   = input->num_columns();
  ColumnLayoutResult layout = input->column_layout(preload_columns_, tile_rows_, stream);

  // Allocate output indices (worst case = num_rows) and counter.
  rmm::device_uvector<SizeType> output_indices(num_rows, stream, mr);
  rmm::device_scalar<SizeType> device_output_count(0, stream, mr);

  // Launch kernel.
  if (num_rows > 0) {
    // Dynamic shared memory holds only the preloaded tile slices. `max_dynamic_smem_bytes` already
    // accounts for the kernel's static output staging buffer.
    std::size_t const dynamic_smem_bytes = layout.tile_buffer_bytes;
    DBCOMPILER_EXPECTS(
      dynamic_smem_bytes <= static_cast<std::size_t>(code_->max_dynamic_smem_bytes()),
      "FilterOperator: preload tile exceeds the per-block shared-memory limit; stage "
      "fewer/narrower columns or use a smaller tile_rows");

    // One block per tile (`tile_rows_` rows each) up to the cap.
    SizeType const grid_size = std::min(divide_round_up(num_rows, tile_rows_),
                                        static_cast<SizeType>(filter_internal::max_grid_size));

    auto num_cols_arg  = num_cols;
    auto num_rows_arg  = num_rows;
    auto tile_rows_arg = tile_rows_;
    auto indices_ptr   = output_indices.data();
    auto count_ptr     = device_output_count.data();
    void* args[]       = {
      &layout.cols, &num_cols_arg, &num_rows_arg, &tile_rows_arg, &indices_ptr, &count_ptr};

    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->filter_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     filter_internal::block_size,
                                     1,
                                     1,
                                     static_cast<unsigned int>(dynamic_smem_bytes),
                                     stream.value(),
                                     args,
                                     nullptr));
  }

  // Read back the output count (synchronizes on stream).
  SizeType const output_count = device_output_count.value(stream);

  // Resize indices to actual count.
  output_indices.resize(output_count, stream);

  // Build output table by composing each column's position list with the selected row indices.
  output = compose_table_pos_list(
    std::move(input), PositionList::from_device_uvector(std::move(output_indices)), stream, mr);
  return OperatorState::finished;
}

}  // namespace dbcompiler
