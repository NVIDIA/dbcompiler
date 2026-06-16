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
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda.h>

#include <algorithm>
#include <utility>
#include <vector>

namespace dbcompiler {

FilterCodeContainer::FilterCodeContainer(NvrtcSource source)
  : ltoir_module_{
      {std::move(source)}, {}, {KernelObject{FILTER_KERNEL_LTOIR_PATH, "filter_kernel"}}},
    filter_kernel_{ltoir_module_.get_function("filter_kernel")}
{
}

FilterCodeContainer::FilterCodeContainer(NvvmSource source)
  : ltoir_module_{
      {}, {std::move(source)}, {KernelObject{FILTER_KERNEL_LTOIR_PATH, "filter_kernel"}}},
    filter_kernel_{ltoir_module_.get_function("filter_kernel")}
{
}

JitTimings const& FilterCodeContainer::jit_timings() const { return ltoir_module_.jit_timings(); }

CUfunction FilterCodeContainer::filter_kernel() const { return filter_kernel_; }

FilterOperator::FilterOperator(FilterCodeContainer const* code) : code_{code} {}

OperatorState FilterOperator::execute(std::unique_ptr<Table> input,
                                      std::unique_ptr<Table>& output,
                                      rmm::cuda_stream_view stream,
                                      rmm::device_async_resource_ref mr)
{
  SizeType const num_rows       = input->num_rows();
  auto const device_column_ptrs = input->column_device_ptrs(stream, mr);

  // Allocate output indices (worst case = num_rows) and counter.
  rmm::device_uvector<SizeType> output_indices(num_rows, stream, mr);
  rmm::device_scalar<SizeType> device_output_count(0, stream, mr);

  // Launch kernel.
  if (num_rows > 0) {
    constexpr SizeType max_grid_size = 10000;
    auto const grid_size =
      std::min(divide_round_up(num_rows, filter_internal::block_size), max_grid_size);

    auto columns_ptr  = device_column_ptrs->data();
    auto num_rows_arg = num_rows;
    auto indices_ptr  = output_indices.data();
    auto count_ptr    = device_output_count.data();
    void* args[]      = {&columns_ptr, &num_rows_arg, &indices_ptr, &count_ptr};

    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->filter_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     filter_internal::block_size,
                                     1,
                                     1,
                                     0,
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
