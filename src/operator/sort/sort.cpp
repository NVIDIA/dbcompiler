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

#include "../preload_columns.hpp"
#include "helper.hpp"
#include "sort_config.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/sort.hpp>
#include <dbcompiler/primitive/concatenate.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <mutex>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

SizeType next_power_of_2(SizeType x)
{
  if (x <= 1) { return 1; }
  x--;
  x |= x >> 1;
  x |= x >> 2;
  x |= x >> 4;
  x |= x >> 8;
  x |= x >> 16;
  return x + 1;
}

/// Counts the number of bitonic swap phases (the ones that ping-pong between the two
/// buffers). The parity of this count tells us which buffer holds the final sorted result.
int n_phases(SizeType pad_n_rows)
{
  int count = 0;
  for (SizeType t = 1; t < pad_n_rows; t <<= 1) {
    for (SizeType w = t; w >= sort_internal::warp_size; w >>= 1) {
      ++count;
    }
  }
  return count;
}

}  // namespace

SortCodeContainer::SortCodeContainer(NvrtcSource source)
{
  expect_no_preload_columns("SortCodeContainer", {source});
  add_link_unit({std::move(source)},
                {},
                {KernelObject{SORT_KERNEL_LTOIR_PATH, SORT_KERNEL_RELOC_PATH, "sort_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

SortCodeContainer::SortCodeContainer(NvvmSource source)
{
  expect_no_preload_columns("SortCodeContainer", {source});
  add_link_unit({},
                {std::move(source)},
                {KernelObject{SORT_KERNEL_LTOIR_PATH, SORT_KERNEL_RELOC_PATH, "sort_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void SortCodeContainer::resolve_kernels(LTOIRModule const& module)
{
  sort_kernel_ = module.get_function("sort_kernel");
  // Allow maximal cluster size, to reduce number of grid.sync()'s in bitonic sort.
  DBCOMPILER_CU_TRY(
    cuFuncSetAttribute(sort_kernel_, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1));
}

CUfunction SortCodeContainer::sort_kernel() const { return sort_kernel_; }

SortOperator::SortOperator(SortCodeContainer const* code) : code_{code} {}

OperatorState SortOperator::execute(std::unique_ptr<Table> input,
                                    std::unique_ptr<Table>& output,
                                    rmm::cuda_stream_view stream,
                                    rmm::device_async_resource_ref mr)
{
  SizeType const num_rows = input->num_rows();
  ColumnLayout cols = input->column_layout(/*preload_columns=*/{}, /*tile_rows=*/0, stream).cols;
  rmm::device_uvector<SizeType> output_indices(num_rows, stream, mr);

  if (num_rows > 0) {
    // Bitonic sort requires power-of-two length and at least one full tile. We pad the index
    // buffer up.
    SizeType const pad_n_rows =
      std::max<SizeType>(sort_internal::block_size, next_power_of_2(num_rows));

    rmm::device_uvector<SizeType> buf_in(pad_n_rows, stream, mr);
    rmm::device_uvector<SizeType> buf_out(pad_n_rows, stream, mr);

    launch_init_indices(buf_in.data(), num_rows, pad_n_rows, num_rows, stream);

    // Start with one warp-friendly tile per CTA, then scale chunk_size up (and n_ctas down)
    // until n_ctas fits on the device. Both must remain powers of two.
    int sm_count = 0;
    {
      int device_id = 0;
      DBCOMPILER_CUDA_TRY(cudaGetDevice(&device_id));
      DBCOMPILER_CUDA_TRY(
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id));
    }
    int chunk_size = std::min<int>(sort_internal::block_size, static_cast<int>(pad_n_rows));
    int n_ctas     = static_cast<int>(pad_n_rows) / chunk_size;
    if (n_ctas > sm_count) {
      int const factor = static_cast<int>(next_power_of_2((n_ctas + sm_count - 1) / sm_count));
      chunk_size *= factor;
      n_ctas /= factor;
    }

    // Bitonic needs a grid-cooperative launch with thread block clusters (sm_90+).
    CUlaunchAttribute attrs[2]  = {};
    attrs[0].id                 = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attrs[0].value.clusterDim.x = n_ctas;
    attrs[0].value.clusterDim.y = 1;
    attrs[0].value.clusterDim.z = 1;
    attrs[1].id                 = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
    attrs[1].value.cooperative  = 1;

    CUlaunchConfig launch_config = {};
    launch_config.gridDimX       = n_ctas;
    launch_config.gridDimY       = 1;
    launch_config.gridDimZ       = 1;
    launch_config.blockDimX      = sort_internal::block_size;
    launch_config.blockDimY      = 1;
    launch_config.blockDimZ      = 1;
    launch_config.sharedMemBytes = 0;
    launch_config.hStream        = stream.value();
    launch_config.attrs          = attrs;
    launch_config.numAttrs       = 2;

    // Probe cluster size: cuOccupancyMaxActiveClusters returns 0 when the requested cluster
    // can't co-reside on the device. Halve and retry until at least one cluster fits. Cluster
    // dim divides n_ctas (both powers of two), so halving preserves the grid-divisibility
    // requirement.
    while (attrs[0].value.clusterDim.x > 0) {
      int num_clusters = 0;
      DBCOMPILER_CU_TRY(
        cuOccupancyMaxActiveClusters(&num_clusters, code_->sort_kernel(), &launch_config));
      if (num_clusters > 0) { break; }
      attrs[0].value.clusterDim.x /= 2;
    }

    auto n_arg          = num_rows;
    auto pad_n_arg      = pad_n_rows;
    auto in_ptr         = buf_in.data();
    auto out_ptr        = buf_out.data();
    auto chunk_arg      = chunk_size;
    auto cluster_arg    = static_cast<int>(attrs[0].value.clusterDim.x);
    void* kernel_args[] = {&cols, &n_arg, &pad_n_arg, &in_ptr, &out_ptr, &chunk_arg, &cluster_arg};
    DBCOMPILER_CU_TRY(cuLaunchKernelEx(&launch_config, code_->sort_kernel(), kernel_args, nullptr));

    // The kernel ping-pongs between buf_in and buf_out, swapping after each w >= warp_size
    // phase; n_phases() counts those swaps so we know which buffer holds the final result.
    SizeType const* result_buffer =
      (n_phases(pad_n_rows) % 2 == 1) ? buf_out.data() : buf_in.data();

    // The padded indices past num_rows are not needed downstream
    DBCOMPILER_CUDA_TRY(cudaMemcpyAsync(output_indices.data(),
                                        result_buffer,
                                        num_rows * sizeof(SizeType),
                                        cudaMemcpyDeviceToDevice,
                                        stream.value()));
  }

  output = compose_table_pos_list(
    std::move(input), PositionList::from_device_uvector(std::move(output_indices)), stream, mr);
  return OperatorState::finished;
}

GlobalSortOperator::GlobalSortOperator(SortCodeContainer const* code,
                                       std::vector<SizeType> single_chunk_resolve_columns,
                                       std::vector<SizeType> single_chunk_gather_varlen_columns)
  : code_{code}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "GlobalSortOperator: code must not be null");
  if (!single_chunk_resolve_columns.empty() || !single_chunk_gather_varlen_columns.empty()) {
    single_chunk_materializer_ =
      std::make_unique<MaterializeOperator>(std::vector<PreloadSpec>{},
                                            std::move(single_chunk_resolve_columns),
                                            std::move(single_chunk_gather_varlen_columns));
  }
}

OperatorState GlobalSortOperator::execute(std::unique_ptr<Table> input,
                                          std::unique_ptr<Table>& output,
                                          [[maybe_unused]] rmm::cuda_stream_view stream,
                                          [[maybe_unused]] rmm::device_async_resource_ref mr)
{
  // GlobalSort defers all device work to finalize(); execute() only buffers the chunk. output is
  // always null because it is a sink operator.
  output = nullptr;

  // execute() may run concurrently on multiple worker threads, so the chunk list and the
  // finalized_ check are guarded by the mutex.
  std::lock_guard<std::mutex> lock(chunks_mutex_);
  DBCOMPILER_EXPECTS(!finalized_, "GlobalSortOperator::execute called after finalize()");
  if (input != nullptr) { chunks_.push_back(std::move(input)); }
  return OperatorState::finished;
}

void GlobalSortOperator::finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  // Take the buffered chunks under the lock. Null chunks were never buffered; empty (0-row) chunks
  // are kept so concatenate() preserves the output schema when every chunk is empty.
  std::vector<std::unique_ptr<Table>> buffered;
  {
    std::lock_guard<std::mutex> lock(chunks_mutex_);
    DBCOMPILER_EXPECTS(!finalized_, "GlobalSortOperator::finalize already called");
    buffered = std::move(chunks_);
    chunks_.clear();
  }

  // No chunk ever arrived: leave result_ null so release_result() returns nullptr.
  if (buffered.empty()) {
    finalized_ = true;
    return;
  }

  // Concatenate every buffered chunk into one contiguous table, then sort it by constructing a
  // SortOperator over the shared code container.
  bool const single_chunk             = buffered.size() == 1;
  std::unique_ptr<Table> concatenated = concatenate(std::move(buffered), stream, mr);
  if (single_chunk && single_chunk_materializer_ != nullptr) {
    std::unique_ptr<Table> materialized;
    single_chunk_materializer_->execute(std::move(concatenated), materialized, stream, mr);
    concatenated = std::move(materialized);
  }
  SortOperator sort_op(code_);
  sort_op.execute(std::move(concatenated), result_, stream, mr);

  stream.synchronize();
  finalized_ = true;
}

std::unique_ptr<Table> GlobalSortOperator::release_result()
{
  DBCOMPILER_EXPECTS(finalized_, "GlobalSortOperator::release_result called before finalize()");
  return std::move(result_);
}

}  // namespace dbcompiler
