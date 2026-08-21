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

#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/rle_semi_join.hpp>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <variant>
#include <vector>

namespace dbcompiler {

namespace {

std::vector<NvrtcSource> rle_probe_sources(NvrtcSource hash, NvrtcSource residual)
{
  std::vector<NvrtcSource> sources;
  sources.reserve(2);
  sources.push_back(std::move(hash));
  sources.push_back(std::move(residual));
  return sources;
}

// The probe kernel's entry point for one run-values encoding; all of them share one object.
char const* rle_probe_kernel_name(CodecKind run_values_codec)
{
  switch (run_values_codec) {
    case CodecKind::plain: return "rle_semi_join_probe_kernel";
    case CodecKind::linear: return "rle_semi_join_probe_linear_kernel";
    default:
      throw NotImplementedError{
        "RleSemiJoinBuildLeftProbeCodeContainer: no probe kernel reads this run-values encoding"};
  }
}

}  // namespace

RleSemiJoinBuildLeftProbeCodeContainer::RleSemiJoinBuildLeftProbeCodeContainer(
  NvrtcSource hash, NvrtcSource residual, CodecKind run_values_codec)
  : run_values_codec_{run_values_codec}
{
  expect_no_preload_columns("RleSemiJoinBuildLeftProbeCodeContainer", {hash, residual});
  add_link_unit(rle_probe_sources(std::move(hash), std::move(residual)),
                {},
                {KernelObject{RLE_SEMI_JOIN_PROBE_LTOIR_PATH,
                              RLE_SEMI_JOIN_PROBE_RELOC_PATH,
                              "rle_semi_join_probe_kernel",
                              {rle_probe_kernel_name(run_values_codec)}}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void RleSemiJoinBuildLeftProbeCodeContainer::resolve_kernels(LTOIRModule const& module)
{ probe_kernel_ = module.get_function(rle_probe_kernel_name(run_values_codec_)); }

CUfunction RleSemiJoinBuildLeftProbeCodeContainer::probe_kernel(CodecKind run_values_codec) const
{
  DBCOMPILER_EXPECTS(run_values_codec == run_values_codec_,
                     "RleSemiJoinBuildLeftProbeCodeContainer: no kernel linked for this encoding");
  return probe_kernel_;
}

RleSemiJoinBuildLeftProbeOperator::RleSemiJoinBuildLeftProbeOperator(
  RleSemiJoinBuildLeftProbeCodeContainer const* code, JoinBuildMultiChunkOperator const* build)
  : code_{code}, build_{build}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "RleSemiJoinBuildLeftProbeOperator: code must not be null");
  DBCOMPILER_EXPECTS(build_ != nullptr,
                     "RleSemiJoinBuildLeftProbeOperator: build must not be null");
}

void RleSemiJoinBuildLeftProbeOperator::initialize_byte_mask(rmm::cuda_stream_view stream,
                                                             rmm::device_async_resource_ref mr)
{
  std::lock_guard<std::mutex> lock(init_mutex_);
  if (initialized_) { return; }

  // One zeroed byte per build row, addressed per build chunk via a device pointer array parallel to
  // the build operator's chunk_columns_array (so the kernel marks chunk_mask_ptrs[chunk][row]).
  SizeType const total_build_rows = build_->total_build_rows();
  byte_mask_ = std::make_unique<rmm::device_uvector<uint8_t>>(total_build_rows, stream, mr);
  if (total_build_rows > 0) {
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(byte_mask_->data(), 0, total_build_rows, stream.value()));
  }

  SizeType const num_chunks = build_->num_chunks();
  chunk_offsets_.resize(num_chunks);
  std::vector<uint8_t*> host_mask_ptrs(num_chunks);
  SizeType offset = 0;
  for (SizeType chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    chunk_offsets_[chunk_idx] = offset;
    host_mask_ptrs[chunk_idx] = byte_mask_->data() + offset;
    offset += build_->build_chunk(chunk_idx)->num_rows();
  }
  chunk_mask_ptrs_ = copy_to_device(host_mask_ptrs, stream, mr);
  initialized_     = true;
}

OperatorState RleSemiJoinBuildLeftProbeOperator::execute(std::unique_ptr<Table> input,
                                                         std::unique_ptr<Table>& output,
                                                         rmm::cuda_stream_view stream,
                                                         rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr,
                     "RleSemiJoinBuildLeftProbeOperator::execute: input must not be null");
  initialize_byte_mask(stream, mr);

  SizeType const num_rows = input->num_rows();
  if (num_rows > 0) {
    // Column 0 is the RLE key blob. num_runs comes from the value stream's node metadata; it is
    // read here to size the grid (one warp per `rle_runs_per_warp` runs with no grid-stride loop,
    // so the grid must cover them all) and also reaches the kernel through the ColumnLayout below.
    Column const* const probe_column = input->column(0);
    input->column(0)->materialize(stream, mr, AccessClass::searchable);
    CodecKind const run_values_codec =
      std::get<RleSpec>(probe_column->data_spec().node()).run_values->kind();
    unsigned int const num_runs = probe_column->data_metadata().rle.num_runs;

    if (num_runs > 0) {
      ColumnLayoutResult layout = input->column_layout({}, 0, stream);
      ColumnLayout& cols        = layout.cols;

      SizeType const num_warps =
        divide_round_up(static_cast<SizeType>(num_runs), rle_runs_per_warp);
      SizeType const grid_size =
        divide_round_up(num_warps, static_cast<SizeType>(rle_probe_warps_per_block));

      hash_map::Slot const* slots_ptr   = build_->slots();
      SizeType capacity_arg             = build_->capacity();
      ColumnLayout const* build_layouts = build_->chunk_column_layouts();
      uint8_t* const* mask_ptrs         = chunk_mask_ptrs_->data();
      uint32_t const* bloom_ptr         = build_->bloom_filter();
      SizeType bloom_num_words_arg      = build_->bloom_num_words();
      void* args[]                      = {&cols,
                                           &slots_ptr,
                                           &capacity_arg,
                                           &build_layouts,
                                           &mask_ptrs,
                                           &bloom_ptr,
                                           &bloom_num_words_arg};
      DBCOMPILER_CU_TRY(cuLaunchKernel(code_->probe_kernel(run_values_codec),
                                       grid_size,
                                       1,
                                       1,
                                       rle_probe_block_size,
                                       1,
                                       1,
                                       0,
                                       stream.value(),
                                       args,
                                       nullptr));
    }
  }

  output = nullptr;
  return OperatorState::finished;
}

uint8_t const* RleSemiJoinBuildLeftProbeOperator::chunk_mask(SizeType chunk_idx) const
{
  if (!byte_mask_) { return nullptr; }
  DBCOMPILER_EXPECTS(chunk_idx < chunk_offsets_.size(),
                     "RleSemiJoinBuildLeftProbeOperator::chunk_mask index out of range");
  return byte_mask_->data() + chunk_offsets_[chunk_idx];
}

}  // namespace dbcompiler
