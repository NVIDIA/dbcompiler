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

#include <dbcompiler/codegen/slot_map.hpp>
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
    case CodecKind::for_bitpack: return "rle_semi_join_probe_for_bitpack_kernel";
    case CodecKind::linear: return "rle_semi_join_probe_linear_kernel";
    default:
      throw NotImplementedError{
        "RleSemiJoinBuildLeftProbeCodeContainer: no probe kernel reads this run-values encoding"};
  }
}

// Checks that the probe key is the searchable whole-column RLE the linked kernel was compiled
// against, and returns its run-values encoding. The kernel reads the run values and boundaries as
// they lie and searches nothing, so a shape that does not match cannot be repaired here: the shape
// is decided when the kernel is chosen, and lowering is what has to deliver it.
CodecKind validate_probe_key(Column const& probe_column)
{
  DBCOMPILER_EXPECTS(
    probe_column.data_spec().kind() == CodecKind::rle,
    "RleSemiJoinBuildLeftProbeOperator::execute: the probe key must be RLE-encoded",
    NotImplementedError);
  DBCOMPILER_EXPECTS(
    probe_column.pos_list() == nullptr,
    "RleSemiJoinBuildLeftProbeOperator::execute: the probe key must not carry a position list",
    NotImplementedError);
  DBCOMPILER_EXPECTS(probe_column.type().type_id() == DataType::INT64,
                     "RleSemiJoinBuildLeftProbeOperator::execute: the probe key must be INT64",
                     NotImplementedError);
  RleSpec const& runs = std::get<RleSpec>(probe_column.data_spec().node());
  DBCOMPILER_EXPECTS(
    runs.run_ends->is_plain(),
    "RleSemiJoinBuildLeftProbeOperator::execute: the probe key's run boundaries must be plain",
    NotImplementedError);
  return runs.run_values->kind();
}

// The kernel reads the build key straight from `Column::data()` as a dense int64 array, so anything
// the row-oriented probe would reach through generated code is out of reach here.
void validate_build_key(Column const& build_column)
{
  DBCOMPILER_EXPECTS(build_column.data_spec().is_plain() && build_column.pos_list() == nullptr &&
                       build_column.type() == DataType{DataType::INT64},
                     "RleSemiJoinBuildLeftProbeOperator: the build key must be a plain INT64 "
                     "column without a position list",
                     NotImplementedError);
}

// The slot a column's value stream starts at. `make_slot_map` is the only place that assignment
// lives, so the kernel is told where a key is rather than deriving it from a column index.
unsigned int key_data_slot(Table const& table, SizeType column_idx)
{
  SlotMap const slots = table.slot_map();
  DBCOMPILER_EXPECTS(column_idx < slots.columns.size(),
                     "RleSemiJoinBuildLeftProbeOperator::execute: the key column index is out of "
                     "range for its table");
  return slots.columns[column_idx].data;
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

RleSemiJoinBuildLeftProbeCodeContainer::RleSemiJoinBuildLeftProbeCodeContainer(
  NvvmSource hash, NvvmSource residual, CodecKind run_values_codec)
  : run_values_codec_{run_values_codec}
{
  expect_no_preload_columns("RleSemiJoinBuildLeftProbeCodeContainer", {hash, residual});
  std::vector<NvvmSource> nvvm_sources;
  nvvm_sources.push_back(std::move(hash));
  nvvm_sources.push_back(std::move(residual));
  add_link_unit({},
                std::move(nvvm_sources),
                {KernelObject{RLE_SEMI_JOIN_PROBE_LTOIR_PATH,
                              RLE_SEMI_JOIN_PROBE_RELOC_PATH,
                              "rle_semi_join_probe_kernel",
                              {rle_probe_kernel_name(run_values_codec)}}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void RleSemiJoinBuildLeftProbeCodeContainer::resolve_kernels(LTOIRModule const& module)
{ probe_kernel_ = module.get_kernel(rle_probe_kernel_name(run_values_codec_)); }

CUfunction RleSemiJoinBuildLeftProbeCodeContainer::probe_kernel(CodecKind run_values_codec) const
{
  DBCOMPILER_EXPECTS(run_values_codec == run_values_codec_,
                     "RleSemiJoinBuildLeftProbeCodeContainer: no kernel linked for this encoding");
  return probe_kernel_.get();
}

RleSemiJoinBuildLeftProbeOperator::RleSemiJoinBuildLeftProbeOperator(
  RleSemiJoinBuildLeftProbeCodeContainer const* code,
  JoinBuildMultiChunkOperator const* build,
  SizeType build_key_column_idx,
  SizeType probe_key_column_idx)
  : code_{code},
    build_{build},
    build_key_column_idx_{build_key_column_idx},
    probe_key_column_idx_{probe_key_column_idx}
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

  // The build key's base pointer per chunk is resolved here rather than in the kernel: the chain
  // walk reads it on its critical path, so it must not cost a dependent load through the layout.
  SizeType const num_chunks = build_->num_chunks();
  chunk_offsets_.resize(num_chunks);
  std::vector<uint8_t*> host_mask_ptrs(num_chunks);
  std::vector<long long const*> host_build_key_ptrs(num_chunks);
  SizeType offset = 0;
  for (SizeType chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    chunk_offsets_[chunk_idx] = offset;
    host_mask_ptrs[chunk_idx] = byte_mask_->data() + offset;
    Column const& build_key   = *build_->build_chunk(chunk_idx)->column(build_key_column_idx_);
    validate_build_key(build_key);
    host_build_key_ptrs[chunk_idx] = static_cast<long long const*>(build_key.data());
    offset += build_->build_chunk(chunk_idx)->num_rows();
  }
  chunk_mask_ptrs_ = copy_to_device(host_mask_ptrs, stream, mr);
  build_key_ptrs_  = copy_to_device(host_build_key_ptrs, stream, mr);
  // Publish only after the mask and pointer arrays are visible to all streams; otherwise, a
  // concurrent execute() on another stream could use incomplete initialization.
  stream.synchronize();
  initialized_ = true;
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
    // num_runs comes from the RLE key's value-stream node metadata; it is read here to size the
    // grid (one warp per `rle_runs_per_warp` runs with no grid-stride loop, so the grid must cover
    // them all) and also reaches the kernel through the ColumnLayout below.
    Column const* const probe_column = input->column(probe_key_column_idx_);
    CodecKind const run_values_codec = validate_probe_key(*probe_column);
    unsigned int const num_runs      = probe_column->data_metadata().rle.num_runs;

    if (num_runs > 0) {
      ColumnLayoutResult layout = input->column_layout({}, 0, stream);
      ColumnLayout& cols        = layout.cols;

      SizeType const num_warps =
        divide_round_up(static_cast<SizeType>(num_runs), rle_runs_per_warp);
      SizeType const grid_size =
        divide_round_up(num_warps, static_cast<SizeType>(rle_probe_warps_per_block));

      unsigned int probe_key_slot_arg    = key_data_slot(*input, probe_key_column_idx_);
      hash_map::Slot const* slots_ptr    = build_->slots();
      SizeType capacity_arg              = build_->capacity();
      ColumnLayout const* build_layouts  = build_->chunk_column_layouts();
      long long const* const* build_keys = build_key_ptrs_->data();
      uint8_t* const* mask_ptrs          = chunk_mask_ptrs_->data();
      uint32_t const* bloom_ptr          = build_->bloom_filter();
      SizeType bloom_num_words_arg       = build_->bloom_num_words();
      void* args[]                       = {&cols,
                                            &probe_key_slot_arg,
                                            &slots_ptr,
                                            &capacity_arg,
                                            &build_layouts,
                                            &build_keys,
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
