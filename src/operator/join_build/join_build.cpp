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

#include "../join_common/routing_shim.hpp"
#include "../preload_columns.hpp"
#include "bloom_partition.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/primitive/concatenate.hpp>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/null_mask.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

// Routes the caller's build-side logical hasher into the kernel's `row_hash_build` symbol and pairs
// it with the build hasher source for linking.
std::vector<NvrtcSource> join_build_sources(NvrtcSource build_hasher, JoinBuildSide build_side)
{
  char const* logical_name = build_side == JoinBuildSide::left ? "row_hash_left" : "row_hash_right";
  std::vector<NvrtcSource> sources;
  sources.reserve(2);
  sources.push_back(std::move(build_hasher));
  sources.push_back(join_common::make_hash_routing_shim("row_hash_build", logical_name));
  return sources;
}

// Computes the open-addressed hash-table capacity for the given build row count.
SizeType hash_table_capacity(SizeType total_build_rows)
{
  // capacity = 2 * total + 1 keeps the load factor near 0.5 and guarantees a free slot for probe
  // termination. Guard the doubling against SizeType overflow before it under-sizes the table.
  constexpr SizeType max_rows = (std::numeric_limits<SizeType>::max() - 1u) / 2u;
  DBCOMPILER_EXPECTS(total_build_rows <= max_rows, "join hash-map capacity exceeds SizeType");
  return 2 * total_build_rows + 1;
}

std::unique_ptr<Table> make_nullable_build_output(
  Table const& build,
  std::vector<SizeType> const& output_column_indices,
  std::vector<DataType> const& output_column_types)
{
  if (output_column_indices.empty()) {
    return std::make_unique<Table>(build.num_rows(), std::vector<std::unique_ptr<Column>>{});
  }

  if (build.num_columns() == 0) {
    std::vector<std::unique_ptr<Column>> columns;
    columns.reserve(output_column_types.size());
    for (DataType const type : output_column_types) {
      columns.push_back(
        std::make_unique<Column>(type.with_nullability(true), /*num_rows=*/0, Buffer{}));
    }
    return std::make_unique<Table>(0, std::move(columns));
  }

  std::vector<std::unique_ptr<Column>> columns = build.view(output_column_indices)->release();
  for (std::unique_ptr<Column>& column : columns) {
    ColumnContents contents = column->release();
    contents.type           = contents.type.with_nullability(true);
    column                  = std::make_unique<Column>(std::move(contents));
  }
  return std::make_unique<Table>(build.num_rows(), std::move(columns));
}

std::unique_ptr<Table> make_null_row(std::vector<DataType> const& output_column_types,
                                     cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<Column>> columns;
  columns.reserve(output_column_types.size());
  for (DataType const type : output_column_types) {
    DataType const nullable_type = type.with_nullability(true);
    std::unique_ptr<Column> column =
      Column::create_fixed_width_column(nullable_type, /*num_rows=*/1, stream, mr);
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(column->mutable_validity(), 0, 1, stream.get()));
    fill_sentinels(column->mutable_data(), column->validity(), 1, nullable_type.type_id(), stream);
    columns.push_back(std::move(column));
  }
  return std::make_unique<Table>(1, std::move(columns));
}

}  // namespace

JoinBuildCodeContainer::JoinBuildCodeContainer(NvrtcSource build_hasher, JoinBuildSide build_side)
{
  expect_no_preload_columns("JoinBuildCodeContainer", {build_hasher});
  add_link_unit(join_build_sources(std::move(build_hasher), build_side),
                {},
                {KernelObject{JOIN_BUILD_LTOIR_PATH, JOIN_BUILD_RELOC_PATH, "join_build_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

JoinBuildCodeContainer::JoinBuildCodeContainer(NvvmSource build_hasher)
{
  expect_no_preload_columns("JoinBuildCodeContainer", {build_hasher});
  std::vector<NvvmSource> nvvm_sources;
  nvvm_sources.push_back(std::move(build_hasher));
  add_link_unit({},
                std::move(nvvm_sources),
                {KernelObject{JOIN_BUILD_LTOIR_PATH, JOIN_BUILD_RELOC_PATH, "join_build_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void JoinBuildCodeContainer::resolve_kernels(LTOIRModule const& module)
{ build_kernel_ = module.get_kernel("join_build_kernel"); }

CUfunction JoinBuildCodeContainer::build_kernel() const { return build_kernel_.get(); }

// ---- JoinBuildOperator (shared base) ----

JoinBuildOperator::JoinBuildOperator(JoinBuildCodeContainer const* code,
                                     std::vector<SizeType> build_output_column_indices,
                                     std::vector<DataType> build_output_column_types,
                                     bool enable_bloom_filter)
  : code_{code},
    build_output_column_indices_{std::move(build_output_column_indices)},
    build_output_column_types_{std::move(build_output_column_types)},
    enable_bloom_filter_{enable_bloom_filter}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "JoinBuildOperator: code must not be null");
  DBCOMPILER_EXPECTS(
    build_output_column_indices_.size() == build_output_column_types_.size(),
    "JoinBuildOperator: build_output_column_indices size must match build_output_column_types");
}

OperatorState JoinBuildOperator::execute(std::unique_ptr<Table> input,
                                         std::unique_ptr<Table>& output,
                                         [[maybe_unused]] cuda::stream_ref stream,
                                         [[maybe_unused]] rmm::device_async_resource_ref mr)
{
  // The build defers all device work to finalize(); execute() only validates the build output
  // column mapping and buffers the chunk.
  output = nullptr;

  if (input != nullptr) {
    for (std::size_t k = 0; k < build_output_column_indices_.size(); ++k) {
      SizeType const col_idx = build_output_column_indices_[k];
      DBCOMPILER_EXPECTS(col_idx < input->num_columns(),
                         "JoinBuildOperator: build output column index out of range");
      DBCOMPILER_EXPECTS(input->column(col_idx)->type() == build_output_column_types_[k],
                         "JoinBuildOperator: build output column type must match declared type");
    }
  }

  std::lock_guard<std::mutex> lock(chunks_mutex_);
  DBCOMPILER_EXPECTS(!finalized_, "JoinBuildOperator::execute called after finalize()");
  if (input != nullptr) { chunks_.push_back(std::move(input)); }
  return OperatorState::finished;
}

void JoinBuildOperator::finalize(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  // Template method: take the buffered chunks under the lock, then delegate the layout-specific
  // hash-table build to the subclass.
  std::vector<std::unique_ptr<Table>> buffered;
  {
    std::lock_guard<std::mutex> lock(chunks_mutex_);
    DBCOMPILER_EXPECTS(!finalized_, "JoinBuildOperator::finalize already called");
    buffered = std::move(chunks_);
    chunks_.clear();
  }

  build_hash_table(std::move(buffered), stream, mr);
  if (bloom_hashes_) {
    DBCOMPILER_EXPECTS(bloom_hash_offset_ == total_build_rows_, "Missing Bloom build hashes");
    build_partitioned_bloom_filter(bloom_hashes_->data(),
                                   total_build_rows_,
                                   bloom_filter_->data(),
                                   bloom_num_words_,
                                   stream,
                                   mr);
    bloom_hashes_.reset();
  }
  finalized_ = true;
}

void JoinBuildOperator::release_execution_state()
{
  // Probes use the lookup structures; retained tables and build-left emission use the preserved
  // build rows and output metadata instead.
  slots_.reset();
  capacity_ = 0;
  bloom_filter_.reset();
  bloom_num_words_ = 0;
  bloom_hashes_.reset();
  bloom_hash_offset_ = 0;
}

void JoinBuildOperator::launch_build_kernel(ColumnLayout const& cols,
                                            SizeType num_rows,
                                            uint16_t chunk_idx,
                                            cuda::stream_ref stream)
{
  if (num_rows == 0) { return; }
  SizeType constexpr block_size = 128;
  SizeType const grid_size      = divide_round_up(num_rows, block_size);

  ColumnLayout cols_arg     = cols;
  SizeType num_rows_arg     = num_rows;
  hash_map::Slot* slots_ptr = slots_->data();
  SizeType capacity_arg     = capacity_;
  uint16_t chunk_idx_arg    = chunk_idx;
  // Separate construction buffers hashes instead of inserting into Bloom during the hash build.
  uint32_t* bloom_ptr          = bloom_filter_ && !bloom_hashes_ ? bloom_filter_->data() : nullptr;
  SizeType bloom_num_words_arg = bloom_num_words_;
  uint32_t* hashes_ptr = bloom_hashes_ ? bloom_hashes_->data() + bloom_hash_offset_ : nullptr;
  void* args[]         = {&cols_arg,
                          &num_rows_arg,
                          &slots_ptr,
                          &capacity_arg,
                          &chunk_idx_arg,
                          &bloom_ptr,
                          &bloom_num_words_arg,
                          &hashes_ptr};
  DBCOMPILER_CU_TRY(cuLaunchKernel(
    code_->build_kernel(), grid_size, 1, 1, block_size, 1, 1, 0, stream.get(), args, nullptr));
  if (bloom_hashes_) { bloom_hash_offset_ += num_rows; }
}

hash_map::Slot const* JoinBuildOperator::slots() const
{
  DBCOMPILER_EXPECTS(finalized_, "JoinBuildOperator::slots called before finalize()");
  DBCOMPILER_EXPECTS(slots_ != nullptr,
                     "JoinBuildOperator::slots called after release_execution_state()");
  return slots_->data();
}

SizeType JoinBuildOperator::capacity() const { return capacity_; }

SizeType JoinBuildOperator::total_build_rows() const { return total_build_rows_; }

std::vector<SizeType> const& JoinBuildOperator::build_output_column_indices() const
{ return build_output_column_indices_; }

std::vector<DataType> const& JoinBuildOperator::build_output_column_types() const
{ return build_output_column_types_; }

void JoinBuildOperator::alloc_bloom_filter(cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr)
{
  // An empty build needs no filter (every probe misses anyway), and a disabled filter leaves
  // bloom_filter_ null so the probe kernels skip the check.
  if (!enable_bloom_filter_ || total_build_rows_ == 0) { return; }

  // Size the filter to roughly one byte per build row.
  SizeType const num_words =
    divide_round_up(total_build_rows_, static_cast<SizeType>(sizeof(uint32_t)));

  bloom_filter_ = std::make_unique<rmm::device_uvector<uint32_t>>(num_words, stream, mr);
  DBCOMPILER_CUDA_TRY(cudaMemsetAsync(bloom_filter_->data(),
                                      0,
                                      static_cast<std::size_t>(num_words) * sizeof(uint32_t),
                                      stream.get()));
  bloom_num_words_ = num_words;

  int l2_bytes = 0;
  DBCOMPILER_CUDA_TRY(
    cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, stream_device(stream).value));
  std::size_t const bloom_bytes = static_cast<std::size_t>(num_words) * sizeof(uint32_t);
  // Avoid buffering and sorting hashes for filters no larger than L2. This capacity check does
  // not guarantee cache residency, since the hash table and other data also use L2.
  if (bloom_bytes > static_cast<std::size_t>(l2_bytes)) {
    bloom_hashes_ = std::make_unique<rmm::device_uvector<uint32_t>>(total_build_rows_, stream, mr);
  }
}

uint32_t const* JoinBuildOperator::bloom_filter() const
{ return bloom_filter_ ? bloom_filter_->data() : nullptr; }

SizeType JoinBuildOperator::bloom_num_words() const { return bloom_num_words_; }

// ---- JoinBuildMultiChunkOperator ----

JoinBuildMultiChunkOperator::JoinBuildMultiChunkOperator(
  JoinBuildCodeContainer const* code,
  std::vector<SizeType> build_output_column_indices,
  std::vector<DataType> build_output_column_types,
  bool enable_bloom_filter)
  : JoinBuildOperator(code,
                      std::move(build_output_column_indices),
                      std::move(build_output_column_types),
                      enable_bloom_filter)
{
}

void JoinBuildMultiChunkOperator::build_hash_table(std::vector<std::unique_ptr<Table>> buffered,
                                                   cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr)
{
  // Drop empty chunks: they contribute nothing to the hash table, and the build-left emit over an
  // empty chunk yields nothing. chunk_idx then indexes the kept (non-empty) chunks consistently.
  for (auto& chunk : buffered) {
    if (chunk && chunk->num_rows() > 0) { built_chunks_.push_back(std::move(chunk)); }
  }

  // chunk_idx is a uint16, so at most 65535 build chunks can be distinguished.
  DBCOMPILER_EXPECTS(built_chunks_.size() <= std::numeric_limits<uint16_t>::max(),
                     "JoinBuildMultiChunkOperator supports at most 65535 build chunks",
                     NotImplementedError);

  for (auto const& chunk : built_chunks_) {
    DBCOMPILER_EXPECTS(
      total_build_rows_ <= std::numeric_limits<SizeType>::max() - chunk->num_rows(),
      "JoinBuildMultiChunkOperator total build row count overflows SizeType");
    total_build_rows_ += chunk->num_rows();
  }

  capacity_ = hash_table_capacity(total_build_rows_);
  slots_    = hash_map::alloc_init_hash_map(capacity_, stream, mr);
  // Initialize the Bloom filter before the build launches populate it (no-op when disabled).
  alloc_bloom_filter(stream, mr);
  if (built_chunks_.empty()) { return; }

  // Build a device array indexed by chunk_idx of each chunk's layout, so a probe can read a
  // matched build row from whichever chunk it was inserted from.
  uint16_t const num_chunks = static_cast<uint16_t>(built_chunks_.size());
  std::vector<ColumnLayout> host_chunk_layouts(num_chunks);
  for (uint16_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    Table const* build_chunk = built_chunks_[chunk_idx].get();
    host_chunk_layouts[chunk_idx] =
      build_chunk->column_layout(/*preload_columns=*/{}, /*tile_rows=*/0, stream).cols;
  }
  chunk_column_layouts_device_ = copy_to_device(host_chunk_layouts, stream, mr);

  // Insert each chunk's rows, tagged with its chunk_idx, into the shared multimap.
  for (uint16_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    launch_build_kernel(
      host_chunk_layouts[chunk_idx], built_chunks_[chunk_idx]->num_rows(), chunk_idx, stream);
  }
}

SizeType JoinBuildMultiChunkOperator::num_chunks() const
{ return static_cast<SizeType>(built_chunks_.size()); }

Table const* JoinBuildMultiChunkOperator::build_chunk(SizeType chunk_idx) const
{
  DBCOMPILER_EXPECTS(chunk_idx < built_chunks_.size(),
                     "JoinBuildMultiChunkOperator::build_chunk index out of range");
  return built_chunks_[chunk_idx].get();
}

ColumnLayout const* JoinBuildMultiChunkOperator::chunk_column_layouts() const
{ return chunk_column_layouts_device_ ? chunk_column_layouts_device_->data() : nullptr; }

// ---- JoinBuildConcatenateOperator ----

JoinBuildConcatenateOperator::JoinBuildConcatenateOperator(
  JoinBuildCodeContainer const* code,
  std::vector<SizeType> build_output_column_indices,
  std::vector<DataType> build_output_column_types,
  bool enable_bloom_filter,
  bool append_null_output_row)
  : JoinBuildOperator(code,
                      std::move(build_output_column_indices),
                      std::move(build_output_column_types),
                      enable_bloom_filter),
    append_null_output_row_{append_null_output_row}
{
}

void JoinBuildConcatenateOperator::build_hash_table(std::vector<std::unique_ptr<Table>> buffered,
                                                    cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr)
{
  // Keep 0-row chunks so the concatenated table retains the build schema even when every chunk is
  // empty; concatenate() skips their (absent) rows but takes the column layout from the first.
  std::vector<std::unique_ptr<Table>> to_concat;
  for (auto& chunk : buffered) {
    if (chunk) { to_concat.push_back(std::move(chunk)); }
  }

  if (to_concat.empty()) {
    // No chunk ever arrived: an empty, schema-less build. Probes all miss; nothing is emitted.
    concatenated_build_ = std::make_unique<Table>(0, std::vector<std::unique_ptr<Column>>{});
  } else {
    concatenated_build_ = concatenate(std::move(to_concat), stream, mr);
  }

  if (append_null_output_row_) {
    std::vector<std::unique_ptr<Table>> output_parts;
    output_parts.reserve(2);
    output_parts.push_back(make_nullable_build_output(
      *concatenated_build_, build_output_column_indices(), build_output_column_types()));
    output_parts.push_back(make_null_row(build_output_column_types(), stream, mr));
    build_output_with_null_row_ = concatenate(std::move(output_parts), stream, mr);
  }

  total_build_rows_ = concatenated_build_->num_rows();
  capacity_         = hash_table_capacity(total_build_rows_);
  slots_            = hash_map::alloc_init_hash_map(capacity_, stream, mr);
  build_column_layout_ =
    concatenated_build_->column_layout(/*preload_columns=*/{}, /*tile_rows=*/0, stream).cols;
  // Initialize the Bloom filter before the build launch populates it (no-op when disabled).
  alloc_bloom_filter(stream, mr);

  // The build is one contiguous table, so a single launch over chunk_idx 0 inserts every row.
  if (total_build_rows_ > 0) {
    launch_build_kernel(build_column_layout_, total_build_rows_, 0, stream);
  }
}

Table const* JoinBuildConcatenateOperator::concatenated_build() const
{ return concatenated_build_.get(); }

Table const* JoinBuildConcatenateOperator::build_output_with_null_row() const
{
  DBCOMPILER_EXPECTS(build_output_with_null_row_ != nullptr,
                     "JoinBuildConcatenateOperator has no build output with a NULL row");
  return build_output_with_null_row_.get();
}

ColumnLayout const& JoinBuildConcatenateOperator::build_column_layout() const
{ return build_column_layout_; }

}  // namespace dbcompiler
