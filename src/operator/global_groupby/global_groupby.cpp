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

#include "../groupby_common/helper.hpp"
#include "../groupby_common/varlen_gather.hpp"
#include "../preload_columns.hpp"
#include "global_groupby_config.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/global_groupby.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace dbcompiler {

GlobalGroupbyCodeContainer::GlobalGroupbyCodeContainer(NvrtcSource hasher_source,
                                                       NvrtcSource comparator_source,
                                                       NvrtcSource init_source,
                                                       NvrtcSource update_source,
                                                       NvrtcSource extract_source)
  : preload_columns_{common_preload_columns("GlobalGroupbyCodeContainer",
                                            {hasher_source, comparator_source, update_source})},
    kv_together_{false}
{
  // Each unit links one precompiled kernel object with copies of exactly the fragments its kernel
  // references.
  add_init_unit({std::move(init_source)}, {});
  add_accumulate_unit(
    {std::move(hasher_source), std::move(comparator_source), std::move(update_source)}, {});
  add_extract_unit({std::move(extract_source)}, {});
}

GlobalGroupbyCodeContainer::GlobalGroupbyCodeContainer(NvrtcSource hasher_source,
                                                       NvrtcSource comparator_source,
                                                       NvrtcSource row_pack_source,
                                                       NvrtcSource row_unpack_source,
                                                       NvrtcSource init_source,
                                                       NvrtcSource update_source,
                                                       NvrtcSource extract_source)
  : preload_columns_{common_preload_columns(
      "GlobalGroupbyCodeContainer",
      {hasher_source, comparator_source, update_source, row_pack_source, row_unpack_source})},
    kv_together_{true}
{
  add_init_unit({std::move(init_source)}, {});
  add_accumulate_unit({std::move(hasher_source),
                       std::move(comparator_source),
                       std::move(row_pack_source),
                       std::move(update_source)},
                      {});
  add_extract_unit({std::move(row_unpack_source), std::move(extract_source)}, {});
}

// The NVVM constructor mirrors the NVRTC one, with single-symbol bitcode modules as fragments.
GlobalGroupbyCodeContainer::GlobalGroupbyCodeContainer(NvvmSource hasher_source,
                                                       NvvmSource comparator_source,
                                                       NvvmSource init_source,
                                                       NvvmSource update_source,
                                                       NvvmSource extract_source)
  : preload_columns_{common_preload_columns("GlobalGroupbyCodeContainer",
                                            {hasher_source, comparator_source, update_source})},
    kv_together_{false}
{
  add_init_unit({}, {std::move(init_source)});
  add_accumulate_unit(
    {}, {std::move(hasher_source), std::move(comparator_source), std::move(update_source)});
  add_extract_unit({}, {std::move(extract_source)});
}

GlobalGroupbyCodeContainer::GlobalGroupbyCodeContainer(NvvmSource hasher_source,
                                                       NvvmSource comparator_source,
                                                       NvvmSource row_pack_source,
                                                       NvvmSource row_unpack_source,
                                                       NvvmSource init_source,
                                                       NvvmSource update_source,
                                                       NvvmSource extract_source)
  : preload_columns_{common_preload_columns(
      "GlobalGroupbyCodeContainer",
      {hasher_source, comparator_source, update_source, row_pack_source, row_unpack_source})},
    kv_together_{true}
{
  add_init_unit({}, {std::move(init_source)});
  add_accumulate_unit({},
                      {std::move(hasher_source),
                       std::move(comparator_source),
                       std::move(row_pack_source),
                       std::move(update_source)});
  add_extract_unit({}, {std::move(row_unpack_source), std::move(extract_source)});
}

void GlobalGroupbyCodeContainer::add_init_unit(std::vector<NvrtcSource> nvrtc_sources,
                                               std::vector<NvvmSource> nvvm_sources)
{
  KernelObject init_kernel_object =
    kv_together_
      ? KernelObject{GROUPBY_INIT_KV_LTOIR_PATH, GROUPBY_INIT_KV_RELOC_PATH, "groupby_init_kernel"}
      : KernelObject{GROUPBY_INIT_LTOIR_PATH, GROUPBY_INIT_RELOC_PATH, "groupby_init_kernel"};
  add_link_unit(std::move(nvrtc_sources),
                std::move(nvvm_sources),
                {init_kernel_object},
                [this](LTOIRModule const& module) {
                  init_kernel_ = module.get_function("groupby_init_kernel");
                });
}

void GlobalGroupbyCodeContainer::add_accumulate_unit(std::vector<NvrtcSource> nvrtc_sources,
                                                     std::vector<NvvmSource> nvvm_sources)
{
  KernelObject accumulate_kernel_object = kv_together_
                                            ? KernelObject{GLOBAL_GROUPBY_ACCUMULATE_KV_LTOIR_PATH,
                                                           GLOBAL_GROUPBY_ACCUMULATE_KV_RELOC_PATH,
                                                           "global_groupby_accumulate_kernel"}
                                            : KernelObject{GLOBAL_GROUPBY_ACCUMULATE_LTOIR_PATH,
                                                           GLOBAL_GROUPBY_ACCUMULATE_RELOC_PATH,
                                                           "global_groupby_accumulate_kernel"};

  add_link_unit(std::move(nvrtc_sources),
                std::move(nvvm_sources),
                {accumulate_kernel_object},
                [this](LTOIRModule const& module) {
                  accumulate_kernel_ = module.get_function("global_groupby_accumulate_kernel");
                  // Opt the accumulate kernel into its max dynamic shared memory once, at
                  // compilation, so the accumulate path never mutates the (shared) function
                  // attribute (a data race across concurrent operators).
                  set_max_dynamic_shared_memory(accumulate_kernel_);
                });
}

void GlobalGroupbyCodeContainer::add_extract_unit(std::vector<NvrtcSource> nvrtc_sources,
                                                  std::vector<NvvmSource> nvvm_sources)
{
  KernelObject extract_kernel_object = kv_together_
                                         ? KernelObject{GLOBAL_GROUPBY_EXTRACT_KV_LTOIR_PATH,
                                                        GLOBAL_GROUPBY_EXTRACT_KV_RELOC_PATH,
                                                        "global_groupby_extract_kernel"}
                                         : KernelObject{GLOBAL_GROUPBY_EXTRACT_LTOIR_PATH,
                                                        GLOBAL_GROUPBY_EXTRACT_RELOC_PATH,
                                                        "global_groupby_extract_kernel"};

  add_link_unit(std::move(nvrtc_sources),
                std::move(nvvm_sources),
                {extract_kernel_object},
                [this](LTOIRModule const& module) {
                  extract_kernel_ = module.get_function("global_groupby_extract_kernel");
                });
}

CUfunction GlobalGroupbyCodeContainer::init_kernel() const { return init_kernel_; }

CUfunction GlobalGroupbyCodeContainer::accumulate_kernel() const { return accumulate_kernel_; }

CUfunction GlobalGroupbyCodeContainer::extract_kernel() const { return extract_kernel_; }

std::vector<SizeType> const& GlobalGroupbyCodeContainer::preload_columns() const
{ return preload_columns_; }

bool GlobalGroupbyCodeContainer::key_value_together() const { return kv_together_; }

GlobalGroupbyOperator::GlobalGroupbyOperator(GlobalGroupbyCodeContainer const* code,
                                             SizeType agg_state_size,
                                             std::vector<SizeType> key_input_column_indices,
                                             std::vector<DataType> key_column_types,
                                             std::vector<DataType> output_agg_column_types,
                                             SizeType cardinality_upper_bound,
                                             SizeType tile_rows)
  : code_{code},
    agg_state_size_{agg_state_size},
    key_input_column_indices_{std::move(key_input_column_indices)},
    key_column_types_{std::move(key_column_types)},
    output_agg_column_types_{std::move(output_agg_column_types)},
    cardinality_upper_bound_{cardinality_upper_bound},
    tile_rows_{tile_rows},
    kv_together_{code != nullptr && code->key_value_together()}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "GlobalGroupbyOperator: code must not be null");
  DBCOMPILER_EXPECTS(agg_state_size_ > 0, "GlobalGroupbyOperator: agg_state_size must be positive");
  DBCOMPILER_EXPECTS(key_input_column_indices_.size() == key_column_types_.size(),
                     "GlobalGroupbyOperator: key_input_column_indices size must match key column "
                     "count");
  DBCOMPILER_EXPECTS(is_valid_preload_tile_rows(tile_rows_),
                     "GlobalGroupbyOperator: tile_rows must be a positive multiple of 128");
}

SizeType GlobalGroupbyOperator::num_key_columns() const
{ return static_cast<SizeType>(key_column_types_.size()); }

OperatorState GlobalGroupbyOperator::execute(std::unique_ptr<Table> input,
                                             std::unique_ptr<Table>& output,
                                             [[maybe_unused]] rmm::cuda_stream_view stream,
                                             [[maybe_unused]] rmm::device_async_resource_ref mr)
{
  // GlobalGroupby defers all device work to finalize(); execute() only validates the chunk's key
  // mapping and buffers it. stream and mr are unused here because no kernels run yet, and output
  // is always null since the grouped result is produced by finalize() and released by
  // release_result().
  output = nullptr;

  if (input != nullptr) {
    groupby::validate_key_input_column_indices(
      key_input_column_indices_, key_column_types_, *input, "GlobalGroupbyOperator");
  }

  // execute() may run concurrently on multiple worker threads, so the chunk list and the
  // finalized_ check are guarded by the mutex.
  std::lock_guard<std::mutex> lock(chunks_mutex_);
  DBCOMPILER_EXPECTS(!finalized_, "GlobalGroupbyOperator::execute called after finalize()");
  if (input != nullptr) { chunks_.push_back(std::move(input)); }
  return OperatorState::finished;
}

void GlobalGroupbyOperator::finalize(rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr)
{
  // finalize() does the actual grouping: it builds one open-addressed hash table sized for the
  // combined row count of every buffered chunk, accumulates all chunks into it, then extracts one
  // output row per surviving group.

  // Take the buffered chunks under the lock and drop empty/null ones.
  std::vector<std::unique_ptr<Table>> valid_chunks;
  {
    std::lock_guard<std::mutex> lock(chunks_mutex_);
    DBCOMPILER_EXPECTS(!finalized_, "GlobalGroupbyOperator::finalize already called");
    for (auto& chunk : chunks_) {
      if (chunk && chunk->num_rows() > 0) { valid_chunks.push_back(std::move(chunk)); }
    }
    chunks_.clear();
  }

  // All empty: produce an empty table carrying the output schema.
  if (valid_chunks.empty()) {
    result_ =
      groupby::make_output_table(key_column_types_, output_agg_column_types_, 0, stream, mr);
    finalized_ = true;
    return;
  }

  // Each Slot records its group's representative row as (chunk_idx, row_idx) with chunk_idx packed
  // into a uint16, so at most 65535 chunks can be distinguished.
  DBCOMPILER_EXPECTS(valid_chunks.size() <= std::numeric_limits<uint16_t>::max(),
                     "GlobalGroupbyOperator supports at most 65535 chunks",
                     NotImplementedError);

  // The shared table is sized from the combined row count, so guard the running sum against
  // SizeType overflow.
  SizeType total_rows = 0;
  for (auto const& chunk : valid_chunks) {
    DBCOMPILER_EXPECTS(total_rows <= std::numeric_limits<SizeType>::max() - chunk->num_rows(),
                       "GlobalGroupbyOperator total row count overflows SizeType");
    total_rows += chunk->num_rows();
  }

  // Size the open-addressed table at ~2x the selected cardinality upper bound. A zero bound uses
  // the total row count, which guarantees a load factor no greater than 50%. Compute and align in
  // 64 bits so an oversized user bound fails before narrowing to SizeType.
  SizeType const cardinality_upper_bound =
    cardinality_upper_bound_ == 0 ? total_rows : cardinality_upper_bound_;
  constexpr std::uint64_t capacity_multiplier = 2;
  std::uint64_t const requested_capacity =
    static_cast<std::uint64_t>(cardinality_upper_bound) * capacity_multiplier;

  constexpr std::size_t sector_bytes = 32;
  std::size_t const slot_size =
    sizeof(hash_map::Slot) +
    (kv_together_ ? align_up(static_cast<std::size_t>(agg_state_size_), sizeof(hash_map::Slot))
                  : 0u);
  SizeType const capacity_alignment =
    sector_bytes % slot_size == 0 ? static_cast<SizeType>(sector_bytes / slot_size) : 1u;
  std::uint64_t const aligned_capacity =
    align_up(requested_capacity, static_cast<std::uint64_t>(capacity_alignment));
  std::uint64_t const max_capacity =
    static_cast<std::uint64_t>(std::numeric_limits<SizeType>::max()) - (kv_together_ ? 1u : 0u);
  DBCOMPILER_EXPECTS(aligned_capacity > 0 && aligned_capacity <= max_capacity,
                     "GlobalGroupbyOperator hash-map capacity exceeds SizeType");
  SizeType const capacity = static_cast<SizeType>(aligned_capacity);

  std::unique_ptr<rmm::device_uvector<hash_map::Slot>> slots = nullptr;
  if (!kv_together_) { slots = hash_map::alloc_init_hash_map(capacity, stream, mr); }
  std::unique_ptr<rmm::device_buffer> slot_storage;
  if (kv_together_) {
    std::size_t const packed_slot_stride = slot_size;
    SizeType const slot_storage_capacity = capacity + 1;
    DBCOMPILER_EXPECTS(static_cast<std::size_t>(slot_storage_capacity) <=
                         std::numeric_limits<std::size_t>::max() / packed_slot_stride,
                       "GlobalGroupbyOperator packed hash-map allocation size overflows size_t");
    slot_storage = std::make_unique<rmm::device_buffer>(
      static_cast<std::size_t>(slot_storage_capacity) * packed_slot_stride, stream, mr);

    SizeType const grid_size =
      divide_round_up(slot_storage_capacity, global_groupby_internal::block_size);
    void* slot_storage_ptr             = slot_storage->data();
    SizeType slot_storage_capacity_arg = slot_storage_capacity;
    SizeType state_size_arg            = agg_state_size_;
    void* args[] = {&slot_storage_ptr, &slot_storage_capacity_arg, &state_size_arg};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->init_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     global_groupby_internal::block_size,
                                     1,
                                     1,
                                     0,
                                     stream.value(),
                                     args,
                                     nullptr));
  } else {
    slot_storage =
      groupby::alloc_init_agg_states(code_->init_kernel(), capacity, agg_state_size_, stream, mr);
  }
  rmm::device_scalar<SizeType> cardinality(0, stream, mr);

  uint16_t const num_chunks = static_cast<uint16_t>(valid_chunks.size());

  // Every chunk has the same shape, so one slot assignment describes them all.
  SlotMap const chunk_slots = valid_chunks[0]->slot_map();

  // Build one ColumnLayout per chunk. The accumulate kernel reads the current chunk's as
  // a __grid_constant__ value, resolves a representative key from `chunk_layouts[chunk_idx]` when
  // it was inserted from another chunk, and the extract kernel reads each group's key from its
  // chunk's layout.
  std::vector<ColumnLayoutResult> host_layouts(num_chunks);
  std::vector<ColumnLayout> host_layout_descriptors(num_chunks);
  std::size_t max_tile_buffer_bytes = 0;
  for (uint16_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    host_layouts[chunk_idx] =
      valid_chunks[chunk_idx]->column_layout(code_->preload_columns(), tile_rows_, stream);
    host_layout_descriptors[chunk_idx] = host_layouts[chunk_idx].cols;
    max_tile_buffer_bytes =
      std::max(max_tile_buffer_bytes, host_layouts[chunk_idx].tile_buffer_bytes);
  }
  auto chunk_layouts_device = copy_to_device(host_layout_descriptors, stream, mr);

  // The accumulate kernel's dynamic shared-memory opt-in is set once at construction; here we only
  // validate that the largest chunk's tile fits within it (per-launch sizes below are <= this).
  if (max_tile_buffer_bytes > 0) {
    int const smem_optin = max_shared_memory_per_block_optin();
    DBCOMPILER_EXPECTS(max_tile_buffer_bytes <= static_cast<std::size_t>(smem_optin),
                       "GlobalGroupbyOperator: preload tile exceeds the per-block shared-memory "
                       "limit; stage fewer/narrower columns or use a smaller tile_rows",
                       NotImplementedError);
  }

  // Accumulate every chunk into the shared table. The accumulate kernel runs once per chunk and is
  // tagged with chunk_idx, so each new slot records which chunk its representative row lives in.
  for (uint16_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    SizeType const chunk_rows = valid_chunks[chunk_idx]->num_rows();
    SizeType const grid_size =
      std::min(divide_round_up(chunk_rows, tile_rows_), global_groupby_internal::max_grid_size);

    ColumnLayout const* chunk_layouts_ptr = chunk_layouts_device->data();
    uint16_t chunk_idx_arg                = chunk_idx;
    SizeType num_rows_arg                 = chunk_rows;
    SizeType tile_rows_arg                = tile_rows_;
    hash_map::Slot* slots_ptr             = kv_together_ ? nullptr : slots->data();
    SizeType capacity_arg                 = capacity;
    void* slot_storage_ptr                = slot_storage->data();
    SizeType state_size_arg               = agg_state_size_;
    SizeType* cardinality_ptr             = cardinality.data();
    void* args[]                          = {&host_layout_descriptors[chunk_idx],
                                             &chunk_layouts_ptr,
                                             &chunk_idx_arg,
                                             &num_rows_arg,
                                             &tile_rows_arg,
                                             &slots_ptr,
                                             &capacity_arg,
                                             &slot_storage_ptr,
                                             &state_size_arg,
                                             &cardinality_ptr};
    DBCOMPILER_CU_TRY(
      cuLaunchKernel(code_->accumulate_kernel(),
                     grid_size,
                     1,
                     1,
                     global_groupby_internal::block_size,
                     1,
                     1,
                     static_cast<unsigned int>(host_layouts[chunk_idx].tile_buffer_bytes),
                     stream.value(),
                     args,
                     nullptr));
  }

  // Number of distinct groups found across all chunks; an empty result short-circuits the rest.
  SizeType const output_cardinality = cardinality.value(stream);
  if (output_cardinality == 0) {
    result_ =
      groupby::make_output_table(key_column_types_, output_agg_column_types_, 0, stream, mr);
    finalized_ = true;
    return;
  }

  // Extract one row per occupied slot into a table sized to the exact group count. The kernel
  // block-scans occupied slots to assign compact output row indices, then calls aggregate_extract
  // with each slot's representative (chunk, row) to write the key and aggregate columns.
  auto output = groupby::make_output_table(
    key_column_types_, output_agg_column_types_, output_cardinality, stream, mr);
  auto const output_cols_owner = output->mutable_column_layout(stream, mr);
  void* const* output_cols     = output_cols_owner->data();
  rmm::device_scalar<SizeType> output_count(0, stream, mr);
  SizeType const slot_storage_capacity = kv_together_ ? capacity + 1 : capacity;

  {
    SizeType const grid_size =
      std::min(divide_round_up(slot_storage_capacity, global_groupby_internal::block_size),
               global_groupby_internal::max_grid_size);
    hash_map::Slot const* slots_ptr       = kv_together_ ? nullptr : slots->data();
    SizeType capacity_arg                 = capacity;
    void const* slot_storage_ptr          = slot_storage->data();
    SizeType state_size_arg               = agg_state_size_;
    ColumnLayout const* chunk_layouts_ptr = chunk_layouts_device->data();
    SizeType* output_count_ptr            = output_count.data();
    void* args[]                          = {&slots_ptr,
                                             &capacity_arg,
                                             &slot_storage_ptr,
                                             &state_size_arg,
                                             &chunk_layouts_ptr,
                                             &output_cols,
                                             &output_count_ptr};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->extract_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     global_groupby_internal::block_size,
                                     1,
                                     1,
                                     0,
                                     stream.value(),
                                     args,
                                     nullptr));
  }

#ifndef NDEBUG
  // The extract kernel must emit exactly the group count the accumulate phase reported.
  SizeType const debug_count = output_count.value(stream);
  assert(debug_count == output_cardinality);
#endif

  // For STRING keys, aggregate_extract cannot emit a finalized StringView: a group's
  // representative row may come from any stored chunk, each chunk has its own varlen buffer, and
  // the merged output buffer does not exist yet. It writes a compact (chunk, physical data row)
  // reference into the output view; gather_varlen resolves those refs through the key-input mapping
  // and materializes one self-contained output varlen buffer.
  std::vector<std::unique_ptr<rmm::device_buffer>> varlen_buffers(num_key_columns());
  for (SizeType col_idx = 0; col_idx < num_key_columns(); ++col_idx) {
    if (key_column_types_[col_idx].type_id() != DataType::STRING) { continue; }
    SizeType const source_col_idx = key_input_column_indices_[col_idx];
    // aggregate_extract writes `(chunk_idx | physical_row_idx << 16)` refs into output key column
    // `col_idx`. The mapping tells gather_varlen which chunk holds the actual StringView and varlen
    // bytes, and the slot assignment tells it where in that chunk they live.
    ColumnSlots const& source_slots = chunk_slots.columns[source_col_idx];
    varlen_buffers[col_idx] = groupby::gather_varlen(chunk_layouts_device->data(),
                                                     source_slots.data,
                                                     source_slots.varlen,
                                                     output->column(col_idx)->mutable_data(),
                                                     output_cardinality,
                                                     stream.value(),
                                                     mr);
  }

  bool const has_gathered_varlen =
    std::any_of(varlen_buffers.begin(), varlen_buffers.end(), [](auto const& buffer) {
      return buffer != nullptr;
    });
  if (has_gathered_varlen) {
    auto output_columns = output->release();
    for (SizeType col_idx = 0; col_idx < num_key_columns(); ++col_idx) {
      if (!varlen_buffers[col_idx]) { continue; }
      ColumnContents output_contents = output_columns[col_idx]->release();
      output_contents.varlen         = Buffer{std::move(varlen_buffers[col_idx])};
      output_columns[col_idx]        = std::make_unique<Column>(std::move(output_contents));
    }
    output = std::make_unique<Table>(output_cardinality, std::move(output_columns));
  }

  stream.synchronize();
  result_    = std::move(output);
  finalized_ = true;
}

std::unique_ptr<Table> GlobalGroupbyOperator::release_result()
{
  DBCOMPILER_EXPECTS(finalized_, "GlobalGroupbyOperator::release_result called before finalize()");
  DBCOMPILER_EXPECTS(result_ != nullptr, "GlobalGroupbyOperator::release_result already called");
  return std::move(result_);
}

}  // namespace dbcompiler
