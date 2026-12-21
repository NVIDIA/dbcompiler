/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../groupby_common/helper.hpp"
#include "../groupby_common/packed_table.cuh"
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
#include <dbcompiler/utilities/cuda_event.hpp>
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
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace dbcompiler {

GlobalGroupbyCodeContainer::GlobalGroupbyCodeContainer(NvrtcSource hasher_source,
                                                       NvrtcSource comparator_source,
                                                       NvrtcSource init_source,
                                                       NvrtcSource update_source,
                                                       NvrtcSource extract_source,
                                                       GlobalGroupbyOutputMode output_mode)
  : preload_columns_{common_preload_columns("GlobalGroupbyCodeContainer",
                                            {hasher_source, comparator_source, update_source})},
    kv_together_{false},
    keys_only_{init_source.source.empty()},
    output_mode_{output_mode}
{
  DBCOMPILER_EXPECTS(output_mode == GlobalGroupbyOutputMode::materialize,
                     "a non-packed GlobalGroupbyCodeContainer cannot retain its table");
  // Each unit links one precompiled kernel object with copies of exactly the fragments its kernel
  // references.
  if (!keys_only_) { add_init_unit({std::move(init_source)}, {}); }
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
                                                       NvrtcSource extract_source,
                                                       GlobalGroupbyOutputMode output_mode)
  : preload_columns_{common_preload_columns(
      "GlobalGroupbyCodeContainer",
      {hasher_source, comparator_source, update_source, row_pack_source, row_unpack_source})},
    kv_together_{true},
    keys_only_{init_source.source.empty()},
    output_mode_{output_mode}
{
  if (!keys_only_) { add_init_unit({std::move(init_source)}, {}); }
  add_accumulate_unit({std::move(hasher_source),
                       std::move(comparator_source),
                       std::move(row_pack_source),
                       std::move(update_source)},
                      {});
  if (output_mode == GlobalGroupbyOutputMode::materialize) {
    add_extract_unit({std::move(row_unpack_source), std::move(extract_source)}, {});
  }
}

// The NVVM constructor mirrors the NVRTC one, with single-symbol bitcode modules as fragments.
GlobalGroupbyCodeContainer::GlobalGroupbyCodeContainer(NvvmSource hasher_source,
                                                       NvvmSource comparator_source,
                                                       NvvmSource init_source,
                                                       NvvmSource update_source,
                                                       NvvmSource extract_source,
                                                       GlobalGroupbyOutputMode output_mode)
  : preload_columns_{common_preload_columns("GlobalGroupbyCodeContainer",
                                            {hasher_source, comparator_source, update_source})},
    kv_together_{false},
    keys_only_{init_source.bitcode.empty()},
    output_mode_{output_mode}
{
  DBCOMPILER_EXPECTS(output_mode == GlobalGroupbyOutputMode::materialize,
                     "a non-packed GlobalGroupbyCodeContainer cannot retain its table");
  if (!keys_only_) { add_init_unit({}, {std::move(init_source)}); }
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
                                                       NvvmSource extract_source,
                                                       GlobalGroupbyOutputMode output_mode)
  : preload_columns_{common_preload_columns(
      "GlobalGroupbyCodeContainer",
      {hasher_source, comparator_source, update_source, row_pack_source, row_unpack_source})},
    kv_together_{true},
    keys_only_{init_source.bitcode.empty()},
    output_mode_{output_mode}
{
  if (!keys_only_) { add_init_unit({}, {std::move(init_source)}); }
  add_accumulate_unit({},
                      {std::move(hasher_source),
                       std::move(comparator_source),
                       std::move(row_pack_source),
                       std::move(update_source)});
  if (output_mode == GlobalGroupbyOutputMode::materialize) {
    add_extract_unit({}, {std::move(row_unpack_source), std::move(extract_source)});
  }
}

void GlobalGroupbyCodeContainer::add_init_unit(std::vector<NvrtcSource> nvrtc_sources,
                                               std::vector<NvvmSource> nvvm_sources)
{
  KernelObject init_kernel_object =
    kv_together_
      ? KernelObject{GROUPBY_INIT_KV_LTOIR_PATH, GROUPBY_INIT_KV_RELOC_PATH, "groupby_init_kernel"}
      : KernelObject{GROUPBY_INIT_LTOIR_PATH, GROUPBY_INIT_RELOC_PATH, "groupby_init_kernel"};
  add_link_unit(
    std::move(nvrtc_sources),
    std::move(nvvm_sources),
    {init_kernel_object},
    [this](LTOIRModule const& module) { init_kernel_ = module.get_kernel("groupby_init_kernel"); });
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
                  accumulate_kernel_ = module.get_kernel("global_groupby_accumulate_kernel");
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
                  extract_kernel_ = module.get_kernel("global_groupby_extract_kernel");
                });
}

CUfunction GlobalGroupbyCodeContainer::init_kernel() const { return init_kernel_.get(); }

CUfunction GlobalGroupbyCodeContainer::accumulate_kernel() const
{ return accumulate_kernel_.get(); }

CUfunction GlobalGroupbyCodeContainer::extract_kernel() const { return extract_kernel_.get(); }

std::vector<SizeType> const& GlobalGroupbyCodeContainer::preload_columns() const
{ return preload_columns_; }

bool GlobalGroupbyCodeContainer::key_value_together() const { return kv_together_; }

bool GlobalGroupbyCodeContainer::keys_only() const { return keys_only_; }

GlobalGroupbyOutputMode GlobalGroupbyCodeContainer::output_mode() const { return output_mode_; }

namespace {

/// Makes every owned buffer of `chunk` deallocate on `stream`, so the chunk can be dropped right
/// after a kernel on `stream` that reads it.
void order_release_after(Table& chunk, cuda::stream_ref stream)
{
  for (SizeType col_idx = 0; col_idx < chunk.num_columns(); ++col_idx) {
    chunk.column(col_idx)->set_stream(stream);
  }
}

}  // namespace

// The open-addressed hash table every chunk accumulates into
struct GlobalGroupbyOperator::HashTable {
  HashTable(SizeType capacity_arg, cuda::stream_ref stream, rmm::device_async_resource_ref mr)
    : capacity{capacity_arg}, cardinality{zeroed_device_scalar<SizeType>(stream, mr)}
  {
  }

  // A table dropped without finalize(), because a worker threw and the query is unwinding, may
  // still be read by accumulate kernels on other streams while its buffers deallocate on the stream
  // that created it. Wait for those kernels on the host first. Errors are ignored because a
  // destructor must not throw.
  ~HashTable()
  {
    for (CudaEvent const& accumulated_chunk : accumulated) {
      static_cast<void>(cudaEventSynchronize(accumulated_chunk.get()));
    }
  }

  /// Number of slots. The packed key/value layout reserves one more than this value for the
  /// all-ones key.
  SizeType capacity;
  /// Hash map slots. `null` for the packed key/value layout, whose keys live in `slot_storage`.
  std::unique_ptr<rmm::device_uvector<hash_map::Slot>> slots;
  /// Aggregate states alone, or packed keys followed by their aggregate state.
  std::unique_ptr<rmm::device_buffer> slot_storage;
  /// Number of distinct groups inserted so far.
  rmm::device_scalar<SizeType> cardinality;
  /// Eager mode: recorded after the slots are initialized; other streams wait on it before
  /// accumulating.
  CudaEvent initialized;
  /// Eager mode: one per accumulated chunk, recorded after its kernel launch. finalize() waits on
  /// all of them. Per chunk rather than per stream, because a per-thread default stream is one
  /// handle value on every host thread.
  /// We use a deque instead of a vector because we release the mutex before recording that event.
  /// Other threads may append more events meanwhile. A growing std::vector can reallocate and
  /// invalidate accumulated. std::deque::emplace_back() preserves pointers and references to
  /// existing elements, so the pointer remains valid.
  std::deque<CudaEvent> accumulated;
};

GlobalGroupbyOperator::GlobalGroupbyOperator(GlobalGroupbyCodeContainer const* code,
                                             SizeType agg_state_size,
                                             std::vector<SizeType> key_input_column_indices,
                                             std::vector<DataType> key_column_types,
                                             std::vector<DataType> output_agg_column_types,
                                             SizeType cardinality_upper_bound,
                                             SizeType tile_rows,
                                             GlobalGroupbyOutputMode output_mode,
                                             bool uses_rle_runs,
                                             SizeType agg_state_alignment)
  : code_{code},
    agg_state_size_{agg_state_size},
    agg_state_alignment_{agg_state_alignment},
    key_input_column_indices_{std::move(key_input_column_indices)},
    key_column_types_{std::move(key_column_types)},
    output_agg_column_types_{std::move(output_agg_column_types)},
    cardinality_upper_bound_{cardinality_upper_bound},
    tile_rows_{tile_rows},
    uses_rle_runs_{uses_rle_runs},
    kv_together_{code != nullptr && code->key_value_together()},
    accumulate_eagerly_{kv_together_ && cardinality_upper_bound != 0},
    output_mode_{output_mode}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "GlobalGroupbyOperator: code must not be null");
  DBCOMPILER_EXPECTS(code_->output_mode() == output_mode_,
                     "GlobalGroupbyOperator output mode must match its code container");
  DBCOMPILER_EXPECTS(code_->keys_only() == (agg_state_size_ == 0),
                     "GlobalGroupbyOperator: key-only mode must match the aggregate state size");
  DBCOMPILER_EXPECTS(
    agg_state_size_ > 0 || (!key_column_types_.empty() && output_agg_column_types_.empty()),
    "GlobalGroupbyOperator: zero state size requires key-only output");
  groupby::validate_state_alignment(agg_state_size_, agg_state_alignment_, "GlobalGroupbyOperator");
  groupby::validate_key_mapping(
    key_input_column_indices_, key_column_types_, "GlobalGroupbyOperator");
  DBCOMPILER_EXPECTS(!uses_rle_runs_ || key_input_column_indices_.size() == 1,
                     "GlobalGroupbyOperator: RLE run folding requires exactly one grouping key");
  DBCOMPILER_EXPECTS(is_valid_preload_tile_rows(tile_rows_),
                     "GlobalGroupbyOperator: tile_rows must be a positive multiple of 128");
  DBCOMPILER_EXPECTS(output_mode_ == GlobalGroupbyOutputMode::materialize || kv_together_,
                     "GlobalGroupbyOperator can retain only a packed table");
  if (output_mode_ == GlobalGroupbyOutputMode::retain_packed_table) {
    retained_table_ready_.emplace();
  }
  // Dropping a chunk once accumulated relies on no varlen gather reading it later, which holds
  // because packed keys are fixed-width. The code generator guarantees this; a STRING key here is a
  // wiring mistake.
  if (kv_together_) {
    bool const has_string_key =
      std::any_of(key_column_types_.begin(), key_column_types_.end(), [](DataType const& type) {
        return type.type_id() == DataType::STRING;
      });
    DBCOMPILER_EXPECTS(!has_string_key,
                       "GlobalGroupbyOperator: packed keys cannot include STRING columns");
  }
}

GlobalGroupbyOperator::~GlobalGroupbyOperator() = default;

GlobalGroupbyRetainedOperator::GlobalGroupbyRetainedOperator(
  GlobalGroupbyCodeContainer const* code,
  SizeType agg_state_size,
  std::vector<SizeType> key_input_column_indices,
  std::vector<DataType> key_column_types,
  std::vector<DataType> output_agg_column_types,
  bool uses_rle_runs,
  SizeType cardinality_upper_bound,
  SizeType tile_rows,
  SizeType agg_state_alignment)
  : GlobalGroupbyOperator(code,
                          agg_state_size,
                          std::move(key_input_column_indices),
                          std::move(key_column_types),
                          std::move(output_agg_column_types),
                          cardinality_upper_bound,
                          tile_rows,
                          GlobalGroupbyOutputMode::retain_packed_table,
                          uses_rle_runs,
                          agg_state_alignment)
{
}

GlobalGroupbyResultOperator::GlobalGroupbyResultOperator(
  GlobalGroupbyCodeContainer const* code,
  SizeType agg_state_size,
  std::vector<SizeType> key_input_column_indices,
  std::vector<DataType> key_column_types,
  std::vector<DataType> output_agg_column_types,
  bool uses_rle_runs,
  SizeType cardinality_upper_bound,
  SizeType tile_rows,
  SizeType agg_state_alignment)
  : GlobalGroupbyOperator(code,
                          agg_state_size,
                          std::move(key_input_column_indices),
                          std::move(key_column_types),
                          std::move(output_agg_column_types),
                          cardinality_upper_bound,
                          tile_rows,
                          GlobalGroupbyOutputMode::materialize,
                          uses_rle_runs,
                          agg_state_alignment)
{
}

SizeType GlobalGroupbyOperator::num_key_columns() const
{ return static_cast<SizeType>(key_column_types_.size()); }

OperatorState GlobalGroupbyOperator::execute(std::unique_ptr<Table> input,
                                             std::unique_ptr<Table>& output,
                                             cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)
{
  // execute() never emits a table. finalize() produces the result.
  output = nullptr;

  if (input != nullptr) {
    groupby::validate_key_input_column_indices(
      key_input_column_indices_, key_column_types_, *input, "GlobalGroupbyOperator");
  }

  // execute() may run concurrently on multiple worker threads, so the mutex guards the chunk list,
  // the table creation, and the finalized_ check.
  CudaEvent* accumulated = nullptr;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    DBCOMPILER_EXPECTS(!finalized_, "GlobalGroupbyOperator::execute called after finalize()");
    if (!accumulate_eagerly_) {
      if (input != nullptr) { chunks_.push_back(std::move(input)); }
      return OperatorState::finished;
    }
    if (input == nullptr || input->num_rows() == 0) { return OperatorState::finished; }

    // In the eager mode, the first chunk creates the table. Chunks on other streams must wait for
    // its initialization. The wait is a no-op on the creating stream.
    if (table_ == nullptr) {
      table_ = make_hash_table(hash_table_capacity(/*total_rows=*/0), stream, mr);
      table_->initialized.record(stream);
    }
    table_->initialized.stream_wait(stream);
    // Creates and stores the completion marker before launching for exception safety.
    accumulated = &table_->accumulated.emplace_back();
  }

  // Nothing reads the chunk after the kernel below, but that kernel does, so the chunk's buffers
  // must deallocate on `stream` rather than on the stream that produced them.
  order_release_after(*input, stream);

  // No lock for the launch: the table pointer never changes after creation, and the kernel updates
  // the slots with device-scope atomics, so concurrent launches from other streams are safe.
  ColumnLayoutResult layout = input->column_layout(code_->preload_columns(), tile_rows_, stream);
  accumulate_chunk(*input, /*chunk_idx=*/0, layout, /*chunk_layouts=*/nullptr, *table_, stream);

  // Without a recorded marker nothing could wait for the kernel, so if recording fails, wait for
  // the kernel here before reporting the error.
  cudaError_t const record_error = cudaEventRecord(accumulated->get(), stream.get());
  if (record_error != cudaSuccess) {
    static_cast<void>(cudaStreamSynchronize(stream.get()));
    DBCOMPILER_CUDA_TRY(record_error);
  }
  return OperatorState::finished;
}

SizeType GlobalGroupbyOperator::hash_table_capacity(std::uint64_t total_rows) const
{
  // Size the table at ~2x the bound, or 2x the total row count when there is no bound, which keeps
  // the load factor at or below 50%. The total must fit SizeType only when no cardinality bound is
  // supplied, because then total_rows determines the hash-table capacity, which is represented by
  // SizeType. With an explicit smaller cardinality bound, the combined input can exceed SizeType
  // while the table still fits.
  if (cardinality_upper_bound_ == 0) {
    DBCOMPILER_EXPECTS(total_rows <= std::numeric_limits<SizeType>::max(),
                       "GlobalGroupbyOperator total row count overflows SizeType; pass a "
                       "cardinality_upper_bound smaller than the input row count");
  }
  SizeType const cardinality_upper_bound =
    cardinality_upper_bound_ == 0 ? static_cast<SizeType>(total_rows) : cardinality_upper_bound_;
  constexpr std::uint64_t capacity_multiplier = 2;
  std::uint64_t const requested_capacity =
    static_cast<std::uint64_t>(cardinality_upper_bound) * capacity_multiplier;

  std::size_t const slot_size =
    kv_together_ ? global_groupby_internal::packed_slot_size(agg_state_size_, agg_state_alignment_)
                 : sizeof(hash_map::Slot);
  SizeType const capacity_alignment = global_groupby_internal::slots_per_sector(slot_size);
  std::uint64_t const aligned_capacity =
    align_up(requested_capacity, static_cast<std::uint64_t>(capacity_alignment));
  std::uint64_t const max_capacity =
    static_cast<std::uint64_t>(std::numeric_limits<SizeType>::max()) - (kv_together_ ? 1u : 0u);
  DBCOMPILER_EXPECTS(aligned_capacity > 0 && aligned_capacity <= max_capacity,
                     "GlobalGroupbyOperator hash-map capacity exceeds SizeType");
  return static_cast<SizeType>(aligned_capacity);
}

std::unique_ptr<GlobalGroupbyOperator::HashTable> GlobalGroupbyOperator::make_hash_table(
  SizeType capacity, cuda::stream_ref stream, rmm::device_async_resource_ref mr) const
{
  auto table = std::make_unique<HashTable>(capacity, stream, mr);
  if (kv_together_) {
    // Keys and states share one slot array, with one extra slot for the all-ones key that would
    // otherwise be indistinguishable from an empty slot.
    std::size_t const slot_size =
      global_groupby_internal::packed_slot_size(agg_state_size_, agg_state_alignment_);
    SizeType const slot_storage_capacity = capacity + 1;
    DBCOMPILER_EXPECTS(static_cast<std::size_t>(slot_storage_capacity) <=
                         std::numeric_limits<std::size_t>::max() / slot_size,
                       "GlobalGroupbyOperator packed hash-map allocation size overflows size_t");
    table->slot_storage = std::make_unique<rmm::device_buffer>(
      static_cast<std::size_t>(slot_storage_capacity) * slot_size, stream, mr);

    if (code_->keys_only()) {
      static_assert(
        global_groupby_internal::packed_slot_size(0, alignof(uint64_t)) == sizeof(uint64_t) &&
          global_groupby_internal::packed_key_sentinel == std::numeric_limits<uint64_t>::max(),
        "Key-only packed slots must be all ones for memset initialization");
      DBCOMPILER_CUDA_TRY(cudaMemsetAsync(
        table->slot_storage->data(), 0xFF, table->slot_storage->size(), stream.get()));
      return table;
    }

    SizeType const grid_size =
      std::min(divide_round_up(slot_storage_capacity, global_groupby_internal::block_size),
               global_groupby_internal::max_grid_size);
    void* slot_storage_ptr             = table->slot_storage->data();
    SizeType slot_storage_capacity_arg = slot_storage_capacity;
    SizeType state_size_arg            = agg_state_size_;
    SizeType state_alignment_arg       = agg_state_alignment_;
    void* args[]                       = {
      &slot_storage_ptr, &slot_storage_capacity_arg, &state_size_arg, &state_alignment_arg};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->init_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     global_groupby_internal::block_size,
                                     1,
                                     1,
                                     0,
                                     stream.get(),
                                     args,
                                     nullptr));
  } else {
    table->slots        = hash_map::alloc_init_hash_map(capacity, stream, mr);
    table->slot_storage = groupby::alloc_init_agg_states(
      code_->init_kernel(), capacity, agg_state_size_, agg_state_alignment_, stream, mr);
  }
  return table;
}

void GlobalGroupbyOperator::accumulate_chunk(Table const& chunk,
                                             uint16_t chunk_idx,
                                             ColumnLayoutResult& layout,
                                             ColumnLayout const* chunk_layouts,
                                             HashTable& table,
                                             cuda::stream_ref stream) const
{
  // The accumulate kernel's dynamic shared-memory opt-in is set once at compilation; here we only
  // validate that this chunk's tile fits within it.
  if (layout.tile_buffer_bytes > 0) {
    int const smem_optin = max_shared_memory_per_block_optin();
    DBCOMPILER_EXPECTS(layout.tile_buffer_bytes <= static_cast<std::size_t>(smem_optin),
                       "GlobalGroupbyOperator: preload tile exceeds the per-block shared-memory "
                       "limit; stage fewer/narrower columns or use a smaller tile_rows",
                       NotImplementedError);
  }

  // chunk_idx tags each new slot with the chunk holding its representative row, and `chunk_layouts`
  // lets the kernel read representatives from other chunks. The packed-key kernel ignores both.
  SizeType const input_count = accumulation_input_count(chunk);
  SizeType const grid_size =
    std::min(divide_round_up(input_count, tile_rows_), global_groupby_internal::max_grid_size);
  ColumnLayout const* chunk_layouts_ptr = chunk_layouts;
  uint16_t chunk_idx_arg                = chunk_idx;
  SizeType num_rows_arg                 = input_count;
  SizeType tile_rows_arg                = tile_rows_;
  hash_map::Slot* slots_ptr             = table.slots ? table.slots->data() : nullptr;
  SizeType capacity_arg                 = table.capacity;
  void* slot_storage_ptr                = table.slot_storage->data();
  SizeType state_size_arg               = agg_state_size_;
  SizeType state_alignment_arg          = agg_state_alignment_;
  SizeType* cardinality_ptr             = table.cardinality.data();
  void* args[]                          = {&layout.cols,
                                           &chunk_layouts_ptr,
                                           &chunk_idx_arg,
                                           &num_rows_arg,
                                           &tile_rows_arg,
                                           &slots_ptr,
                                           &capacity_arg,
                                           &slot_storage_ptr,
                                           &state_size_arg,
                                           &state_alignment_arg,
                                           &cardinality_ptr};
  DBCOMPILER_CU_TRY(cuLaunchKernel(code_->accumulate_kernel(),
                                   grid_size,
                                   1,
                                   1,
                                   global_groupby_internal::block_size,
                                   1,
                                   1,
                                   static_cast<unsigned int>(layout.tile_buffer_bytes),
                                   stream.get(),
                                   args,
                                   nullptr));
}

std::unique_ptr<Table> GlobalGroupbyOperator::extract_groups(
  HashTable const& table,
  SizeType output_cardinality,
  ColumnLayout const* chunk_layouts,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr) const
{
  // One output row per occupied slot. The kernel block-scans occupied slots to assign compact row
  // indices, then writes each group's key (unpacked from the slot, or read from its representative
  // row) and aggregates.
  auto output = groupby::make_output_table(
    key_column_types_, output_agg_column_types_, output_cardinality, stream, mr);
  auto const output_cols_owner              = output->mutable_column_layout(stream, mr);
  void* const* output_cols                  = output_cols_owner->data();
  rmm::device_scalar<SizeType> output_count = zeroed_device_scalar<SizeType>(stream, mr);
  SizeType const slot_storage_capacity      = kv_together_ ? table.capacity + 1 : table.capacity;

  SizeType const grid_size =
    std::min(divide_round_up(slot_storage_capacity, global_groupby_internal::block_size),
             global_groupby_internal::max_grid_size);
  hash_map::Slot const* slots_ptr       = table.slots ? table.slots->data() : nullptr;
  SizeType capacity_arg                 = table.capacity;
  void const* slot_storage_ptr          = table.slot_storage->data();
  SizeType state_size_arg               = agg_state_size_;
  SizeType state_alignment_arg          = agg_state_alignment_;
  ColumnLayout const* chunk_layouts_ptr = chunk_layouts;
  SizeType* output_count_ptr            = output_count.data();
  void* args[]                          = {&slots_ptr,
                                           &capacity_arg,
                                           &slot_storage_ptr,
                                           &state_size_arg,
                                           &state_alignment_arg,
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
                                   stream.get(),
                                   args,
                                   nullptr));

#ifndef NDEBUG
  // The extract kernel must emit exactly the group count the accumulate phase reported.
  SizeType const debug_count = output_count.value(stream);
  assert(debug_count == output_cardinality);
#endif
  return output;
}

void GlobalGroupbyOperator::finalize(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  if (accumulate_eagerly_) {
    finalize_eager(stream, mr);
  } else {
    finalize_deferred(stream, mr);
  }
}

void GlobalGroupbyOperator::finalize_eager(cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr)
{
  if (output_mode_ == GlobalGroupbyOutputMode::retain_packed_table) {
    HashTable* table = nullptr;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      DBCOMPILER_EXPECTS(!finalized_, "GlobalGroupbyOperator::finalize already called");
      finalized_ = true;
      table      = table_.get();
    }
    if (table != nullptr) {
      for (CudaEvent const& accumulated : table->accumulated) {
        accumulated.stream_wait(stream);
      }
    }
    retained_table_ready_->record(stream);
    return;
  }

  // The chunks were accumulated in execute(); only the extract is left.
  std::unique_ptr<HashTable> table;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    DBCOMPILER_EXPECTS(!finalized_, "GlobalGroupbyOperator::finalize already called");
    finalized_ = true;
    table      = std::move(table_);
  }

  // No non-empty chunk arrived: produce an empty table carrying the output schema.
  if (table == nullptr) {
    result_ =
      groupby::make_output_table(key_column_types_, output_agg_column_types_, 0, stream, mr);
    return;
  }

  // Accumulate launches may still be queued on other streams; order the extract behind all of
  // them.
  for (CudaEvent const& accumulated : table->accumulated) {
    accumulated.stream_wait(stream);
  }

  // An empty result short-circuits the rest. Reading the count synchronizes `stream`, so dropping
  // the table on return is safe.
  SizeType const output_cardinality = table->cardinality.value(stream);
  if (output_cardinality == 0) {
    result_ =
      groupby::make_output_table(key_column_types_, output_agg_column_types_, 0, stream, mr);
    return;
  }

  std::unique_ptr<Table> output =
    extract_groups(*table, output_cardinality, /*chunk_layouts=*/nullptr, stream, mr);

  // The hash table may have been created on another stream, so finish reading it on `stream` before
  // it goes out of scope.
  stream.sync();
  result_ = std::move(output);
}

SizeType GlobalGroupbyOperator::accumulation_input_count(Table const& chunk) const
{
  if (!uses_rle_runs_) { return chunk.num_rows(); }
  Column const& key_column = *chunk.column(key_input_column_indices_.front());
  DBCOMPILER_EXPECTS(key_column.data_spec().kind() == CodecKind::rle && !key_column.pos_list(),
                     "GlobalGroupbyOperator: RLE run folding requires a dense RLE key column");
  SizeType const num_runs = key_column.data_metadata().rle.num_runs;
  DBCOMPILER_EXPECTS(num_runs > 0 && num_runs <= chunk.num_rows(),
                     "GlobalGroupbyOperator: invalid RLE run count for a nonempty chunk");
  return num_runs;
}

void GlobalGroupbyOperator::finalize_deferred(cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  // Build one hash table over every buffered chunk, accumulate them all, then retain or extract.

  // Take the buffered chunks under the lock and drop empty/null ones.
  std::vector<std::unique_ptr<Table>> valid_chunks;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    DBCOMPILER_EXPECTS(!finalized_, "GlobalGroupbyOperator::finalize already called");
    finalized_ = true;
    for (auto& chunk : chunks_) {
      if (chunk && chunk->num_rows() > 0) { valid_chunks.push_back(std::move(chunk)); }
    }
    chunks_.clear();
  }

  // All empty: retain an empty packed table or produce an empty table carrying the output schema.
  if (valid_chunks.empty()) {
    if (output_mode_ == GlobalGroupbyOutputMode::retain_packed_table) {
      retained_table_ready_->record(stream);
      return;
    }
    result_ =
      groupby::make_output_table(key_column_types_, output_agg_column_types_, 0, stream, mr);
    return;
  }

  // Each run contains one complete grouping key. Repeated keys across runs or chunks can only
  // overestimate the number of groups. Use the same input unit as the accumulation kernel.
  std::uint64_t total_inputs = 0;
  for (auto const& chunk : valid_chunks) {
    SizeType const input_count = accumulation_input_count(*chunk);
    DBCOMPILER_EXPECTS(input_count <= std::numeric_limits<std::uint64_t>::max() - total_inputs,
                       "GlobalGroupbyOperator: accumulated input count exceeds uint64_t");
    total_inputs += input_count;
  }
  std::unique_ptr<HashTable> table = make_hash_table(hash_table_capacity(total_inputs), stream, mr);

  std::optional<SlotMap> chunk_slots;
  std::unique_ptr<rmm::device_uvector<ColumnLayout>> chunk_layouts_device;
  if (kv_together_) {
    // A packed slot stores its key, so each chunk can be accumulated and released immediately
    // without a cross-chunk descriptor array or a uint16 chunk index.
    for (auto& chunk : valid_chunks) {
      ColumnLayoutResult layout =
        chunk->column_layout(code_->preload_columns(), tile_rows_, stream);
      accumulate_chunk(*chunk,
                       /*chunk_idx=*/0,
                       layout,
                       /*chunk_layouts=*/nullptr,
                       *table,
                       stream);
      order_release_after(*chunk, stream);
    }
    valid_chunks.clear();
  } else {
    // Referenced-key slots record (chunk_idx, row_idx), so their uint16 chunk index and the device
    // descriptor array must remain valid through extraction.
    DBCOMPILER_EXPECTS(valid_chunks.size() <= std::numeric_limits<uint16_t>::max(),
                       "GlobalGroupbyOperator supports at most 65535 referenced-key chunks",
                       NotImplementedError);
    uint16_t const num_chunks = static_cast<uint16_t>(valid_chunks.size());
    chunk_slots.emplace(valid_chunks[0]->slot_map());

    std::vector<ColumnLayoutResult> host_layouts(num_chunks);
    std::vector<ColumnLayout> host_layout_descriptors(num_chunks);
    for (uint16_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
      host_layouts[chunk_idx] =
        valid_chunks[chunk_idx]->column_layout(code_->preload_columns(), tile_rows_, stream);
      host_layout_descriptors[chunk_idx] = host_layouts[chunk_idx].cols;
    }
    chunk_layouts_device = copy_to_device(host_layout_descriptors, stream, mr);

    for (uint16_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
      accumulate_chunk(*valid_chunks[chunk_idx],
                       chunk_idx,
                       host_layouts[chunk_idx],
                       chunk_layouts_device->data(),
                       *table,
                       stream);
    }
  }

  if (output_mode_ == GlobalGroupbyOutputMode::retain_packed_table) {
    table_ = std::move(table);
    retained_table_ready_->record(stream);
    return;
  }

  // Number of distinct groups found across all chunks; an empty result short-circuits the rest.
  SizeType const output_cardinality = table->cardinality.value(stream);
  if (output_cardinality == 0) {
    result_ =
      groupby::make_output_table(key_column_types_, output_agg_column_types_, 0, stream, mr);
    return;
  }

  std::unique_ptr<Table> output =
    extract_groups(*table,
                   output_cardinality,
                   chunk_layouts_device ? chunk_layouts_device->data() : nullptr,
                   stream,
                   mr);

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
    DBCOMPILER_EXPECTS(chunk_slots.has_value() && chunk_layouts_device != nullptr,
                       "GlobalGroupbyOperator string extraction requires chunk layouts");
    ColumnSlots const& source_slots = chunk_slots->columns[source_col_idx];
    varlen_buffers[col_idx] = groupby::gather_varlen(chunk_layouts_device->data(),
                                                     source_slots.data,
                                                     source_slots.varlen,
                                                     output->column(col_idx)->mutable_data(),
                                                     output_cardinality,
                                                     stream.get(),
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

  stream.sync();
  result_ = std::move(output);
}

std::unique_ptr<Table> GlobalGroupbyOperator::take_materialized_result()
{
  DBCOMPILER_EXPECTS(finalized_,
                     "GlobalGroupbyResultOperator::release_result called before finalize()");
  DBCOMPILER_EXPECTS(output_mode_ == GlobalGroupbyOutputMode::materialize,
                     "GlobalGroupbyOperator was configured to retain its packed hash table");
  DBCOMPILER_EXPECTS(result_ != nullptr,
                     "GlobalGroupbyResultOperator::release_result already called");
  return std::move(result_);
}

std::unique_ptr<Table> GlobalGroupbyResultOperator::release_result()
{ return take_materialized_result(); }

void const* GlobalGroupbyOperator::packed_slot_storage() const
{
  DBCOMPILER_EXPECTS(finalized_, "packed_slot_storage called before finalize()");
  DBCOMPILER_EXPECTS(output_mode_ == GlobalGroupbyOutputMode::retain_packed_table,
                     "packed_slot_storage requires retain_packed_table mode");
  return table_ == nullptr ? nullptr : table_->slot_storage->data();
}

SizeType GlobalGroupbyOperator::packed_slot_capacity() const
{
  DBCOMPILER_EXPECTS(finalized_, "packed_slot_capacity called before finalize()");
  DBCOMPILER_EXPECTS(output_mode_ == GlobalGroupbyOutputMode::retain_packed_table,
                     "packed_slot_capacity requires retain_packed_table mode");
  return table_ == nullptr ? 0 : table_->capacity;
}

SizeType GlobalGroupbyOperator::aggregate_state_size() const { return agg_state_size_; }

void GlobalGroupbyOperator::wait_for_packed_table(cuda::stream_ref stream) const
{
  DBCOMPILER_EXPECTS(finalized_, "wait_for_packed_table called before finalize()");
  DBCOMPILER_EXPECTS(output_mode_ == GlobalGroupbyOutputMode::retain_packed_table,
                     "wait_for_packed_table requires retain_packed_table mode");
  DBCOMPILER_EXPECTS(retained_table_ready_.has_value(),
                     "wait_for_packed_table requires an initialized ready event");
  retained_table_ready_->stream_wait(stream);
}

void GlobalGroupbyOperator::release_execution_state()
{
  if (output_mode_ == GlobalGroupbyOutputMode::retain_packed_table) { table_.reset(); }
}

}  // namespace dbcompiler
