/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../groupby_common/helper.hpp"
#include "../groupby_common/varlen_gather.hpp"
#include "../preload_columns.hpp"
#include "dict_preagg_types.hpp"
#include "local_groupby_config.hpp"

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/local_groupby.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/table/buffer.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/string_conversion.hpp>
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
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

// Precompiled kernel objects.
KernelObject init_kernel_object()
{ return {GROUPBY_INIT_LTOIR_PATH, GROUPBY_INIT_RELOC_PATH, "groupby_init_kernel"}; }

KernelObject accumulate_kernel_object(bool has_filter)
{
  return {has_filter ? LOCAL_GROUPBY_ACCUMULATE_FILTERED_LTOIR_PATH
                     : LOCAL_GROUPBY_ACCUMULATE_UNFILTERED_LTOIR_PATH,
          has_filter ? LOCAL_GROUPBY_ACCUMULATE_FILTERED_RELOC_PATH
                     : LOCAL_GROUPBY_ACCUMULATE_UNFILTERED_RELOC_PATH,
          "local_groupby_accumulate_kernel"};
}

KernelObject extract_kernel_object()
{
  return {LOCAL_GROUPBY_EXTRACT_LTOIR_PATH,
          LOCAL_GROUPBY_EXTRACT_RELOC_PATH,
          "local_groupby_extract_kernel"};
}

KernelObject preagg_mapping_kernel_object(bool has_filter, bool keys_only)
{
  if (keys_only) {
    return {has_filter ? PREAGG_MAPPING_KEYS_ONLY_FILTERED_LTOIR_PATH
                       : PREAGG_MAPPING_KEYS_ONLY_LTOIR_PATH,
            has_filter ? PREAGG_MAPPING_KEYS_ONLY_FILTERED_RELOC_PATH
                       : PREAGG_MAPPING_KEYS_ONLY_RELOC_PATH,
            "preagg_mapping_kernel"};
  }
  return {has_filter ? PREAGG_MAPPING_FILTERED_LTOIR_PATH : PREAGG_MAPPING_LTOIR_PATH,
          has_filter ? PREAGG_MAPPING_FILTERED_RELOC_PATH : PREAGG_MAPPING_RELOC_PATH,
          "preagg_mapping_kernel"};
}

KernelObject preagg_aggregate_kernel_object(bool has_filter)
{
  return {has_filter ? PREAGG_AGGREGATE_FILTERED_LTOIR_PATH : PREAGG_AGGREGATE_LTOIR_PATH,
          has_filter ? PREAGG_AGGREGATE_FILTERED_RELOC_PATH : PREAGG_AGGREGATE_RELOC_PATH,
          "preagg_aggregate_kernel"};
}

KernelObject preagg_dict_aggregate_kernel_object(bool has_filter)
{
  return {has_filter ? PREAGG_DICT_AGGREGATE_FILTERED_LTOIR_PATH : PREAGG_DICT_AGGREGATE_LTOIR_PATH,
          has_filter ? PREAGG_DICT_AGGREGATE_FILTERED_RELOC_PATH : PREAGG_DICT_AGGREGATE_RELOC_PATH,
          "preagg_dict_aggregate_kernel"};
}

// Computes the dynamic shared-memory footprint required by preagg_mapping_kernel for a
// per-block hash map that can hold up to `threshold` groups before spilling.
SizeType mapping_dynamic_shared_mem_bytes(SizeType threshold)
{
  SizeType const shared_memory_hash_map_capacity = 2 * threshold;
  // preagg_mapping_kernel lays out dynamic shared memory as an open-addressed hash table
  // followed by rep_rows. Each rep_rows entry stores the input row that first created the
  // corresponding in-block group, so later aggregation can read that group's key values.
  std::size_t const slots_bytes =
    static_cast<std::size_t>(shared_memory_hash_map_capacity) * sizeof(hash_map::Slot);
  std::size_t const rows_bytes = static_cast<std::size_t>(threshold) * sizeof(SizeType);
  return static_cast<SizeType>(slots_bytes + rows_bytes);
}

// Computes the largest preaggregation group threshold whose mapping kernel shared-memory
// allocation, including the block-local hash table and the staged tile, fits both the
// occupancy-derived budget at `occupancy_floor` and the per-block opt-in limit. The tile and the
// hash table share the dynamic budget, so a larger tile lowers the threshold.
SizeType compute_max_mapping_threshold(CUfunction mapping_kernel,
                                       double occupancy_floor,
                                       std::size_t tile_buffer_bytes)
{
  int static_shared        = 0;
  int const dynamic_budget = dynamic_shared_budget(
    mapping_kernel, local_groupby_internal::block_size, static_shared, occupancy_floor);
  std::size_t const hash_table_budget =
    dynamic_budget > static_cast<int>(tile_buffer_bytes)
      ? static_cast<std::size_t>(dynamic_budget) - tile_buffer_bytes
      : 0;
  if (hash_table_budget == 0) { return 0; }

  // Each threshold group reserves two hash-map slots plus one representative row id in dynamic
  // shared memory, so the hash table's footprint is exactly threshold * bytes_per_threshold_group.
  std::size_t const bytes_per_threshold_group = 2 * sizeof(hash_map::Slot) + sizeof(SizeType);
  SizeType threshold = static_cast<SizeType>(hash_table_budget / bytes_per_threshold_group);

  std::size_t const block_optin_limit =
    static_cast<std::size_t>(max_shared_memory_per_block_optin());
  while (threshold > 0 && static_cast<std::size_t>(mapping_dynamic_shared_mem_bytes(threshold)) +
                              tile_buffer_bytes + static_cast<std::size_t>(static_shared) >
                            block_optin_limit) {
    --threshold;
  }
  return threshold;
}

// Computes the largest number of aggregate-state locations whose shared-memory allocation -- the
// states plus the staged tile -- fits both the occupancy-derived budget at `occupancy_floor` and
// the per-block opt-in limit.
SizeType compute_max_agg_locations(CUfunction agg_kernel,
                                   SizeType agg_state_size,
                                   double occupancy_floor,
                                   std::size_t tile_buffer_bytes)
{
  int static_shared        = 0;
  int const dynamic_budget = dynamic_shared_budget(
    agg_kernel, local_groupby_internal::block_size, static_shared, occupancy_floor);
  std::size_t const states_budget = dynamic_budget > static_cast<int>(tile_buffer_bytes)
                                      ? static_cast<std::size_t>(dynamic_budget) - tile_buffer_bytes
                                      : 0;
  if (states_budget == 0) { return 0; }

  SizeType max_locations = std::min(static_cast<SizeType>(states_budget / agg_state_size),
                                    local_groupby_internal::block_size);

  std::size_t const block_optin_limit =
    static_cast<std::size_t>(max_shared_memory_per_block_optin());
  while (max_locations > 0 && static_cast<std::size_t>(max_locations) * agg_state_size +
                                  tile_buffer_bytes + static_cast<std::size_t>(static_shared) >
                                block_optin_limit) {
    --max_locations;
  }
  return max_locations;
}

// Preaggregation output tables are allocated with an upper-bound row count before the aggregate
// kernel runs. Rebuild the table and its columns with the actual row count
// reported by the kernel.
void rebuild_table_row_count(std::unique_ptr<Table>& table, SizeType num_rows)
{
  auto columns = table->release();
  for (auto& column : columns) {
    ColumnContents contents = column->release();
    contents.num_rows       = num_rows;
    column                  = std::make_unique<Column>(std::move(contents));
  }
  table = std::make_unique<Table>(num_rows, std::move(columns));
}

}  // namespace

LocalGroupbyCodeContainer::LocalGroupbyCodeContainer(NvrtcSource hasher_source,
                                                     NvrtcSource comparator_source,
                                                     NvrtcSource init_source,
                                                     NvrtcSource update_source,
                                                     NvrtcSource extract_source,
                                                     bool use_preagg,
                                                     bool use_dict_preagg,
                                                     bool keys_only)
  : mapping_preload_columns_{
      common_preload_columns("LocalGroupbyCodeContainer", {hasher_source, comparator_source})},
    aggregate_preload_columns_{update_source.preload_columns},
    keys_only_{keys_only}
{
  add_units<NvrtcSource>(hasher_source,
                         comparator_source,
                         init_source,
                         update_source,
                         extract_source,
                         nullptr,
                         use_preagg,
                         use_dict_preagg);
}

LocalGroupbyCodeContainer::LocalGroupbyCodeContainer(NvrtcSource hasher_source,
                                                     NvrtcSource comparator_source,
                                                     NvrtcSource init_source,
                                                     NvrtcSource update_source,
                                                     NvrtcSource extract_source,
                                                     NvrtcSource filter_source,
                                                     bool use_preagg,
                                                     bool use_dict_preagg,
                                                     bool keys_only)
  : mapping_preload_columns_{common_preload_columns(
      "LocalGroupbyCodeContainer", {hasher_source, comparator_source, filter_source})},
    aggregate_preload_columns_{update_source.preload_columns},
    keys_only_{keys_only}
{
  add_units<NvrtcSource>(hasher_source,
                         comparator_source,
                         init_source,
                         update_source,
                         extract_source,
                         &filter_source,
                         use_preagg,
                         use_dict_preagg);
}

LocalGroupbyCodeContainer::LocalGroupbyCodeContainer(NvvmSource hasher_source,
                                                     NvvmSource comparator_source,
                                                     NvvmSource init_source,
                                                     NvvmSource update_source,
                                                     NvvmSource extract_source,
                                                     bool use_preagg,
                                                     bool use_dict_preagg,
                                                     bool keys_only)
  : mapping_preload_columns_{
      common_preload_columns("LocalGroupbyCodeContainer", {hasher_source, comparator_source})},
    aggregate_preload_columns_{update_source.preload_columns},
    keys_only_{keys_only}
{
  add_units<NvvmSource>(hasher_source,
                        comparator_source,
                        init_source,
                        update_source,
                        extract_source,
                        nullptr,
                        use_preagg,
                        use_dict_preagg);
}

LocalGroupbyCodeContainer::LocalGroupbyCodeContainer(NvvmSource hasher_source,
                                                     NvvmSource comparator_source,
                                                     NvvmSource init_source,
                                                     NvvmSource update_source,
                                                     NvvmSource extract_source,
                                                     NvvmSource filter_source,
                                                     bool use_preagg,
                                                     bool use_dict_preagg,
                                                     bool keys_only)
  : mapping_preload_columns_{common_preload_columns(
      "LocalGroupbyCodeContainer", {hasher_source, comparator_source, filter_source})},
    aggregate_preload_columns_{update_source.preload_columns},
    keys_only_{keys_only}
{
  add_units<NvvmSource>(hasher_source,
                        comparator_source,
                        init_source,
                        update_source,
                        extract_source,
                        &filter_source,
                        use_preagg,
                        use_dict_preagg);
}

// All four constructors select the same kernel objects and fragments. Only the compiler that
// consumes those fragments differs between NVRTC and NVVM.
template <typename Source>
void LocalGroupbyCodeContainer::add_units(Source const& hasher,
                                          Source const& comparator,
                                          Source const& init,
                                          Source const& update,
                                          Source const& extract,
                                          Source const* filter,
                                          bool use_preagg,
                                          bool use_dict_preagg)
{
  DBCOMPILER_EXPECTS(use_preagg || !use_dict_preagg,
                     "LocalGroupbyCodeContainer: use_dict_preagg requires use_preagg");
  auto const add_kernel = [this](KernelObject object,
                                 std::vector<Source> sources,
                                 DeviceKernel& kernel,
                                 bool dynamic_shared_memory) {
    auto resolve = [&kernel, name = object.name, dynamic_shared_memory](LTOIRModule const& module) {
      kernel = module.get_kernel(name.c_str());
      // Opt in once at compilation so concurrent executions never mutate a shared function.
      if (dynamic_shared_memory) { set_max_dynamic_shared_memory(kernel); }
    };
    if constexpr (std::is_same_v<Source, NvvmSource>) {
      add_link_unit({}, std::move(sources), {std::move(object)}, std::move(resolve));
    } else {
      add_link_unit(std::move(sources), {}, {std::move(object)}, std::move(resolve));
    }
  };

  bool const has_filter  = filter != nullptr;
  auto const with_filter = [filter](std::vector<Source> sources) {
    if (filter != nullptr) { sources.push_back(*filter); }
    return sources;
  };
  if (!keys_only_) { add_kernel(init_kernel_object(), {init}, init_kernel_, false); }
  add_kernel(accumulate_kernel_object(has_filter),
             with_filter({hasher, comparator, update}),
             accumulate_kernel_,
             true);
  add_kernel(extract_kernel_object(), {extract}, extract_kernel_, false);
  if (!use_preagg) { return; }

  if (use_dict_preagg) {
    add_kernel(preagg_dict_aggregate_kernel_object(has_filter),
               with_filter({init, update, extract}),
               preagg_dict_aggregate_kernel_,
               true);
  }
  std::vector<Source> mapping_sources = with_filter({hasher, comparator});
  if (keys_only_) { mapping_sources.push_back(extract); }
  add_kernel(preagg_mapping_kernel_object(has_filter, keys_only_),
             std::move(mapping_sources),
             preagg_mapping_kernel_,
             true);
  if (!keys_only_) {
    add_kernel(preagg_aggregate_kernel_object(has_filter),
               {init, update, extract},
               preagg_aggregate_kernel_,
               true);
  }
}

CUfunction LocalGroupbyCodeContainer::init_kernel() const { return init_kernel_.get(); }

CUfunction LocalGroupbyCodeContainer::accumulate_kernel() const { return accumulate_kernel_.get(); }

CUfunction LocalGroupbyCodeContainer::extract_kernel() const { return extract_kernel_.get(); }

CUfunction LocalGroupbyCodeContainer::preagg_mapping_kernel() const
{ return preagg_mapping_kernel_.get(); }

CUfunction LocalGroupbyCodeContainer::preagg_aggregate_kernel() const
{ return preagg_aggregate_kernel_.get(); }

std::vector<SizeType> const& LocalGroupbyCodeContainer::mapping_preload_columns() const
{ return mapping_preload_columns_; }

std::vector<SizeType> const& LocalGroupbyCodeContainer::aggregate_preload_columns() const
{ return aggregate_preload_columns_; }

CUfunction LocalGroupbyCodeContainer::preagg_dict_aggregate_kernel() const
{ return preagg_dict_aggregate_kernel_.get(); }

bool LocalGroupbyCodeContainer::keys_only() const { return keys_only_; }

LocalGroupbyOperator::LocalGroupbyOperator(LocalGroupbyCodeContainer const* code,
                                           SizeType agg_state_size,
                                           std::vector<SizeType> key_input_column_indices,
                                           std::vector<DataType> key_column_types,
                                           std::vector<DataType> output_agg_column_types,
                                           SizeType tile_rows,
                                           double occupancy_floor,
                                           SizeType agg_state_alignment)
  : code_{code},
    agg_state_size_{agg_state_size},
    agg_state_alignment_{agg_state_alignment},
    key_input_column_indices_{std::move(key_input_column_indices)},
    key_column_types_{std::move(key_column_types)},
    output_agg_column_types_{std::move(output_agg_column_types)},
    tile_rows_{tile_rows},
    occupancy_floor_{occupancy_floor}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "LocalGroupbyOperator: code must not be null");
  DBCOMPILER_EXPECTS(code_->keys_only() == (agg_state_size_ == 0),
                     "LocalGroupbyOperator: key-only mode must match the aggregate state size");
  DBCOMPILER_EXPECTS(
    agg_state_size_ > 0 || (!key_column_types_.empty() && output_agg_column_types_.empty()),
    "LocalGroupbyOperator: zero state size requires key-only output");
  groupby::validate_state_alignment(agg_state_size_, agg_state_alignment_, "LocalGroupbyOperator");
  groupby::validate_key_mapping(
    key_input_column_indices_, key_column_types_, "LocalGroupbyOperator");
  // TMA bulk copies need 16B-aligned source offsets and 16B-sized transfers. Requiring
  // tile_rows to be a multiple of 128 makes each bitpacked tile start at a 16B boundary
  // for any bit_width, while also keeping FOR decode word-aligned.
  DBCOMPILER_EXPECTS(is_valid_preload_tile_rows(tile_rows_),
                     "LocalGroupbyOperator: tile_rows must be a positive multiple of 128");
  DBCOMPILER_EXPECTS(occupancy_floor_ > 0.0 && occupancy_floor_ <= 1.0,
                     "LocalGroupbyOperator: occupancy_floor must be in (0, 1]");

  // The non-preaggregation accumulate kernel runs the mapping and aggregate fragments in one pass,
  // so it stages the union of the container's two per-phase preload sets.
  union_preload_columns_ = code_->mapping_preload_columns();
  union_preload_columns_.insert(union_preload_columns_.end(),
                                code_->aggregate_preload_columns().begin(),
                                code_->aggregate_preload_columns().end());
  std::sort(union_preload_columns_.begin(), union_preload_columns_.end());
  union_preload_columns_.erase(
    std::unique(union_preload_columns_.begin(), union_preload_columns_.end()),
    union_preload_columns_.end());
}

SizeType LocalGroupbyOperator::num_key_columns() const
{ return static_cast<SizeType>(key_column_types_.size()); }

bool LocalGroupbyOperator::is_preagg_enabled() const
{ return code_->preagg_mapping_kernel() != nullptr; }

OperatorState LocalGroupbyOperator::execute(std::unique_ptr<Table> input,
                                            std::unique_ptr<Table>& output,
                                            cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr, "LocalGroupbyOperator::execute input must not be null");
  SizeType const num_rows = input->num_rows();
  groupby::validate_key_input_column_indices(
    key_input_column_indices_, key_column_types_, *input, "LocalGroupbyOperator");

  if (num_rows == 0) {
    output = groupby::make_output_table(key_column_types_, output_agg_column_types_, 0, stream, mr);
    return OperatorState::finished;
  }

  // aggregate_extract materializes fixed-width StringView words, but long-string payload bytes
  // still live in the source input column selected by key_input_column_indices_. Repair the output
  // column after extraction by either compacting referenced bytes, moving the whole source varlen
  // buffer, or preserving a borrowed view.
  auto const fixup_string_varlen = [&](SizeType output_cardinality, SizeType input_num_rows) {
    bool const has_string_keys =
      std::any_of(key_column_types_.begin(), key_column_types_.end(), [](DataType key_type) {
        return key_type.type_id() == DataType::STRING;
      });
    if (!has_string_keys || output_cardinality == 0) { return; }

    // If the output cardinality is much smaller than the input size, we should compact the varlen
    // to save memory.
    bool const should_compact = static_cast<double>(output_cardinality) <
                                static_cast<double>(input_num_rows) *
                                  local_groupby_internal::varlen_compaction_row_ratio_threshold;

    auto input_columns  = input->release();
    auto output_columns = output->release();

    for (SizeType col_idx = 0; col_idx < num_key_columns(); ++col_idx) {
      if (key_column_types_[col_idx].type_id() != DataType::STRING) { continue; }

      SizeType const input_col_idx = key_input_column_indices_[col_idx];
      Column* input_column         = input_columns[input_col_idx].get();
      if (input_column->varlen() == nullptr) { continue; }

      ColumnContents output_contents = output_columns[col_idx]->release();
      if (should_compact) {
        // The extract fragment copied StringView words into output key column `col_idx`, but
        // those long-string offsets still point into the mapped input column's varlen buffer.
        // Compacting rewrites the offsets and copies only the referenced bytes.
        auto compacted_varlen =
          compact_string_varlen(output_contents.data.slot(0).buffer.mutable_data(),
                                output_cardinality,
                                input_column->varlen(),
                                /*validity=*/nullptr,
                                stream,
                                mr);
        output_contents.varlen = compacted_varlen ? Buffer{std::move(compacted_varlen)} : Buffer{};
      } else if (input_column->owns_varlen()) {
        // When most rows survive, moving the whole source varlen buffer is cheaper than compacting.
        // This consumes the input table, which is legal because execute() owns it.
        ColumnContents input_contents = input_column->release();
        output_contents.varlen        = std::move(input_contents.varlen);
      } else {
        // Views produced by TableScan and other operators may borrow varlen storage. Preserve that
        // dependency as a non-owning view on the output column.
        output_contents.varlen = Buffer{input_column->varlen(),
                                        input_column->varlen_size(),
                                        input_column->varlen_memory_resource(),
                                        input_column->varlen_location()};
      }

      output_columns[col_idx] = std::make_unique<Column>(std::move(output_contents));
    }

    output = std::make_unique<Table>(output_cardinality, std::move(output_columns));
  };

  if (is_preagg_enabled()) {
    bool const keys_only = code_->keys_only();
    ColumnLayoutResult mapping_layout =
      input->column_layout(code_->mapping_preload_columns(), tile_rows_, stream);
    ColumnLayoutResult aggregate_layout =
      input->column_layout(code_->aggregate_preload_columns(), tile_rows_, stream);
    // For the dict path the mapping kernel is skipped, so we preload the union of both sets to
    // ensure staged access to every column the dict aggregate kernel touches.
    ColumnLayoutResult union_layout =
      input->column_layout(union_preload_columns_, tile_rows_, stream);

    // Pad the per-state stride to decrease shared-memory bank conflicts.
    //
    // When the stride in 4-byte words shares a factor with the 32 banks a given field's update
    // collides across states. For example, if the state is 48B (12 words) and gcd(12, 32) = 4,
    // then every same-field atomicAdd across states lands on only 8 of 32 banks -> a 4-way
    // conflict. If we pad the stride to 56B, then gcd(14, 32) = 2, so every same-field atomicAdd
    // across states lands on 16 of 32 banks -> a 2-way conflict. In general, we want the gcd to be
    // as low as possible.
    //
    // The stride must be a multiple of the state's largest field alignment so each state stays
    // aligned for its atomics. A state that holds a 128-bit value says so through its 16-byte
    // alignment. Any other state holding an 8-byte field (int64/double) is always sized to a
    // multiple of 8, so `agg_state_size_ % 8 != 0` proves it is 4-byte-only and 4-byte alignment is
    // enough. Choosing an *odd* number of alignment units then minimizes gcd with the 32 banks:
    // 4-byte-only -> odd word count -> gcd 1 (conflict-free); has an 8-byte field -> odd count of
    // 8B units -> gcd 2 (the int64 floor); has a 16-byte field -> odd count of 16B units -> gcd 4.
    // Note: a 4-byte-only state whose size happens to be a multiple of 8 (e.g. 4x int32) is
    // treated as 8-byte-aligned here and only reaches gcd 2; distinguishing it needs the field
    // alignment, not just the byte size.
    SizeType const agg_state_align =
      agg_state_alignment_ > 8 ? agg_state_alignment_ : ((agg_state_size_ % 8 == 0) ? 8 : 4);
    SizeType agg_state_align_units = divide_round_up(agg_state_size_, agg_state_align);
    if (!keys_only && agg_state_align_units % 2 == 0) { ++agg_state_align_units; }
    SizeType const agg_state_stride = agg_state_align_units * agg_state_align;

    constexpr SizeType max_mapping_index_value = 255;

    SizeType dict_cardinality = 1;
    DictKeyColumns dict_key_cols{};
    bool do_dict_opt = false;
    // Aggregate-state slots each preaggregation block reserves in dynamic shared memory.
    SizeType reserved_agg_locations = 0;
    // Independent state copies per group that the dictionary kernel spreads updates across.
    SizeType copies_per_group = 0;
    // The dictionary kernel reads each key's codes with the FOR decoder. Plain codes fit that
    // layout with a zero base and 32 bits per code. Other codecs need the generic mapping kernel.
    auto const supports_dict_preagg = [&](SizeType column_idx) {
      // The dictionary path does not evaluate key expressions to determine groups. It reads each
      // key’s dictionary code directly from the backing column’s position-list slot. So a key must
      // have a backing column, and derived keys are not supported.
      if (column_idx == no_key_input_column) { return false; }
      auto const& codes = input->column(column_idx)->pos_list();
      DBCOMPILER_EXPECTS(codes != nullptr,
                         "LocalGroupbyOperator: the dict preaggregation path needs every key "
                         "column to be position-list-backed");
      CodecKind const codec = codes->spec().kind();
      return codec == CodecKind::plain || codec == CodecKind::for_bitpack;
    };
    if (code_->preagg_dict_aggregate_kernel() != nullptr &&
        num_key_columns() <= dict_preagg_max_key_columns &&
        std::all_of(key_input_column_indices_.begin(),
                    key_input_column_indices_.end(),
                    supports_dict_preagg)) {
      // The kernel reads each key's dictionary codes from its position-list slot, so resolve the
      // slots here through the same assignment the layout was built from.
      SlotMap const slot_map              = input->slot_map();
      dict_key_cols.num_keys              = static_cast<unsigned int>(num_key_columns());
      std::uint64_t full_dict_cardinality = 1;
      for (unsigned int key_idx = 0; key_idx < dict_key_cols.num_keys; ++key_idx) {
        SizeType const key_col = key_input_column_indices_[key_idx];
        std::size_t const col_cardinality =
          input->column(key_col)->data_size() /
          fixed_element_size(key_column_types_[key_idx].type_id());
        dict_key_cols.pos_list_slots[key_idx] = slot_map.columns[key_col].pos_list;
        dict_key_cols.cardinalities[key_idx]  = static_cast<unsigned int>(col_cardinality);
        full_dict_cardinality *= col_cardinality;
      }
      if (full_dict_cardinality > 0 && full_dict_cardinality <= max_mapping_index_value) {
        dict_cardinality = static_cast<SizeType>(full_dict_cardinality);
        // Key-only grouping reserves just one representative per dictionary entry. Use that
        // as the entire per-group cost when checking the kernel's shared-memory budget.
        std::size_t const dict_overhead_bytes =
          keys_only ? 0 : static_cast<std::size_t>(dict_cardinality) * sizeof(SizeType);
        SizeType const agg_location_budget =
          compute_max_agg_locations(code_->preagg_dict_aggregate_kernel(),
                                    keys_only ? sizeof(SizeType) : agg_state_stride,
                                    occupancy_floor_,
                                    union_layout.tile_buffer_bytes + dict_overhead_bytes);
        if (dict_cardinality <= agg_location_budget) {
          do_dict_opt = true;
          // Reserve only the state copies the dictionary kernel uses, so unused budget slots do
          // not cap SM occupancy on low-cardinality groups.
          copies_per_group =
            keys_only
              ? 1
              : local_groupby_internal::compute_agg_multiplication_factor(
                  dict_cardinality, agg_location_budget, local_groupby_internal::block_size);
          reserved_agg_locations = copies_per_group * dict_cardinality;
        }
      }
    }
    if (!do_dict_opt && !keys_only) {
      // Each block learns its group count only inside the kernel, so reserve the whole budget.
      reserved_agg_locations = compute_max_agg_locations(code_->preagg_aggregate_kernel(),
                                                         agg_state_stride,
                                                         occupancy_floor_,
                                                         aggregate_layout.tile_buffer_bytes);
    }

    // Only the two-kernel path stores per-row group IDs in uint8_t. It reserves 0xFF for
    // filtered-out rows, so its group count cannot exceed 255.
    SizeType const mapping_threshold =
      do_dict_opt
        ? 0
        : compute_max_mapping_threshold(
            code_->preagg_mapping_kernel(), occupancy_floor_, mapping_layout.tile_buffer_bytes);
    // Direct extraction needs neither a per-row mapping index nor aggregate state.
    SizeType const cardinality_threshold =
      keys_only ? mapping_threshold
                : std::min({mapping_threshold, reserved_agg_locations, max_mapping_index_value});

    // Try preaggregation when the block-local groups fit in shared memory.
    if (do_dict_opt || cardinality_threshold > 0) {
      SizeType const rows_per_preagg_block =
        local_groupby_internal::block_size * local_groupby_internal::preagg_min_rows_per_thread;
      SizeType const preagg_grid_size = std::min(divide_round_up(num_rows, rows_per_preagg_block),
                                                 local_groupby_internal::max_grid_size);

      bool const extract_in_mapping = keys_only && !do_dict_opt;
      bool const needs_mapping      = !keys_only && !do_dict_opt;
      // Only the two-kernel path passes per-row group ids and representatives through global
      // memory. Both single-kernel paths extract directly from shared memory.
      rmm::device_uvector<uint8_t> mapping_index(needs_mapping ? num_rows : 0, stream, mr);
      rmm::device_uvector<SizeType> block_cardinality(
        needs_mapping ? preagg_grid_size : 0, stream, mr);
      rmm::device_uvector<SizeType> rep_rows(
        needs_mapping ? static_cast<std::size_t>(preagg_grid_size) * cardinality_threshold : 0,
        stream,
        mr);

      auto const allocate_output = [&](SizeType groups_per_block) {
        SizeType const capacity = preagg_grid_size * groups_per_block;
        output = groupby::make_output_table(key_column_types_,
                                            output_agg_column_types_,
                                            keys_only ? std::min(num_rows, capacity) : capacity,
                                            stream,
                                            mr);
        return output->mutable_column_layout(stream, mr);
      };
      auto output_cols_owner =
        extract_in_mapping ? allocate_output(cardinality_threshold) : nullptr;

      auto const launch_mapping = [&](SizeType* spilled_ptr, SizeType* output_count_ptr) {
        SizeType num_rows_arg    = num_rows;
        SizeType tile_rows_arg   = tile_rows_;
        SizeType tile_bytes_arg  = static_cast<SizeType>(mapping_layout.tile_buffer_bytes);
        uint8_t* mapping_ptr     = mapping_index.data();
        SizeType* block_card_ptr = block_cardinality.data();
        SizeType* rep_rows_ptr   = rep_rows.data();
        SizeType threshold_arg   = cardinality_threshold;
        SizeType capacity_arg    = 2 * cardinality_threshold;
        void* const* output_cols = extract_in_mapping ? output_cols_owner->data() : nullptr;
        std::array<void*, 10> args;
        if (extract_in_mapping) {
          args = {&mapping_layout.cols,
                  &num_rows_arg,
                  &tile_rows_arg,
                  &tile_bytes_arg,
                  &output_cols,
                  &output_count_ptr,
                  &threshold_arg,
                  &capacity_arg,
                  &spilled_ptr};
        } else {
          args = {&mapping_layout.cols,
                  &num_rows_arg,
                  &tile_rows_arg,
                  &tile_bytes_arg,
                  &mapping_ptr,
                  &block_card_ptr,
                  &rep_rows_ptr,
                  &threshold_arg,
                  &capacity_arg,
                  &spilled_ptr};
        }
        unsigned int const mapping_shared_bytes = static_cast<unsigned int>(
          static_cast<std::size_t>(mapping_dynamic_shared_mem_bytes(cardinality_threshold)) +
          mapping_layout.tile_buffer_bytes);
        DBCOMPILER_CU_TRY(cuLaunchKernel(code_->preagg_mapping_kernel(),
                                         preagg_grid_size,
                                         1,
                                         1,
                                         local_groupby_internal::block_size,
                                         1,
                                         1,
                                         mapping_shared_bytes,
                                         stream.get(),
                                         args.data(),
                                         nullptr));
      };

      struct PreaggResult {
        SizeType spilled;
        SizeType output_count;
      };
      PreaggResult result{};
      if (extract_in_mapping) {
        // Direct extraction produces both values in one kernel. Read them back together.
        auto device_result = zeroed_device_scalar<PreaggResult>(stream, mr);
        launch_mapping(&device_result.data()->spilled, &device_result.data()->output_count);
        result = device_result.value(stream);
      } else if (needs_mapping) {
        auto spilled_flag = zeroed_device_scalar<SizeType>(stream, mr);
        launch_mapping(spilled_flag.data(), nullptr);
        result.spilled = spilled_flag.value(stream);
      }

      if (result.spilled != 0) {
        // Other blocks may already have emitted keys. Retry the entire chunk in the fallback.
        if (extract_in_mapping) { output.reset(); }
      } else {
        if (!extract_in_mapping) {
          output_cols_owner          = allocate_output(reserved_agg_locations);
          void* const* output_cols   = output_cols_owner->data();
          auto output_count          = zeroed_device_scalar<SizeType>(stream, mr);
          SizeType* output_count_ptr = output_count.data();

          // For the dict path, dynamic shared memory also holds rep_rows (one SizeType per group).
          std::size_t const dict_active_overhead =
            do_dict_opt ? static_cast<std::size_t>(dict_cardinality) * sizeof(SizeType) : 0;
          std::size_t const agg_tile_buffer_bytes =
            do_dict_opt ? union_layout.tile_buffer_bytes : aggregate_layout.tile_buffer_bytes;
          unsigned int const aggregate_shared_bytes = static_cast<unsigned int>(
            static_cast<std::size_t>(reserved_agg_locations) * agg_state_stride +
            agg_tile_buffer_bytes + dict_active_overhead);
          SizeType num_rows_arg          = num_rows;
          SizeType tile_rows_arg         = tile_rows_;
          SizeType tile_bytes_arg        = static_cast<SizeType>(agg_tile_buffer_bytes);
          uint8_t const* mapping_ptr     = mapping_index.data();
          SizeType const* block_card_ptr = block_cardinality.data();
          SizeType const* rep_rows_ptr   = rep_rows.data();
          SizeType state_size_arg        = agg_state_stride;
          SizeType threshold_arg         = cardinality_threshold;
          SizeType max_locations_arg     = reserved_agg_locations;
          SizeType copies_per_group_arg  = copies_per_group;

          std::array<void*, 12> args;
          if (do_dict_opt) {
            args = {&union_layout.cols,
                    &num_rows_arg,
                    &tile_rows_arg,
                    &tile_bytes_arg,
                    &output_cols,
                    &output_count_ptr,
                    &state_size_arg,
                    &copies_per_group_arg,
                    &dict_key_cols};
          } else {
            args = {&aggregate_layout.cols,
                    &num_rows_arg,
                    &tile_rows_arg,
                    &tile_bytes_arg,
                    &mapping_ptr,
                    &block_card_ptr,
                    &rep_rows_ptr,
                    &output_cols,
                    &output_count_ptr,
                    &state_size_arg,
                    &threshold_arg,
                    &max_locations_arg};
          }

          CUfunction const launch_agg_kernel =
            do_dict_opt ? code_->preagg_dict_aggregate_kernel() : code_->preagg_aggregate_kernel();
          DBCOMPILER_CU_TRY(cuLaunchKernel(launch_agg_kernel,
                                           preagg_grid_size,
                                           1,
                                           1,
                                           local_groupby_internal::block_size,
                                           1,
                                           1,
                                           aggregate_shared_bytes,
                                           stream.get(),
                                           args.data(),
                                           nullptr));
          result.output_count = output_count.value(stream);
        }

        if (result.output_count == 0) {
          output =
            groupby::make_output_table(key_column_types_, output_agg_column_types_, 0, stream, mr);
          return OperatorState::finished;
        }

        rebuild_table_row_count(output, result.output_count);
        fixup_string_varlen(result.output_count, num_rows);
        stream.sync();
        return OperatorState::finished;
      }
    }
  }

  // The fallback path: if preaggregation is disabled, the budget left no room for a viable
  // threshold, or a block spills, we use the regular global-memory hash-map aggregation path,
  // staging the union of the two preload sets so both the mapping and aggregate fragments find
  // their staged columns.
  ColumnLayoutResult union_layout =
    input->column_layout(union_preload_columns_, tile_rows_, stream);

  constexpr SizeType max_rows_for_global_hash_map =
    (std::numeric_limits<SizeType>::max() - 1u) / 2u;
  DBCOMPILER_EXPECTS(num_rows <= max_rows_for_global_hash_map,
                     "Local groupby hash-map capacity exceeds SizeType");
  SizeType const capacity = 2 * num_rows + 1;
  auto slots              = hash_map::alloc_init_hash_map(capacity, stream, mr);
  auto agg_states         = groupby::alloc_init_agg_states(
    code_->init_kernel(), capacity, agg_state_size_, agg_state_alignment_, stream, mr);
  rmm::device_scalar<SizeType> cardinality = zeroed_device_scalar<SizeType>(stream, mr);

  std::size_t const accumulate_smem_bytes = union_layout.tile_buffer_bytes;
  if (accumulate_smem_bytes > 0) {
    // The accumulate kernel's MAX_DYNAMIC_SHARED opt-in is set once at construction; here we only
    // validate that this chunk's tile fits within it.
    int const smem_optin = max_shared_memory_per_block_optin();
    DBCOMPILER_EXPECTS(accumulate_smem_bytes <= static_cast<std::size_t>(smem_optin),
                       "LocalGroupbyOperator: preload tile exceeds the per-block shared-memory "
                       "limit; stage fewer/narrower columns or use a smaller tile_rows",
                       NotImplementedError);
  }

  {
    SizeType const grid_size =
      std::min(divide_round_up(num_rows, tile_rows_), local_groupby_internal::max_grid_size);
    SizeType num_rows_arg     = num_rows;
    SizeType tile_rows_arg    = tile_rows_;
    hash_map::Slot* slots_ptr = slots->data();
    SizeType capacity_arg     = capacity;
    void* agg_ptr             = agg_states->data();
    SizeType state_size_arg   = agg_state_size_;
    SizeType* cardinality_ptr = cardinality.data();
    void* args[]              = {&union_layout.cols,
                                 &num_rows_arg,
                                 &tile_rows_arg,
                                 &slots_ptr,
                                 &capacity_arg,
                                 &agg_ptr,
                                 &state_size_arg,
                                 &cardinality_ptr};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->accumulate_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     local_groupby_internal::block_size,
                                     1,
                                     1,
                                     static_cast<unsigned int>(accumulate_smem_bytes),
                                     stream.get(),
                                     args,
                                     nullptr));
  }

  SizeType const output_cardinality = cardinality.value(stream);
  if (output_cardinality == 0) {
    output = groupby::make_output_table(key_column_types_, output_agg_column_types_, 0, stream, mr);
    return OperatorState::finished;
  }

  output = groupby::make_output_table(
    key_column_types_, output_agg_column_types_, output_cardinality, stream, mr);
  auto const output_cols_owner              = output->mutable_column_layout(stream, mr);
  void* const* output_cols                  = output_cols_owner->data();
  rmm::device_scalar<SizeType> output_count = zeroed_device_scalar<SizeType>(stream, mr);

  {
    SizeType const grid_size =
      std::min(divide_round_up(capacity, local_groupby_internal::block_size),
               local_groupby_internal::max_grid_size);
    hash_map::Slot const* slots_ptr = slots->data();
    SizeType capacity_arg           = capacity;
    void const* agg_ptr             = agg_states->data();
    SizeType state_size_arg         = agg_state_size_;
    SizeType* output_count_ptr      = output_count.data();
    void* args[]                    = {&union_layout.cols,
                                       &slots_ptr,
                                       &capacity_arg,
                                       &agg_ptr,
                                       &state_size_arg,
                                       &output_cols,
                                       &output_count_ptr};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->extract_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     local_groupby_internal::block_size,
                                     1,
                                     1,
                                     0,
                                     stream.get(),
                                     args,
                                     nullptr));
  }

#ifndef NDEBUG
  SizeType const debug_count = output_count.value(stream);
  assert(debug_count == output_cardinality);
#endif

  fixup_string_varlen(output_cardinality, num_rows);
  stream.sync();
  return OperatorState::finished;
}

}  // namespace dbcompiler
