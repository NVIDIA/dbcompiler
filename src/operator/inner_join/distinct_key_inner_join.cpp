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

#include "../join_common/join_config.hpp"
#include "../join_common/routing_shim.hpp"
#include "../preload_columns.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/operator/inner_join.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/pos_list.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda.h>

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

// Probe sources for distinct-key inner join: the logical left hasher routed into `row_hash_probe`,
// plus the shared predicate.
std::vector<NvrtcSource> distinct_inner_probe_sources(NvrtcSource left_hasher,
                                                      NvrtcSource predicate)
{
  std::vector<NvrtcSource> sources;
  sources.reserve(3);
  sources.push_back(std::move(left_hasher));
  sources.push_back(std::move(predicate));
  sources.push_back(join_common::make_hash_routing_shim("row_hash_probe", "row_hash_left"));
  return sources;
}

}  // namespace

DistinctKeyInnerJoinProbeCodeContainer::DistinctKeyInnerJoinProbeCodeContainer(
  NvrtcSource left_hasher, NvrtcSource predicate)
  : preload_columns_{
      common_preload_columns("DistinctKeyInnerJoinProbeCodeContainer", {left_hasher, predicate})}
{
  add_link_unit(distinct_inner_probe_sources(std::move(left_hasher), std::move(predicate)),
                {},
                {KernelObject{DISTINCT_KEY_INNER_JOIN_PROBE_LTOIR_PATH,
                              DISTINCT_KEY_INNER_JOIN_PROBE_RELOC_PATH,
                              "distinct_key_inner_join_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

DistinctKeyInnerJoinProbeCodeContainer::DistinctKeyInnerJoinProbeCodeContainer(
  NvvmSource left_hasher, NvvmSource predicate)
  : preload_columns_{
      common_preload_columns("DistinctKeyInnerJoinProbeCodeContainer", {left_hasher, predicate})}
{
  std::vector<NvrtcSource> nvrtc_sources;
  nvrtc_sources.push_back(join_common::make_hash_routing_shim("row_hash_probe", "row_hash_left"));
  std::vector<NvvmSource> nvvm_sources;
  nvvm_sources.push_back(std::move(left_hasher));
  nvvm_sources.push_back(std::move(predicate));
  add_link_unit(std::move(nvrtc_sources),
                std::move(nvvm_sources),
                {KernelObject{DISTINCT_KEY_INNER_JOIN_PROBE_LTOIR_PATH,
                              DISTINCT_KEY_INNER_JOIN_PROBE_RELOC_PATH,
                              "distinct_key_inner_join_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void DistinctKeyInnerJoinProbeCodeContainer::resolve_kernels(LTOIRModule const& module)
{
  probe_kernel_ = module.get_function("distinct_key_inner_join_probe_kernel");
  // Opt the kernel into its max dynamic shared memory once, at compilation, so execute() never
  // mutates the (shared) function attribute (a data race across concurrent operators).
  max_dynamic_smem_bytes_ = static_cast<SizeType>(set_max_dynamic_shared_memory(probe_kernel_));
}

CUfunction DistinctKeyInnerJoinProbeCodeContainer::probe_kernel() const { return probe_kernel_; }

SizeType DistinctKeyInnerJoinProbeCodeContainer::max_dynamic_smem_bytes() const
{ return max_dynamic_smem_bytes_; }

std::vector<SizeType> const& DistinctKeyInnerJoinProbeCodeContainer::preload_columns() const
{ return preload_columns_; }

DistinctKeyInnerJoinProbeOperator::DistinctKeyInnerJoinProbeOperator(
  DistinctKeyInnerJoinProbeCodeContainer const* code,
  JoinBuildConcatenateOperator const* build,
  SizeType tile_rows)
  : code_{code}, build_{build}, tile_rows_{tile_rows}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "DistinctKeyInnerJoinProbeOperator: code must not be null");
  DBCOMPILER_EXPECTS(build_ != nullptr,
                     "DistinctKeyInnerJoinProbeOperator: build must not be null");
  DBCOMPILER_EXPECTS(tile_rows_ % 128 == 0 && tile_rows_ >= join_internal::block_size,
                     "DistinctKeyInnerJoinProbeOperator: tile_rows must be a positive multiple of "
                     "128 and >= block_size");
}

OperatorState DistinctKeyInnerJoinProbeOperator::execute(std::unique_ptr<Table> input,
                                                         std::unique_ptr<Table>& output,
                                                         rmm::cuda_stream_view stream,
                                                         rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr,
                     "DistinctKeyInnerJoinProbeOperator::execute: input must not be null");

  // The kernel describes the probe columns with a fixed-capacity ColumnLayout. Assign the slots up
  // front so an over-wide probe table fails loudly even for an empty chunk, which never reaches
  // the layout build below.
  SizeType const num_probe_cols = input->num_columns();
  (void)input->slot_map();

  // Validate the container's preload columns up front so a bad set fails loudly even on an empty
  // probe chunk. A FOR-bitpacked data buffer is eligible because staging is codec-agnostic: it
  // copies the packed payload and the probe fragments decode it (`decode_for_bitpack_staged_data`).
  std::vector<SizeType> const& preload_columns = code_->preload_columns();
  for (SizeType const col_idx : preload_columns) {
    DBCOMPILER_EXPECTS(col_idx >= 0 && col_idx < num_probe_cols,
                       "DistinctKeyInnerJoinProbeOperator: preload column index out of range");
    Column const* col = input->column(col_idx);
    DBCOMPILER_EXPECTS(col->type().type_id() != DataType::STRING && !col->has_validity_mask() &&
                         (col->data_spec().kind() == CodecKind::plain ||
                          col->data_spec().kind() == CodecKind::for_bitpack),
                       "DistinctKeyInnerJoinProbeOperator: a preload column is not eligible for "
                       "TMA preload; string, nullable, and columns whose data buffer is "
                       "compressed with a codec other than FOR-bitpack are not supported",
                       NotImplementedError);
    // A position-list-backed column stages its position list; the probe fragments read it as raw
    // uint32 indices, so a compressed (e.g. FOR-bitpacked) position list is not supported.
    DBCOMPILER_EXPECTS(col->pos_list() == nullptr || !col->pos_list()->is_compressed(),
                       "DistinctKeyInnerJoinProbeOperator: a preload column has a compressed "
                       "position list, which is not supported for TMA preload",
                       NotImplementedError);
  }

  SizeType const num_rows = input->num_rows();

  // Worst case every probe row matches its one build row, so size both index arrays to num_rows.
  rmm::device_uvector<SizeType> probe_indices(num_rows, stream, mr);
  rmm::device_uvector<SizeType> build_indices(num_rows, stream, mr);
  rmm::device_scalar<SizeType> output_count(0, stream, mr);

  if (num_rows > 0) {
    ColumnLayoutResult layout    = input->column_layout(preload_columns, tile_rows_, stream);
    ColumnLayout& probe_cols     = layout.cols;
    std::size_t const smem_bytes = layout.tile_buffer_bytes;

    // The staged tile must fit the kernel's dynamic shared-memory ceiling (opted in once at
    // compilation); a large tile_rows or many preloaded columns can exceed it.
    DBCOMPILER_EXPECTS(smem_bytes <= static_cast<std::size_t>(code_->max_dynamic_smem_bytes()),
                       "DistinctKeyInnerJoinProbeOperator: staged TMA tile exceeds the kernel's "
                       "dynamic shared-memory limit; reduce tile_rows or the preloaded column set");

    // Grid-stride over `tile_rows_`-row tiles.
    SizeType const grid_size =
      std::min(divide_round_up(num_rows, tile_rows_), join_internal::max_grid_size);

    SizeType num_rows_arg           = num_rows;
    SizeType tile_rows_arg          = tile_rows_;
    hash_map::Slot const* slots_ptr = build_->slots();
    SizeType capacity_arg           = build_->capacity();
    ColumnLayout build_cols         = build_->build_column_layout();
    SizeType* probe_indices_ptr     = probe_indices.data();
    SizeType* build_indices_ptr     = build_indices.data();
    SizeType* out_count_ptr         = output_count.data();
    uint32_t const* bloom_ptr       = build_->bloom_filter();
    SizeType bloom_num_words_arg    = build_->bloom_num_words();
    // The no-preload fast path skips barrier init and stage_tile entirely in the kernel.
    SizeType preload_enabled_arg = preload_columns.empty() ? 0 : 1;
    void* args[]                 = {&probe_cols,
                                    &num_rows_arg,
                                    &tile_rows_arg,
                                    &slots_ptr,
                                    &capacity_arg,
                                    &build_cols,
                                    &probe_indices_ptr,
                                    &build_indices_ptr,
                                    &out_count_ptr,
                                    &bloom_ptr,
                                    &bloom_num_words_arg,
                                    &preload_enabled_arg};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->probe_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     join_internal::block_size,
                                     1,
                                     1,
                                     static_cast<unsigned int>(smem_bytes),
                                     stream.value(),
                                     args,
                                     nullptr));
  }

  SizeType const matched = output_count.value(stream);
  probe_indices.resize(matched, stream);
  build_indices.resize(matched, stream);

  // Assemble output in logical left-then-right order: the probe (left) columns over the input
  // chunk, followed by the build (right) output columns over a non-owning view of the concatenated
  // build table (which the build operator continues to own).
  auto left_table = compose_table_pos_list(
    std::move(input), PositionList::from_device_uvector(std::move(probe_indices)), stream, mr);

  std::vector<std::unique_ptr<Column>> output_columns;
  output_columns.reserve(left_table->num_columns() + build_->build_output_column_indices().size());
  // A carried probe column that is still whole-column RLE passes through encoded; a downstream
  // `Column::materialize` decodes only its matched rows.
  for (auto& column : left_table->release()) {
    output_columns.push_back(std::move(column));
  }

  // Append the build (right) output columns named by `build_output_column_indices`.
  std::vector<SizeType> const& build_output_indices = build_->build_output_column_indices();
  if (!build_output_indices.empty()) {
    Table const* concatenated_build = build_->concatenated_build();
    if (concatenated_build->num_columns() == 0) {
      // The build stream was empty: no chunk ever arrived, so the concatenated build carries no
      // schema and projecting the absent build columns via view() would throw, so emit the
      // build-side output columns empty, typed from the build operator's declared output types.
      for (DataType const type : build_->build_output_column_types()) {
        output_columns.push_back(std::make_unique<Column>(type, /*num_rows=*/0, Buffer{}));
      }
    } else {
      auto build_view = concatenated_build->view(build_output_indices);
      auto right_table =
        compose_table_pos_list(std::move(build_view),
                               PositionList::from_device_uvector(std::move(build_indices)),
                               stream,
                               mr);
      for (auto& column : right_table->release()) {
        output_columns.push_back(std::move(column));
      }
    }
  }

  output = std::make_unique<Table>(matched, std::move(output_columns));
  return OperatorState::finished;
}

}  // namespace dbcompiler
