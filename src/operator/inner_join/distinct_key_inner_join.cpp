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

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/inner_join.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/pos_list.hpp>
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
{
  add_link_unit(distinct_inner_probe_sources(std::move(left_hasher), std::move(predicate)),
                {},
                {KernelObject{DISTINCT_KEY_INNER_JOIN_PROBE_LTOIR_PATH,
                              "distinct_key_inner_join_probe_kernel"}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void DistinctKeyInnerJoinProbeCodeContainer::resolve_kernels(LTOIRModule const& module)
{ probe_kernel_ = module.get_function("distinct_key_inner_join_probe_kernel"); }

CUfunction DistinctKeyInnerJoinProbeCodeContainer::probe_kernel() const { return probe_kernel_; }

DistinctKeyInnerJoinProbeOperator::DistinctKeyInnerJoinProbeOperator(
  DistinctKeyInnerJoinProbeCodeContainer const* code, JoinBuildConcatenateOperator const* build)
  : code_{code}, build_{build}
{
  DBCOMPILER_EXPECTS(code_ != nullptr, "DistinctKeyInnerJoinProbeOperator: code must not be null");
  DBCOMPILER_EXPECTS(build_ != nullptr,
                     "DistinctKeyInnerJoinProbeOperator: build must not be null");
}

OperatorState DistinctKeyInnerJoinProbeOperator::execute(std::unique_ptr<Table> input,
                                                         std::unique_ptr<Table>& output,
                                                         rmm::cuda_stream_view stream,
                                                         rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr,
                     "DistinctKeyInnerJoinProbeOperator::execute: input must not be null");

  SizeType const num_rows      = input->num_rows();
  auto const probe_column_ptrs = input->column_device_ptrs(stream, mr);

  // Worst case every probe row matches its one build row, so size both index arrays to num_rows.
  rmm::device_uvector<SizeType> probe_indices(num_rows, stream, mr);
  rmm::device_uvector<SizeType> build_indices(num_rows, stream, mr);
  rmm::device_scalar<SizeType> output_count(0, stream, mr);

  if (num_rows > 0) {
    SizeType const grid_size =
      std::min(divide_round_up(num_rows, join_internal::block_size), join_internal::max_grid_size);

    void const* const* probe_ptr      = probe_column_ptrs->data();
    SizeType num_rows_arg             = num_rows;
    hash_map::Slot const* slots_ptr   = build_->slots();
    SizeType capacity_arg             = build_->capacity();
    void const* const* build_cols_ptr = build_->build_columns();
    SizeType* probe_indices_ptr       = probe_indices.data();
    SizeType* build_indices_ptr       = build_indices.data();
    SizeType* out_count_ptr           = output_count.data();
    uint32_t const* bloom_ptr         = build_->bloom_filter();
    SizeType bloom_num_words_arg      = build_->bloom_num_words();
    void* args[]                      = {&probe_ptr,
                                         &num_rows_arg,
                                         &slots_ptr,
                                         &capacity_arg,
                                         &build_cols_ptr,
                                         &probe_indices_ptr,
                                         &build_indices_ptr,
                                         &out_count_ptr,
                                         &bloom_ptr,
                                         &bloom_num_words_arg};
    DBCOMPILER_CU_TRY(cuLaunchKernel(code_->probe_kernel(),
                                     grid_size,
                                     1,
                                     1,
                                     join_internal::block_size,
                                     1,
                                     1,
                                     0,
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
