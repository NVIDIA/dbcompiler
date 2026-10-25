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

#include "../inner_join/probe_output.hpp"
#include "../preload_columns.hpp"

#include <dbcompiler/codegen/slot_map.hpp>
#include <dbcompiler/compression/rle.hpp>
#include <dbcompiler/error.hpp>
#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/operator/rle_inner_join.hpp>
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/utilities/helper.hpp>
#include <dbcompiler/utilities/memory.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda.h>

#include <cstdint>
#include <memory>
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
    case CodecKind::plain: return "rle_distinct_key_inner_join_probe_kernel";
    case CodecKind::for_bitpack: return "rle_distinct_key_inner_join_probe_for_bitpack_kernel";
    case CodecKind::linear: return "rle_distinct_key_inner_join_probe_linear_kernel";
    default:
      throw NotImplementedError{
        "RleDistinctKeyInnerJoinProbeCodeContainer: no probe kernel reads "
        "this run-values encoding"};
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
    "RleDistinctKeyInnerJoinProbeOperator::execute: the probe key must be RLE-encoded",
    NotImplementedError);
  DBCOMPILER_EXPECTS(
    probe_column.pos_list() == nullptr,
    "RleDistinctKeyInnerJoinProbeOperator::execute: the probe key must not carry a position list",
    NotImplementedError);
  DBCOMPILER_EXPECTS(probe_column.type().type_id() == DataType::INT64,
                     "RleDistinctKeyInnerJoinProbeOperator::execute: the probe key must be INT64",
                     NotImplementedError);
  RleSpec const& runs = std::get<RleSpec>(probe_column.data_spec().node());
  DBCOMPILER_EXPECTS(runs.run_ends->is_plain(),
                     "RleDistinctKeyInnerJoinProbeOperator::execute: the probe key's run "
                     "boundaries must be plain",
                     NotImplementedError);
  return runs.run_values->kind();
}

// The kernel reads the build key straight from `Column::data()` as a dense int64 array, which is
// what the concatenating build always produces, so anything the row-oriented probe would reach
// through generated code is out of reach here.
void validate_build_key(Column const& build_column)
{
  DBCOMPILER_EXPECTS(build_column.data_spec().is_plain() && build_column.pos_list() == nullptr &&
                       build_column.type() == DataType{DataType::INT64},
                     "RleDistinctKeyInnerJoinProbeOperator: the build key must be a plain INT64 "
                     "column without a position list",
                     NotImplementedError);
}

// The slot a column's value stream starts at. `make_slot_map` is the only place that assignment
// lives, so the kernel is told where a key is rather than deriving it from a column index.
unsigned int key_data_slot(Table const& table, SizeType column_idx)
{
  SlotMap const slots = table.slot_map();
  DBCOMPILER_EXPECTS(column_idx < slots.columns.size(),
                     "RleDistinctKeyInnerJoinProbeOperator::execute: the key column index is out "
                     "of range for its table");
  return slots.columns[column_idx].data;
}

}  // namespace

RleDistinctKeyInnerJoinProbeCodeContainer::RleDistinctKeyInnerJoinProbeCodeContainer(
  NvrtcSource hash, NvrtcSource residual, CodecKind run_values_codec)
  : run_values_codec_{run_values_codec}
{
  expect_no_preload_columns("RleDistinctKeyInnerJoinProbeCodeContainer", {hash, residual});
  add_link_unit(rle_probe_sources(std::move(hash), std::move(residual)),
                {},
                {KernelObject{RLE_DISTINCT_KEY_INNER_JOIN_PROBE_LTOIR_PATH,
                              RLE_DISTINCT_KEY_INNER_JOIN_PROBE_RELOC_PATH,
                              "rle_distinct_key_inner_join_probe_kernel",
                              {rle_probe_kernel_name(run_values_codec)}}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

RleDistinctKeyInnerJoinProbeCodeContainer::RleDistinctKeyInnerJoinProbeCodeContainer(
  NvvmSource hash, NvvmSource residual, CodecKind run_values_codec)
  : run_values_codec_{run_values_codec}
{
  expect_no_preload_columns("RleDistinctKeyInnerJoinProbeCodeContainer", {hash, residual});
  std::vector<NvvmSource> nvvm_sources;
  nvvm_sources.push_back(std::move(hash));
  nvvm_sources.push_back(std::move(residual));
  add_link_unit({},
                std::move(nvvm_sources),
                {KernelObject{RLE_DISTINCT_KEY_INNER_JOIN_PROBE_LTOIR_PATH,
                              RLE_DISTINCT_KEY_INNER_JOIN_PROBE_RELOC_PATH,
                              "rle_distinct_key_inner_join_probe_kernel",
                              {rle_probe_kernel_name(run_values_codec)}}},
                [this](LTOIRModule const& module) { resolve_kernels(module); });
}

void RleDistinctKeyInnerJoinProbeCodeContainer::resolve_kernels(LTOIRModule const& module)
{ probe_kernel_ = module.get_kernel(rle_probe_kernel_name(run_values_codec_)); }

CUfunction RleDistinctKeyInnerJoinProbeCodeContainer::probe_kernel(CodecKind run_values_codec) const
{
  DBCOMPILER_EXPECTS(
    run_values_codec == run_values_codec_,
    "RleDistinctKeyInnerJoinProbeCodeContainer: no kernel linked for this encoding");
  return probe_kernel_.get();
}

RleDistinctKeyInnerJoinProbeOperator::RleDistinctKeyInnerJoinProbeOperator(
  RleDistinctKeyInnerJoinProbeCodeContainer const* code,
  JoinBuildConcatenateOperator const* build,
  SizeType build_key_column_idx,
  SizeType probe_key_column_idx,
  bool has_residual)
  : code_{code},
    build_{build},
    build_key_column_idx_{build_key_column_idx},
    probe_key_column_idx_{probe_key_column_idx},
    has_residual_{has_residual}
{
  DBCOMPILER_EXPECTS(code_ != nullptr,
                     "RleDistinctKeyInnerJoinProbeOperator: code must not be null");
  DBCOMPILER_EXPECTS(build_ != nullptr,
                     "RleDistinctKeyInnerJoinProbeOperator: build must not be null");
}

OperatorState RleDistinctKeyInnerJoinProbeOperator::execute(std::unique_ptr<Table> input,
                                                            std::unique_ptr<Table>& output,
                                                            cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr,
                     "RleDistinctKeyInnerJoinProbeOperator::execute: input must not be null");

  SizeType const num_rows = input->num_rows();
  // Each probe row falls in exactly one run, and a run matches at most one build row, so no probe
  // row can be emitted twice: `num_rows` bounds the output exactly as it does for the row-oriented
  // probe. An empty build cannot emit any rows, so avoid allocating the full-capacity index arrays
  // in that case.
  bool const has_build_rows      = build_->total_build_rows() > 0;
  SizeType const output_capacity = has_build_rows ? num_rows : 0;
  rmm::device_uvector<SizeType> probe_indices(output_capacity, stream, mr);
  rmm::device_uvector<SizeType> build_indices(output_capacity, stream, mr);
  rmm::device_scalar<SizeType> output_count = zeroed_device_scalar<SizeType>(stream, mr);

  // An empty build has no key column to read (a build that never saw a chunk carries no schema at
  // all), and every probe would miss anyway.
  if (num_rows > 0 && has_build_rows) {
    // num_runs comes from the RLE key's value-stream node metadata; it is read here to size the
    // grid (one warp per `rle_runs_per_warp` runs with no grid-stride loop, so the grid must cover
    // them all) and also reaches the kernel through the ColumnLayout below.
    Column const* const probe_column = input->column(probe_key_column_idx_);
    CodecKind const run_values_codec = validate_probe_key(*probe_column);
    unsigned int const num_runs      = probe_column->data_metadata().rle.num_runs;

    Column const* const build_column = build_->concatenated_build()->column(build_key_column_idx_);
    validate_build_key(*build_column);

    if (num_runs > 0) {
      ColumnLayoutResult layout = input->column_layout({}, 0, stream);
      ColumnLayout& probe_cols  = layout.cols;

      SizeType const num_warps =
        divide_round_up(static_cast<SizeType>(num_runs), rle_runs_per_warp);
      SizeType const grid_size =
        divide_round_up(num_warps, static_cast<SizeType>(rle_probe_warps_per_block));

      unsigned int probe_key_slot_arg = key_data_slot(*input, probe_key_column_idx_);
      hash_map::Slot const* slots_ptr = build_->slots();
      SizeType capacity_arg           = build_->capacity();
      ColumnLayout build_cols         = build_->build_column_layout();
      auto const* build_keys_ptr      = static_cast<long long const*>(build_column->data());
      SizeType* probe_indices_ptr     = probe_indices.data();
      SizeType* build_indices_ptr     = build_indices.data();
      SizeType* out_count_ptr         = output_count.data();
      uint32_t const* bloom_ptr       = build_->bloom_filter();
      SizeType bloom_num_words_arg    = build_->bloom_num_words();
      SizeType has_residual_arg       = has_residual_ ? 1 : 0;
      void* args[]                    = {&probe_cols,
                                         &probe_key_slot_arg,
                                         &slots_ptr,
                                         &capacity_arg,
                                         &build_cols,
                                         &build_keys_ptr,
                                         &probe_indices_ptr,
                                         &build_indices_ptr,
                                         &out_count_ptr,
                                         &bloom_ptr,
                                         &bloom_num_words_arg,
                                         &has_residual_arg};
      DBCOMPILER_CU_TRY(cuLaunchKernel(code_->probe_kernel(run_values_codec),
                                       grid_size,
                                       1,
                                       1,
                                       rle_probe_block_size,
                                       1,
                                       1,
                                       0,
                                       stream.get(),
                                       args,
                                       nullptr));
    }
  }

  SizeType const matched = output_count.value(stream);
  probe_indices.resize(matched, stream);
  build_indices.resize(matched, stream);

  output = inner_join::compose_probe_output(
    std::move(input), std::move(probe_indices), std::move(build_indices), *build_, stream, mr);
  return OperatorState::finished;
}

}  // namespace dbcompiler
