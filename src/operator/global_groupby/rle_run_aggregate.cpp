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

#include <dbcompiler/error.hpp>
#include <dbcompiler/operator/rle_run_aggregate.hpp>
#include <dbcompiler/plan/tma_preload.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/utilities/helper.hpp>

#include <rmm/device_uvector.hpp>

#include <utility>

namespace dbcompiler {

RleRunAggregateCodeContainer::RleRunAggregateCodeContainer(GlobalGroupbyBitcode bitcode)
{
  DBCOMPILER_EXPECTS(bitcode.uses_rle_runs && bitcode.has_row_pack,
                     "RLE run aggregate requires a packed fixed-width RLE key");
  DBCOMPILER_EXPECTS(!bitcode.run_source.bitcode.empty(),
                     "RLE run aggregate requires a generated run function");
  add_link_unit(
    {},
    {std::move(bitcode.run_source)},
    {KernelObject{
      RLE_RUN_AGGREGATE_LTOIR_PATH, RLE_RUN_AGGREGATE_RELOC_PATH, "rle_run_aggregate_kernel"}},
    [this](LTOIRModule const& module) { kernel_ = module.get_kernel("rle_run_aggregate_kernel"); });
}

RleRunAggregateOperator::RleRunAggregateOperator(RleRunAggregateCodeContainer const* code,
                                                 SizeType key_column_idx,
                                                 std::vector<DataType> key_types,
                                                 std::vector<DataType> aggregate_types)
  : code_{code},
    key_column_idx_{key_column_idx},
    key_types_{std::move(key_types)},
    aggregate_types_{std::move(aggregate_types)}
{
}

OperatorState RleRunAggregateOperator::execute(std::unique_ptr<Table> input,
                                               std::unique_ptr<Table>& output,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  DBCOMPILER_EXPECTS(input != nullptr, "RLE run aggregate requires an input table");
  Column const& key = *input->column(key_column_idx_);
  DBCOMPILER_EXPECTS(key.data_spec().kind() == CodecKind::rle && !key.pos_list(),
                     "RLE run aggregate requires a dense RLE key");
  SizeType num_runs = input->num_rows() == 0 ? 0 : key.data_metadata().rle.num_runs;
  DBCOMPILER_EXPECTS(num_runs <= input->num_rows() && (input->num_rows() == 0 || num_runs > 0),
                     "RLE run aggregate received an invalid run count");
  output = groupby::make_output_table(key_types_, aggregate_types_, num_runs, stream, mr);
  if (num_runs == 0) { return OperatorState::finished; }
  ColumnLayoutResult layout     = input->column_layout({}, default_preload_tile_rows, stream);
  auto output_layout            = output->mutable_column_layout(stream, mr);
  void* const* output_cols      = output_layout->data();
  void* args[]                  = {&layout.cols, &num_runs, &output_cols};
  unsigned int const block_size = 256;
  unsigned int const grid_size  = divide_round_up(num_runs, block_size);
  DBCOMPILER_CU_TRY(cuLaunchKernel(
    code_->kernel(), grid_size, 1, 1, block_size, 1, 1, 0, stream.value(), args, nullptr));
  // Input can include borrowed host buffers; finish reading them before returning ownership.
  stream.synchronize();
  return OperatorState::finished;
}

}  // namespace dbcompiler
