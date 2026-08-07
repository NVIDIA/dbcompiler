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

#pragma once

#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {

/**
 * @brief Names one column of the input chunk to preload and which of its buffers to relocate.
 */
struct PreloadSpec {
  SizeType column_idx;  ///< Index of the column to preload.
  BufferMask buffers;   ///< Buffers to relocate; must select at least one buffer.
};

/**
 * @brief A streaming operator that stages and/or materializes selected columns of each chunk.
 *
 * `execute()` runs three phases over the chunk, in order:
 *
 *  1. Preload: for each entry in the preload set, the selected buffers of the named column are
 *     relocated into the memory resource `mr`. Residency is tracked per buffer, so only buffers
 *     that live outside `mr` are copied and a buffer already resident there passes through
 *     untouched.
 *  2. Resolve: `Column::materialize()` decodes a delta-bitpacked value stream and removes any
 *     position-list indirection, decoding its indices and gathering the selected data when needed.
 *     The resulting buffers are allocated from `mr`. Sequential streams must be resolved because
 *     generated access cannot read them directly.
 *  3. Gather varlen: selected resolved STRING columns compact their referenced long-string bytes
 *     into owning storage and rewrite their offsets. This is an explicit ownership operation;
 *     resolving StringView words alone leaves their varlen buffer unchanged.
 *
 * A column may appear in multiple sets; the varlen set must be a subset of the resolve set. Because
 * preload runs first, a column that is both preloaded and resolved is gathered from its
 * device-resident copy; every new buffer is allocated from `mr`. Columns absent from all three
 * sets pass through unchanged.
 *
 * This trades a copy/gather now for cheaper repeated access later -- for example a join key read
 * once per build row and again on every probe match, or a groupby key hashed and compared many
 * times. None of the phases changes a column's logical values or row count.
 */
class MaterializeOperator : public Operator {
 public:
  /**
   * @brief Constructs a materialize operator with separate preload, resolve, and varlen sets.
   *
   * @param[in] preload_columns Columns to relocate into the execution memory resource before the
   *                            resolve pass.
   * @param[in] resolve_columns Indices of the columns whose position lists to resolve, in any
   * order.
   * @param[in] gather_varlen_columns Subset of `resolve_columns` whose STRING storage must become
   *                                  self-contained after resolution.
   */
  explicit MaterializeOperator(std::vector<PreloadSpec> preload_columns,
                               std::vector<SizeType> resolve_columns,
                               std::vector<SizeType> gather_varlen_columns = {});

  /**
   * @brief Preloads, resolves, then gathers varlen for the configured columns in place.
   *
   * @param[in]  input  The input table (consumed by the call).
   * @param[out] output The input table with the configured columns preloaded and/or materialized.
   * @param[in]  stream CUDA stream on which the copies and gather kernels are launched.
   * @param[in]  mr     Device memory resource used for the preloaded and materialized buffers.
   *
   * @return Always returns OperatorState::finished.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  std::vector<PreloadSpec> preload_columns_;
  std::vector<SizeType> resolve_columns_;
  std::vector<SizeType> gather_varlen_columns_;
};

}  // namespace dbcompiler
