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

class BufferTransport;

/// @brief Identifies a column and both requirements it must meet after materialization.
struct MaterializeRequest {
  SizeType column_idx;           ///< Index of the column to rewrite.
  MaterializationTarget target;  ///< Required codec access and row layout.
};

/// @brief Builds materialization requests with the same target for each named column.
[[nodiscard]] inline std::vector<MaterializeRequest> build_materialize_requests(
  std::vector<SizeType> const& column_indices, MaterializationTarget target)
{
  std::vector<MaterializeRequest> requests;
  requests.reserve(column_indices.size());
  for (SizeType const column_idx : column_indices) {
    requests.push_back(MaterializeRequest{column_idx, target});
  }
  return requests;
}

/**
 * @brief A streaming operator that relocates and/or materializes selected columns of each chunk.
 *
 * `execute()` runs three phases over the chunk, in order:
 *
 *  1. Relocate: selected buffers outside the execution GPU are copied into `mr` through the
 *     transport. Buffers already on that GPU pass through, even from another allocator. Encodings
 *     and shared position lists are preserved. Borrowed storage still needs its original owner.
 *  2. Resolve: `Column::materialize()` rewrites each requested column until it reaches that
 *     column's codec-access and row-layout target. The resulting buffers are allocated from `mr`.
 *  3. Gather varlen: selected resolved STRING columns compact their referenced long-string bytes
 *     into owning storage and rewrite their offsets. This is an explicit ownership operation;
 *     resolving StringView words alone leaves their varlen buffer unchanged.
 *
 * A column may appear in multiple sets; the varlen set must be a subset of the materialize set, and
 * only a column materialized to dense plain values can be gathered. Relocation runs first, so later
 * phases consume any device-local copy. Every newly allocated buffer uses `mr`. Columns absent from
 * all three sets pass through unchanged.
 *
 * This trades a copy/gather now for cheaper repeated access later -- for example a join key read
 * once per build row and again on every probe match, or a groupby key hashed and compared many
 * times. None of the phases changes a column's logical values or row count.
 */
class MaterializeOperator : public Operator {
 public:
  /**
   * @brief Constructs a materialize operator with separate relocation, materialize, and varlen
   * sets.
   *
   * @param[in] relocation_requests Column buffers to make local to the execution GPU before the
   *                                materialize pass. New storage is allocated from `mr`.
   * @param[in] materialize_requests Columns to rewrite and the target each one's consumer needs.
   * @param[in] gather_varlen_columns Subset of the plain-dense targets in
   *                                  `materialize_requests` whose STRING storage must become
   *                                  self-contained.
   * @param[in] transport Borrowed transfer backend that must outlive this operator. Null uses the
   *                      compatibility CUDA backend.
   */
  explicit MaterializeOperator(std::vector<BufferRelocationRequest> relocation_requests,
                               std::vector<MaterializeRequest> materialize_requests,
                               std::vector<SizeType> gather_varlen_columns = {},
                               BufferTransport const* transport            = nullptr);

  /**
   * @brief Relocates, resolves, then gathers varlen for the configured columns in place.
   *
   * @param[in]  input  The input table (consumed by the call).
   * @param[out] output The input table with the configured columns relocated and/or materialized.
   * @param[in]  stream CUDA stream on which the copies and gather kernels are launched.
   * @param[in]  mr     Device memory resource used for relocated and materialized buffers.
   *
   * @return Always returns OperatorState::finished.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  std::vector<BufferRelocationRequest> relocation_requests_;
  std::vector<MaterializeRequest> materialize_requests_;
  std::vector<SizeType> gather_varlen_columns_;
  BufferTransport const* transport_;
};

}  // namespace dbcompiler
