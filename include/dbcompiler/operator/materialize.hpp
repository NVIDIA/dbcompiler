/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <memory>
#include <vector>

namespace dbcompiler {

/// @brief Identifies a column and the requirements it must meet after materialization.
struct MaterializeRequest {
  SizeType column_idx;           ///< Index of the column to rewrite.
  MaterializationTarget target;  ///< Required codec access and row layout.
  /// Whether a STRING column also compacts its characters. Requires a plain dense target.
  bool gather_varlen = false;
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
 *  1. Relocate: selected buffers outside the execution GPU are copied into `mr`. Buffers already
 *     on that GPU pass through, even from another allocator. Encodings and shared position lists
 *     are preserved. Borrowed storage still needs its original owner.
 *  2. Resolve: `Column::materialize()` rewrites each requested column until it reaches that
 *     column's codec-access and row-layout target. The resulting buffers are allocated from `mr`.
 *  3. Gather varlen: requests that set `gather_varlen` also compact their STRING column's
 *     referenced long-string bytes into new owning storage and rewrite their offsets. Resolving
 *     StringView words alone leaves their varlen buffer unchanged.
 *
 * A column may appear in both sets. Only a request with a dense plain target can gather varlen.
 * Relocation runs first, so later phases consume any device-local copy. Every newly allocated
 * buffer uses `mr`. Columns absent from both sets pass through unchanged.
 *
 * This trades a copy/gather now for cheaper repeated access later -- for example a join key read
 * once per build row and again on every probe match, or a groupby key hashed and compared many
 * times. None of the phases changes a column's logical values or row count.
 */
class MaterializeOperator : public Operator {
 public:
  /**
   * @brief Constructs a materialize operator with separate relocation and materialize sets.
   *
   * @param[in] relocation_requests Column buffers to make local to the execution GPU before the
   *                                materialize pass. New storage is allocated from `mr`.
   * @param[in] materialize_requests Columns to rewrite, the target each one's consumer needs, and
   *                                 whether each also compacts its STRING characters.
   *
   * @throw LogicError if a relocation request selects no buffers, or if a request gathers varlen
   *        without a dense plain target.
   */
  explicit MaterializeOperator(std::vector<BufferRelocationRequest> relocation_requests,
                               std::vector<MaterializeRequest> materialize_requests);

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
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  std::vector<BufferRelocationRequest> relocation_requests_;
  std::vector<MaterializeRequest> materialize_requests_;
};

}  // namespace dbcompiler
