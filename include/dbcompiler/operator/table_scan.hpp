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

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace dbcompiler {

/**
 * @brief Source operator that scans a named table in fixed-size row chunks.
 */
class TableScanOperator : public Operator {
 public:
  /// Default chunk row budget (200M rows).
  static constexpr SizeType default_chunk_size = 200'000'000;

  /**
   * @brief Constructs a table scan over the catalog table `table_name`.
   *
   * @param[in] catalog    Catalog to scan; must outlive this operator.
   * @param[in] table_name Name of the table to scan.
   * @param[in] projection Column indices to emit; must be non-empty and contain in-range
   *                       indices into the registered schema.
   * @param[in] chunk_size Maximum rows per chunk. A multiple of 128 is recommended so that the
   *                       emitted chunks can be consumed by an operator that uses TMA preloading.
   */
  TableScanOperator(Catalog const* catalog,
                    std::string table_name,
                    std::vector<SizeType> projection,
                    SizeType chunk_size = default_chunk_size);

  /**
   * @brief Emits the next chunk.
   *
   * For deivce-memory input, the output is a non-owning view into one partition of the catalog
   * table. Chunks never cross partition boundaries: every chunk lies entirely within a single
   * partition, and a partition's final chunk may hold fewer than `chunk_size` rows. `input` must be
   * null (this is a source operator). Returns `has_more_output` if more chunks remain after the one
   * just emitted; returns `finished` otherwise (including when no chunk was emitted because the
   * scan is already exhausted, in which case `output` is set to nullptr).
   *
   * Safe to call concurrently from multiple threads on distinct streams.
   *
   * @param[in]  input  Must be null (source operator).
   * @param[out] output The emitted chunk, or nullptr when exhausted.
   * @param[in]  stream CUDA stream (unused; accepted for interface compatibility).
   * @param[in]  mr     Device memory resource (unused; accepted for interface compatibility).
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  struct ChunkDescriptor {
    SizeType partition_idx;  ///< Index into the catalog entry's partition vector.
    SizeType row_start;      ///< Row offset within the partition.
    SizeType num_rows;       ///< Rows in this chunk; <= chunk_size_, possibly smaller for
                             ///< the partition's tail chunk.
  };

  std::vector<Table const*> partitions_;  ///< Cached partition pointers from the catalog.
  std::vector<SizeType> projection_;
  SizeType chunk_size_;
  std::vector<ChunkDescriptor> chunks_;  ///< Flat enumeration of all chunks across all
                                         ///< partitions; built in the constructor.
  std::atomic<SizeType> next_chunk_{0};
};

}  // namespace dbcompiler
