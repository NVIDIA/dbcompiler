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
#include <dbcompiler/io/nvcomp_parquet.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/runtime/scan_work_queue.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace dbcompiler {

namespace io {
class IOCache;
}  // namespace io

/**
 * @brief Source operator that streams Parquet files from disk in row-group partitions.
 *
 * Unlike `TableScanOperator`, which dispenses views over in-memory partitions, this operator
 * performs I/O and decoding during query execution: each `execute()` call reads from the
 * NVCOMP-parquet files with `pread` into pinned host memory, copies the compressed bytes to the
 * device, and decompresses them there with nvCOMP. The emitted partition is an owning, dense
 * `Table` allocated from the `mr` passed to `execute()`. When a node-local I/O cache is enabled,
 * chunk bytes and their parsed layouts come from the cache instead, so repeated scans skip the disk
 * read and the host-side parse.
 *
 * Each `execute()` call emits exactly one row group as one partition, so the files' row-group
 * size decides the streaming granularity. Row groups are never split or packed together.
 */
class ParquetScanOperator : public Operator {
 public:
  /**
   * @brief Constructs a scan over the Parquet files registered in the catalog as `table_name`.
   *
   * @param[in] catalog    Catalog holding the table. Must outlive this operator.
   * @param[in] table_name Name of the table to scan.
   * @param[in] projection Column indices to emit. Must be non-empty and contain in-range
   *                       indices into the registered schema in the catalog.
   * @param[in] staging_mr Pinned memory resource the scan's staging buffers come from.
   * @param[in] work       Shared row-group assignment. When omitted, creates a standalone
   *                       assignment for the current GPU.
   *
   * @throw LogicError if the table is not file-backed, the projection is invalid, or a backing
   *        file cannot be opened.
   */
  ParquetScanOperator(Catalog const* catalog,
                      std::string table_name,
                      std::vector<SizeType> projection,
                      rmm::host_device_async_resource_ref staging_mr,
                      std::optional<ScanWork> work = std::nullopt,
                      io::IOCache* cache           = nullptr);

  ~ParquetScanOperator() override;

  /**
   * @brief Reads, decompresses, and emits the next partition.
   *
   * `input` must be null (this is a source operator). The output table owns freshly decoded
   * device buffers allocated from `mr`. All device work runs on `stream`. Returns `has_more_output`
   * while partitions remain and `finished` otherwise (with `output` set to nullptr once
   * exhausted).
   *
   * @param[in]  input  Must be null (source operator).
   * @param[out] output The emitted partition, or nullptr when exhausted.
   * @param[in]  stream CUDA stream for all copies, decompression, and kernels.
   * @param[in]  mr     Device memory resource for the output table and decode scratch.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  // Decodes one projected column of one row group into an owning dense device column.
  [[nodiscard]] std::unique_ptr<Column> decode_column(SizeType row_group_idx,
                                                      std::size_t projection_idx,
                                                      rmm::cuda_stream_view stream,
                                                      rmm::device_async_resource_ref mr);

  io::FileTableMetadata const* metadata_;  ///< Owned by the catalog.
  std::unique_ptr<io::IOCache> private_cache_;
  io::IOCache* cache_;                  ///< Node-local chunk cache, or null when disabled.
  std::vector<DataType> column_types_;  ///< Types of the projected columns, projection order.
  std::vector<SizeType> projection_;
  /// One open descriptor per backing file, empty when `cache_` is set: cache loads open their own.
  std::vector<int> file_descriptors_;

  /// Pinned memory resource the staging scratch buffers are allocated from.
  rmm::host_device_async_resource_ref staging_mr_;

  ScanWork work_;
  std::optional<CpuNumaNodeId> host_node_;
};

}  // namespace dbcompiler
