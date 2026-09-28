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
#include <dbcompiler/runtime/scan_work_queue.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace dbcompiler {

/**
 * @brief Source operator that scans a named in-memory table one partition at a time.
 *
 * The scan granularity is the catalog partition: the loader chooses it by how it splits rows
 * across `Catalog::append_partition` calls. Emitting whole partitions avoids slicing compressed
 * columns, and it keeps every emitted buffer at its allocation base, which operators that use TMA
 * preloading rely on.
 */
class TableScanOperator : public Operator {
 public:
  /**
   * @brief Constructs a table scan over the catalog table `table_name`.
   *
   * @param[in] catalog    Catalog to scan; must outlive this operator.
   * @param[in] table_name Name of the table to scan.
   * @param[in] projection Column indices to emit; must be non-empty and contain in-range
   *                       indices into the registered schema.
   * @param[in] work       Shared partition assignment. When omitted, creates a standalone
   *                       assignment for the current GPU.
   */
  TableScanOperator(Catalog const* catalog,
                    std::string table_name,
                    std::vector<SizeType> projection,
                    std::optional<ScanWork> work = std::nullopt);

  /**
   * @brief Emits the next partition.
   *
   * The output is a non-owning projected view of one whole partition of the catalog table.
   * `input` must be null (this is a source operator). Returns `has_more_output` if more
   * partitions remain after the one just emitted; returns `finished` otherwise (including when
   * no partition was emitted because the scan is already exhausted, in which case `output` is
   * set to nullptr).
   *
   * Safe to call concurrently from multiple threads on distinct streams.
   *
   * @param[in]  input  Must be null (source operator).
   * @param[out] output The emitted partition view, or nullptr when exhausted.
   * @param[in]  stream CUDA stream (unused; accepted for interface compatibility).
   * @param[in]  mr     Device memory resource (unused; accepted for interface compatibility).
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  std::vector<Table const*> partitions_;  ///< Cached partition pointers from the catalog.
  std::vector<SizeType> projection_;
  ScanWork work_;
};

}  // namespace dbcompiler
