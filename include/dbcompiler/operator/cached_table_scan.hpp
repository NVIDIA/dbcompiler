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
#include <dbcompiler/runtime/device_input_cache.hpp>
#include <dbcompiler/runtime/scan_work_queue.hpp>
#include <dbcompiler/table/column.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace dbcompiler {

/**
 * @brief Latest point at which a cached buffer may still be read.
 */
enum class CachedBufferReleaseClass : std::uint8_t {
  /**
   * @brief Retained while one worker processes its current partition.
   *
   * The pin is released when the same worker stream requests its next partition, or when the scan
   * is finalized for the last partition. Use this class when downstream operators only read the
   * buffer while processing that partition and retain no references to it.
   */
  streaming,

  /**
   * @brief Retained until execution and finalization of the containing pipeline complete.
   *
   * Use this class when an operator may keep the buffer between `execute()` calls or read it during
   * `finalize()`, but the completed pipeline endpoint does not retain a reference afterward.
   */
  pipeline_retained,

  /**
   * @brief Retained after pipeline completion while endpoint storage may still borrow the buffer.
   *
   * The pin is released only when the driver determines that the completed endpoint and all later
   * pipelines that depend on its retained storage can be released. This includes buffers that cross
   * a pipeline boundary through late materialization or remain reachable while the final result is
   * still owned by the final pipeline endpoint and awaiting extraction.
   */
  escaping
};

/// Physical column buffers in the order used by `CachedBufferReleasePolicy`.
inline constexpr std::array<BufferMask, 4> column_buffer_kinds = {
  data_buffer, varlen_buffer, pos_list_buffer, validity_buffer};

/**
 * @brief Cache release policy for one projected column.
 *
 * Each entry corresponds to the buffer at the same position in `column_buffer_kinds`. An empty
 * entry (empty optional) means that buffer is not cached.
 */
using CachedBufferReleasePolicy =
  std::array<std::optional<CachedBufferReleaseClass>, column_buffer_kinds.size()>;

/**
 * @brief Scans catalog partitions and uses cached device buffers when available.
 *
 * Each selected buffer is cached independently. Failed admissions fall back to catalog storage.
 */
class CachedTableScanOperator : public Operator {
 public:
  /**
   * @brief Constructs a cache-aware scan of `table_name`.
   *
   * @param[in] catalog        Catalog that owns the scanned partitions.
   * @param[in] table_name     In-memory table to scan.
   * @param[in] projection     Non-empty list of column indices to emit.
   * @param[in] buffer_release_policies Cache policy for each projected column.
   * @param[in] cache                   Cache serving the copies. Must outlive all returned pins.
   * @param[in] escaping_pins           Escaping pins managed by the driver.
   * @param[in] work                    Shared partition assignment. When omitted, creates a
   *                                    standalone assignment for the current GPU.
   */
  CachedTableScanOperator(Catalog const* catalog,
                          std::string const& table_name,
                          std::vector<SizeType> projection,
                          std::vector<CachedBufferReleasePolicy> buffer_release_policies,
                          DeviceInputCache* cache,
                          CachedColumnPinSet* escaping_pins,
                          std::optional<ScanWork> work = std::nullopt);

  /**
   * @brief Emits the next partition.
   *
   * Cached buffers replace their catalog counterparts when available. The final partition is
   * emitted with `finished`. A later call also returns `finished` with null output.
   *
   * Safe to call concurrently from multiple threads on distinct streams.
   *
   * @param[in]  input  Must be null because this is a source operator.
   * @param[out] output Non-owning partition view, or null when exhausted.
   * @param[in]  stream Stream used for cache copies.
   * @param[in]  mr     Execution resource, which must match the cache's bound resource.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

  /// Releases each worker's final streaming pins.
  void finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) override;

 private:
  std::vector<Table const*> partitions_;
  std::vector<SizeType> projection_;
  std::vector<CachedBufferReleasePolicy> buffer_release_policies_;
  DeviceInputCache* cache_;
  CachedColumnPinSet pipeline_retained_pins_;  ///< Released when the finalized scan is destroyed.
  CachedColumnPinSet streaming_pins_;
  CachedColumnPinSet* escaping_pins_;
  ScanWork work_;
};

}  // namespace dbcompiler
