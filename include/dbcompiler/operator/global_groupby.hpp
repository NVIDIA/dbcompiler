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

#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/result_sink.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <memory>
#include <mutex>
#include <vector>

namespace dbcompiler {

/**
 * @brief Compiled global-groupby fragments linked with precompiled groupby kernels.
 *
 * Takes the hash, equality, aggregate, and extract fragments via NVRTC (C++ source ctor) or
 * libNVVM (LLVM bitcode ctor, the codegen path); the compiled code can be shared across multiple
 * GlobalGroupbyOperator instances.
 *
 * Fragment signatures match LocalGroupbyCodeContainer. `row_hash` and `row_equal` define the
 * grouping key. `aggregate_update` folds one row from the table passed to GlobalGroupbyOperator
 * into the state and must be atomic-safe when multiple threads update the same group. For
 * local-to-global chaining, that usually means `aggregate_update` reads the local partial
 * aggregate columns. `aggregate_extract` writes key columns first, then aggregate columns.
 */
class GlobalGroupbyCodeContainer : public CodeContainer {
 public:
  /**
   * @brief Captures global-groupby fragments to compile via NVRTC.
   *
   * @param[in] hasher_source     NVRTC source defining `row_hash`.
   * @param[in] comparator_source NVRTC source defining `row_equal`.
   * @param[in] init_source       NVRTC source defining `aggregate_init`.
   * @param[in] update_source     NVRTC source defining `aggregate_update`.
   * @param[in] extract_source    NVRTC source defining `aggregate_extract`.
   */
  GlobalGroupbyCodeContainer(NvrtcSource hasher_source,
                             NvrtcSource comparator_source,
                             NvrtcSource init_source,
                             NvrtcSource update_source,
                             NvrtcSource extract_source);

  /**
   * @brief Captures global-groupby fragments with a query-provided packed-key function via NVRTC.
   *
   * `row_pack_source` and `row_unpack_source` define the packed-key interface. Their presence
   * selects the packed key/value global-groupby kernels.
   */
  GlobalGroupbyCodeContainer(NvrtcSource hasher_source,
                             NvrtcSource comparator_source,
                             NvrtcSource row_pack_source,
                             NvrtcSource row_unpack_source,
                             NvrtcSource init_source,
                             NvrtcSource update_source,
                             NvrtcSource extract_source);

  /**
   * @brief Captures global-groupby bitcode fragments for compilation by libNVVM.
   *
   * Each source is a separate module defining one fragment symbol. `emit_global_groupby()`
   * produces this layout.
   *
   * @param[in] hasher_source     Bitcode defining `row_hash`.
   * @param[in] comparator_source Bitcode defining `row_equal`.
   * @param[in] init_source       Bitcode defining `aggregate_init`.
   * @param[in] update_source     Bitcode defining `aggregate_update`.
   * @param[in] extract_source    Bitcode defining `aggregate_extract`.
   */
  GlobalGroupbyCodeContainer(NvvmSource hasher_source,
                             NvvmSource comparator_source,
                             NvvmSource init_source,
                             NvvmSource update_source,
                             NvvmSource extract_source);

  /**
   * @brief Captures global-groupby bitcode with a query-provided packed-key function.
   *
   * `row_pack_source` and `row_unpack_source` define the packed-key interface. Their presence
   * selects the packed key/value global-groupby kernels.
   */
  GlobalGroupbyCodeContainer(NvvmSource hasher_source,
                             NvvmSource comparator_source,
                             NvvmSource row_pack_source,
                             NvvmSource row_unpack_source,
                             NvvmSource init_source,
                             NvvmSource update_source,
                             NvvmSource extract_source);

  /**
   * @brief Returns the compiled aggregate-state init kernel.
   */
  [[nodiscard]] CUfunction init_kernel() const;

  /**
   * @brief Returns the compiled global accumulate kernel.
   */
  [[nodiscard]] CUfunction accumulate_kernel() const;

  /**
   * @brief Returns the compiled hash-table extract kernel.
   */
  [[nodiscard]] CUfunction extract_kernel() const;

  /**
   * @brief Returns the input columns the compiled fragments read from the staged shared-memory
   * tile.
   *
   * This is the set GlobalGroupbyOperator stages via TMA. Empty means the accumulate kernel runs
   * without staging.
   */
  [[nodiscard]] std::vector<SizeType> const& preload_columns() const;

  /**
   * @brief Whether this container links key/value-together kernels, whose per-slot storage
   * contains a packed key followed by its aggregate state.
   */
  [[nodiscard]] bool key_value_together() const;

 private:
  // Per-kernel link-unit factories. Each unit gets exactly the JIT fragments its kernel references.
  void add_init_unit(std::vector<NvrtcSource> nvrtc_sources, std::vector<NvvmSource> nvvm_sources);
  void add_accumulate_unit(std::vector<NvrtcSource> nvrtc_sources,
                           std::vector<NvvmSource> nvvm_sources);
  void add_extract_unit(std::vector<NvrtcSource> nvrtc_sources,
                        std::vector<NvvmSource> nvvm_sources);

  CUfunction init_kernel_{};
  CUfunction accumulate_kernel_{};
  CUfunction extract_kernel_{};
  std::vector<SizeType> preload_columns_;
  bool kv_together_;
};

/**
 * @brief Sink operator that merges one or more grouped or raw chunks into final groups.
 *
 * execute() stores input chunks for finalize(). finalize() builds one hash table over all
 * accumulated chunks, extracts the final result table, and makes it available via
 * release_result(). execute() is thread-safe; callers must ensure no execute() call is in
 * flight when finalize() starts.
 *
 * `key_input_column_indices[i]` identifies the input column that backs output key column `i`, or
 * is `no_key_input_column` for a derived fixed-width key. An ordinary mapped input column's
 * DataType must match `key_column_types[i]` for every chunk passed to execute(). STRING keys always
 * require a mapped source because final varlen gather resolves extracted string references against
 * the stored source chunks.
 */
class GlobalGroupbyOperator : public Operator, public ResultSink {
 public:
  /**
   * @brief Constructs a global groupby sink.
   *
   * @param[in] code                     Compiled fragments and kernels; must outlive this object.
   * @param[in] agg_state_size           Size in bytes of the opaque aggregate state per group.
   * @param[in] key_input_column_indices Backing input column or `no_key_input_column` for each
   *                                     output key.
   * @param[in] key_column_types         Schema of the output key columns.
   * @param[in] output_agg_column_types  Schema of the aggregate output columns.
   * @param[in] cardinality_upper_bound  Upper bound on the number of distinct groups across all
   *                                     input chunks. Zero uses the total input row count.
   * @param[in] tile_rows                Rows per processing tile. Must be a positive multiple of
   *                                     128.
   * @pre If nonzero, `cardinality_upper_bound` is no smaller than the number of distinct groups
   *      across all input chunks. Violating this precondition may prevent `finalize()` from
   *      completing.
   */
  GlobalGroupbyOperator(GlobalGroupbyCodeContainer const* code,
                        SizeType agg_state_size,
                        std::vector<SizeType> key_input_column_indices,
                        std::vector<DataType> key_column_types,
                        std::vector<DataType> output_agg_column_types,
                        SizeType cardinality_upper_bound = 0,
                        SizeType tile_rows               = 1024);

  /**
   * @brief Stores one input chunk for merging during finalize().
   *
   * `output` is set to nullptr. Empty and null chunks are ignored during finalize(). Safe to call
   * concurrently from multiple worker threads on distinct streams. Throws if finalize() has
   * already been called.
   *
   * @param[in]  input  Grouped or raw input table; consumed by the call.
   * @param[out] output Always set to nullptr; results are exposed via finalize().
   * @param[in]  stream Unused by execute(); accepted for Operator interface compatibility.
   * @param[in]  mr     Unused by execute(); accepted for Operator interface compatibility.
   * @return Always returns OperatorState::finished.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

  /**
   * @brief Merges all stored chunks and materializes the final grouped table.
   *
   * Builds one hash table over all non-empty chunks, accumulates rows into it, extracts the final
   * result table, and stores that table for release_result(). Single-use: further execute() or
   * finalize() calls throw. The caller must ensure no execute() calls are in flight.
   *
   * @throws LogicError if hash-table capacity arithmetic overflows.
   *
   * @param[in] stream CUDA stream on which merge and extract kernels are launched.
   * @param[in] mr     Device memory resource used for temporary and result allocations.
   */
  void finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) override;

  /**
   * @brief Releases the result table produced by finalize().
   *
   * One-shot: ownership of the stored result is transferred to the caller. Throws if finalize()
   * has not been called yet or if release_result() was already called.
   */
  [[nodiscard]] std::unique_ptr<Table> release_result() override;

 private:
  [[nodiscard]] SizeType num_key_columns() const;

  GlobalGroupbyCodeContainer const* code_;
  SizeType agg_state_size_;
  std::vector<SizeType> key_input_column_indices_;
  std::vector<DataType> key_column_types_;
  std::vector<DataType> output_agg_column_types_;
  SizeType cardinality_upper_bound_;
  SizeType tile_rows_;
  std::mutex chunks_mutex_;
  std::vector<std::unique_ptr<Table>> chunks_;
  bool finalized_{false};
  std::unique_ptr<Table> result_;
  bool kv_together_{false};
};

}  // namespace dbcompiler
