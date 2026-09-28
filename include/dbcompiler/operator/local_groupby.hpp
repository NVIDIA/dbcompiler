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
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <memory>
#include <vector>

namespace dbcompiler {

/**
 * @brief Compiled local-groupby fragments linked with precompiled groupby kernels.
 *
 * Takes the hash, equality, aggregate, and extract fragments via NVRTC (C++ source ctors) or
 * libNVVM (LLVM bitcode ctors, the codegen path); the compiled code can be shared across multiple
 * LocalGroupbyOperator instances. The five required sources must define:
 * @code
 * extern "C" __device__ uint32_t row_hash(
 *     ColumnLayout const* cols, void const* shared_base, SizeType local_idx, SizeType global_idx);
 * extern "C" __device__ uint32_t row_equal(
 *     ColumnLayout const* lhs_cols, void const* shared_base, SizeType lhs_local_idx,
 *     SizeType lhs_global_idx, ColumnLayout const* rhs_cols, SizeType rhs_global_idx);
 * extern "C" __device__ void aggregate_init(void* state);
 * extern "C" __device__ void aggregate_update(
 *     void* state, ColumnLayout const* cols, void const* shared_base, SizeType local_idx,
 *     SizeType global_idx);
 * extern "C" __device__ void aggregate_extract(
 *     ColumnLayout const* input_cols, SizeType input_global_idx, void const* state,
 *     void* const* output_cols, SizeType output_row_idx, uint16_t chunk_idx);
 * @endcode
 * `row_hash` and `row_equal` define the grouping key. `aggregate_update` folds one input row into
 * the state and must be atomic-safe when multiple threads update the same group. The
 * `aggregate_extract` fragment writes a complete output row: key columns first, then aggregate
 * columns. For LocalGroupbyOperator, `chunk_idx` is always 0.
 *
 * The filtered constructor additionally links a source defining
 * `filter_predicate(cols, shared_base, local_idx, global_idx)`. Only rows for which the predicate
 * returns nonzero participate in the groupby. Constructors with `use_preagg=true` also link the two
 * shared-memory preaggregation kernels used by LocalGroupbyOperator's low-cardinality fast path.
 * `use_dict_preagg=true` additionally links the dict-key preaggregation aggregate kernel in its
 * own link unit. It requires `use_preagg=true` because execute() falls back to the generic
 * preaggregation kernels when the dict fast path does not apply to a chunk.
 *
 * The dict kernel's presence is the only signal LocalGroupbyOperator uses to attempt the dict
 * fast path -- dictionary encoding is not detectable from the input columns at execute() time (a
 * dict column's codes pos_list is structurally identical to a filter selection vector). The
 * caller must therefore guarantee that every key column of every operator sharing the container
 * is dictionary-encoded (`DICT` or `DICT_FOR_BITPACK`) before passing `use_dict_preagg=true`.
 * Enabling it for other keys makes the dict kernel misread raw key values as dictionary codes
 * and silently corrupt results whenever a chunk passes the cardinality threshold.
 *
 * TMA preloading is configured per phase when the fragments are emitted, and the container is
 * the authority operators stage from. The mapping set (keys and filter inputs) is read by the
 * `row_hash`, `row_equal`, and `filter_predicate` fragments. The aggregate set (measures) is read
 * by `aggregate_update` alone.
 */
class LocalGroupbyCodeContainer : public CodeContainer {
 public:
  /**
   * @brief Captures unfiltered local-groupby fragments to compile via NVRTC.
   *
   * @param[in] hasher_source     NVRTC source defining `row_hash`.
   * @param[in] comparator_source NVRTC source defining 32-bit `row_equal`.
   * @param[in] init_source       NVRTC source defining `aggregate_init`.
   * @param[in] update_source     NVRTC source defining `aggregate_update`.
   * @param[in] extract_source    NVRTC source defining `aggregate_extract`.
   * @param[in] use_preagg        Whether to link the local preaggregation kernels.
   * @param[in] use_dict_preagg   Whether to also link the dict-key preaggregation aggregate
   *                              kernel. Requires `use_preagg`.
   */
  LocalGroupbyCodeContainer(NvrtcSource hasher_source,
                            NvrtcSource comparator_source,
                            NvrtcSource init_source,
                            NvrtcSource update_source,
                            NvrtcSource extract_source,
                            bool use_preagg      = false,
                            bool use_dict_preagg = false);

  /**
   * @brief Captures filtered local-groupby fragments to compile via NVRTC.
   *
   * The filter source must define
   * `uint32_t filter_predicate(ColumnLayout const* cols, void const* shared_base,
   * unsigned int local_idx, unsigned int global_idx)`, matching FilterOperator's predicate
   * contract.
   *
   * @param[in] hasher_source     NVRTC source defining `row_hash`.
   * @param[in] comparator_source NVRTC source defining 32-bit `row_equal`.
   * @param[in] init_source       NVRTC source defining `aggregate_init`.
   * @param[in] update_source     NVRTC source defining `aggregate_update`.
   * @param[in] extract_source    NVRTC source defining `aggregate_extract`.
   * @param[in] filter_source     NVRTC source defining 32-bit `filter_predicate`.
   * @param[in] use_preagg        Whether to link the local preaggregation kernels.
   * @param[in] use_dict_preagg   Whether to also link the dict-key preaggregation aggregate
   *                              kernel. Requires `use_preagg`.
   */
  LocalGroupbyCodeContainer(NvrtcSource hasher_source,
                            NvrtcSource comparator_source,
                            NvrtcSource init_source,
                            NvrtcSource update_source,
                            NvrtcSource extract_source,
                            NvrtcSource filter_source,
                            bool use_preagg      = false,
                            bool use_dict_preagg = false);

  /**
   * @brief Captures unfiltered local-groupby bitcode fragments for compilation by libNVVM.
   *
   * Each source is a separate module defining one fragment symbol. `emit_local_groupby()` produces
   * this layout.
   *
   * @param[in] hasher_source     Bitcode defining `row_hash`.
   * @param[in] comparator_source Bitcode defining 32-bit `row_equal`.
   * @param[in] init_source       Bitcode defining `aggregate_init`.
   * @param[in] update_source     Bitcode defining `aggregate_update`.
   * @param[in] extract_source    Bitcode defining `aggregate_extract`.
   * @param[in] use_preagg        Whether to link the local preaggregation kernels.
   * @param[in] use_dict_preagg   Whether to also link the dict-key preaggregation aggregate
   *                              kernel. Requires `use_preagg`.
   */
  LocalGroupbyCodeContainer(NvvmSource hasher_source,
                            NvvmSource comparator_source,
                            NvvmSource init_source,
                            NvvmSource update_source,
                            NvvmSource extract_source,
                            bool use_preagg      = false,
                            bool use_dict_preagg = false);

  /**
   * @brief Captures filtered local-groupby bitcode fragments for compilation by libNVVM.
   *
   * Each source is a separate module defining one fragment symbol. `filter_source` adds the
   * predicate applied before aggregation.
   *
   * @param[in] hasher_source     Bitcode defining `row_hash`.
   * @param[in] comparator_source Bitcode defining 32-bit `row_equal`.
   * @param[in] init_source       Bitcode defining `aggregate_init`.
   * @param[in] update_source     Bitcode defining `aggregate_update`.
   * @param[in] extract_source    Bitcode defining `aggregate_extract`.
   * @param[in] filter_source     Bitcode defining 32-bit `filter_predicate`.
   * @param[in] use_preagg        Whether to link the local preaggregation kernels.
   * @param[in] use_dict_preagg   Whether to also link the dict-key preaggregation aggregate
   *                              kernel. Requires `use_preagg`.
   */
  LocalGroupbyCodeContainer(NvvmSource hasher_source,
                            NvvmSource comparator_source,
                            NvvmSource init_source,
                            NvvmSource update_source,
                            NvvmSource extract_source,
                            NvvmSource filter_source,
                            bool use_preagg      = false,
                            bool use_dict_preagg = false);

  /**
   * @brief Returns the compiled aggregate-state init kernel.
   */
  [[nodiscard]] CUfunction init_kernel() const;

  /**
   * @brief Returns the compiled local accumulate kernel.
   */
  [[nodiscard]] CUfunction accumulate_kernel() const;

  /**
   * @brief Returns the compiled hash-table extract kernel.
   */
  [[nodiscard]] CUfunction extract_kernel() const;

  /**
   * @brief Returns the preaggregation mapping kernel, or nullptr when preagg is disabled.
   */
  [[nodiscard]] CUfunction preagg_mapping_kernel() const;

  /**
   * @brief Returns the preaggregation aggregate kernel, or nullptr when preagg is disabled.
   */
  [[nodiscard]] CUfunction preagg_aggregate_kernel() const;

  /**
   * @brief Returns the dict-encoding preaggregation aggregate kernel, or nullptr when the
   * container was built without `use_dict_preagg`.
   */
  [[nodiscard]] CUfunction preagg_dict_aggregate_kernel() const;

  /**
   * @brief Returns the input columns the mapping fragments (hash, equality, filter) read from the
   * staged shared-memory tile.
   *
   * This is the set the preaggregation mapping kernel stages.
   */
  [[nodiscard]] std::vector<SizeType> const& mapping_preload_columns() const;

  /**
   * @brief Returns the input columns `aggregate_update` reads from the staged shared-memory tile.
   *
   * This is the set the preaggregation aggregate kernel stages. The non-preaggregation accumulate
   * kernel runs both phases in one pass and stages the union of `mapping_preload_columns` and
   * `aggregate_preload_columns`.
   */
  [[nodiscard]] std::vector<SizeType> const& aggregate_preload_columns() const;

 private:
  // Per-kernel link-unit factories. Each unit gets exactly the JIT fragments its kernel references.
  void add_init_unit(std::vector<NvrtcSource> nvrtc_sources, std::vector<NvvmSource> nvvm_sources);
  void add_accumulate_unit(std::vector<NvrtcSource> nvrtc_sources,
                           std::vector<NvvmSource> nvvm_sources,
                           bool has_filter);
  void add_extract_unit(std::vector<NvrtcSource> nvrtc_sources,
                        std::vector<NvvmSource> nvvm_sources);
  void add_preagg_units(std::vector<NvrtcSource> mapping_nvrtc_sources,
                        std::vector<NvvmSource> mapping_nvvm_sources,
                        std::vector<NvrtcSource> aggregate_nvrtc_sources,
                        std::vector<NvvmSource> aggregate_nvvm_sources,
                        bool has_filter);
  void add_dict_preagg_unit(std::vector<NvrtcSource> nvrtc_sources,
                            std::vector<NvvmSource> nvvm_sources,
                            bool has_filter);

  DeviceKernel init_kernel_{};
  DeviceKernel accumulate_kernel_{};
  DeviceKernel extract_kernel_{};
  DeviceKernel preagg_mapping_kernel_{};
  DeviceKernel preagg_aggregate_kernel_{};
  DeviceKernel preagg_dict_aggregate_kernel_{};
  std::vector<SizeType> mapping_preload_columns_;
  std::vector<SizeType> aggregate_preload_columns_;
};

/**
 * @brief Streaming groupby operator.
 *
 * Each execute() call builds a fresh hash table over one input chunk and returns a partial
 * grouped output table whose schema is `key_column_types ++ output_agg_column_types`.
 *
 * `key_input_column_indices[i]` identifies the input column that backs output key column `i`, or
 * is `no_key_input_column` for a derived fixed-width key. An ordinary mapped input column's
 * DataType must match `key_column_types[i]` when execute() is called. STRING keys always require a
 * mapped source because post-extract varlen fixup must copy or retain bytes from it.
 *
 * finalize() is inherited as a no-op. A single instance is safe to share across worker threads
 * because all mutable buffers are local to execute().
 */
class LocalGroupbyOperator : public Operator {
 public:
  /**
   * @brief Constructs a stateless local groupby operator.
   *
   * `tile_rows` determines how many rows from the staged columns are held in shared memory. For
   * the preaggregation fast path, that preload tile shares the dynamic shared-memory budget with
   * the block-local hash table and aggregate-state storage. `occupancy_floor` controls the
   * dynamic shared-memory budget. If the preload tile consumes that budget, preaggregation is
   * skipped and the operator falls back to the regular global hash-map path.
   *
   * @param[in] code                      Compiled fragments and kernels; must outlive this object.
   * @param[in] agg_state_size            Size in bytes of the opaque aggregate state per group.
   * @param[in] key_input_column_indices  Backing input column or `no_key_input_column` for each
   *                                      output key.
   * @param[in] key_column_types          Schema of the output key columns.
   * @param[in] output_agg_column_types   Schema of the aggregate output columns.
   * @param[in] tile_rows                 Rows per processing tile. Must be a positive multiple of
   *                                      128.
   * @param[in] occupancy_floor           Absolute SM occupancy in (0, 1] to keep reachable when
   *                                      sizing preaggregation shared memory (clamped to what the
   *                                      kernel can achieve given its register/thread use). Lower
   *                                      values allow more dynamic shared memory per block at the
   *                                      cost of resident blocks.
   */
  LocalGroupbyOperator(LocalGroupbyCodeContainer const* code,
                       SizeType agg_state_size,
                       std::vector<SizeType> key_input_column_indices,
                       std::vector<DataType> key_column_types,
                       std::vector<DataType> output_agg_column_types,
                       SizeType tile_rows     = 1024,
                       double occupancy_floor = 0.50);

  /**
   * @brief Groups one input table chunk and emits one partial grouped table.
   *
   * The standard path emits one row per group in the input chunk. The preaggregation fast path
   * may emit multiple rows for the same key; feed that output to GlobalGroupbyOperator when
   * unique final keys are required. Empty input produces an empty table with the configured
   * output schema.
   *
   * @param[in]  input  Input table to group; consumed by the call.
   * @param[out] output Partial grouped table produced by the operator.
   * @param[in]  stream CUDA stream on which all work is launched.
   * @param[in]  mr     Device memory resource used for temporary and output allocations.
   * @return Always returns OperatorState::finished.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  [[nodiscard]] SizeType num_key_columns() const;
  [[nodiscard]] bool is_preagg_enabled() const;

  LocalGroupbyCodeContainer const* code_;
  SizeType agg_state_size_;
  std::vector<SizeType> key_input_column_indices_;
  std::vector<DataType> key_column_types_;
  std::vector<DataType> output_agg_column_types_;
  // Union of the container's mapping and aggregate preload sets, staged by the
  // non-preaggregation accumulate kernel, which runs both phases in one pass.
  std::vector<SizeType> union_preload_columns_;
  SizeType tile_rows_;
  double occupancy_floor_;
};

}  // namespace dbcompiler
