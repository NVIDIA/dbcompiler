/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/operator/result_sink.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>
#include <dbcompiler/utilities/cuda_event.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda.h>
#include <cuda/stream_ref>

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace dbcompiler {
/**
 * @brief Selects what a global-groupby pipeline endpoint exposes after finalization.
 */
enum class GlobalGroupbyOutputMode {
  materialize,         ///< Extract a compact table available through ResultSink.
  retain_packed_table  ///< Keep the packed key/state table for a dependent probe pipeline.
};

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
 * An empty `init_source` selects key-only grouping. In this mode `aggregate_extract` receives a
 * null state pointer for non-packed keys. Packed keys are unpacked directly.
 *
 * `retain_packed_table` omits the extract link unit and is valid only for the packed-key
 * constructors.
 */
class GlobalGroupbyCodeContainer : public CodeContainer {
 public:
  /**
   * @brief Captures global-groupby fragments to compile via NVRTC.
   *
   * @param[in] hasher_source     NVRTC source defining `row_hash`.
   * @param[in] comparator_source NVRTC source defining `row_equal`.
   * @param[in] init_source       NVRTC source defining `aggregate_init`, empty for key-only
   * grouping.
   * @param[in] update_source     NVRTC source defining `aggregate_update`.
   * @param[in] extract_source    NVRTC source defining `aggregate_extract`.
   */
  GlobalGroupbyCodeContainer(
    NvrtcSource hasher_source,
    NvrtcSource comparator_source,
    NvrtcSource init_source,
    NvrtcSource update_source,
    NvrtcSource extract_source,
    GlobalGroupbyOutputMode output_mode = GlobalGroupbyOutputMode::materialize);

  /**
   * @brief Captures global-groupby fragments with a query-provided packed-key function via NVRTC.
   *
   * `row_pack_source` and `row_unpack_source` define the packed-key interface. Their presence
   * selects the packed key/value global-groupby kernels.
   */
  GlobalGroupbyCodeContainer(
    NvrtcSource hasher_source,
    NvrtcSource comparator_source,
    NvrtcSource row_pack_source,
    NvrtcSource row_unpack_source,
    NvrtcSource init_source,
    NvrtcSource update_source,
    NvrtcSource extract_source,
    GlobalGroupbyOutputMode output_mode = GlobalGroupbyOutputMode::materialize);

  /**
   * @brief Captures global-groupby bitcode fragments for compilation by libNVVM.
   *
   * Each source is a separate module defining one fragment symbol. `emit_global_groupby()`
   * produces this layout.
   *
   * @param[in] hasher_source     Bitcode defining `row_hash`.
   * @param[in] comparator_source Bitcode defining `row_equal`.
   * @param[in] init_source       Bitcode defining `aggregate_init`, empty for key-only grouping.
   * @param[in] update_source     Bitcode defining `aggregate_update`.
   * @param[in] extract_source    Bitcode defining `aggregate_extract`.
   */
  GlobalGroupbyCodeContainer(
    NvvmSource hasher_source,
    NvvmSource comparator_source,
    NvvmSource init_source,
    NvvmSource update_source,
    NvvmSource extract_source,
    GlobalGroupbyOutputMode output_mode = GlobalGroupbyOutputMode::materialize);

  /**
   * @brief Captures global-groupby bitcode with a query-provided packed-key function.
   *
   * `row_pack_source` and `row_unpack_source` define the packed-key interface. Their presence
   * selects the packed key/value global-groupby kernels.
   */
  GlobalGroupbyCodeContainer(
    NvvmSource hasher_source,
    NvvmSource comparator_source,
    NvvmSource row_pack_source,
    NvvmSource row_unpack_source,
    NvvmSource init_source,
    NvvmSource update_source,
    NvvmSource extract_source,
    GlobalGroupbyOutputMode output_mode = GlobalGroupbyOutputMode::materialize);

  /**
   * @brief Returns the compiled aggregate-state init kernel, or nullptr for key-only grouping.
   */
  [[nodiscard]] CUfunction init_kernel() const;

  /**
   * @brief Returns the compiled global accumulate kernel.
   */
  [[nodiscard]] CUfunction accumulate_kernel() const;

  /**
   * @brief Returns the compiled hash-table extract kernel, or null when extraction was omitted.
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

  /**
   * @brief Returns whether the groupby produces distinct keys without aggregate state.
   */
  [[nodiscard]] bool keys_only() const;

  /**
   * @brief Returns the output mode for which the kernel set was linked.
   */
  [[nodiscard]] GlobalGroupbyOutputMode output_mode() const;

 private:
  // Per-kernel link-unit factories. Each unit gets exactly the JIT fragments its kernel references.
  void add_init_unit(std::vector<NvrtcSource> nvrtc_sources, std::vector<NvvmSource> nvvm_sources);
  void add_accumulate_unit(std::vector<NvrtcSource> nvrtc_sources,
                           std::vector<NvvmSource> nvvm_sources);
  void add_extract_unit(std::vector<NvrtcSource> nvrtc_sources,
                        std::vector<NvvmSource> nvvm_sources);

  DeviceKernel init_kernel_{};
  DeviceKernel accumulate_kernel_{};
  DeviceKernel extract_kernel_{};
  std::vector<SizeType> preload_columns_;
  bool kv_together_;
  bool keys_only_;
  GlobalGroupbyOutputMode output_mode_;
};

/**
 * @brief Sink operator that merges one or more grouped or raw chunks into final groups.
 *
 * Chunks arrive through execute(). GlobalGroupbyResultOperator materializes the grouped table,
 * while GlobalGroupbyRetainedOperator keeps a packed table for direct probing by a preaggregated
 * GroupJoin. There are two accumulation modes:
 *
 * - Eager: with packed keys (`code->key_value_together()`) and a nonzero
 *   `cardinality_upper_bound`, the bound sizes the hash table, so each execute() call folds its
 *   chunk into the table and drops it. The slots hold the keys, so no chunk is read again, and
 *   finalize() only extracts.
 * - Deferred: otherwise execute() stores the chunks and finalize() builds the table and
 *   accumulates them. The table is sized from the total row count. Finalization normally extracts
 *   the result, but a preaggregated GroupJoin instead retains a packed table.
 *
 * execute() is thread-safe across worker threads on distinct streams. No execute() call may be in
 * flight when finalize() starts; finalize() orders its own work behind every stream's accumulate
 * kernels.
 *
 * `key_input_column_indices[i]` identifies the input column that backs output key column `i`, or
 * is `no_key_input_column` for a derived fixed-width key. Mapped input indices must be unique.
 * Each mapped column's type must match `key_column_types[i]` for every chunk passed to execute().
 * STRING keys always require a mapped source because final varlen gather resolves extracted string
 * references against the stored source chunks.
 */
class GlobalGroupbyOperator : public Operator {
 protected:
  /**
   * @brief Constructs a global groupby sink.
   *
   * @param[in] code                     Compiled fragments and kernels; must outlive this object.
   * @param[in] agg_state_size           Bytes per group. Must be zero exactly when
   *                                     `code->keys_only()` is true.
   * @param[in] key_input_column_indices Backing input column or `no_key_input_column` for each
   *                                     output key.
   * @param[in] key_column_types         Schema of the output key columns.
   * @param[in] output_agg_column_types  Schema of the aggregate output columns.
   * @param[in] cardinality_upper_bound  Upper bound on the number of distinct groups across all
   *                                     input chunks. Zero uses the total input row count, which
   *                                     must then fit SizeType. Nonzero with packed keys selects
   *                                     eager accumulation.
   * @param[in] tile_rows                Rows per processing tile. Must be a positive multiple of
   *                                     128.
   * @param[in] output_mode              Whether finalize() extracts a result or retains its packed
   *                                     table.
   * @param[in] uses_rle_runs            Whether the input is one row per RLE run.
   * @param[in] agg_state_alignment      Alignment in bytes that the address of every aggregate
   *                                     state must have, either 8 or 16. A state that holds a
   *                                     128-bit value requires 16, and `agg_state_size` must then
   *                                     be a multiple of 16.
   * @pre If nonzero, `cardinality_upper_bound` is no smaller than the number of distinct groups
   *      across all input chunks. Violating this precondition may prevent accumulation from
   *      completing.
   * @pre `retain_packed_table` requires a code container with key/value-together storage.
   */
  GlobalGroupbyOperator(GlobalGroupbyCodeContainer const* code,
                        SizeType agg_state_size,
                        std::vector<SizeType> key_input_column_indices,
                        std::vector<DataType> key_column_types,
                        std::vector<DataType> output_agg_column_types,
                        SizeType cardinality_upper_bound,
                        SizeType tile_rows,
                        GlobalGroupbyOutputMode output_mode,
                        bool uses_rle_runs,
                        SizeType agg_state_alignment);

 public:
  ~GlobalGroupbyOperator() override;

  /**
   * @brief Accepts one input chunk.
   *
   * Eager mode folds the chunk into the hash table on `stream` and releases it; deferred mode
   * stores it for finalize(). Empty and null chunks are ignored. Safe to call concurrently from
   * multiple worker threads on distinct streams. Throws if finalize() has already been called, or
   * if the bound's hash-table capacity exceeds SizeType.
   *
   * @param[in]  input  Grouped or raw input table; consumed by the call.
   * @param[out] output Always set to nullptr; results are exposed via finalize().
   * @param[in]  stream Stream for eager accumulation; unused in deferred mode.
   * @param[in]  mr     Memory resource for the hash table in eager mode; unused in deferred mode.
   * @return Always returns OperatorState::finished.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) override;

  /**
   * @brief Completes the grouping and optionally materializes the final grouped table.
   *
   * Deferred mode builds the hash table and accumulates the stored chunks first; eager mode has
   * already done that. Result-producing instances then extract a table for release_result();
   * preaggregated GroupJoin build instances retain their packed table instead. Single-use: further
   * execute() or finalize() calls throw. No execute() call may be in flight.
   *
   * @throws LogicError if hash-table capacity arithmetic overflows.
   *
   * @param[in] stream CUDA stream on which merge and extract kernels are launched.
   * @param[in] mr     Device memory resource used for temporary and result allocations.
   */
  void finalize(cuda::stream_ref stream, rmm::device_async_resource_ref mr) override;

  void release_execution_state() override;

 protected:
  [[nodiscard]] std::unique_ptr<Table> take_materialized_result();

  /**
   * @brief Returns the packed key/state table retained for a dependent probe pipeline.
   *
   * These accessors are valid after finalize() only in `retain_packed_table` mode. A null slot
   * pointer and zero capacity describe an empty aggregation. A consumer must call
   * wait_for_packed_table() on its stream before launching device work that reads the storage.
   */
  [[nodiscard]] void const* packed_slot_storage() const;
  [[nodiscard]] SizeType packed_slot_capacity() const;
  [[nodiscard]] SizeType aggregate_state_size() const;
  void wait_for_packed_table(cuda::stream_ref stream) const;

 private:
  struct HashTable;

  [[nodiscard]] SizeType num_key_columns() const;
  /// Number of rows or single-key RLE runs processed by the accumulation kernel.
  [[nodiscard]] SizeType accumulation_input_count(Table const& chunk) const;
  /// Number of slots for the bound, or for `total_rows` input units when the bound is zero.
  [[nodiscard]] SizeType hash_table_capacity(std::uint64_t total_rows) const;
  /// Allocates the slots and initializes every aggregate state on `stream`.
  [[nodiscard]] std::unique_ptr<HashTable> make_hash_table(SizeType capacity,
                                                           cuda::stream_ref stream,
                                                           rmm::device_async_resource_ref mr) const;
  /// Launches the accumulate kernel for one chunk. `chunk_layouts` lets the kernel read the
  /// representative rows of earlier chunks and is unused with packed keys.
  void accumulate_chunk(Table const& chunk,
                        uint16_t chunk_idx,
                        ColumnLayoutResult& layout,
                        ColumnLayout const* chunk_layouts,
                        HashTable& table,
                        cuda::stream_ref stream) const;
  /// Writes one output row per occupied slot into a new table of `output_cardinality` rows.
  [[nodiscard]] std::unique_ptr<Table> extract_groups(HashTable const& table,
                                                      SizeType output_cardinality,
                                                      ColumnLayout const* chunk_layouts,
                                                      cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr) const;
  void finalize_eager(cuda::stream_ref stream, rmm::device_async_resource_ref mr);
  void finalize_deferred(cuda::stream_ref stream, rmm::device_async_resource_ref mr);

  GlobalGroupbyCodeContainer const* code_;
  SizeType agg_state_size_;
  SizeType agg_state_alignment_;
  std::vector<SizeType> key_input_column_indices_;
  std::vector<DataType> key_column_types_;
  std::vector<DataType> output_agg_column_types_;
  SizeType cardinality_upper_bound_;
  SizeType tile_rows_;
  std::mutex state_mutex_;  ///< Guards chunks_, the creation of table_, and finalized_.
  std::vector<std::unique_ptr<Table>> chunks_;  ///< Deferred mode: chunks awaiting finalize().
  std::unique_ptr<HashTable> table_;  ///< Eager mode: created by the first non-empty chunk.
  bool finalized_{false};
  std::unique_ptr<Table> result_;
  bool uses_rle_runs_{false};
  bool kv_together_{false};
  bool accumulate_eagerly_{false};
  GlobalGroupbyOutputMode output_mode_{GlobalGroupbyOutputMode::materialize};
  std::optional<CudaEvent> retained_table_ready_;
};

/**
 * @brief Packed-table global-groupby endpoint for a dependent probe pipeline.
 */
class GlobalGroupbyRetainedOperator final : public GlobalGroupbyOperator {
 public:
  GlobalGroupbyRetainedOperator(GlobalGroupbyCodeContainer const* code,
                                SizeType agg_state_size,
                                std::vector<SizeType> key_input_column_indices,
                                std::vector<DataType> key_column_types,
                                std::vector<DataType> output_agg_column_types,
                                bool uses_rle_runs,
                                SizeType cardinality_upper_bound = 0,
                                SizeType tile_rows               = 1024,
                                SizeType agg_state_alignment     = alignof(int64_t));

  using GlobalGroupbyOperator::aggregate_state_size;
  using GlobalGroupbyOperator::packed_slot_capacity;
  using GlobalGroupbyOperator::packed_slot_storage;
  using GlobalGroupbyOperator::wait_for_packed_table;
};

/**
 * @brief Materializing global-groupby endpoint exposed to the runtime as a ResultSink.
 */
class GlobalGroupbyResultOperator final : public GlobalGroupbyOperator, public ResultSink {
 public:
  GlobalGroupbyResultOperator(GlobalGroupbyCodeContainer const* code,
                              SizeType agg_state_size,
                              std::vector<SizeType> key_input_column_indices,
                              std::vector<DataType> key_column_types,
                              std::vector<DataType> output_agg_column_types,
                              bool uses_rle_runs,
                              SizeType cardinality_upper_bound = 0,
                              SizeType tile_rows               = 1024,
                              SizeType agg_state_alignment     = alignof(int64_t));

  [[nodiscard]] std::unique_ptr<Table> release_result() override;
};

}  // namespace dbcompiler
