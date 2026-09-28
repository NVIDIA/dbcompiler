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
#include <dbcompiler/primitive/hash_map.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace dbcompiler {

/**
 * @brief Which logical side (left or right) a build operator hashes.
 *
 * The join exposes hashers in logical order (`row_hash_left` / `row_hash_right`); the build code
 * container routes the chosen side into the build kernel's fixed `row_hash_build` symbol.
 * Build-left semi joins hash the left table; build-right semi and distinct-key inner joins hash the
 * right.
 */
enum class JoinBuildSide { left, right };

/**
 * @brief Compiled join build fragment linked with the precompiled multimap build kernel.
 *
 * The caller's build-side logical hasher (`row_hash_left` for build-left, `row_hash_right` for
 * build-right / distinct-inner) is routed into the kernel's `row_hash_build` symbol via a
 * generated shim. The build kernel does not use `row_predicate` -- it is a multimap and performs
 * no key comparison.
 */
class JoinBuildCodeContainer : public CodeContainer {
 public:
  /**
   * @brief Captures the build hasher to compile and link with the multimap build kernel.
   *
   * @param[in] build_hasher Source defining the build-side logical hasher: `row_hash_left` when
   *                         `build_side == left`, or `row_hash_right` when `build_side == right`.
   * @param[in] build_side   Which logical side this build hashes; selects the hasher symbol routed
   *                         into the kernel's `row_hash_build`.
   */
  JoinBuildCodeContainer(NvrtcSource build_hasher, JoinBuildSide build_side);

  /**
   * @brief Captures an LLVM bitcode build hasher and links it with the multimap build kernel.
   */
  JoinBuildCodeContainer(NvvmSource build_hasher, JoinBuildSide build_side);

  /**
   * @brief Returns the compiled multimap build kernel.
   */
  [[nodiscard]] CUfunction build_kernel() const;

 private:
  void resolve_kernels(LTOIRModule const& module);

  DeviceKernel build_kernel_{};
};

/**
 * @brief Abstract sink that buffers build chunks and builds the join hash table over them.
 *
 * Holds the machinery common to both build layouts: execute() buffers each build chunk, and
 * finalize() sizes one open-addressed hash table for the combined build row count
 * (`capacity = 2 * total_build_rows + 1`) and inserts every build row as a multimap (no dedup). How
 * the buffered chunks are turned into one slot-addressable column set differs by layout and is the
 * one customization point, `build_hash_table()`, implemented by the two concrete subclasses:
 *   * JoinBuildMultiChunkOperator keeps the chunks separate and tags each slot with its chunk
 *     (used by the semi-join variants, whose build columns are never emitted or emitted per chunk).
 *   * JoinBuildConcatenateOperator merges the chunks into one contiguous table and builds over it
 *     (used by inner joins, whose output pairs probe rows with build rows that may
 *     match from any chunk under one position list).
 *
 * The multi-chunk layout preserves each buffered column's position list. Its hash and predicate
 * fragments must therefore handle that indirection, either after explicit materialization or by
 * resolving the position list themselves. The concatenate layout instead resolves every position
 * list while merging the chunks, so its fragments always address dense columns directly.
 */
class JoinBuildOperator : public Operator {
 public:
  /**
   * @brief Buffers one build chunk for finalize().
   *
   * `output` is set to nullptr. Null chunks are ignored. Safe to call concurrently. Throws if
   * finalize() already ran.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) final;

  /**
   * @brief Builds the hash table over all buffered chunks. Single-use.
   *
   * Not thread-safe with execute(): callers must ensure no execute() call is in flight when
   * finalize() starts.
   */
  void finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) final;

  /**
   * @brief Releases the probe lookup structures while preserving the build rows.
   *
   * Call only after `finalize()` and after every probe using this build has finished. The
   * hash-table slots and Bloom filter are freed, and their reported sizes become zero. Buffered
   * chunks or the concatenated build table, the build-row count, and output metadata remain
   * available because previously produced tables may still reference the build rows.
   *
   * After this call, `slots()` throws and the lookup accessors must not be used to launch another
   * probe.
   */
  void release_execution_state() override;

  /**
   * @brief Returns the device pointer to the finalized hash-table slots.
   *
   * @return Pointer to the first hash-table slot, valid until lookup-state release or destruction.
   *
   * @throw LogicError if `finalize()` has not completed or `release_execution_state()` has already
   *        released the slots.
   */
  [[nodiscard]] hash_map::Slot const* slots() const;

  /**
   * @brief Returns the hash-table capacity.
   *
   * @return Number of slots after finalization, or zero before finalization or after releasing the
   *         lookup state.
   */
  [[nodiscard]] SizeType capacity() const;

  /**
   * @brief Total number of build rows inserted into the hash table.
   */
  [[nodiscard]] SizeType total_build_rows() const;

  /**
   * @brief Column indices of the build columns emitted, in output order. Empty for build-right
   * semi, which never emits build columns.
   */
  [[nodiscard]] std::vector<SizeType> const& build_output_column_indices() const;

  /**
   * @brief Declared types of the emitted build columns, parallel to
   * `build_output_column_indices()`.
   */
  [[nodiscard]] std::vector<DataType> const& build_output_column_types() const;

  /**
   * @brief Returns the finalized Bloom filter, if one remains available.
   *
   * @return Device pointer to the Bloom filter words, or `nullptr` when the filter is disabled, the
   *         build has not been finalized, the build is empty, or `release_execution_state()` has
   *         released it. A non-null pointer remains valid until lookup-state release or
   *         destruction.
   */
  [[nodiscard]] uint32_t const* bloom_filter() const;

  /**
   * @brief Returns the number of 32-bit Bloom filter words.
   *
   * @return Zero before finalization, when the filter is disabled, when the build is empty, or
   * after releasing the lookup state.
   */
  [[nodiscard]] SizeType bloom_num_words() const;

  JoinBuildOperator(JoinBuildOperator const&)            = delete;
  JoinBuildOperator& operator=(JoinBuildOperator const&) = delete;

 protected:
  /**
   * @brief Constructs the shared build state.
   *
   * @param[in] code                        Compiled build fragment and kernel; must outlive this.
   * @param[in] build_output_column_indices Column indices of the build columns emitted (empty when
   *                                        the build side is never emitted, i.e. build-right semi).
   * @param[in] build_output_column_types   Expected type of each emitted build column; validated
   *                                        against every chunk. Size must match the indices.
   * @param[in] enable_bloom_filter         When true, finalize() also builds a Bloom filter over
   * the build keys so probes can reject non-matching rows before the hash-table walk. The filter is
   * auto-sized at finalize from the build row count (see `alloc_bloom_filter`).
   */
  JoinBuildOperator(JoinBuildCodeContainer const* code,
                    std::vector<SizeType> build_output_column_indices,
                    std::vector<DataType> build_output_column_types,
                    bool enable_bloom_filter);

  /**
   * @brief Subclass hook: insert the buffered chunks into the hash table.
   *
   * Called once by finalize() with all buffered chunks. The implementation fills the shared
   * hash-table state (`slots_`, `capacity_`, `total_build_rows_`), plus any layout-specific
   * addressing state it owns.
   */
  virtual void build_hash_table(std::vector<std::unique_ptr<Table>> buffered,
                                rmm::cuda_stream_view stream,
                                rmm::device_async_resource_ref mr) = 0;

  /**
   * @brief Launches the multimap build kernel over one chunk, tagging slots with `chunk_idx`.
   *
   * No-op when `num_rows` is 0. Inserts each row into the hash map, using the shared
   * `slots_` and `capacity_` that must already be allocated before launch. When the Bloom
   * filter is enabled, `alloc_bloom_filter` must also run first so this kernel can
   * insert each row's key hash into `bloom_filter_`.
   */
  void launch_build_kernel(ColumnLayout const& cols,
                           SizeType num_rows,
                           uint16_t chunk_idx,
                           rmm::cuda_stream_view stream);

  /**
   * @brief Allocates and zeros the Bloom filter.
   *
   * No-op when the filter is disabled or the build is empty (leaving `bloom_filter()` null).
   */
  void alloc_bloom_filter(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr);

  // Shared hash table, sized and filled by build_hash_table() in the subclass.
  std::unique_ptr<rmm::device_uvector<hash_map::Slot>> slots_;
  SizeType capacity_{0};
  SizeType total_build_rows_{0};
  // Optional build-side Bloom filter (null when disabled or empty).
  std::unique_ptr<rmm::device_uvector<uint32_t>> bloom_filter_;
  SizeType bloom_num_words_{0};

 private:
  JoinBuildCodeContainer const* code_;
  // Column indices of the build columns emitted by the build-left emit source and the
  // distinct-inner probe, as direct column references validated against each chunk; empty for
  // build-right semi, which never emits build columns.
  std::vector<SizeType> build_output_column_indices_;
  std::vector<DataType> build_output_column_types_;
  bool enable_bloom_filter_;

  std::mutex chunks_mutex_;
  std::vector<std::unique_ptr<Table>> chunks_;
  bool finalized_{false};
};

/**
 * @brief Build sink that keeps the build chunks separate, addressed per chunk by a slot's
 * chunk_idx.
 *
 * Used by the semi-join variants. finalize() builds the hash table with slots recording each
 * chunk's index, plus device arrays of per-chunk column pointers and `ColumnLayout` descriptors so
 * a probe can read a matched build row from whichever chunk holds it. Build chunks are referenced
 * in place (never copied), so this operator must outlive consumption of any output composed over
 * them.
 */
class JoinBuildMultiChunkOperator : public JoinBuildOperator {
 public:
  /**
   * @brief Constructs a multi-chunk build sink. See JoinBuildOperator for the parameters.
   */
  explicit JoinBuildMultiChunkOperator(JoinBuildCodeContainer const* code,
                                       std::vector<SizeType> build_output_column_indices = {},
                                       std::vector<DataType> build_output_column_types   = {},
                                       bool enable_bloom_filter                          = false);

  /**
   * @brief Number of non-empty build chunks.
   */
  [[nodiscard]] SizeType num_chunks() const;

  /**
   * @brief Non-owning access to build chunk `chunk_idx`.
   */
  [[nodiscard]] Table const* build_chunk(SizeType chunk_idx) const;

  /**
   * @brief Device array of never-preloaded layouts, indexed by a slot's `chunk_idx`.
   *
   * Each layout preserves the corresponding build chunk's compression metadata. Returns nullptr
   * when there are no build chunks.
   */
  [[nodiscard]] ColumnLayout const* chunk_column_layouts() const;

 protected:
  void build_hash_table(std::vector<std::unique_ptr<Table>> buffered,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  std::vector<std::unique_ptr<Table>> built_chunks_;
  std::unique_ptr<rmm::device_uvector<ColumnLayout>> chunk_column_layouts_device_;
};

/**
 * @brief Build sink that merges the build chunks into one contiguous table before building.
 *
 * Used by inner joins. finalize() concatenates the buffered chunks (via `dbcompiler::concatenate`)
 * into one table, then builds the hash table over it. `concatenate` returns a table with dense,
 * plain, and owning columns so the hash and predicate fragments never see a position list through
 * this operator, and the concatenated table outlives the buffered inputs.
 */
class JoinBuildConcatenateOperator : public JoinBuildOperator {
 public:
  /**
   * @brief Constructs a concatenate build sink. See JoinBuildOperator for the parameters.
   *
   * When `append_null_output_row` is true, finalize also creates a projected nullable output table
   * with one trailing NULL row. That row is not inserted into the hash table.
   */
  explicit JoinBuildConcatenateOperator(JoinBuildCodeContainer const* code,
                                        std::vector<SizeType> build_output_column_indices = {},
                                        std::vector<DataType> build_output_column_types   = {},
                                        bool enable_bloom_filter                          = false,
                                        bool append_null_output_row                       = false);

  /**
   * @brief Non-owning access to the concatenated build table.
   */
  [[nodiscard]] Table const* concatenated_build() const;

  /**
   * @brief Returns the projected nullable build output with its trailing synthetic NULL row.
   *
   * @throw LogicError if this build was not configured with `append_null_output_row`.
   */
  [[nodiscard]] Table const* build_output_with_null_row() const;

  /**
   * @brief Never-preloaded ColumnLayout describing the concatenated build table's columns.
   */
  [[nodiscard]] ColumnLayout const& build_column_layout() const;

 protected:
  void build_hash_table(std::vector<std::unique_ptr<Table>> buffered,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  std::unique_ptr<Table> concatenated_build_;
  std::unique_ptr<Table> build_output_with_null_row_;
  ColumnLayout build_column_layout_{};
  bool append_null_output_row_;
};

}  // namespace dbcompiler
