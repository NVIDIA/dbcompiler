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
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace dbcompiler {

// TODO (2 versions -> 1 version): Revise or delete this overload tag once unified to dual-index.
/**
 * @brief Tag selecting the TMA-preload accumulate kernel variant on the NVRTC filtered ctor.
 *
 * The preload ctor has the same five-`NvrtcSource` signature as the plain filtered ctor, so this
 * empty tag disambiguates the two overloads. Fragments compiled for the preload variant must use
 * the dual-index ABI (`local_idx`, `global_idx`); see ReduceCodeContainer's preload ctor.
 */
struct ReducePreloadTag {};

/**
 * @brief Default shared-memory sub-tile size (in rows) for the TMA-preload accumulate path.
 *
 * A sub-tile is the unit a block stages into shared memory per cp.async.bulk; the tradeoff is
 * per-tile barrier/sync overhead (favoring larger tiles) against shared-memory occupancy (favoring
 * smaller tiles). The optimal point is query-dependent -- it grows as fewer or narrower columns are
 * preloaded, or once columns are bit-packed -- so each `ReduceOperator` may override it. The value
 * must be a positive multiple of 128 so that, for 4B/8B elements, every tile slice starts on the
 * 16B boundary cp.async.bulk requires.
 */
constexpr SizeType default_preload_tile_rows = 1024;

/**
 * @brief Compiled reduce aggregate fragments linked with the precompiled reduce kernels.
 *
 * Compiles the four user-provided aggregate fragments (init / update / merge / extract) into LTO
 * IR, then links them with the precompiled reduce kernel LTO IR using nvJitLink to produce
 * ready-to-launch CUDA kernels.
 *
 * The constructor overloads select between the NVRTC and libNVVM compile paths via the
 * argument type. The four fragments must define these symbols (the NVRTC path expects one symbol
 * per source; the NVVM path expects all four in a single bitcode module):
 * @code
 * extern "C" __device__ void aggregate_init(void* aggregate);
 * extern "C" __device__ void aggregate_update(
 *     void const* const* columns, unsigned int row_idx, void* aggregate);
 * extern "C" __device__ void aggregate_merge(void* dst, void const* src);
 * extern "C" __device__ void aggregate_extract(void const* state, void** output_columns);
 * @endcode
 * `aggregate_update` may be invoked concurrently on the same shared-memory state by threads
 * within a block; the user is responsible for atomic-safe updates (e.g. `atomicAdd` or
 * `atomicAdd_block`). `aggregate_merge` may be invoked concurrently on the same device-resident
 * global state by threads in different blocks and across overlapping execute() calls; the user
 * must use device-scope atomicity here. `aggregate_extract` writes the extracted scalars into
 * row 0 of the output columns and is called single-threaded by the framework.
 *
 * Filtered constructor overloads link a filtered accumulate kernel that calls
 * `filter_predicate(columns, row_idx)` per row and only invokes `aggregate_update` when it
 * returns true (filter+aggregate fusion). Overloads without an explicit filter source link a
 * filter-free accumulate kernel, so unfiltered callers do not need to provide or compile a
 * match-all predicate.
 */
class ReduceCodeContainer {
 public:
  /**
   * @brief Compiles four NVRTC sources (one per fragment) and links them with the reduce kernel
   * LTO IR.
   *
   * @param[in] init_source    NVRTC source defining `aggregate_init`.
   * @param[in] update_source  NVRTC source defining `aggregate_update`.
   * @param[in] merge_source   NVRTC source defining `aggregate_merge`.
   * @param[in] extract_source NVRTC source defining `aggregate_extract`.
   */
  ReduceCodeContainer(NvrtcSource init_source,
                      NvrtcSource update_source,
                      NvrtcSource merge_source,
                      NvrtcSource extract_source);

  /**
   * @brief Compiles a single libNVVM bitcode buffer containing all four aggregate symbols and
   * links it with the reduce kernel LTO IR.
   *
   * Use this overload when the fragments are emitted programmatically (e.g. from a query plan):
   * an LLVM module naturally holds all four `aggregate_*` functions, sharing types and decls.
   *
   * @param[in] source LLVM bitcode wrapped as an NvvmSource. Must define all four
   *                   `aggregate_init`, `aggregate_update`, `aggregate_merge`, and
   *                   `aggregate_extract` symbols.
   */
  explicit ReduceCodeContainer(NvvmSource source);

  /**
   * @brief Compiles four NVRTC aggregate fragments and one NVRTC filter fragment, then links
   * them with the reduce kernel LTO IR.
   *
   * This is the filtered counterpart to the 4-argument NVRTC ctor. The filter source must
   * define `bool filter_predicate(void const* const* columns, unsigned int row_idx)` -- the
   * same contract as `filter_kernel.cu`, so a predicate written for FilterOperator can be
   * reused verbatim here.
   *
   * @param[in] init_source    NVRTC source defining `aggregate_init`.
   * @param[in] update_source  NVRTC source defining `aggregate_update`.
   * @param[in] merge_source   NVRTC source defining `aggregate_merge`.
   * @param[in] extract_source NVRTC source defining `aggregate_extract`.
   * @param[in] filter_source  NVRTC source defining `filter_predicate`.
   */
  ReduceCodeContainer(NvrtcSource init_source,
                      NvrtcSource update_source,
                      NvrtcSource merge_source,
                      NvrtcSource extract_source,
                      NvrtcSource filter_source);

  /**
   * @brief Compiles an aggregate libNVVM bitcode buffer and a separate filter libNVVM bitcode
   * buffer, then links them with the reduce kernel LTO IR.
   *
   * The two bitcodes are kept as independent `NvvmSource`s rather than fused into one module
   * so the aggregate emitter and the filter emitter can stay decoupled. Sharing types or
   * helpers between them is not required.
   *
   * @param[in] agg_source     LLVM bitcode defining `aggregate_init`, `aggregate_update`,
   *                           `aggregate_merge`, and `aggregate_extract`.
   * @param[in] filter_source  LLVM bitcode defining `filter_predicate`.
   */
  ReduceCodeContainer(NvvmSource agg_source, NvvmSource filter_source);

  // TODO (2 versions -> 1 version): Revise or delete this preload-only ctor (merges into the
  // filtered ctor) once unified to dual-index.
  /**
   * @brief Compiles four NVRTC aggregate fragments and one NVRTC filter fragment for the
   * TMA-preload accumulate kernel variant, then links them with that kernel's LTO IR.
   *
   * Unlike the plain filtered ctor, the linked kernel stages selected columns into shared memory
   * via cp.async.bulk and invokes the fragments with the preload ABI. The fragments must therefore
   * define:
   * @code
   * bool filter_predicate(ColumnLayout const* cols, CompressionMetadata const* meta,
   *                       void const* shared_base, unsigned local_idx, unsigned global_idx);
   * void aggregate_update(ColumnLayout const* cols, CompressionMetadata const* meta,
   *                       void const* shared_base, unsigned local_idx, unsigned global_idx,
   *                       void* aggregate);
   * @endcode
   * A preloaded column is read from `shared_base` at `local_idx`; a non-preloaded column from its
   * global base at `global_idx`. The set of preloaded columns is supplied separately via
   * `ReduceOperator`.
   *
   * @param[in] init_source    NVRTC source defining `aggregate_init`.
   * @param[in] update_source  NVRTC source defining the dual-index `aggregate_update`.
   * @param[in] merge_source   NVRTC source defining `aggregate_merge`.
   * @param[in] extract_source NVRTC source defining `aggregate_extract`.
   * @param[in] filter_source  NVRTC source defining the dual-index `filter_predicate`.
   */
  ReduceCodeContainer(NvrtcSource init_source,
                      NvrtcSource update_source,
                      NvrtcSource merge_source,
                      NvrtcSource extract_source,
                      NvrtcSource filter_source,
                      ReducePreloadTag);

  /**
   * @brief Returns the JIT compilation timing breakdown.
   */
  [[nodiscard]] JitTimings const& jit_timings() const;

  // TODO (2 versions -> 1 version): Revise or delete is_preload() once unified to dual-index.
  /**
   * @brief Returns whether this container links the TMA-preload accumulate kernel variant.
   */
  [[nodiscard]] bool is_preload() const;

  /**
   * @brief Returns the compiled init kernel function handle.
   */
  [[nodiscard]] CUfunction init_kernel() const;

  /**
   * @brief Returns the compiled accumulate kernel function handle.
   */
  [[nodiscard]] CUfunction accumulate_kernel() const;

  /**
   * @brief Returns the compiled extract kernel function handle.
   */
  [[nodiscard]] CUfunction extract_kernel() const;

  ReduceCodeContainer(ReduceCodeContainer const&)            = delete;
  ReduceCodeContainer& operator=(ReduceCodeContainer const&) = delete;

 private:
  LTOIRModule ltoir_module_;
  CUfunction init_kernel_;
  CUfunction accumulate_kernel_;
  CUfunction extract_kernel_;
  // TODO (2 versions -> 1 version): Revise or delete the is_preload_ flag once unified to
  // dual-index.
  bool is_preload_{false};  ///< True when the preload accumulate-kernel variant is linked.
};

/**
 * @brief Non-grouping aggregation sink operator.
 *
 * Each execute() call atomically folds its input chunk into a single device-resident aggregate
 * state owned by the operator. finalize() runs the user's extract fragment exactly once and
 * returns an owning one-row result table. After finalize() neither execute() nor finalize() may
 * be called again. Concurrent execute() from multiple worker threads on distinct streams is
 * supported; the user's aggregate_merge must use device-scope atomicity.
 */
class ReduceOperator : public Operator {
 public:
  /**
   * @brief Constructs a reduce operator and initializes its aggregate state.
   *
   * Allocates the device-resident aggregate state and runs aggregate_init on it.
   *
   * @param[in] code                Compiled fragments and kernels (must outlive this object)
   * @param[in] agg_state_size      Size in bytes of the opaque aggregate state
   * @param[in] output_column_types Schema of the one-row output table produced by finalize()
   * @param[in] stream              CUDA stream used to initialize the global state
   * @param[in] mr                  Device memory resource used for the aggregate-state allocation
   * @param[in] preload_columns     Input-column indices to stage into shared memory via TMA. Empty
   *                                (the default) selects the plain accumulate path. When non-empty,
   *                                `code` must link the preload kernel variant (see
   *                                ReduceCodeContainer's preload ctor); each execute() then stages
   *                                exactly these columns and reads them at `local_idx`.
   * @param[in] preload_tile_rows   Shared-memory sub-tile size (rows) for the preload path; this is
   *                                the per-query tuning knob. Must be a positive multiple of 128.
   *                                Ignored when `preload_columns` is empty.
   * @param[in] block_size          Preload-kernel thread-block size; per-query tuning knob (dense
   *                                prefers 128, compressed 256). Must be a power of two, a multiple
   *                                of 32, `<= preload_tile_rows`, and
   *                                `<= reduce_internal::block_size_ceiling`. Ignored when
   *                                `preload_columns` is empty.
   */
  ReduceOperator(ReduceCodeContainer const* code,
                 SizeType agg_state_size,
                 std::vector<DataType> output_column_types,
                 rmm::cuda_stream_view stream,
                 rmm::device_async_resource_ref mr,
                 std::vector<SizeType> preload_columns = {},
                 SizeType preload_tile_rows            = default_preload_tile_rows,
                 SizeType block_size                   = 256);

  /**
   * @brief Folds the input table into the operator's global aggregate state.
   *
   * `output` is left null. Returns OperatorState::finished. Safe to call concurrently from
   * multiple worker threads on different streams (the user's aggregate_merge must use
   * device-scope atomicity). Throws if finalize() has already been called.
   *
   * @param[in]  input  Input table to fold (consumed by the call)
   * @param[out] output Always set to nullptr; results are exposed via finalize()
   * @param[in]  stream CUDA stream on which the accumulate kernel is launched
   * @param[in]  mr     Unused (no allocations occur in execute())
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

  /**
   * @brief Runs aggregate_extract on the accumulated state and stores the one-row result
   * internally so it can be retrieved via `release_result()`.
   *
   * Single-use: allocates a fresh one-row owning result table, populates it via the user's
   * aggregate_extract fragment, and stores ownership inside the operator. After this call the
   * operator is finalized and any further `execute()` or `finalize()` call throws.
   *
   * The caller is responsible for ensuring no other `execute()` invocations are in flight on
   * different streams when this method is called.
   *
   * @param[in] stream CUDA stream on which the extract kernel is launched
   * @param[in] mr     Device memory resource used to allocate the result table
   */
  void finalize(rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) override;

  /**
   * @brief Releases the one-row result table produced by `finalize()`.
   *
   * One-shot: ownership of the stored result is transferred to the caller. Throws if
   * `finalize()` has not been called yet or if `release_result()` was already called.
   */
  [[nodiscard]] std::unique_ptr<Table> release_result();

 private:
  /// Stages `preload_columns_` into shared memory and launches the preload accumulate kernel.
  void launch_preload(std::unique_ptr<Table> input,
                      SizeType num_rows,
                      rmm::cuda_stream_view stream,
                      rmm::device_async_resource_ref mr);

  ReduceCodeContainer const* code_;
  SizeType agg_state_size_;
  std::vector<DataType> output_column_types_;
  rmm::device_buffer global_state_;        ///< agg_state_size_ bytes
  std::vector<SizeType> preload_columns_;  ///< Columns to TMA-stage; empty => plain accumulate.
  SizeType preload_tile_rows_;             ///< Per-query shared-memory sub-tile size (rows).
  SizeType block_size_;                    ///< Per-query preload-kernel thread-block size.
  bool finalized_{false};                  ///< Set by finalize(); blocks further execute().
  std::unique_ptr<Table> result_;  ///< Populated by finalize(); moved out by release_result().
};

}  // namespace dbcompiler
