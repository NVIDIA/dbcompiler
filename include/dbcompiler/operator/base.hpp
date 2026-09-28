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
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace dbcompiler {

/**
 * @brief Return state from an operator output method.
 *
 * Operators return this to indicate whether they have finished the current execute/drain sequence
 * or have more output to emit.
 */
enum class OperatorState {
  has_more_output,  ///< The operator has more output to produce; call the same method again.
  finished          ///< The current execute/drain sequence is complete.
};

/**
 * @brief Abstract base class for operators.
 */
class Operator {
 public:
  Operator()                           = default;
  virtual ~Operator()                  = default;
  Operator(Operator const&)            = delete;
  Operator& operator=(Operator const&) = delete;
  Operator(Operator&&)                 = delete;
  Operator& operator=(Operator&&)      = delete;

  /**
   * @brief Consumes the input table and produces an output table.
   *
   * @param[in]  input  Input table; consumed by the call.
   * @param[out] output Output table produced by the operator.
   * @param[in]  stream CUDA stream on which all work is launched.
   * @param[in]  mr     Device memory resource for any allocations owned by the output.
   * @return            Whether the operator has more output to emit on subsequent calls.
   */
  virtual OperatorState execute(std::unique_ptr<Table> input,
                                std::unique_ptr<Table>& output,
                                rmm::cuda_stream_view stream,
                                rmm::device_async_resource_ref mr) = 0;

  /**
   * @brief Emits output remaining after the input stream is exhausted.
   *
   * Pipeline drivers call this serially after every execute() call has completed. One call may
   * produce at most one output table. Return `has_more_output` to request another call, or
   * `finished` after the final output. A call returning `has_more_output` must produce a non-null
   * output. The final call may produce an output while returning `finished`.
   *
   * A drained output is passed only to operators after this one in the same pipeline. The default
   * implementation emits nothing.
   *
   * @param[out] output Output table, or null when no table is produced.
   * @param[in]  stream CUDA stream on which all work is launched.
   * @param[in]  mr     Device memory resource for any allocations owned by the output.
   * @return            Whether another drain() call is required.
   */
  virtual OperatorState drain(std::unique_ptr<Table>& output,
                              rmm::cuda_stream_view /* stream */,
                              rmm::device_async_resource_ref /* mr */)
  {
    output = nullptr;
    return OperatorState::finished;
  }

  /**
   * @brief Finalize the operator after the input stream is exhausted.
   *
   * Pipeline drivers call this exactly once after drain() finishes. Usually, this is used by sink
   * operators. For example, `ReduceOperator` runs its extract phase so the result becomes
   * retrievable through a sink-specific accessor. `JoinBuildOperator` uses it to insert the build
   * table rows into the hash table.
   *
   * @param[in] stream CUDA stream on which finalization work is launched.
   * @param[in] mr     Device memory resource for any allocations the sink owns.
   */
  virtual void finalize(rmm::cuda_stream_view /* stream */, rmm::device_async_resource_ref /* mr */)
  {
  }

  /**
   * @brief Releases resources needed only while dependent pipelines execute.
   *
   * The runtime may call this at most once after `finalize()` and after every pipeline that uses
   * this endpoint as an execution dependency has finished. The endpoint itself remains alive
   * because a table still borrows its storage or because it holds a result that has not yet been
   * extracted.
   *
   * For example, `JoinBuildOperator` releases its hash-table slots and Bloom filter after all
   * probes finish, while preserving the build rows referenced by join output tables.
   *
   * A subclass must preserve every buffer reachable from previously produced tables and every
   * result still available through `ResultSink` or `BorrowableResultSink`. The default
   * implementation releases nothing.
   */
  virtual void release_execution_state() {}
};

class CodeContainer;
class FragmentCache;

// Forward-declare here to be the friend of LinkUnit and CodeContainer. See runtime/compile.hpp
// for the documentation.
void compile_in_parallel(std::vector<CodeContainer*> const& containers, SizeType num_threads);

/**
 * @brief Represents one nvJitLink invocation where the JIT fragments and kernel objects are linked
 * into one CUDA module.
 *
 * This class is the schedulable unit of JIT compilation. The constructor only captures the inputs
 * and compile() does the work, exactly once. Distinct units may compile concurrently on different
 * host threads. Units are created and owned by a CodeContainer via add_link_unit().
 */
class LinkUnit {
 public:
  /**
   * @brief Resolves kernel handles from the freshly linked module.
   *
   * Runs exactly once, before the unit is marked compiled, on whichever thread performs the
   * unit's link (a worker thread under compile_in_parallel()).
   */
  using ResolveFn = std::function<void(LTOIRModule const&)>;

  /**
   * @brief Captures the inputs of one link.
   *
   * @param[in] nvrtc_sources  CUDA sources to compile into linker fragments; may be empty.
   * @param[in] nvvm_sources   LLVM bitcode to compile into linker fragments; may be empty.
   * @param[in] kernel_objects Precompiled kernel representations to link with the fragments.
   * @param[in] resolve        Hook that resolves kernel handles from the linked module.
   */
  LinkUnit(std::vector<NvrtcSource> nvrtc_sources,
           std::vector<NvvmSource> nvvm_sources,
           std::vector<KernelObject> kernel_objects,
           ResolveFn resolve);

  LinkUnit(LinkUnit const&)            = delete;
  LinkUnit& operator=(LinkUnit const&) = delete;
  LinkUnit(LinkUnit&&)                 = delete;
  LinkUnit& operator=(LinkUnit&&)      = delete;

  /**
   * @brief Compiles, links, and resolves this unit on the calling thread.
   *
   * Sources are compiled one at a time without a fragment cache, so duplicate inputs are compiled
   * independently. Linking begins after every source has compiled. Requires a current CUDA context
   * and throws `LogicError` if the unit is already compiled.
   */
  void compile();

  /// Prepares device-specific modules and handles without compiling or linking again.
  void prepare(GPUDeviceId device) const;

  /**
   * @brief Returns true once the unit is linked and resolved.
   */
  [[nodiscard]] bool is_compiled() const;

  /**
   * @brief Returns the JIT compilation timing breakdown. Only valid once compiled.
   */
  [[nodiscard]] JitTimings jit_timings() const;

 private:
  // compile_in_parallel drives the per-source tasks below directly instead of calling compile().
  friend void compile_in_parallel(std::vector<CodeContainer*> const& containers,
                                  SizeType num_threads);

  // One task is created for each captured NVRTC or libNVVM source.
  [[nodiscard]] SizeType num_compile_tasks() const;

  // Compiles source `task_idx` into the linker representation required by the active JIT mode.
  // Distinct indices write to distinct fragment slots and may run concurrently. A non-null cache
  // shares byte-identical inputs; a null cache always compiles the source.
  void run_compile_task(SizeType task_idx, FragmentCache* fragment_cache);

  // Links the compiled fragments with the active kernel representations, loads the CUDA module,
  // and invokes the resolve hook. All compile tasks must be complete, and the calling thread must
  // have a current CUDA context.
  void link_and_resolve();

  std::vector<NvrtcSource> nvrtc_sources_;  ///< Released by link_and_resolve().
  std::vector<NvvmSource> nvvm_sources_;    ///< Released by link_and_resolve().
  std::vector<KernelObject> kernel_objects_;
  std::vector<LTOIRFragment> ltoir_fragments_;  ///< Compiled fragment slots; released after link.
  ResolveFn resolve_;                           ///< Released by link_and_resolve().
  std::optional<LTOIRModule> ltoir_module_;
};

/**
 * @brief Abstract base class for JIT code containers.
 *
 * A code container owns one or more link units and holds the compiled, ready-to-launch kernels.
 * Derived constructors assemble the units with add_link_unit(), passing each unit exactly the
 * JIT fragments its precompiled kernels reference. The unit's resolve hook stores the kernel
 * handles into the derived container. A derived container also records and is the authority for the
 * set of columns to TMA-preload into the shared tile.
 *
 * The compilation must be run exactly once. There are two ways to compile a code container.
 * Accessors do not guard against use before compilation. `compile()` runs the compilation serially,
 * while compile_in_parallel() (runtime/compile.hpp) runs the compilation and linking in parallel.
 */
class CodeContainer {
 public:
  virtual ~CodeContainer() = default;

  CodeContainer(CodeContainer const&)            = delete;
  CodeContainer& operator=(CodeContainer const&) = delete;

  /**
   * @brief Compiles every link unit serially on the calling thread.
   *
   * Units do not share a fragment cache, so duplicate inputs are compiled independently. Requires
   * a current CUDA context and throws `LogicError` if any unit is already compiled. Distinct
   * containers may be compiled concurrently on separate host threads.
   */
  void compile();

  /// Prepares device-specific modules and handles without compiling or linking again.
  void prepare(GPUDeviceId device) const;

  /**
   * @brief Returns true once every link unit is compiled.
   */
  [[nodiscard]] bool is_compiled() const;

  /**
   * @brief Returns the JIT compilation timing breakdown, summed over the link units. Only valid
   * once compiled.
   */
  [[nodiscard]] JitTimings jit_timings() const;

 protected:
  CodeContainer() = default;

  /**
   * @brief Creates and takes ownership of one link unit. No compilation happens here.
   *
   * See LinkUnit::ResolveFn for the resolve hook's contract.
   */
  LinkUnit& add_link_unit(std::vector<NvrtcSource> nvrtc_sources,
                          std::vector<NvvmSource> nvvm_sources,
                          std::vector<KernelObject> kernel_objects,
                          LinkUnit::ResolveFn resolve);

 private:
  // compile_in_parallel schedules units_ directly instead of calling compile().
  friend void compile_in_parallel(std::vector<CodeContainer*> const& containers,
                                  SizeType num_threads);

  std::vector<std::unique_ptr<LinkUnit>> units_;
};

}  // namespace dbcompiler
