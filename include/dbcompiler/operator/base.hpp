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

#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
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
                                cuda::stream_ref stream,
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
                              cuda::stream_ref /* stream */,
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
  virtual void finalize(cuda::stream_ref /* stream */, rmm::device_async_resource_ref /* mr */) {}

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
class JitCompileService;

/**
 * @brief Where a code container is in its one-time compilation.
 *
 * Every container starts not compiled. Submitting it to a `JitCompileService` makes it compiling.
 * When the submission finishes, the container becomes compiled if every one of its link units
 * linked, and failed otherwise. Both outcomes are final, so a failed container cannot be submitted
 * again.
 */
enum class CompileState : std::uint8_t { not_compiled, compiling, compiled, failed };

/**
 * @brief Represents one nvJitLink invocation where the JIT fragments and kernel objects are linked
 * into one CUDA module.
 *
 * This class is the schedulable unit of JIT compilation. The constructor only captures the inputs.
 * A `JitCompileService` later compiles the sources and links the unit, exactly once, and distinct
 * units may compile concurrently on different worker threads. Units are created and owned by a
 * CodeContainer via add_link_unit().
 */
class LinkUnit {
 public:
  /**
   * @brief Resolves kernel handles from the freshly linked module.
   *
   * Runs exactly once, before the unit is marked compiled, on the compile service worker that
   * links the unit.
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

 private:
  // The container prepares the unit and reads its timings. The compile service compiles the
  // sources, links the unit, and checks the outcome.
  friend class CodeContainer;
  friend class JitCompileService;

  /**
   * @brief Makes the unit's kernels launchable on `device` without compiling or linking again.
   *
   * This is mainly useful for multi-GPU. A loaded CUmodule and the CUfunction handles inside it
   * belong to one GPU's CUDA context and can't be launched on another GPU.
   *
   * Preparing a device that is already prepared does nothing. The calling thread's current device
   * is restored before returning.
   *
   * @param[in] device GPU on which to load the linked module and resolve the kernel handles.
   *
   * @throw LogicError if the unit has not been compiled.
   * @throw NotImplementedError if `device` has a different architecture than the compiling GPU.
   */
  void prepare(GPUDeviceId device) const;

  /**
   * @brief Reports whether the unit has finished compiling.
   *
   * @return True once the unit is linked and its resolve hook has run, false before that.
   */
  [[nodiscard]] bool is_compiled() const;

  /**
   * @brief Reports how long each phase of compiling and linking this unit took.
   *
   * @pre The unit is compiled, as reported by `is_compiled()`.
   *
   * @return The JIT compilation timing breakdown of this unit.
   */
  [[nodiscard]] JitTimings jit_timings() const;

  // One task is created for each captured NVRTC or libNVVM source.
  [[nodiscard]] SizeType num_compile_tasks() const;

  // Compiles source `task_idx` into LTO-IR in the LTO mode, and SASS in the No-LTO mode.
  // Distinct indices write to distinct fragment slots and may run concurrently.
  void run_compile_task(SizeType task_idx);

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
 * A container is compiled once, by submitting it to a `JitCompileService`
 * (runtime/jit_compile_service.hpp), and `compile_state()` reports how far that got.
 */
class CodeContainer {
 public:
  virtual ~CodeContainer() = default;

  CodeContainer(CodeContainer const&)            = delete;
  CodeContainer& operator=(CodeContainer const&) = delete;

  /**
   * @brief Makes the container's kernels launchable on `device` without compiling or linking
   * again.
   *
   * This is mainly useful for multi-GPU. A loaded CUmodule and the CUfunction handles inside it
   * belong to one GPU's CUDA context and can't be launched on another GPU.
   *
   * Preparing a device that is already prepared does nothing. The calling thread's current device
   * is restored before returning.
   *
   * @param[in] device GPU on which to load every link unit's module and resolve the kernel handles.
   *
   * @throw LogicError if the container has not been compiled.
   * @throw NotImplementedError if `device` has a different architecture than the compiling GPU.
   */
  void prepare(GPUDeviceId device) const;

  /**
   * @brief Returns where the container is in its compilation.
   *
   * Safe to call while the container is compiling.
   */
  [[nodiscard]] CompileState compile_state() const;

  /**
   * @brief Returns true once the container is compiled, which means that every link unit linked.
   */
  [[nodiscard]] bool is_compiled() const;

  /**
   * @brief Returns the JIT compilation timing breakdown, summed over the link units.
   *
   * @throw LogicError if the container is not compiled.
   */
  [[nodiscard]] JitTimings jit_timings() const;

  /**
   * @brief Returns the JIT compilation timing breakdown of each link unit, in the order the units
   * were added.
   *
   * @throw LogicError if the container is not compiled.
   */
  [[nodiscard]] std::vector<JitTimings> unit_timings() const;

  /**
   * @brief Returns the names of the precompiled kernel objects that each link unit links, in the
   * order the units were added.
   *
   * The names, such as "project_kernel", tell which kind of operator a unit's code belongs to. The
   * outer vector lines up with `unit_timings()`, and the names are available before compilation.
   */
  [[nodiscard]] std::vector<std::vector<std::string>> unit_kernel_names() const;

  /**
   * @brief Returns a hash of the code this container compiles, for checking that two processes
   * compiled the same plan.
   *
   * Containers that two processes build from the same plan and schema with the same build return
   * the same value. Compiling releases the sources, so call this before submitting the container
   * to a compile service.
   *
   * @throw LogicError if compilation has started.
   */
  [[nodiscard]] std::uint64_t source_fingerprint() const;

 protected:
  CodeContainer() = default;

  /**
   * @brief Creates and takes ownership of one link unit. No compilation happens here.
   *
   * See LinkUnit::ResolveFn for the resolve hook's contract.
   */
  void add_link_unit(std::vector<NvrtcSource> nvrtc_sources,
                     std::vector<NvvmSource> nvvm_sources,
                     std::vector<KernelObject> kernel_objects,
                     LinkUnit::ResolveFn resolve);

 private:
  // JitCompileService claims the container, schedules its units, and records the outcome.
  friend class JitCompileService;

  std::vector<std::unique_ptr<LinkUnit>> units_;
  std::atomic<CompileState> state_{CompileState::not_compiled};
};

}  // namespace dbcompiler
