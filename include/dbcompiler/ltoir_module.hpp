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

#include <dbcompiler/runtime/memory_location.hpp>
#include <dbcompiler/types.hpp>

#include <cuda.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace dbcompiler {

/**
 * @brief Timing breakdown for the JIT compilation phases.
 */
struct JitTimings {
  double compile_ms;          ///< Source compilation to LTO IR across NVRTC/libNVVM inputs;
                              ///< deduped fragments contribute zero (charged to the producer)
  double fatbin_load_ms;      ///< Loading the kernel LTO IR object from disk
  double jitlink_ms;          ///< nvJitLink linking of LTO IR inputs
  double module_load_ms;      ///< Loading the linked cubin into a CUDA module
  size_t ltoir_size;          ///< Total LTO IR bytes (sum of NVRTC and NVVM outputs)
  size_t kernel_object_size;  ///< Total size of pre-compiled kernel objects in bytes
  size_t cubin_size;          ///< Size of the linked cubin in bytes
  size_t deduped_fragments;   ///< Fragments served from the batch FragmentCache instead of compiled
  size_t link_count        = 0;  ///< Successful nvJitLink operations
  size_t module_load_count = 0;  ///< Device-specific modules loaded from the shared cubin
};

/**
 * @brief Source code to be compiled to LTO IR via NVRTC.
 */
struct NvrtcSource {
  std::string source;        ///< CUDA source code
  std::string program_name;  ///< Name passed to nvrtcCreateProgram (e.g. "predicate.cu")

  /// Input-column indices the fragment reads from the staged shared-memory tile.
  /// `FragmentBuilder::render()` fills this from the primary side's preload set. A hand-written
  /// source must fill it manually if and only if it reads staged columns; a source that reads
  /// every column from global memory, or reads no columns at all, leaves it empty.
  std::vector<SizeType> preload_columns;
};

/**
 * @brief LLVM bitcode to be compiled to LTO IR via libNVVM.
 *
 * The bitcode must use a version of NVVM IR that the runtime libNVVM accepts. The current
 * conda env pins LLVM 21.1.0 against the libNVVM shipped with CUDA 13.2; see docs/jit.md for the
 * version-pinning rationale.
 */
struct NvvmSource {
  std::vector<char> bitcode;  ///< LLVM bitcode bytes (output of llvm::WriteBitcodeToFile)
  std::string program_name;   ///< Name passed to nvvmAddModuleToProgram (e.g. "predicate.bc")

  /// Input-column indices the fragment reads from the staged shared-memory tile. The LLVM emitters
  /// fill it.
  std::vector<SizeType> preload_columns;
};

/**
 * @brief Precompiled representations of a kernel for the runtime linker.
 */
struct KernelObject {
  std::filesystem::path ltoir_path;       ///< LTO IR object used by the default pipeline
  std::filesystem::path reloc_path;       ///< Relocatable-SASS object used by the no-LTO pipeline
  std::string name;                       ///< Name passed to nvJitLink (e.g. "filter_kernel")
  std::vector<std::string> used_kernels;  ///< Entry points to keep; empty keeps every kernel

  /**
   * @brief Returns the object path for the process-wide JIT mode.
   */
  [[nodiscard]] std::filesystem::path const& path() const;
};

/**
 * @brief LTO IR produced by compiling one NVRTC or libNVVM source.
 *
 * This is used as the intermediate between compile_to_ltoir() and the linking LTOIRModule
 * constructor, so the two stages can run on different threads.
 */
struct LTOIRFragment {
  std::vector<char> data;  ///< LTO IR bytes in LTO mode, relocatable cubin in no-LTO mode
  std::string name;        ///< Name passed to nvJitLink (the source's program_name)
  double compile_ms{0.0};  ///< Host time spent compiling this source; zero for deduped fragments
  bool deduped{false};     ///< True when `data` was copied from a FragmentCache hit
};

/**
 * @brief Caches the device architecture and verifies that the current GPU matches it.
 *
 * Idempotent and thread-safe. Requires an initialized CUDA runtime. Does not initialize NVRTC.
 */
void initialize_jit_compiler();

/**
 * @brief Warms up NVRTC by caching the device architecture and preparing its precompiled header.
 *
 * Optional before compiling CUDA sources to exclude header setup from timing measurements. The
 * first CUDA source compilation otherwise prepares the header on demand. LLVM sources do not
 * need this setup. Idempotent and thread-safe. Requires an initialized CUDA runtime.
 */
void initialize_nvrtc_compiler();

/**
 * @brief Compiles one NVRTC source to LTO IR.
 *
 * Thread-safe: each call uses its own NVRTC program handle, so distinct sources may compile
 * concurrently on different host threads.
 *
 * @param[in] source The CUDA source to compile
 * @return The compiled LTO IR fragment
 */
[[nodiscard]] LTOIRFragment compile_to_ltoir(NvrtcSource const& source);

/**
 * @brief Compiles one libNVVM bitcode buffer to LTO IR. Thread-safe like the NVRTC overload.
 *
 * @param[in] source The LLVM bitcode to compile
 * @return The compiled LTO IR fragment
 */
[[nodiscard]] LTOIRFragment compile_to_ltoir(NvvmSource const& source);

struct LinkedModuleState;
struct KernelState;

/**
 * @brief A kernel with one CUDA function handle per prepared GPU.
 *
 * The linked binary is shared. get() selects the handle for the calling thread's current device.
 * Attributes set before execution are applied to every loaded copy. Keep configuration separate
 * from execution so no function attributes change while kernels are running.
 */
class DeviceKernel {
 public:
  /// An empty handle represents an optional kernel that was not requested. get() returns null.
  DeviceKernel() = default;
  [[nodiscard]] CUfunction get() const;
  void set_attribute(CUfunction_attribute attribute, int value);

 private:
  friend class LTOIRModule;
  DeviceKernel(std::shared_ptr<LinkedModuleState> module, std::shared_ptr<KernelState> kernel);
  std::shared_ptr<LinkedModuleState> module_;
  std::shared_ptr<KernelState> kernel_;
};

/**
 * @brief Links one cubin and loads a separate CUDA module on each prepared GPU.
 *
 * Constructors compile sources if necessary, link once, and load on the current device. prepare()
 * reuses those binary bytes on other identical GPUs. DeviceKernel retains the linked binary and
 * loaded modules. The last owner unloads every module on its owning device.
 */
class LTOIRModule {
 public:
  /**
   * @brief Serially compiles sources, links with kernel objects, and loads the CUDA module.
   *
   * Accepts both NVRTC sources (compiled from CUDA source strings) and libNVVM sources
   * (compiled from LLVM bitcode). All compiled LTO IR outputs are linked together with
   * `kernel_objects` via nvJitLink to produce a single cubin. The two source kinds are
   * typically used exclusively -- callers either pass non-empty `nvrtc_sources` or
   * non-empty `nvvm_sources`, not both -- but mixing is permitted.
   *
   * This constructor compiles every source on the calling thread before linking. For parallel
   * compilation, compile each source with compile_to_ltoir() and use the LTOIRFragment
   * constructor instead.
   *
   * @param[in] nvrtc_sources   NVRTC sources to compile to LTO IR (may be empty)
   * @param[in] nvvm_sources    libNVVM bitcode buffers to compile to LTO IR (may be empty)
   * @param[in] kernel_objects  Mode-specific representations of the precompiled kernels to link
   */
  LTOIRModule(std::vector<NvrtcSource> const& nvrtc_sources,
              std::vector<NvvmSource> const& nvvm_sources,
              std::vector<KernelObject> const& kernel_objects);

  /**
   * @brief Links pre-compiled LTO IR fragments with kernel objects and loads the CUDA module.
   *
   * This constructor does not compile sources. It is the second phase of the parallel path: worker
   * threads compile sources into LTOIRFragment slots, then one thread links the completed
   * fragments with the kernel objects and loads the resulting cubin.
   *
   * @param[in] ltoir_fragments Compiled LTO IR fragments to link (may be empty)
   * @param[in] kernel_objects  Mode-specific representations of the precompiled kernels to link
   */
  LTOIRModule(std::vector<LTOIRFragment> const& ltoir_fragments,
              std::vector<KernelObject> const& kernel_objects);

  ~LTOIRModule();

  LTOIRModule(LTOIRModule const&)                = delete;
  LTOIRModule& operator=(LTOIRModule const&)     = delete;
  LTOIRModule(LTOIRModule&&) noexcept            = default;
  LTOIRModule& operator=(LTOIRModule&&) noexcept = default;

  /// Loads the already linked cubin and resolves kernels on this GPU, at most once.
  /// Preserves the caller's selected device and never recompiles or relinks.
  void prepare(GPUDeviceId device) const;

  /// Registers a kernel for preparation on other GPUs as well as the current device.
  [[nodiscard]] DeviceKernel get_kernel(char const* name) const;

  /**
   * @brief Looks up a kernel function on the current, already prepared device.
   *
   * @param[in] name The kernel function name
   * @return The CUfunction handle
   */
  [[nodiscard]] CUfunction get_function(char const* name) const;

  /**
   * @brief Returns the JIT compilation timing breakdown.
   */
  [[nodiscard]] JitTimings jit_timings() const;

 private:
  std::shared_ptr<LinkedModuleState> state_;
};

}  // namespace dbcompiler
