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

#include <dbcompiler/types.hpp>

#include <cuda.h>

#include <filesystem>
#include <string>
#include <utility>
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
 * @brief Performs the one-time JIT compiler setup: caches the device architecture and creates the
 * per-process prelude PCH.
 *
 * Idempotent and thread-safe. It runs automatically on the first fragment compile, or the user can
 * call it explicitly. Requires an initialized CUDA runtime.
 */
void initialize_jit_compiler();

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

/**
 * @brief RAII wrapper for a JIT-compiled CUDA module built from NVRTC/libNVVM sources and
 * precompiled kernel objects.
 *
 * The module build has two phases: source compilation to LTO IR, then nvJitLink plus module load.
 * Callers that want a serial convenience path can pass sources directly to LTOIRModule. Callers
 * that compile sources on worker threads should first produce LTOIRFragment values with
 * compile_to_ltoir(), then pass those fragments to the linking constructor. The loaded module is
 * unloaded on destruction.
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

  // Move-only: copying is deleted, moving transfers ownership of the CUmodule handle.
  LTOIRModule(LTOIRModule const&)            = delete;
  LTOIRModule& operator=(LTOIRModule const&) = delete;

  LTOIRModule(LTOIRModule&& other) noexcept
    : module_{std::exchange(other.module_, nullptr)}, jit_timings_{other.jit_timings_}
  {
  }

  LTOIRModule& operator=(LTOIRModule&& other) noexcept
  {
    if (this != &other) {
      if (module_) { cuModuleUnload(module_); }
      module_      = std::exchange(other.module_, nullptr);
      jit_timings_ = other.jit_timings_;
    }
    return *this;
  }

  /**
   * @brief Looks up a kernel function by name in the loaded module.
   *
   * @param[in] name The kernel function name
   * @return The CUfunction handle
   */
  [[nodiscard]] CUfunction get_function(char const* name) const;

  /**
   * @brief Returns the JIT compilation timing breakdown.
   */
  [[nodiscard]] JitTimings const& jit_timings() const;

 private:
  CUmodule module_{};
  JitTimings jit_timings_{};
};

}  // namespace dbcompiler
