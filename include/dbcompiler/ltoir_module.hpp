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
  double nvrtc_compile_ms;    ///< NVRTC compilation to LTO IR (0 when no NVRTC sources)
  double nvvm_compile_ms;     ///< libNVVM compilation to LTO IR (0 when no NVVM sources)
  double fatbin_load_ms;      ///< Loading the kernel LTO IR object from disk
  double jitlink_ms;          ///< nvJitLink linking of LTO IR inputs
  double module_load_ms;      ///< Loading the linked cubin into a CUDA module
  size_t ltoir_size;          ///< Total LTO IR bytes (sum of NVRTC and NVVM outputs)
  size_t kernel_object_size;  ///< Total size of pre-compiled kernel objects in bytes
  size_t cubin_size;          ///< Size of the linked cubin in bytes
};

/**
 * @brief Source code to be compiled to LTO IR via NVRTC.
 */
struct NvrtcSource {
  std::string source;        ///< CUDA source code
  std::string program_name;  ///< Name passed to nvrtcCreateProgram (e.g. "predicate.cu")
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
};

/**
 * @brief A pre-compiled kernel LTO IR object file on disk.
 */
struct KernelObject {
  std::filesystem::path path;  ///< Path to the LTO IR object file
  std::string name;            ///< Name used when adding to nvJitLink (e.g. "filter_kernel")
};

/**
 * @brief RAII wrapper for a JIT-compiled CUDA module built from NVRTC/libNVVM sources and LTO IR
 * objects.
 *
 * Compiles the given NVRTC/libNVVM sources to LTO IR, reads the kernel object files from disk,
 * links everything with nvJitLink, and loads the resulting cubin into a CUmodule. The module is
 * unloaded on destruction.
 */
class LTOIRModule {
 public:
  /**
   * @brief Compiles sources, links with kernel objects, and loads the resulting CUDA module.
   *
   * Accepts both NVRTC sources (compiled from CUDA source strings) and libNVVM sources
   * (compiled from LLVM bitcode). All compiled LTO IR outputs are linked together with
   * @p kernel_objects via nvJitLink to produce a single cubin. The two source kinds are
   * typically used exclusively -- callers either pass non-empty @p nvrtc_sources or
   * non-empty @p nvvm_sources, not both -- but mixing is permitted.
   *
   * @param[in] nvrtc_sources   NVRTC sources to compile to LTO IR (may be empty)
   * @param[in] nvvm_sources    libNVVM bitcode buffers to compile to LTO IR (may be empty)
   * @param[in] kernel_objects  Pre-compiled kernel LTO IR object files to link
   */
  LTOIRModule(std::vector<NvrtcSource> const& nvrtc_sources,
              std::vector<NvvmSource> const& nvvm_sources,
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
