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

#include <dbcompiler/error.hpp>
#include <dbcompiler/ltoir_module.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <nvJitLink.h>
#include <nvrtc.h>
#include <nvvm.h>

#include <array>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>

namespace dbcompiler {

namespace {

/// `-I` flag pointing at the project `include` directory so runtime NVRTC sources can include the
/// JIT helper headers (e.g. `<dbcompiler/nvrtc/row_hasher.cuh>`). DBCOMPILER_JIT_INCLUDE_PATH is
/// defined by CMake.
std::string const jit_include_opt = std::string{"-I"} + DBCOMPILER_JIT_INCLUDE_PATH;

/// Compute capability of the current device, formatted as both `-arch=` flags expected by
/// NVRTC (sm_XX) and libNVVM (compute_XX). They are the same XX, only the prefix differs.
struct CudaArchArgs {
  std::string nvrtc;  ///< e.g. "-arch=sm_90"
  std::string nvvm;   ///< e.g. "-arch=compute_90"
};

CudaArchArgs get_device_arch()
{
  cudaDeviceProp device_props;
  DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&device_props, 0));
  std::string const suffix =
    std::to_string(device_props.major) + std::to_string(device_props.minor);
  return {.nvrtc = "-arch=sm_" + suffix, .nvvm = "-arch=compute_" + suffix};
}

std::vector<char> compile_nvrtc_to_ltoir(std::string const& source,
                                         char const* program_name,
                                         char const* arch)
{
  nvrtcProgram prog;
  DBCOMPILER_NVRTC_TRY(
    nvrtcCreateProgram(&prog, source.c_str(), program_name, 0, nullptr, nullptr));

  std::array<char const*, 4> nvrtc_opts = {
    "-dlto", arch, "-nvvm-version=nvvm-latest", jit_include_opt.c_str()};
  nvrtcResult const compile_result =
    nvrtcCompileProgram(prog, static_cast<int>(nvrtc_opts.size()), nvrtc_opts.data());
  if (compile_result != NVRTC_SUCCESS) {
    size_t log_size;
    nvrtcGetProgramLogSize(prog, &log_size);
    std::string log(log_size, '\0');
    nvrtcGetProgramLog(prog, log.data());
    nvrtcDestroyProgram(&prog);
    throw CUDAError{"NVRTC compilation failed: " + log};
  }

  size_t ltoir_size;
  DBCOMPILER_NVRTC_TRY(nvrtcGetLTOIRSize(prog, &ltoir_size));
  std::vector<char> ltoir(ltoir_size);
  DBCOMPILER_NVRTC_TRY(nvrtcGetLTOIR(prog, ltoir.data()));
  DBCOMPILER_NVRTC_TRY(nvrtcDestroyProgram(&prog));
  return ltoir;
}

std::vector<char> compile_nvvm_to_ltoir(std::vector<char> const& bitcode,
                                        char const* program_name,
                                        char const* arch)
{
  nvvmProgram prog;
  DBCOMPILER_NVVM_TRY(nvvmCreateProgram(&prog));
  DBCOMPILER_NVVM_TRY(nvvmAddModuleToProgram(prog, bitcode.data(), bitcode.size(), program_name));

  std::array<char const*, 3> nvvm_opts = {arch, "-gen-lto", "-nvvm-version=nvvm-latest"};
  nvvmResult const compile_result =
    nvvmCompileProgram(prog, static_cast<int>(nvvm_opts.size()), nvvm_opts.data());
  if (compile_result != NVVM_SUCCESS) {
    size_t log_size;
    nvvmGetProgramLogSize(prog, &log_size);
    std::string log(log_size, '\0');
    nvvmGetProgramLog(prog, log.data());
    nvvmDestroyProgram(&prog);
    throw CUDAError{"libNVVM compilation failed: " + log};
  }

  size_t result_size;
  DBCOMPILER_NVVM_TRY(nvvmGetCompiledResultSize(prog, &result_size));
  std::vector<char> ltoir(result_size);
  DBCOMPILER_NVVM_TRY(nvvmGetCompiledResult(prog, ltoir.data()));
  DBCOMPILER_NVVM_TRY(nvvmDestroyProgram(&prog));
  return ltoir;
}

std::vector<char> read_file(std::filesystem::path const& path)
{
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) { throw CUDAError{"Failed to open kernel LTO IR file: " + path.string()}; }
  auto const size = static_cast<size_t>(file.tellg());
  file.seekg(0);
  std::vector<char> data(size);
  file.read(data.data(), static_cast<std::streamsize>(size));
  return data;
}

}  // namespace

LTOIRModule::LTOIRModule(std::vector<NvrtcSource> const& nvrtc_sources,
                         std::vector<NvvmSource> const& nvvm_sources,
                         std::vector<KernelObject> const& kernel_objects)
{
  // 1. Get device compute capability (in both NVRTC and NVVM arch formats).
  auto const arch = get_device_arch();

  // 2. Compile NVRTC sources to LTO IR.
  auto const nvrtc_start = std::chrono::steady_clock::now();

  std::vector<std::vector<char>> nvrtc_ltoirs;
  nvrtc_ltoirs.reserve(nvrtc_sources.size());
  for (auto const& src : nvrtc_sources) {
    nvrtc_ltoirs.push_back(
      compile_nvrtc_to_ltoir(src.source, src.program_name.c_str(), arch.nvrtc.c_str()));
  }

  auto const nvrtc_end = std::chrono::steady_clock::now();

  // 3. Compile libNVVM sources to LTO IR.
  auto const nvvm_start = std::chrono::steady_clock::now();

  std::vector<std::vector<char>> nvvm_ltoirs;
  nvvm_ltoirs.reserve(nvvm_sources.size());
  for (auto const& src : nvvm_sources) {
    nvvm_ltoirs.push_back(
      compile_nvvm_to_ltoir(src.bitcode, src.program_name.c_str(), arch.nvvm.c_str()));
  }

  auto const nvvm_end = std::chrono::steady_clock::now();

  // 4. Read kernel LTO IR objects from files.
  auto const fatbin_start = std::chrono::steady_clock::now();

  std::vector<std::vector<char>> kernel_data;
  kernel_data.reserve(kernel_objects.size());
  for (auto const& obj : kernel_objects) {
    kernel_data.push_back(read_file(obj.path));
  }

  auto const fatbin_end = std::chrono::steady_clock::now();

  // 5. Create nvJitLink handle, add all inputs, and link.
  auto const jitlink_start = std::chrono::steady_clock::now();

  std::array<char const*, 3> jitlink_opts = {
    "-lto", arch.nvrtc.c_str(), "-nvvm-version=nvvm-latest"};
  nvJitLinkHandle handle;
  DBCOMPILER_NVJITLINK_TRY(
    nvJitLinkCreate(&handle, static_cast<uint32_t>(jitlink_opts.size()), jitlink_opts.data()));

  // Add NVRTC LTO IR inputs.
  for (size_t idx = 0; idx < nvrtc_sources.size(); ++idx) {
    DBCOMPILER_NVJITLINK_TRY(nvJitLinkAddData(handle,
                                              NVJITLINK_INPUT_LTOIR,
                                              nvrtc_ltoirs[idx].data(),
                                              nvrtc_ltoirs[idx].size(),
                                              nvrtc_sources[idx].program_name.c_str()));
  }

  // Add libNVVM LTO IR inputs.
  for (size_t idx = 0; idx < nvvm_sources.size(); ++idx) {
    DBCOMPILER_NVJITLINK_TRY(nvJitLinkAddData(handle,
                                              NVJITLINK_INPUT_LTOIR,
                                              nvvm_ltoirs[idx].data(),
                                              nvvm_ltoirs[idx].size(),
                                              nvvm_sources[idx].program_name.c_str()));
  }

  // Add kernel object files.
  for (size_t idx = 0; idx < kernel_objects.size(); ++idx) {
    DBCOMPILER_NVJITLINK_TRY(nvJitLinkAddData(handle,
                                              NVJITLINK_INPUT_OBJECT,
                                              kernel_data[idx].data(),
                                              kernel_data[idx].size(),
                                              kernel_objects[idx].name.c_str()));
  }

  // Complete linking and extract cubin.
  DBCOMPILER_NVJITLINK_TRY(nvJitLinkComplete(handle));

  size_t cubin_size;
  DBCOMPILER_NVJITLINK_TRY(nvJitLinkGetLinkedCubinSize(handle, &cubin_size));
  std::vector<char> cubin(cubin_size);
  DBCOMPILER_NVJITLINK_TRY(nvJitLinkGetLinkedCubin(handle, cubin.data()));
  DBCOMPILER_NVJITLINK_TRY(nvJitLinkDestroy(&handle));

  auto const jitlink_end = std::chrono::steady_clock::now();

  // 6. Load module.
  auto const module_start = std::chrono::steady_clock::now();

  DBCOMPILER_CU_TRY(cuModuleLoadData(&module_, cubin.data()));

  auto const module_end = std::chrono::steady_clock::now();

  size_t ltoir_size = 0;
  for (auto const& ltoir : nvrtc_ltoirs) {
    ltoir_size += ltoir.size();
  }
  for (auto const& ltoir : nvvm_ltoirs) {
    ltoir_size += ltoir.size();
  }
  size_t kernel_object_size = 0;
  for (auto const& kd : kernel_data) {
    kernel_object_size += kd.size();
  }

  auto const to_ms = [](auto duration) {
    return std::chrono::duration_cast<std::chrono::microseconds>(duration).count() / 1e3;
  };
  jit_timings_ = {.nvrtc_compile_ms   = to_ms(nvrtc_end - nvrtc_start),
                  .nvvm_compile_ms    = to_ms(nvvm_end - nvvm_start),
                  .fatbin_load_ms     = to_ms(fatbin_end - fatbin_start),
                  .jitlink_ms         = to_ms(jitlink_end - jitlink_start),
                  .module_load_ms     = to_ms(module_end - module_start),
                  .ltoir_size         = ltoir_size,
                  .kernel_object_size = kernel_object_size,
                  .cubin_size         = cubin_size};
}

LTOIRModule::~LTOIRModule()
{
  if (module_) { cuModuleUnload(module_); }
}

CUfunction LTOIRModule::get_function(char const* name) const
{
  CUfunction function;
  DBCOMPILER_CU_TRY(cuModuleGetFunction(&function, module_, name));
  return function;
}

JitTimings const& LTOIRModule::jit_timings() const { return jit_timings_; }

}  // namespace dbcompiler
