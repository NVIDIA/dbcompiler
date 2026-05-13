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

#include <array>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>

namespace dbcompiler {

namespace {

std::string get_device_arch()
{
  cudaDeviceProp device_props;
  DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&device_props, 0));
  return std::string{"-arch=sm_"} + std::to_string(device_props.major) +
         std::to_string(device_props.minor);
}

std::vector<char> compile_nvrtc_to_ltoir(std::string const& source,
                                         char const* program_name,
                                         char const* arch)
{
  nvrtcProgram prog;
  DBCOMPILER_NVRTC_TRY(
    nvrtcCreateProgram(&prog, source.c_str(), program_name, 0, nullptr, nullptr));

  std::array<char const*, 2> nvrtc_opts = {"-dlto", arch};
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

LTOIRModule::LTOIRModule(std::vector<NvrtcSource> const& sources,
                         std::vector<KernelObject> const& kernel_objects)
{
  // 1. Get device compute capability.
  auto const arch = get_device_arch();

  // 2. Compile NVRTC sources to LTO IR.
  auto const nvrtc_start = std::chrono::steady_clock::now();

  std::vector<std::vector<char>> compiled_ltoirs;
  compiled_ltoirs.reserve(sources.size());
  for (auto const& src : sources) {
    compiled_ltoirs.push_back(
      compile_nvrtc_to_ltoir(src.source, src.program_name.c_str(), arch.c_str()));
  }

  auto const nvrtc_end = std::chrono::steady_clock::now();

  // 3. Read kernel LTO IR objects from files.
  auto const fatbin_start = std::chrono::steady_clock::now();

  std::vector<std::vector<char>> kernel_data;
  kernel_data.reserve(kernel_objects.size());
  for (auto const& obj : kernel_objects) {
    kernel_data.push_back(read_file(obj.path));
  }

  auto const fatbin_end = std::chrono::steady_clock::now();

  // 4. Create nvJitLink handle, add all inputs, and link.
  auto const jitlink_start = std::chrono::steady_clock::now();

  std::array<char const*, 2> jitlink_opts = {"-lto", arch.c_str()};
  nvJitLinkHandle handle;
  DBCOMPILER_NVJITLINK_TRY(
    nvJitLinkCreate(&handle, static_cast<uint32_t>(jitlink_opts.size()), jitlink_opts.data()));

  // Add compiled NVRTC LTO IR inputs.
  for (size_t idx = 0; idx < sources.size(); ++idx) {
    DBCOMPILER_NVJITLINK_TRY(nvJitLinkAddData(handle,
                                              NVJITLINK_INPUT_LTOIR,
                                              compiled_ltoirs[idx].data(),
                                              compiled_ltoirs[idx].size(),
                                              sources[idx].program_name.c_str()));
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

  // 5. Load module.
  auto const module_start = std::chrono::steady_clock::now();

  DBCOMPILER_CU_TRY(cuModuleLoadData(&module_, cubin.data()));

  auto const module_end = std::chrono::steady_clock::now();

  size_t ltoir_size = 0;
  for (auto const& ltoir : compiled_ltoirs) {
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
