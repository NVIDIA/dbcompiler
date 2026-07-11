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
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <optional>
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

CudaArchArgs const& get_device_arch()
{
  // Queried once the device 0 architecture once and cache the result.
  static CudaArchArgs const arch = [] {
    cudaDeviceProp device_props;
    DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&device_props, 0));
    std::string const suffix =
      std::to_string(device_props.major) + std::to_string(device_props.minor);
    return CudaArchArgs{.nvrtc = "-arch=sm_" + suffix, .nvvm = "-arch=compute_" + suffix};
  }();
  return arch;
}

double elapsed_ms(std::chrono::steady_clock::time_point start,
                  std::chrono::steady_clock::time_point end)
{ return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1e3; }

// Every NVRTC fragment includes the shared JIT prelude so all NVRTC fragments start with the
// identical include sequence and can share one precompiled header.
//
// The PCH is created once per process and consumed with --use-pch, which NVRTC serves from its
// in-memory PCH heap. Sharing the file across processes would not work. Refer to
// https://docs.nvidia.com/cuda/nvrtc/index.html#implementation-overview.
std::string const pre_include_opt = "--pre-include=dbcompiler/nvrtc/jit_prelude.cuh";

/// Compiles the prelude alone with --create-pch into a per-process temp file. The create options
/// must match the fragment-compile options exactly or NVRTC rejects the PCH at use. On heap
/// exhaustion the PCH heap is grown and creation retried once. Returns false when the PCH could not
/// be created.
bool create_pch_file(std::filesystem::path const& pch_path)
{
  std::string const create_opt = "--create-pch=" + pch_path.string();

  auto const try_create = [&](size_t* required_heap) {
    nvrtcProgram prog;
    // The NVRTC program body is intentionally empty, so create_pch_file() is compiling “empty
    // source plus the forced pre-include” to create a PCH for the common prelude.
    DBCOMPILER_NVRTC_TRY(nvrtcCreateProgram(&prog, "", "jit_prelude_pch.cu", 0, nullptr, nullptr));
    std::array<char const*, 6> opts = {"-dlto",
                                       get_device_arch().nvrtc.c_str(),
                                       "-nvvm-version=nvvm-latest",
                                       jit_include_opt.c_str(),
                                       pre_include_opt.c_str(),
                                       create_opt.c_str()};
    // nvrtcCompileProgram can succeed while PCH creation fails, so nvrtcGetPCHCreateStatus is the
    // authoritative result.
    nvrtcResult const compile_result =
      nvrtcCompileProgram(prog, static_cast<int>(opts.size()), opts.data());
    nvrtcResult const pch_status = nvrtcGetPCHCreateStatus(prog);
    if (pch_status == NVRTC_ERROR_PCH_CREATE_HEAP_EXHAUSTED && required_heap != nullptr) {
      nvrtcGetPCHHeapSizeRequired(prog, required_heap);
    }
    nvrtcDestroyProgram(&prog);
    return compile_result != NVRTC_SUCCESS ? compile_result : pch_status;
  };

  size_t required_heap = 0;
  nvrtcResult status   = try_create(&required_heap);
  if (status == NVRTC_ERROR_PCH_CREATE_HEAP_EXHAUSTED && required_heap > 0 &&
      nvrtcSetPCHHeapSize(required_heap) == NVRTC_SUCCESS) {
    status = try_create(nullptr);
  }
  return status == NVRTC_SUCCESS;
}

/// The per-process prelude PCH: created on first use, file removed at process exit. The option is
/// "--use-pch=<file>" on success, or automatic "--pch" when creation fails (e.g. unwritable temp
/// dir) so fragment compiles still share the prelude parse through the automatic PCH heap.
class PrecompiledHeaders {
 public:
  PrecompiledHeaders()
  {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
                                 ("dbcompiler_jit_prelude_" + std::to_string(getpid()) + ".pch");
    try {
      if (create_pch_file(path)) {
        pch_path_ = std::move(path);
        option_   = "--use-pch=" + pch_path_.string();
        return;
      }
    } catch (...) {
    }
    option_ = "--pch";
  }

  ~PrecompiledHeaders()
  {
    if (!pch_path_.empty()) {
      std::error_code cleanup_error;
      std::filesystem::remove(pch_path_, cleanup_error);
    }
  }

  [[nodiscard]] std::string const& option() const { return option_; }

 private:
  std::filesystem::path pch_path_;
  std::string option_;
};

/// The PCH option for fragment compiles. The `static` makes the first caller create the PCH.
std::string const& nvrtc_pch_option()
{
  static PrecompiledHeaders const prelude_pch;
  return prelude_pch.option();
}

/// One NVRTC compile attempt. Returns the LTO IR on success; otherwise fills `log` and returns
/// nullopt.
std::optional<std::vector<char>> try_nvrtc_compile(std::string const& source,
                                                   char const* program_name,
                                                   std::vector<char const*> const& options,
                                                   std::string& log)
{
  nvrtcProgram prog;
  DBCOMPILER_NVRTC_TRY(
    nvrtcCreateProgram(&prog, source.c_str(), program_name, 0, nullptr, nullptr));
  nvrtcResult const compile_result =
    nvrtcCompileProgram(prog, static_cast<int>(options.size()), options.data());
  if (compile_result != NVRTC_SUCCESS) {
    size_t log_size;
    nvrtcGetProgramLogSize(prog, &log_size);
    log.assign(log_size, '\0');
    nvrtcGetProgramLog(prog, log.data());
    nvrtcDestroyProgram(&prog);
    return std::nullopt;
  }

  size_t ltoir_size;
  DBCOMPILER_NVRTC_TRY(nvrtcGetLTOIRSize(prog, &ltoir_size));
  std::vector<char> ltoir(ltoir_size);
  DBCOMPILER_NVRTC_TRY(nvrtcGetLTOIR(prog, ltoir.data()));
  DBCOMPILER_NVRTC_TRY(nvrtcDestroyProgram(&prog));
  return ltoir;
}

std::vector<char> compile_nvrtc_to_ltoir(std::string const& source,
                                         char const* program_name,
                                         char const* arch)
{
  std::vector<char const*> options = {"-dlto",
                                      arch,
                                      "-nvvm-version=nvvm-latest",
                                      jit_include_opt.c_str(),
                                      pre_include_opt.c_str(),
                                      nvrtc_pch_option().c_str()};

  std::string log;
  if (std::optional<std::vector<char>> ltoir =
        try_nvrtc_compile(source, program_name, options, log)) {
    return std::move(*ltoir);
  }

  // The first NVRTC compilation failed. Retry again without the PCH option.
  options.resize(options.size() - 2);
  std::string retry_log;
  if (std::optional<std::vector<char>> ltoir =
        try_nvrtc_compile(source, program_name, options, retry_log)) {
    std::fprintf(stderr,
                 "warning: NVRTC compilation with the prelude PCH failed for %s; retrying "
                 "without it succeeded.\n%s",
                 program_name,
                 log.c_str());
    return std::move(*ltoir);
  }
  throw CUDAError{"NVRTC compilation failed: " + retry_log};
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

void initialize_jit_compiler()
{
  get_device_arch();
  nvrtc_pch_option();
}

LTOIRFragment compile_to_ltoir(NvrtcSource const& source)
{
  auto const start        = std::chrono::steady_clock::now();
  std::vector<char> ltoir = compile_nvrtc_to_ltoir(
    source.source, source.program_name.c_str(), get_device_arch().nvrtc.c_str());
  auto const end = std::chrono::steady_clock::now();
  return LTOIRFragment{
    .data = std::move(ltoir), .name = source.program_name, .compile_ms = elapsed_ms(start, end)};
}

LTOIRFragment compile_to_ltoir(NvvmSource const& source)
{
  auto const start        = std::chrono::steady_clock::now();
  std::vector<char> ltoir = compile_nvvm_to_ltoir(
    source.bitcode, source.program_name.c_str(), get_device_arch().nvvm.c_str());
  auto const end = std::chrono::steady_clock::now();
  return LTOIRFragment{
    .data = std::move(ltoir), .name = source.program_name, .compile_ms = elapsed_ms(start, end)};
}

namespace {

// Serially compiles all sources to LTO IR; the single-threaded compilation stage backing the
// source-taking LTOIRModule constructor.
std::vector<LTOIRFragment> compile_sources_to_ltoir(std::vector<NvrtcSource> const& nvrtc_sources,
                                                    std::vector<NvvmSource> const& nvvm_sources)
{
  std::vector<LTOIRFragment> ltoir_fragments;
  ltoir_fragments.reserve(nvrtc_sources.size() + nvvm_sources.size());
  for (auto const& src : nvrtc_sources) {
    ltoir_fragments.push_back(compile_to_ltoir(src));
  }
  for (auto const& src : nvvm_sources) {
    ltoir_fragments.push_back(compile_to_ltoir(src));
  }
  return ltoir_fragments;
}

}  // namespace

LTOIRModule::LTOIRModule(std::vector<NvrtcSource> const& nvrtc_sources,
                         std::vector<NvvmSource> const& nvvm_sources,
                         std::vector<KernelObject> const& kernel_objects)
  : LTOIRModule{compile_sources_to_ltoir(nvrtc_sources, nvvm_sources), kernel_objects}
{
}

LTOIRModule::LTOIRModule(std::vector<LTOIRFragment> const& ltoir_fragments,
                         std::vector<KernelObject> const& kernel_objects)
{
  CudaArchArgs const& arch = get_device_arch();

  // 1. Read kernel LTO IR objects from files.
  auto const fatbin_start = std::chrono::steady_clock::now();

  std::vector<std::vector<char>> kernel_data;
  kernel_data.reserve(kernel_objects.size());
  for (auto const& obj : kernel_objects) {
    kernel_data.push_back(read_file(obj.path));
  }

  auto const fatbin_end = std::chrono::steady_clock::now();

  // 2. Create nvJitLink handle, add all inputs, and link.
  auto const jitlink_start = std::chrono::steady_clock::now();

  std::array<char const*, 3> jitlink_opts = {
    "-lto", arch.nvrtc.c_str(), "-nvvm-version=nvvm-latest"};
  nvJitLinkHandle handle;
  DBCOMPILER_NVJITLINK_TRY(
    nvJitLinkCreate(&handle, static_cast<uint32_t>(jitlink_opts.size()), jitlink_opts.data()));

  // Add compiled LTO IR inputs.
  for (auto const& ltoir_fragment : ltoir_fragments) {
    DBCOMPILER_NVJITLINK_TRY(nvJitLinkAddData(handle,
                                              NVJITLINK_INPUT_LTOIR,
                                              ltoir_fragment.data.data(),
                                              ltoir_fragment.data.size(),
                                              ltoir_fragment.name.c_str()));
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

  // 3. Load module.
  auto const module_start = std::chrono::steady_clock::now();

  DBCOMPILER_CU_TRY(cuModuleLoadData(&module_, cubin.data()));

  auto const module_end = std::chrono::steady_clock::now();

  // Fold per-source compile times into a total. With parallel compilation this sums host times
  // across threads, which can exceed the compilation wall time.
  double compile_ms = 0.0;
  size_t ltoir_size = 0;
  for (auto const& ltoir_fragment : ltoir_fragments) {
    compile_ms += ltoir_fragment.compile_ms;
    ltoir_size += ltoir_fragment.data.size();
  }
  size_t kernel_object_size = 0;
  for (auto const& kd : kernel_data) {
    kernel_object_size += kd.size();
  }

  jit_timings_ = {.compile_ms         = compile_ms,
                  .fatbin_load_ms     = elapsed_ms(fatbin_start, fatbin_end),
                  .jitlink_ms         = elapsed_ms(jitlink_start, jitlink_end),
                  .module_load_ms     = elapsed_ms(module_start, module_end),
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
