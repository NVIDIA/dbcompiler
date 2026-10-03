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
#include <dbcompiler/utilities/device.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <nvJitLink.h>
#include <nvPTXCompiler.h>
#include <nvrtc.h>
#include <nvvm.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace dbcompiler {

namespace {

/// Returns whether the JIT pipeline uses relocatable device code instead of LTO IR.
///
/// The first call reads `DBCOMPILER_NO_LTO`; any nonempty value other than `"0"` enables this mode
/// for the rest of the process. NVRTC then emits relocatable cubins, libNVVM emits PTX that
/// nvPTXCompiler assembles into relocatable cubins, and nvJitLink consumes the matching
/// relocatable-SASS kernel objects. This moves SASS generation into the fragment compilation stage
/// and disables link-time cross-module optimization.
bool no_lto_mode()
{
  static bool const enabled = [] {
    char const* value = std::getenv("DBCOMPILER_NO_LTO");
    return value != nullptr && *value != '\0' && std::string_view{value} != "0";
  }();
  return enabled;
}

/// `-I` flag pointing at the project `include` directory so runtime NVRTC sources can include the
/// JIT helper headers (e.g. `<dbcompiler/nvrtc/row_hasher.cuh>`). DBCOMPILER_JIT_INCLUDE_PATH is
/// defined by CMake.
std::string const jit_include_opt = std::string{"-I"} + DBCOMPILER_JIT_INCLUDE_PATH;

/// One compilation target shared by the identical GPUs used in this process.
struct CudaArchArgs {
  int major;
  int minor;
  std::string nvrtc;  ///< e.g. "-arch=sm_90"
  std::string nvvm;   ///< e.g. "-arch=compute_90"
  std::string ptxas;  ///< e.g. "--gpu-name=sm_90"
};

CudaArchArgs const& get_device_arch()
{
  // Query once so every compilation stage targets the same architecture.
  static CudaArchArgs const arch = [] {
    cudaDeviceProp device_props;
    int device = 0;
    DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
    DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&device_props, device));
    std::string const suffix =
      std::to_string(device_props.major) + std::to_string(device_props.minor);
    return CudaArchArgs{.major = device_props.major,
                        .minor = device_props.minor,
                        .nvrtc = "-arch=sm_" + suffix,
                        .nvvm  = "-arch=compute_" + suffix,
                        .ptxas = "--gpu-name=sm_" + suffix};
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
    // NVRTC requires PCH creation and use to have matching compilation options. Mirror the active
    // fragment mode (LTO or no-LTO) here so the resulting PCH can be reused by
    // compile_nvrtc_to_ltoir().
    std::vector<char const*> opts;
    if (no_lto_mode()) {
      opts = {"--relocatable-device-code=true",
              get_device_arch().nvrtc.c_str(),
              jit_include_opt.c_str(),
              pre_include_opt.c_str(),
              create_opt.c_str()};
    } else {
      opts = {"-dlto",
              get_device_arch().nvrtc.c_str(),
              "-nvvm-version=nvvm-latest",
              jit_include_opt.c_str(),
              pre_include_opt.c_str(),
              create_opt.c_str()};
    }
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

/// Writes a source that failed to compile next to the process's temporary files and returns the
/// path, or a short explanation if the write itself failed. Best effort: it runs while an error is
/// already being reported, so every failure becomes part of the returned string rather than a
/// second exception thrown over the first.
std::string dump_failed_source(std::string const& source, char const* program_name)
{
  try {
    std::error_code error;
    std::filesystem::path const directory = std::filesystem::temp_directory_path(error);
    if (error) { return "<no temporary directory: " + error.message() + ">"; }
    // Program names repeat across containers (`row_hash.cu`, `aggregate_update.cu`, ...), and
    // `compile_in_parallel` compiles them from several threads of one process, so the pid alone
    // does not make the path unique. Two fragments failing at once would otherwise overwrite each
    // other and report source belonging to the wrong one, which is worse than no dump at all.
    static std::atomic<unsigned int> next_dump_sequence{0};
    unsigned int const sequence = next_dump_sequence.fetch_add(1, std::memory_order_relaxed);
    std::string const path =
      (directory / std::format("dbcompiler-nvrtc-{}-{}-{}", getpid(), sequence, program_name))
        .string();
    std::ofstream out{path};
    if (!out) { return "<could not open " + path + ">"; }
    out << source;
    if (!out) { return "<could not write " + path + ">"; }
    return path;
  } catch (std::exception const& error) {
    return std::string{"<could not dump source: "} + error.what() + ">";
  }
}

/// Compiles one NVRTC source and returns the linker input for the active mode.
///
/// The result contains LTO IR in the default mode and a relocatable cubin in no-LTO mode. An NVRTC
/// compilation failure is reported through `log` and `std::nullopt`; API failures still throw.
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

  // Relocatable-device-code compilation runs ptxas inside NVRTC, while `-dlto` leaves code
  // generation to nvJitLink.
  if (no_lto_mode()) {
    size_t cubin_size;
    DBCOMPILER_NVRTC_TRY(nvrtcGetCUBINSize(prog, &cubin_size));
    std::vector<char> cubin(cubin_size);
    DBCOMPILER_NVRTC_TRY(nvrtcGetCUBIN(prog, cubin.data()));
    DBCOMPILER_NVRTC_TRY(nvrtcDestroyProgram(&prog));
    return cubin;
  } else {
    size_t ltoir_size;
    DBCOMPILER_NVRTC_TRY(nvrtcGetLTOIRSize(prog, &ltoir_size));
    std::vector<char> ltoir(ltoir_size);
    DBCOMPILER_NVRTC_TRY(nvrtcGetLTOIR(prog, ltoir.data()));
    DBCOMPILER_NVRTC_TRY(nvrtcDestroyProgram(&prog));
    return ltoir;
  }
}

std::vector<char> compile_nvrtc_to_ltoir(std::string const& source,
                                         char const* program_name,
                                         char const* arch)
{
  // LTO mode stops after LTO IR generation. No-LTO mode instead asks NVRTC to generate
  // relocatable device code and omits the LTO-output version option.
  std::vector<char const*> options;
  if (no_lto_mode()) {
    options = {"--relocatable-device-code=true",
               arch,
               jit_include_opt.c_str(),
               pre_include_opt.c_str(),
               nvrtc_pch_option().c_str()};
  } else {
    options = {"-dlto",
               arch,
               "-nvvm-version=nvvm-latest",
               jit_include_opt.c_str(),
               pre_include_opt.c_str(),
               nvrtc_pch_option().c_str()};
  }

  std::string log;
  if (std::optional<std::vector<char>> ltoir =
        try_nvrtc_compile(source, program_name, options, log)) {
    return std::move(*ltoir);
  }

  // PCH reuse is only an optimization. Before reporting a compile failure, retry once without it.
  options.pop_back();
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
  // NVRTC's diagnostic cites line numbers in a source the author never wrote: fragments are
  // generated, and their slot indices follow from the whole column list rather than from anything
  // visible at the call site. Dump the exact text that failed so the message can be read against
  // it.
  throw CUDAError{"NVRTC compilation failed: " + retry_log + "\nfailing source dumped to " +
                  dump_failed_source(source, program_name)};
}

/// Converts libNVVM PTX into a relocatable cubin for the no-LTO linker.
///
/// Compiling only the current fragment moves SASS generation before the device-link stage, so
/// independent libNVVM fragments can perform code generation concurrently.
std::vector<char> assemble_ptx_to_relocatable_cubin(std::vector<char> const& ptx)
{
  // libNVVM includes a terminating NUL in its PTX result, but nvPTXCompiler expects the source
  // length without trailing terminators.
  size_t ptx_size = ptx.size();
  while (ptx_size > 0 && ptx[ptx_size - 1] == '\0') {
    --ptx_size;
  }

  nvPTXCompilerHandle compiler;
  DBCOMPILER_NVPTXCOMPILER_TRY(nvPTXCompilerCreate(&compiler, ptx_size, ptx.data()));
  // `--compile-only` is the in-process equivalent of `ptxas -c`.
  std::array<char const*, 2> options = {get_device_arch().ptxas.c_str(), "--compile-only"};
  nvPTXCompileResult const compile_result =
    nvPTXCompilerCompile(compiler, static_cast<int>(options.size()), options.data());
  if (compile_result != NVPTXCOMPILE_SUCCESS) {
    size_t log_size = 0;
    nvPTXCompilerGetErrorLogSize(compiler, &log_size);
    std::string log(log_size, '\0');
    nvPTXCompilerGetErrorLog(compiler, log.data());
    nvPTXCompilerDestroy(&compiler);
    throw CUDAError{"nvPTXCompiler PTX assembly failed: " + log};
  }

  size_t cubin_size;
  DBCOMPILER_NVPTXCOMPILER_TRY(nvPTXCompilerGetCompiledProgramSize(compiler, &cubin_size));
  std::vector<char> cubin(cubin_size);
  DBCOMPILER_NVPTXCOMPILER_TRY(nvPTXCompilerGetCompiledProgram(compiler, cubin.data()));
  DBCOMPILER_NVPTXCOMPILER_TRY(nvPTXCompilerDestroy(&compiler));
  return cubin;
}

std::vector<char> compile_nvvm_to_ltoir(std::vector<char> const& bitcode,
                                        char const* program_name,
                                        char const* arch)
{
  nvvmProgram prog;
  DBCOMPILER_NVVM_TRY(nvvmCreateProgram(&prog));
  DBCOMPILER_NVVM_TRY(nvvmAddModuleToProgram(prog, bitcode.data(), bitcode.size(), program_name));

  // LTO mode requests LTO IR; no-LTO mode requests PTX for subsequent assembly into a relocatable
  // cubin. Both modes need `-nvvm-version=nvvm-latest` to select the reader compatible with the
  // LLVM 21 bitcode produced by this project. Without it, libNVVM selects its LLVM 7 reader and
  // rejects the module.
  std::vector<char const*> nvvm_opts;
  if (no_lto_mode()) {
    nvvm_opts = {arch, "-nvvm-version=nvvm-latest"};
  } else {
    nvvm_opts = {arch, "-gen-lto", "-nvvm-version=nvvm-latest"};
  }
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
  std::vector<char> compiled(result_size);
  DBCOMPILER_NVVM_TRY(nvvmGetCompiledResult(prog, compiled.data()));
  DBCOMPILER_NVVM_TRY(nvvmDestroyProgram(&prog));

  if (no_lto_mode()) { return assemble_ptx_to_relocatable_cubin(compiled); }
  return compiled;
}

std::vector<char> read_file(std::filesystem::path const& path)
{
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) { throw CUDAError{"Failed to open kernel object file: " + path.string()}; }
  auto const size = static_cast<size_t>(file.tellg());
  file.seekg(0);
  std::vector<char> data(size);
  file.read(data.data(), static_cast<std::streamsize>(size));
  return data;
}

}  // namespace

std::filesystem::path const& KernelObject::path() const
{ return no_lto_mode() ? reloc_path : ltoir_path; }

void initialize_jit_compiler()
{
  CudaArchArgs const& target = get_device_arch();
  int device                 = 0;
  cudaDeviceProp properties{};
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&properties, device));
  DBCOMPILER_EXPECTS(properties.major == target.major && properties.minor == target.minor,
                     "JIT compilation requires a common GPU architecture",
                     NotImplementedError);
}

void initialize_nvrtc_compiler()
{
  initialize_jit_compiler();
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

// Serial implementation of the LTOIRModule constructor's compile stage. Each result contains LTO IR
// or a relocatable cubin according to the process-wide mode.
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

// The `-kernels-used` option for each entry point the kernel objects declared, as owned strings
// because the link only takes pointers into them.
std::vector<std::string> used_kernel_options(std::vector<KernelObject> const& kernel_objects)
{
  std::vector<std::string> options;
  for (KernelObject const& obj : kernel_objects) {
    for (std::string const& kernel_name : obj.used_kernels) {
      options.push_back("-kernels-used=" + kernel_name);
    }
  }
  return options;
}

}  // namespace

// Function slots never resize. Preparing a new GPU publishes its handles independently of
// execution on already prepared GPUs. The launch path only reads the current device's slot.
struct KernelState {
  KernelState(std::string kernel_name, int device_count)
    : name{std::move(kernel_name)}, functions(static_cast<std::size_t>(device_count))
  {
  }
  std::string name;
  std::vector<std::atomic<CUfunction>> functions;
  std::map<CUfunction_attribute, int> attributes;
};

struct LinkedModuleState {
  std::mutex mutex;
  std::vector<char> cubin;
  std::map<int, CUmodule> modules;
  std::vector<std::shared_ptr<KernelState>> kernels;
  JitTimings timings{};

  ~LinkedModuleState()
  {
    for (auto const& [device, module] : modules) {
      rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{device}};
      cuModuleUnload(module);
    }
  }

  // Called with mutex held and the destination device selected.
  void load(int device)
  {
    if (modules.contains(device)) { return; }
    initialize_jit_compiler();
    auto const start = std::chrono::steady_clock::now();
    CUmodule module{};
    DBCOMPILER_CU_TRY(cuModuleLoadData(&module, cubin.data()));
    std::vector<CUfunction> functions;
    try {
      for (auto const& kernel : kernels) {
        CUfunction function{};
        DBCOMPILER_CU_TRY(cuModuleGetFunction(&function, module, kernel->name.c_str()));
        for (auto const& [attribute, value] : kernel->attributes) {
          DBCOMPILER_CU_TRY(cuFuncSetAttribute(function, attribute, value));
        }
        functions.push_back(function);
      }
      modules.emplace(device, module);
    } catch (...) {
      cuModuleUnload(module);
      throw;
    }
    for (std::size_t kernel_idx = 0; kernel_idx < kernels.size(); ++kernel_idx) {
      kernels[kernel_idx]->functions[device].store(functions[kernel_idx],
                                                   std::memory_order_release);
    }
    timings.module_load_ms += elapsed_ms(start, std::chrono::steady_clock::now());
    ++timings.module_load_count;
  }
};

DeviceKernel::DeviceKernel(std::shared_ptr<LinkedModuleState> module,
                           std::shared_ptr<KernelState> kernel)
  : module_{std::move(module)}, kernel_{std::move(kernel)}
{
}

CUfunction DeviceKernel::get() const
{
  if (kernel_ == nullptr) { return nullptr; }
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  CUfunction function = kernel_->functions[device].load(std::memory_order_acquire);
  DBCOMPILER_EXPECTS(function != nullptr, "Kernel has not been prepared on the selected GPU");
  return function;
}

void DeviceKernel::set_attribute(CUfunction_attribute attribute, int value)
{
  DBCOMPILER_EXPECTS(kernel_ != nullptr, "Cannot configure an absent kernel");
  std::lock_guard<std::mutex> const lock(module_->mutex);
  for (auto const& [device, module] : module_->modules) {
    CUDADeviceGuard const guard{GPUDeviceId{device}};
    DBCOMPILER_CU_TRY(cuFuncSetAttribute(kernel_->functions[device].load(), attribute, value));
  }
  kernel_->attributes[attribute] = value;
}

LTOIRModule::LTOIRModule(std::vector<NvrtcSource> const& nvrtc_sources,
                         std::vector<NvvmSource> const& nvvm_sources,
                         std::vector<KernelObject> const& kernel_objects)
  : LTOIRModule{compile_sources_to_ltoir(nvrtc_sources, nvvm_sources), kernel_objects}
{
}

LTOIRModule::LTOIRModule(std::vector<LTOIRFragment> const& ltoir_fragments,
                         std::vector<KernelObject> const& kernel_objects)
  : state_{std::make_shared<LinkedModuleState>()}
{
  initialize_jit_compiler();
  CudaArchArgs const& arch = get_device_arch();

  // Load the representation of each precompiled kernel that matches the active link mode.
  auto const fatbin_start = std::chrono::steady_clock::now();

  std::vector<std::vector<char>> kernel_data;
  kernel_data.reserve(kernel_objects.size());
  for (auto const& obj : kernel_objects) {
    kernel_data.push_back(read_file(obj.path()));
  }

  auto const fatbin_end = std::chrono::steady_clock::now();

  // Link the compiled fragments and precompiled kernels into an executable cubin.
  auto const jitlink_start = std::chrono::steady_clock::now();

  // The default mode enables cross-module LTO. No-LTO mode omits the LTO-only options because all
  // inputs already contain architecture-specific code.
  std::vector<char const*> jitlink_opts;
  if (no_lto_mode()) {
    jitlink_opts = {arch.nvrtc.c_str()};
  } else {
    jitlink_opts = {"-lto", arch.nvrtc.c_str(), "-nvvm-version=nvvm-latest"};
  }
  std::vector<std::string> const used_kernel_opts = used_kernel_options(kernel_objects);
  for (std::string const& opt : used_kernel_opts) {
    jitlink_opts.push_back(opt.c_str());
  }

  struct LinkHandle {
    nvJitLinkHandle value{};
    ~LinkHandle()
    {
      if (value != nullptr) { nvJitLinkDestroy(&value); }
    }
  } link_handle;
  nvJitLinkHandle& handle = link_handle.value;
  DBCOMPILER_NVJITLINK_TRY(
    nvJitLinkCreate(&handle, static_cast<uint32_t>(jitlink_opts.size()), jitlink_opts.data()));

  // Tell nvJitLink which representation compile_to_ltoir() placed in each fragment.
  nvJitLinkInputType const fragment_input_type =
    no_lto_mode() ? NVJITLINK_INPUT_CUBIN : NVJITLINK_INPUT_LTOIR;
  for (auto const& ltoir_fragment : ltoir_fragments) {
    DBCOMPILER_NVJITLINK_TRY(nvJitLinkAddData(handle,
                                              fragment_input_type,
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
  handle = nullptr;

  auto const jitlink_end = std::chrono::steady_clock::now();

  // Sum host work across fragments rather than measuring wall time. Parallel compilation can make
  // this total exceed elapsed time; cache hits contribute zero so each distinct compile is charged
  // only to its producer.
  double compile_ms        = 0.0;
  size_t ltoir_size        = 0;
  size_t deduped_fragments = 0;
  for (auto const& ltoir_fragment : ltoir_fragments) {
    compile_ms += ltoir_fragment.compile_ms;
    ltoir_size += ltoir_fragment.data.size();
    if (ltoir_fragment.deduped) { ++deduped_fragments; }
  }
  size_t kernel_object_size = 0;
  for (auto const& kd : kernel_data) {
    kernel_object_size += kd.size();
  }

  state_->cubin   = std::move(cubin);
  state_->timings = {.compile_ms         = compile_ms,
                     .fatbin_load_ms     = elapsed_ms(fatbin_start, fatbin_end),
                     .jitlink_ms         = elapsed_ms(jitlink_start, jitlink_end),
                     .module_load_ms     = 0.0,
                     .ltoir_size         = ltoir_size,
                     .kernel_object_size = kernel_object_size,
                     .cubin_size         = cubin_size,
                     .deduped_fragments  = deduped_fragments,
                     .link_count         = 1};
  int device      = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  state_->load(device);
}

LTOIRModule::~LTOIRModule() = default;

void LTOIRModule::prepare(GPUDeviceId device) const
{
  std::lock_guard<std::mutex> const lock(state_->mutex);
  if (state_->modules.contains(device.value)) { return; }
  CUDADeviceGuard const guard{device};
  state_->load(device.value);
}

DeviceKernel LTOIRModule::get_kernel(char const* name) const
{
  std::lock_guard<std::mutex> const lock(state_->mutex);
  for (auto const& kernel : state_->kernels) {
    if (kernel->name == name) { return DeviceKernel{state_, kernel}; }
  }
  int device_count = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&device_count));
  auto kernel = std::make_shared<KernelState>(name, device_count);
  for (auto const& [device, module] : state_->modules) {
    CUDADeviceGuard const guard{GPUDeviceId{device}};
    CUfunction function{};
    DBCOMPILER_CU_TRY(cuModuleGetFunction(&function, module, name));
    kernel->functions[device].store(function, std::memory_order_release);
  }
  state_->kernels.push_back(kernel);
  return DeviceKernel{state_, std::move(kernel)};
}

CUfunction LTOIRModule::get_function(char const* name) const { return get_kernel(name).get(); }

JitTimings LTOIRModule::jit_timings() const
{
  std::lock_guard<std::mutex> const lock(state_->mutex);
  return state_->timings;
}

}  // namespace dbcompiler
