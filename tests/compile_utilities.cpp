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

#include "compile_utilities.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/jit_compile_service.hpp>

#include <cuda_runtime.h>

namespace dbcompiler::test {

void compile(CodeContainer& container)
{
  // The service requires a current CUDA context. Binding the primary context here keeps a test
  // from depending on whether an earlier CUDA call happened to create it.
  DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  JitCompileService service;
  service.submit({&container}).wait();
}

CompiledQuery compile_plan(PlanNode const& root, Catalog const& catalog)
{
  DBCOMPILER_CUDA_TRY(cudaFree(nullptr));
  int device = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDevice(&device));
  GPUDeviceId const current{device};
  // get() waits for the compilation, so the temporary service outlives it.
  JitCompileService service;
  return compile_plan_async(root, catalog, std::span{&current, 1}, service).get();
}

CompiledQuery compile_plan(PlanNode const& root,
                           Catalog const& catalog,
                           std::span<std::shared_ptr<GPURuntime> const> runtimes)
{
  std::vector<GPUDeviceId> const devices = devices_of(runtimes);
  JitCompileService service;
  return compile_plan_async(root, catalog, devices, service).get();
}

std::vector<GPUDeviceId> devices_of(std::span<std::shared_ptr<GPURuntime> const> runtimes)
{
  std::vector<GPUDeviceId> devices;
  devices.reserve(runtimes.size());
  for (std::shared_ptr<GPURuntime> const& runtime : runtimes) {
    DBCOMPILER_EXPECTS(runtime != nullptr, "devices_of: runtimes must not be null");
    devices.push_back(runtime->device());
  }
  return devices;
}

}  // namespace dbcompiler::test
