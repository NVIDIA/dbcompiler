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

#include <dbcompiler/catalog.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/plan/base.hpp>
#include <dbcompiler/runtime/driver.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/types.hpp>

#include <memory>
#include <span>
#include <vector>

namespace dbcompiler::test {

/**
 * @brief Compiles one code container and waits for it.
 *
 * Operator tests need a compiled container but do not measure how it was compiled. This runs a
 * temporary `JitCompileService` on the primary context of the calling thread's current GPU, so the
 * kernels load there.
 *
 * @param[in] container Container to compile. It must be in `CompileState::not_compiled`.
 *
 * @throw The container's compilation or link failure, such as a `CUDAError`.
 */
void compile(CodeContainer& container);

/**
 * @brief Compiles a plan for the calling thread's current GPU and waits for it.
 *
 * Runs `compile_plan_async` on a temporary `JitCompileService` with only the current GPU, so the
 * query is ready to execute there without a `GPURuntime`.
 *
 * @param[in] root    Root of the plan to compile.
 * @param[in] catalog Catalog registering the schemas the plan reads.
 *
 * @return The compiled query.
 *
 * @throw The exceptions of `compile_plan_async` and `PendingQuery::get`.
 */
[[nodiscard]] CompiledQuery compile_plan(PlanNode const& root, Catalog const& catalog);

/**
 * @brief Compiles a plan for the GPUs of `runtimes` and waits for it.
 *
 * Runs `compile_plan_async` on a temporary `JitCompileService`. The code links on the first
 * runtime's GPU and is prepared on every runtime's GPU. Preserves the caller's selected device.
 *
 * @param[in] root     Root of the plan to compile.
 * @param[in] catalog  Catalog registering the schemas the plan reads.
 * @param[in] runtimes Runtimes the compiled query will run on.
 *
 * @return The compiled query.
 *
 * @throw LogicError if a runtime is null.
 * @throw The exceptions of `compile_plan_async` and `PendingQuery::get`.
 */
[[nodiscard]] CompiledQuery compile_plan(PlanNode const& root,
                                         Catalog const& catalog,
                                         std::span<std::shared_ptr<GPURuntime> const> runtimes);

/**
 * @brief Returns the GPU of each runtime, in order.
 *
 * @throw LogicError if a runtime is null.
 */
[[nodiscard]] std::vector<GPUDeviceId> devices_of(
  std::span<std::shared_ptr<GPURuntime> const> runtimes);

}  // namespace dbcompiler::test
