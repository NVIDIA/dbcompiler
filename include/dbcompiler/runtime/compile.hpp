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

#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/types.hpp>

#include <vector>

namespace dbcompiler {

/**
 * @brief Compiles multiple code containers in parallel.
 *
 * Each container contributes its link units, which compile and link independently. All sources
 * across all link units form one flat task pool, and each unit is linked, loaded, and resolved by
 * the worker that finishes its last source. Units are dispensed in descending kernel-object size
 * (a proxy for link codegen time) so the longest link, which bounds the batch, starts first.
 *
 * A batch-scoped `FragmentCache` compiles each distinct NVRTC source or libNVVM bitcode buffer
 * once. Matching tasks reuse the compiled fragment but still perform their owning link unit's
 * nvJitLink invocation independently. `JitTimings::deduped_fragments` counts these cache hits.
 *
 * Workers adopt the calling thread's current CUDA context, which must be initialized.
 *
 * @param[in] containers  The containers to compile. All containers must be non-null, distinct, and
 *                        not compiled yet.
 * @param[in] num_threads Maximum number of worker threads; 0 (the default) uses
 *                        std::thread::hardware_concurrency().
 */
void compile_in_parallel(std::vector<CodeContainer*> const& containers, SizeType num_threads = 0);

}  // namespace dbcompiler
