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

#include <dbcompiler/ltoir_module.hpp>

#include <string>

namespace dbcompiler::join_common {

// The join kernels call fixed hasher symbols (`row_hash_build` / `row_hash_probe`); the caller
// supplies logical hashers (`row_hash_left` / `row_hash_right`). The shims below emit an NVRTC
// source defining `physical_name` as a forwarding call to `logical_name`, so the code container
// can route the logical hasher into the kernel's physical name depending on the build side
// (build-left or build-right) without the caller rewriting anything. Predicates need no routing:
// there is one per join and the kernels call `row_predicate` directly with logical operands.

/**
 * @brief Generates a hasher routing shim on the dual-index ABI
 * `(ColumnLayout const* cols, void const* shared_base, unsigned local_idx, unsigned global_idx)`.
 *
 * @param physical_name The symbol the kernel calls (e.g. "row_hash_probe").
 * @param logical_name  The caller's hasher symbol to forward to (e.g. "row_hash_left").
 */
NvrtcSource make_hash_routing_shim(char const* physical_name, char const* logical_name);

/**
 * @brief Generates a hasher routing shim on the single-index ABI
 * `(void const* const* columns, unsigned row_idx)`, for join kernels not yet migrated to the
 * dual-index ABI.
 *
 * @param physical_name The symbol the kernel calls (e.g. "row_hash_build").
 * @param logical_name  The caller's hasher symbol to forward to (e.g. "row_hash_right").
 */
NvrtcSource make_hash_routing_shim_legacy(char const* physical_name, char const* logical_name);

}  // namespace dbcompiler::join_common
