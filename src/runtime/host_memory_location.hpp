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

#include <dbcompiler/runtime/memory_location.hpp>

#include <cstddef>

namespace dbcompiler::detail {
// Register only ranges whose allocation policy guarantees one CPU NUMA home. Pool suballocations
// inherit this guarantee. Buffers snapshot it at construction and never consult it while executing.
void register_host_memory(void* pointer, std::size_t bytes, CpuNumaNodeId node);
void unregister_host_memory(void* pointer) noexcept;
}  // namespace dbcompiler::detail
