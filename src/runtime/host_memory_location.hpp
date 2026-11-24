/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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
