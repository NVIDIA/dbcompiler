/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstdint>

namespace dbcompiler {

/**
 * @brief Inserts build hashes into a Bloom filter after grouping their high eight bits.
 *
 * Preserves the input hashes and existing filter bits. The caller zeros a new filter before use.
 * All work and temporary-buffer releases are ordered on stream. Empty input is a no-op.
 */
void build_partitioned_bloom_filter(uint32_t const* hashes,
                                    SizeType num_rows,
                                    uint32_t* bloom_filter,
                                    SizeType num_words,
                                    cuda::stream_ref stream,
                                    rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
