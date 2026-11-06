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
