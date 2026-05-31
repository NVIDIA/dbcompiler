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

namespace dbcompiler {

// Strings of at most this many bytes are stored inline in the upper 48 bits of the StringView
// word; longer strings live in a separate varlen buffer that the word's offset points into.
inline constexpr unsigned short short_string_inline_max_len = 6;

// We use unsigned long long here so that it can be used as a header in NVRTC.

__device__ inline unsigned short string_length(unsigned long long string_view)
{ return static_cast<unsigned short>(string_view & 0xFFFFu); }

__device__ inline unsigned long long string_offset(unsigned long long string_view)
{ return string_view >> 16; }

__device__ inline unsigned long long make_string_view(unsigned short length,
                                                      unsigned long long offset)
{ return static_cast<unsigned long long>(length) | (offset << 16); }

// Each string in the varlen buffer is guaranteed to start at a 4-byte aligned offset.
__device__ inline unsigned long long align_varlen_size(unsigned long long size)
{ return (size + 3ull) & ~3ull; }

}  // namespace dbcompiler
