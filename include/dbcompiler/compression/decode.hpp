/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/compression/encoded_sequence.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

namespace dbcompiler {

/**
 * @brief Restores one complete encoded leaf stream of physical element type `T`.
 *
 * `T` may be `int32_t`, `int64_t`, or `SizeType`.
 *
 * @throw NotImplementedError if `kind` has no whole-stream decoder for `T`.
 */
template <typename T>
[[nodiscard]] Buffer decode_full_stream(CodecKind kind,
                                        EncodedSlot const& encoded,
                                        SizeType count,
                                        cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr);

/// Restores a complete encoded column leaf using the physical type underlying `type`.
[[nodiscard]] Buffer decode_full_stream(CodecKind kind,
                                        EncodedSlot const& encoded,
                                        DataType type,
                                        SizeType count,
                                        cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
