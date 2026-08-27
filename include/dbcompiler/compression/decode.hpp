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

#include <dbcompiler/compression/codec_spec.hpp>
#include <dbcompiler/compression/encoded_sequence.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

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
                                        rmm::cuda_stream_view stream,
                                        rmm::device_async_resource_ref mr);

/// Restores a complete encoded column leaf using the physical type underlying `type`.
[[nodiscard]] Buffer decode_full_stream(CodecKind kind,
                                        EncodedSlot const& encoded,
                                        DataType type,
                                        SizeType count,
                                        rmm::cuda_stream_view stream,
                                        rmm::device_async_resource_ref mr);

}  // namespace dbcompiler
