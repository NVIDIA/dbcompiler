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

#include <cstddef>
#include <cstdint>

namespace dbcompiler::io {

/**
 * @brief Reads exactly `bytes` bytes from a file descriptor at an absolute offset.
 *
 * Retries partial reads until the requested range is filled. The file descriptor's current
 * position is not changed.
 *
 * @param[in] file_descriptor File descriptor to read.
 * @param[out] destination    Buffer receiving the bytes.
 * @param[in] bytes           Number of bytes to read.
 * @param[in] offset          Absolute file offset at which to start reading.
 *
 * @throw SystemError if the read fails or reaches EOF before filling the buffer.
 */
void pread_exact(int file_descriptor,
                 std::uint8_t* destination,
                 std::size_t bytes,
                 std::int64_t offset);

}  // namespace dbcompiler::io
