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

#include <dbcompiler/error.hpp>
#include <dbcompiler/io/read.hpp>

#include <unistd.h>

namespace dbcompiler::io {

void pread_exact(int file_descriptor,
                 std::uint8_t* destination,
                 std::size_t bytes,
                 std::int64_t offset)
{
  while (bytes > 0) {
    ssize_t const bytes_read =
      ::pread(file_descriptor, destination, bytes, static_cast<off_t>(offset));
    DBCOMPILER_EXPECTS(bytes_read > 0,
                       "pread_exact: read failed or reached EOF before filling the buffer",
                       SystemError);
    destination += bytes_read;
    bytes -= static_cast<std::size_t>(bytes_read);
    offset += bytes_read;
  }
}

}  // namespace dbcompiler::io
