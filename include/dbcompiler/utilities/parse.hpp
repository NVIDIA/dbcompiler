/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <string_view>

namespace dbcompiler {

/**
 * @brief Parses a byte count with an optional binary K/M/G suffix.
 *
 * Suffixes are case-insensitive, so, for example, `24g` and `24G` both represent 24 GiB.
 *
 * @param[in] text Byte count to parse.
 * @return Parsed byte count.
 *
 * @throws LogicError If the input is empty, malformed, or outside the range of `std::size_t`.
 */
[[nodiscard]] std::size_t parse_byte_count(std::string_view text);

}  // namespace dbcompiler
