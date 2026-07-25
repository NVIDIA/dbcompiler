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
#include <dbcompiler/utilities/parse.hpp>

#include <charconv>
#include <limits>
#include <system_error>

namespace dbcompiler {

std::size_t parse_byte_count(std::string_view text)
{
  DBCOMPILER_EXPECTS(!text.empty(), "parse_byte_count: empty byte count");

  std::size_t value          = 0;
  char const* const text_end = text.data() + text.size();
  auto const [suffix, error] = std::from_chars(text.data(), text_end, value);
  DBCOMPILER_EXPECTS(error != std::errc::invalid_argument,
                     "parse_byte_count: byte count has no leading digits");
  DBCOMPILER_EXPECTS(error != std::errc::result_out_of_range,
                     "parse_byte_count: byte count exceeds size_t");

  std::size_t shift = 0;
  if (suffix != text_end) {
    switch (*suffix) {
      case 'k':
      case 'K': shift = 10; break;
      case 'm':
      case 'M': shift = 20; break;
      case 'g':
      case 'G': shift = 30; break;
      default: throw LogicError{"parse_byte_count: invalid byte count suffix"};
    }
    DBCOMPILER_EXPECTS(suffix + 1 == text_end,
                       "parse_byte_count: trailing characters in byte count");
  }

  DBCOMPILER_EXPECTS(value <= (std::numeric_limits<std::size_t>::max() >> shift),
                     "parse_byte_count: byte count exceeds size_t");
  return value << shift;
}

}  // namespace dbcompiler
