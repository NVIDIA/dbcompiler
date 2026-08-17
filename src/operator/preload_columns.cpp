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

#include "preload_columns.hpp"

#include <dbcompiler/error.hpp>

#include <algorithm>
#include <format>
#include <string>
#include <vector>

namespace dbcompiler {

namespace {

std::string format_columns(std::vector<SizeType> const& columns)
{
  std::string text = "[";
  for (SizeType idx = 0; idx < columns.size(); ++idx) {
    text += std::format("{}{}", idx == 0 ? "" : ", ", columns[idx]);
  }
  return text + "]";
}

std::vector<SizeType> sorted_copy(std::vector<SizeType> const& columns)
{
  std::vector<SizeType> copy = columns;
  std::sort(copy.begin(), copy.end());
  return copy;
}

}  // namespace

std::vector<SizeType> common_preload_columns(char const* container_name,
                                             std::initializer_list<PreloadDeclaration> sources)
{
  PreloadDeclaration const* adopted = nullptr;
  for (PreloadDeclaration const& declaration : sources) {
    if (declaration.preload_columns.empty()) { continue; }
    if (adopted == nullptr) {
      adopted = &declaration;
      continue;
    }
    if (sorted_copy(adopted->preload_columns) != sorted_copy(declaration.preload_columns)) {
      throw LogicError{std::format(
        "{}: inconsistent TMA preload configuration: fragment '{}' was compiled to read staged "
        "columns {}, but fragment '{}' expects {}; compile linked fragments with the same preload "
        "columns",
        container_name,
        adopted->program_name,
        format_columns(adopted->preload_columns),
        declaration.program_name,
        format_columns(declaration.preload_columns))};
    }
  }
  return adopted == nullptr ? std::vector<SizeType>{} : adopted->preload_columns;
}

void expect_no_preload_columns(char const* container_name,
                               std::initializer_list<PreloadDeclaration> sources)
{
  for (PreloadDeclaration const& declaration : sources) {
    if (!declaration.preload_columns.empty()) {
      throw LogicError{std::format(
        "{}: fragment '{}' was compiled to read staged columns {}, but this container's kernels "
        "never stage a shared-memory tile; compile the fragment without preload columns",
        container_name,
        declaration.program_name,
        format_columns(declaration.preload_columns))};
    }
  }
}

}  // namespace dbcompiler
