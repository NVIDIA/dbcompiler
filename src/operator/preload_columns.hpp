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

#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/types.hpp>

#include <initializer_list>
#include <string>
#include <vector>

namespace dbcompiler {

/**
 * @brief Non-owning view of the metadata used to validate a fragment's preload columns.
 *
 * Adapts both `NvrtcSource` and `NvvmSource` to the common representation accepted by the preload
 * validation routines. The program name identifies the fragment in diagnostics. The source must
 * outlive this view.
 */
struct PreloadDeclaration {
  std::string const& program_name;
  std::vector<SizeType> const& preload_columns;

  PreloadDeclaration(NvrtcSource const& source)
    : program_name{source.program_name}, preload_columns{source.preload_columns}
  {
  }
  PreloadDeclaration(NvvmSource const& source)
    : program_name{source.program_name}, preload_columns{source.preload_columns}
  {
  }
};

/**
 * @brief Returns the set of columns preloaded by `sources`.
 *
 * All non-empty declarations must contain the same columns. Although staging their union would be
 * valid, disagreement is treated as a likely code-generation configuration error.
 *
 * @throw LogicError if two sources declare different non-empty sets, naming both fragments.
 *
 * @param[in] container_name Container name used in the failure message.
 * @param[in] sources        The fragment sources a kernel of the container links.
 *
 * @return The common preload set; empty when no source declares one.
 */
[[nodiscard]] std::vector<SizeType> common_preload_columns(
  char const* container_name, std::initializer_list<PreloadDeclaration> sources);

/**
 * @brief Verifies that no source in `sources` expects a staged tile.
 *
 * Guards the containers whose kernels never stage shared memory (e.g., the join builds): a fragment
 * compiled to read a preloaded tile would read unstaged shared memory there, so reject it at
 * construction instead.
 *
 * @throw LogicError if a source declares a non-empty preload set, naming the fragment.
 *
 * @param[in] container_name Container name used in the failure message.
 * @param[in] sources        The fragment sources a kernel of the container links.
 */
void expect_no_preload_columns(char const* container_name,
                               std::initializer_list<PreloadDeclaration> sources);

}  // namespace dbcompiler
