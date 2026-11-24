/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/codegen/access_plan.hpp>

#include <optional>
#include <vector>

namespace dbcompiler {

class Expression;

[[nodiscard]] std::vector<char> emit_filter_bitcode_from_access_plans(
  Expression const& root, std::vector<std::optional<AccessPlan>> const& access_plans);

}  // namespace dbcompiler
