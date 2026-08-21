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

#include <dbcompiler/codegen/access_plan.hpp>

#include <optional>
#include <vector>

namespace dbcompiler {

class Expression;

[[nodiscard]] std::vector<char> emit_filter_bitcode_from_access_plans(
  Expression const& root, std::vector<std::optional<AccessPlan>> const& access_plans);

}  // namespace dbcompiler
