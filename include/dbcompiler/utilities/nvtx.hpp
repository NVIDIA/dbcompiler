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

#include <nvtx3/nvtx3.hpp>

namespace dbcompiler {

/**
 * @brief Tag type for the DBCompiler NVTX domain.
 *
 * Every NVTX range emitted by dbcompiler lives in this single domain so the ranges group together
 * under one "DBCompiler" domain in profiles.
 */
struct DBCompilerDomain {
  static constexpr char const* name{"DBCompiler"};  ///< NVTX domain name.
};

/**
 * @brief Alias for a scoped NVTX range in the DBCompiler domain.
 *
 * Example:
 * @code
 * void some_function() {
 *   dbcompiler::ScopedRange range{"custom_name"};
 *   ...
 * }
 * @endcode
 */
using ScopedRange = ::nvtx3::scoped_range_in<DBCompilerDomain>;

}  // namespace dbcompiler

/**
 * @brief Emits an NVTX range in the DBCompiler domain spanning the lifetime of the enclosing
 * function, named after the function.
 *
 * Example:
 * @code
 * void some_function() {
 *   DBCOMPILER_FUNC_RANGE();
 *   ...
 * }
 * @endcode
 */
#define DBCOMPILER_FUNC_RANGE() NVTX3_FUNC_RANGE_IN(dbcompiler::DBCompilerDomain)
