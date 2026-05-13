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

#include <cassert>
#include <concepts>

#if defined(__CUDACC__)
#define DBCOMPILER_HOST_DEVICE __host__ __device__
#else
#define DBCOMPILER_HOST_DEVICE
#endif

namespace dbcompiler {

/**
 * @brief Helper function for integer division by rounding up to next-higher integer.
 *
 * @tparam Type1 The type of the dividend
 * @tparam Type2 The type of the divisor
 *
 * @param[in] dividend The dividend
 * @param[in] divisor  The divisor (must not be zero)
 * @return The result of dividing dividend by divisor, rounded up
 */
template <typename Type1, typename Type2>
  requires std::integral<Type1> && std::integral<Type2>
DBCOMPILER_HOST_DEVICE constexpr Type1 divide_round_up(Type1 dividend, Type2 divisor)
{
  assert(divisor != 0);
  return dividend / divisor + (dividend % divisor != 0);
}

}  // namespace dbcompiler
