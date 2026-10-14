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

// `DBCOMPILER_HOST_DEVICE` marks a function that GPU kernels, NVRTC fragments, and host code all
// compile. nvcc and NVRTC both define `__CUDACC__`.
#if defined(__CUDACC__)
#define DBCOMPILER_HOST_DEVICE __host__ __device__
#else
#define DBCOMPILER_HOST_DEVICE
#endif

// NVRTC fragments include this header only for the macro above. NVRTC cannot open standard library
// headers, so it skips the rest of this file. Only NVRTC defines `__CUDACC_RTC__`.
#if !defined(__CUDACC_RTC__)

#include <cassert>
#include <concepts>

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

/**
 * @brief Helper function for rounding an integer up to the next multiple of an alignment.
 *
 * @tparam Type1 The type of the value to align
 * @tparam Type2 The type of the alignment
 *
 * @param[in] value     The value to align
 * @param[in] alignment The alignment (must not be zero)
 *
 * @return The aligned value
 */
template <typename Type1, typename Type2>
  requires std::integral<Type1> && std::integral<Type2>
DBCOMPILER_HOST_DEVICE constexpr Type1 align_up(Type1 value, Type2 alignment)
{ return divide_round_up(value, alignment) * alignment; }

}  // namespace dbcompiler

#endif  // !defined(__CUDACC_RTC__)
