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

namespace dbcompiler {

/**
 * @brief Returns the Gregorian year of a date given as days since 1970-01-01.
 *
 * Implements Howard Hinnant's civil-from-days algorithm. Handles negative `days` (dates before the
 * epoch).
 */
__device__ inline int year_from_epoch_days(int days)
{
  long long const z            = static_cast<long long>(days) + 719468;
  long long const era          = (z >= 0 ? z : z - 146096) / 146097;
  unsigned long long const doe = static_cast<unsigned long long>(z - era * 146097);
  unsigned long long const yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  long long const y            = static_cast<long long>(yoe) + era * 400;
  unsigned long long const doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  unsigned long long const mp  = (5 * doy + 2) / 153;
  unsigned int const month =
    mp < 10 ? static_cast<unsigned int>(mp) + 3 : static_cast<unsigned int>(mp) - 9;
  return static_cast<int>(y + (month <= 2 ? 1 : 0));
}

}  // namespace dbcompiler
