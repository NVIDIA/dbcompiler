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
#include <dbcompiler/utilities/cpu_affinity.hpp>

#include <sched.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstring>
#include <string>

namespace dbcompiler {
namespace {
std::vector<unsigned long> affinity_mask()
{
  std::vector<unsigned long> mask(16);
  while (::sched_getaffinity(0,
                             mask.size() * sizeof(unsigned long),
                             reinterpret_cast<cpu_set_t*>(mask.data())) != 0) {
    DBCOMPILER_EXPECTS(errno == EINVAL, "Cannot read CPU affinity", SystemError);
    mask.resize(mask.size() * 2);
  }
  return mask;
}
constexpr std::size_t bits_per_word = sizeof(unsigned long) * CHAR_BIT;
}  // namespace

std::vector<int> current_cpu_affinity()
{
  std::vector<unsigned long> const mask = affinity_mask();
  std::vector<int> cpus;
  for (std::size_t cpu = 0; cpu < mask.size() * bits_per_word; ++cpu) {
    if ((mask[cpu / bits_per_word] & (1UL << (cpu % bits_per_word))) != 0) {
      cpus.push_back(static_cast<int>(cpu));
    }
  }
  return cpus;
}

CPUAffinityGuard::CPUAffinityGuard(std::span<int const> cpus)
{
  if (cpus.empty()) { return; }
  set_affinity(cpus, current_cpu_affinity());
}

CPUAffinityGuard::CPUAffinityGuard(std::span<int const> cpus, std::span<int const> allowed_cpus)
{ set_affinity(cpus.empty() ? allowed_cpus : cpus, allowed_cpus); }

void CPUAffinityGuard::set_affinity(std::span<int const> cpus, std::span<int const> allowed_cpus)
{
  previous_ = affinity_mask();
  std::vector<unsigned long> selected(previous_.size(), 0);
  bool any = false;
  for (int cpu : cpus) {
    DBCOMPILER_EXPECTS(cpu >= 0, "CPU affinity contains a negative CPU ID");
    std::size_t const word = static_cast<std::size_t>(cpu) / bits_per_word;
    if (word >= previous_.size()) { continue; }
    unsigned long const bit = 1UL << (cpu % bits_per_word);
    if (std::find(allowed_cpus.begin(), allowed_cpus.end(), cpu) != allowed_cpus.end()) {
      selected[word] |= bit;
      any = true;
    }
  }
  DBCOMPILER_EXPECTS(any, "No allowed CPU is near the selected GPU", NotImplementedError);
  if (::sched_setaffinity(0,
                          selected.size() * sizeof(unsigned long),
                          reinterpret_cast<cpu_set_t const*>(selected.data())) != 0) {
    throw SystemError{std::string{"Cannot bind CPU affinity: "} + std::strerror(errno)};
  }
}

CPUAffinityGuard::~CPUAffinityGuard()
{
  if (!previous_.empty()) {
    ::sched_setaffinity(0,
                        previous_.size() * sizeof(unsigned long),
                        reinterpret_cast<cpu_set_t const*>(previous_.data()));
  }
}
}  // namespace dbcompiler
