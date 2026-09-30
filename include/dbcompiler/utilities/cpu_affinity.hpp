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

#include <span>
#include <vector>

namespace dbcompiler {
/// Returns the CPUs currently allowed for the calling thread.
[[nodiscard]] std::vector<int> current_cpu_affinity();

/// Restricts the calling thread to the allowed subset of cpus, restoring its affinity on exit.
/// An empty list leaves affinity unchanged. Throws if no requested CPU is allowed.
class CPUAffinityGuard {
 public:
  explicit CPUAffinityGuard(std::span<int const> cpus);
  /// Uses the dispatch caller's allowed CPUs for a pooled worker whose inherited mask may differ.
  /// An empty nearby CPU list selects the caller's full allowed set. Restores the worker on exit.
  CPUAffinityGuard(std::span<int const> cpus, std::span<int const> allowed_cpus);
  ~CPUAffinityGuard();
  CPUAffinityGuard(CPUAffinityGuard const&)            = delete;
  CPUAffinityGuard& operator=(CPUAffinityGuard const&) = delete;

 private:
  void set_affinity(std::span<int const> cpus, std::span<int const> allowed_cpus);
  std::vector<unsigned long> previous_;
};
}  // namespace dbcompiler
