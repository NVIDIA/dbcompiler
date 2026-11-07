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

#include "run_placement.hpp"

#include <dbcompiler/error.hpp>

#include <algorithm>

namespace dbcompiler {

RunPlacement::RunPlacement(std::span<GPUDeviceId const> available,
                           ExecuteOptions const& options,
                           SizeType rank,
                           SizeType num_ranks)
  : gpus{options.gpus.value_or(std::vector<GPUDeviceId>{available.begin(), available.end()})},
    rank{rank},
    num_ranks{num_ranks},
    num_instances{options.num_instances.value_or(static_cast<SizeType>(gpus.size() * num_ranks))},
    num_threads{options.num_threads.value_or(static_cast<SizeType>(gpus.size()))},
    num_hash_partitions{options.num_hash_partitions.value_or(num_instances)},
    exchange_delivery{options.exchange_delivery}
{
  DBCOMPILER_EXPECTS(!gpus.empty(), "Execution GPU group must not be empty");
  DBCOMPILER_EXPECTS(num_ranks > 0 && rank < num_ranks, "Invalid rank position");
  DBCOMPILER_EXPECTS(num_instances > 0 && num_hash_partitions > 0,
                     "Instance and hash partition counts must be positive");
  DBCOMPILER_EXPECTS(num_instances >= total_gpus(),
                     "num_instances must provide at least one pipeline instance per selected GPU");
  DBCOMPILER_EXPECTS(num_threads >= gpus.size(),
                     "num_threads must provide at least one host worker per selected GPU");
  for (std::size_t gpu_idx = 0; gpu_idx < gpus.size(); ++gpu_idx) {
    DBCOMPILER_EXPECTS(
      std::find(available.begin(), available.end(), gpus[gpu_idx]) != available.end(),
      "Execution GPU is not enabled");
    DBCOMPILER_EXPECTS(
      std::find(gpus.begin(), gpus.begin() + gpu_idx, gpus[gpu_idx]) == gpus.begin() + gpu_idx,
      "Duplicate GPU in execution group");
  }
}

}  // namespace dbcompiler
