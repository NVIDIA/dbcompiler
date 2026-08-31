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

#include <dbcompiler/operator/join_build.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>

namespace dbcompiler::inner_join {

/**
 * @brief Builds late-materialized inner-join output from matched row-index pairs.
 *
 * The indices become position lists without gathering column data. Output contains every probe
 * column followed by the selected build columns. `build` must outlive the returned table.
 *
 * @param[in] probe_input    The probe chunk the pairs index into; consumed.
 * @param[in] probe_indices  Probe row of each emitted pair.
 * @param[in] build_indices  Build row of each emitted pair, parallel to `probe_indices`.
 * @param[in] build          Finalized build operator holding the concatenated build table.
 */
[[nodiscard]] std::unique_ptr<Table> compose_probe_output(
  std::unique_ptr<Table> probe_input,
  rmm::device_uvector<SizeType> probe_indices,
  rmm::device_uvector<SizeType> build_indices,
  JoinBuildConcatenateOperator const& build,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr);

}  // namespace dbcompiler::inner_join
