/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/operator/anti_join.hpp>
#include <dbcompiler/operator/rle_semi_join.hpp>

namespace dbcompiler {

// Build-left anti join over a probe side whose join key is whole-column RLE encoded (e.g. TPC-H
// Q21: candidate l1 is the build/left side, lineitem l3 the probe/right side, with l_orderkey RLE
// encoded). Exactly as the row-oriented build-left anti join reuses the row-oriented semi-join
// probe, this run-oriented variant reuses the run-oriented semi-join probe verbatim: its mark-mask
// kernel and probe sink only record which build (left) rows matched, which is precisely the
// information the anti emit needs. The anti semantics (keep the *unmarked* rows) live entirely in
// `AntiJoinBuildLeftEmitOperator`, which reads the mask through the shared `MatchMaskSource`
// interface that `RleSemiJoinBuildLeftProbeOperator` implements. These aliases let RLE anti-join
// pipelines name the reused pieces under the `RleAntiJoinBuildLeft...` family.
using RleAntiJoinBuildLeftProbeCodeContainer = RleSemiJoinBuildLeftProbeCodeContainer;
using RleAntiJoinBuildLeftProbeOperator      = RleSemiJoinBuildLeftProbeOperator;
using RleAntiJoinBuildLeftEmitOperator       = AntiJoinBuildLeftEmitOperator;

}  // namespace dbcompiler
