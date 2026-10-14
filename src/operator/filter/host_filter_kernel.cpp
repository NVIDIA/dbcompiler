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

// Host filter kernel for the CPU backend. Clang compiles this file into bitcode, which the runtime
// links with the predicate fragment and optimizes so that the predicate is inlined into the loop,
// and into an object file that calls the separately compiled predicate. It must include only the
// headers allowed by the host kernel header check in CMakeLists.txt.

#include <dbcompiler/nvrtc/table.hpp>
#include <dbcompiler/types.hpp>

#include <bit>
#include <cstdint>

namespace dbcompiler {

/// Predicate to be linked at JIT time. It keeps the GPU fragment's signature: the host kernel
/// preloads nothing, so it passes a null `shared_base` and the same row for both indices.
extern "C" uint32_t filter_predicate(ColumnLayout const* cols,
                                     void const* shared_base,
                                     SizeType local_idx,
                                     SizeType global_idx);

namespace {

constexpr SizeType rows_per_mask = 64;

/// Evaluates the predicate on `num_rows` consecutive rows starting at `first_row`, where
/// `num_rows` is at most `rows_per_mask`, and returns a mask whose bit `lane_idx` is set when row
/// `first_row + lane_idx` passes. Apart from the OR into the mask, iterations are independent, so
/// the loop vectorizes once the predicate is inlined.
uint64_t evaluate_predicate_mask(ColumnLayout const* cols, SizeType first_row, SizeType num_rows)
{
  uint64_t mask = 0;
  for (SizeType lane_idx = 0; lane_idx < num_rows; ++lane_idx) {
    SizeType const row_idx = first_row + lane_idx;
    uint64_t const passed  = filter_predicate(cols, nullptr, row_idx, row_idx) != 0;
    mask |= passed << lane_idx;
  }
  return mask;
}

/// Writes `first_row + lane_idx` for every set bit `lane_idx` of `mask`, lowest first, starting at
/// `out_indices[out_count]`, and returns the new output count.
SizeType append_passing_rows(uint64_t mask,
                             SizeType first_row,
                             SizeType* out_indices,
                             SizeType out_count)
{
  while (mask != 0) {
    out_indices[out_count] = first_row + static_cast<SizeType>(std::countr_zero(mask));
    ++out_count;
    mask &= mask - 1;
  }
  return out_count;
}

}  // namespace

/// Writes the index of every row in `[0, num_rows)` that passes `filter_predicate` to
/// `out_indices` in ascending order and returns how many it wrote. `out_indices` must have room for
/// `num_rows` entries.
///
/// The loop evaluates a mask of 64 rows before writing any index, rather than appending each
/// passing row as it goes, because a conditional increment of the output count is a loop-carried
/// dependency that prevents LLVM from vectorizing the predicate loop.
extern "C" SizeType host_filter_kernel(ColumnLayout const* cols,
                                       SizeType num_rows,
                                       SizeType* out_indices)
{
  SizeType out_count           = 0;
  SizeType const num_full_rows = num_rows - num_rows % rows_per_mask;
  for (SizeType first_row = 0; first_row < num_full_rows; first_row += rows_per_mask) {
    uint64_t const mask = evaluate_predicate_mask(cols, first_row, rows_per_mask);
    out_count           = append_passing_rows(mask, first_row, out_indices, out_count);
  }
  if (num_full_rows < num_rows) {
    uint64_t const mask = evaluate_predicate_mask(cols, num_full_rows, num_rows - num_full_rows);
    out_count           = append_passing_rows(mask, num_full_rows, out_indices, out_count);
  }
  return out_count;
}

}  // namespace dbcompiler
