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

#include <dbcompiler/ltoir_module.hpp>
#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda.h>

#include <memory>
#include <optional>
#include <variant>
#include <vector>

namespace dbcompiler {

/// Default number of rows in one TMA tile for the computed-project kernel.
inline constexpr SizeType project_default_tma_preload_tile_rows = 1024;

/**
 * @brief An input column that a project passes through to its output unchanged.
 */
struct MovedInputColumn {
  SizeType input_column_idx;
};

/**
 * @brief How a project produces one computed output column and what that column still needs after
 * the row kernel has run.
 *
 * Lowering decides the kind from the expression's type and shape. A fixed-width result is complete
 * once the row kernel has written it. So is an inline string, whose values can never exceed the
 * inline capacity of the StringView word. A view string contains words pointing into the source
 * column's bytes, and the operator then copies those bytes into a new buffer in a seperate kernel.
 */
struct ComputedColumnPlan {
  enum class Kind { fixed_width, inline_string, view_string };

  DataType type;
  Kind kind;
  /// Input column whose varlen buffer a view string's words point into. Set only for
  /// `view_string`.
  std::optional<SizeType> view_source;
};

/**
 * @brief One output position of a project: an input column moved through, or a column computed
 * here.
 *
 * Note that the codegen uses the computed column index numbered by their order among the computed
 * entries, not including the moved input columns.
 */
using ProjectColumn = std::variant<MovedInputColumn, ComputedColumnPlan>;

/**
 * @brief Compiled expression-project code ready for execution.
 *
 * The supplied LLVM module defines `project_row`. This container links it with the precompiled
 * project kernel.
 */
class ProjectCodeContainer : public CodeContainer {
 public:
  explicit ProjectCodeContainer(NvvmSource source);

  [[nodiscard]] CUfunction project_kernel() const;

  /**
   * @brief Returns the kernel's dynamic shared-memory ceiling.
   */
  [[nodiscard]] SizeType max_dynamic_smem_bytes() const;

  /**
   * @brief Returns the set of input columns using TMA preload.
   */
  [[nodiscard]] std::vector<SizeType> const& preload_columns() const;

 private:
  void resolve_kernels(LTOIRModule const& module);

  DeviceKernel project_kernel_{};
  SizeType max_dynamic_smem_bytes_{};
  std::vector<SizeType> preload_columns_;
};

/**
 * @brief A streaming operator that moves selected columns and evaluates new expressions.
 *
 * An index-only project is allocation-free and launches no kernel. A project with computed columns
 * evaluates all expressions in one kernel, then interleaves those owning columns with moved input
 * columns in the configured output order.
 */
class ProjectOperator : public Operator {
 public:
  /**
   * @brief Constructs an index-only project.
   *
   * @param[in] column_indices Indices of input columns to move, in output order. Must be unique.
   *
   * @throw LogicError if an input index is duplicated.
   */
  explicit ProjectOperator(std::vector<SizeType> column_indices);

  /**
   * @brief Constructs a generalized project.
   *
   * @param[in] code           Compiled row-evaluation code. Must be non-null exactly when
   *                           `output_columns` has a computed entry and must outlive this operator.
   * @param[in] output_columns What fills each result column, in output order.
   * @param[in] tile_rows      Input rows staged per tile. Must be a positive multiple of 128 and
   *                           at least the kernel block size.
   *
   * @throw LogicError if a moved input column is repeated, a plan's kind does not match its type,
   *        or `code` is inconsistent with the presence of computed columns.
   * @throw NotImplementedError for nullable computed columns.
   */
  ProjectOperator(ProjectCodeContainer const* code,
                  std::vector<ProjectColumn> output_columns,
                  SizeType tile_rows = project_default_tma_preload_tile_rows);

  /**
   * @brief Consumes one input chunk and produces its projected columns.
   *
   * @throw LogicError if `input` is null or an input mapping is out of range.
   */
  OperatorState execute(std::unique_ptr<Table> input,
                        std::unique_ptr<Table>& output,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr) override;

 private:
  ProjectCodeContainer const* code_;
  std::vector<ProjectColumn> output_columns_;
  /// The computed entries of `output_columns_` in order, the schema of the computed table.
  std::vector<ComputedColumnPlan> computed_columns_;
  SizeType tile_rows_{project_default_tma_preload_tile_rows};
};

}  // namespace dbcompiler
