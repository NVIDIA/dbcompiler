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

#include <dbcompiler/operator/base.hpp>
#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <vector>

namespace dbcompiler {

class Catalog;

/**
 * @brief Everything an operator needs from the run it is being built for.
 *
 * Grouped into one struct so that a new per-run input -- a later pipeline's reference to an
 * earlier one's build operator, for instance -- is added in one place rather than in every
 * blueprint's signature.
 */
struct RunContext {
  /// Catalog the run reads; must outlive the operators built from it.
  Catalog const* catalog;
  /// Maximum rows per scan chunk; see `TableScanOperator`.
  SizeType chunk_size;
  /// Stream for construction-time device work, such as initializing an operator's global state.
  /// execute() receives its stream separately from the pipeline driver.
  rmm::cuda_stream_view stream;
  /// Memory resource for device allocations the operator makes at construction.
  rmm::device_async_resource_ref mr;
};

/**
 * @brief How to build one operator, described once and reused by every run.
 *
 * Operators are cheap to create but the code they run is not, so the two are separated: a
 * blueprint holds the compiled code and the settings the operator was compiled with, and hands out
 * a new operator whenever a run needs one.
 *
 * Blueprints never change once compilation finishes, so runs may build from them concurrently.
 */
class OperatorBlueprint {
 public:
  virtual ~OperatorBlueprint() = default;

  OperatorBlueprint(OperatorBlueprint const&)            = delete;
  OperatorBlueprint& operator=(OperatorBlueprint const&) = delete;

  /**
   * @brief Returns the code this operator needs compiled, so a query can compile it all at once.
   *
   * Null for operators that run no generated code, such as a table scan. An operator never needs
   * more than one of these: a container already holds every kernel the operator runs, and those
   * are compiled together within it.
   */
  [[nodiscard]] virtual CodeContainer* code_container() { return nullptr; }

  /**
   * @brief Builds a fresh operator for one run.
   *
   * @param[in] context Inputs specific to this run; must outlive the returned operator.
   */
  [[nodiscard]] virtual std::unique_ptr<Operator> make_operator(
    RunContext const& context) const = 0;

 protected:
  OperatorBlueprint() = default;
};

/**
 * @brief One chain of operators that runs as a linear sequence.
 */
struct Pipeline {
  std::vector<std::unique_ptr<OperatorBlueprint>> operators;
};

}  // namespace dbcompiler
