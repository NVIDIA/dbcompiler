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

#include <dbcompiler/table/table.hpp>
#include <dbcompiler/types.hpp>

#include <memory>

namespace dbcompiler {

/**
 * @brief Interface for completed sink operators that transfer ownership of a table result.
 *
 * A sink implements this interface when it retains the output table instead of forwarding rows to
 * another operator. After the sink's pipeline finishes, the runtime can move that result into a
 * continuation pipeline or return it as the query result without depending on the sink's concrete
 * type.
 */
class ResultSink {
 public:
  virtual ~ResultSink() = default;

  /**
   * @brief Hands the collected result to the caller.
   *
   * Callable once the operator's pipeline has finished, and only once: the result is moved out
   * rather than copied.
   */
  [[nodiscard]] virtual std::unique_ptr<Table> release_result() = 0;
};

/**
 * @brief Implemented by finalized sinks whose result can be read without transferring ownership.
 *
 * The sink keeps every buffer referenced by the returned table views valid, either by owning it or
 * by preserving an explicitly external lifetime such as catalog storage. Each consumer gets a
 * fresh view and may destroy it independently, but the sink must outlive all such views. Exposing
 * chunks individually preserves the producer's chunking and avoids one concatenated copy.
 */
class BorrowableResultSink {
 public:
  virtual ~BorrowableResultSink() = default;

  /**
   * @brief Returns the number of result chunks available after finalization.
   */
  [[nodiscard]] virtual SizeType num_result_chunks() const = 0;

  /**
   * @brief Returns a non-owning view of one finalized result chunk.
   *
   * The returned table is independently destructible but remains valid only while this sink is
   * alive. `chunk_idx` must be smaller than `num_result_chunks()`.
   */
  [[nodiscard]] virtual std::unique_ptr<Table> result_chunk_view(SizeType chunk_idx) const = 0;
};

}  // namespace dbcompiler
