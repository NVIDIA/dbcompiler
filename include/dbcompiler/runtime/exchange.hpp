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
#include <span>

namespace dbcompiler {

class StageCompletion;
using ExchangeId = SizeType;

/**
 * @brief Sink-owned publication of immutable chunks and their delivery state.
 *
 * append_to_all() and append_to() may be called concurrently. finish() is called once after
 * publishing workers stop. The stage barrier completes producer GPU work and required delivery
 * before any source reads. This endpoint and all borrowed input owners survive delivery and every
 * downstream borrowed read.
 */
class ExchangePublication {
 public:
  virtual ~ExchangePublication() = default;
  /// Publishes one chunk to every receiver configured for this producer.
  virtual void append_to_all(std::unique_ptr<Table> chunk) = 0;
  /// Publishes one chunk only to `receiver`, which must be configured for this producer.
  virtual void append_to(SizeType receiver, std::unique_ptr<Table> chunk) = 0;
  virtual void finish()                                                   = 0;
};

/**
 * @brief One receiver's cursor over completed deliveries, shared by its host workers.
 *
 * next() may be called concurrently after the producer and delivery barrier. A null result marks
 * exhaustion. Each chunk is emitted once. Borrowed views depend on the publishing endpoint;
 * received owning copies transfer ownership downstream, with releases ordered on stream.
 */
class ExchangeInput {
 public:
  virtual ~ExchangeInput()                                                        = default;
  [[nodiscard]] virtual std::unique_ptr<Table> next(cuda::stream_ref stream)      = 0;
};

/**
 * @brief Connects logical exchange endpoints independently of process and GPU placement.
 *
 * The query owns this service. Sinks own publications, and sources own their input cursors.
 * Backends arrange receive allocation and delivery before consumer construction, register their
 * transfer work with the producer stage, and keep CUDA or network details outside operators.
 * Published storage is retained by endpoint dependencies rather than a second ownership graph.
 * Backends preserve Table::source_row_range as control metadata alongside the column buffers.
 * The query coordinator serializes endpoint creation and destruction.
 */
class ExchangeRuntime {
 public:
  virtual ~ExchangeRuntime() = default;
  [[nodiscard]] virtual std::unique_ptr<ExchangePublication> make_publication(
    ExchangeId exchange,
    SizeType producer,
    std::span<SizeType const> receivers,
    StageCompletion& completion) = 0;
  /// Creates the sole cursor for this receiver, after the stage barrier.
  [[nodiscard]] virtual std::unique_ptr<ExchangeInput> make_input(ExchangeId exchange,
                                                                  SizeType receiver) = 0;
};

}  // namespace dbcompiler
