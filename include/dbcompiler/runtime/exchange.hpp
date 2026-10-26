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

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <memory>
#include <span>

namespace dbcompiler {

class StageCompletion;
using ExchangeId = SizeType;

/**
 * @brief How one receiver obtains the chunks a producer publishes for it.
 *
 * The class is chosen per pair of GPUs when a query runs instead of by the plan or plan lowering,
 * so one compiled plan runs unchanged on machines whose GPUs are linked differently.
 */
enum class ExchangeDeliveryClass {
  /// The receiver's kernels read the producer's memory in place. This is cheap when the two GPUs
  /// are the same GPU or are connected by NVLink.
  borrow,
  /// The receiver copies each chunk into its own memory before any kernel reads it. Over PCIe,
  /// one bulk copy is generally cheaper than reading the remote GPU's memory in the kernel.
  copy,
};

/**
 * @brief The column shape a compiled plan gives the chunks that broadcast and gather deliver.
 *
 * Kernels are compiled for the exact shape the plan predicts, so this is chosen when a plan is
 * lowered. It decides which delivery classes a run may use. Hash and split shuffles always deliver
 * dense chunks.
 */
enum class ExchangeLayout {
  /// Chunks keep the shape they had before the exchange. A column can reach its rows through a
  /// position list. Runs of these plans always borrow. This suits a single GPU and GPUs that are
  /// all connected by NVLink.
  preserve,
  /// Lowering resolves every position list before a broadcast or gather, so each delivered chunk
  /// references only its own rows and copying it moves only those rows. Compressed values without
  /// a position list keep their encoding. Runs of these plans may borrow or copy.
  dense,
};

/**
 * @brief The chunks that one producer instance sends through an exchange.
 *
 * Each exchange sink owns one publication. While the producer stage runs, the sink's workers
 * append chunks, and the publication takes ownership of them. Receivers can read the chunks only
 * after finish() and the producer stage's barrier, which waits for the GPU work of every producer
 * in the stage. Work that writes a chunk may therefore still be pending on the appending worker's
 * stream when the chunk is appended. Once recorded, a chunk is never modified, so its receivers
 * can share it.
 *
 * Appending takes the worker's stream and memory resource because a publication may prepare a
 * chunk for its receivers before recording it. For example, when a receiver of the chunk copies,
 * the publication replaces a string column's borrowed character buffer with a compact owned copy.
 * The receiver then copies only the characters that the chunk's rows use rather than the whole
 * borrowed buffer.
 *
 * Several workers may append concurrently. The publication must outlive every ExchangeInput that
 * reads from it and every borrowed chunk those inputs return. The owners of any storage that the
 * published chunks borrow must live equally long.
 */
class ExchangePublication {
 public:
  virtual ~ExchangePublication() = default;

  /**
   * @brief Publishes a chunk to every receiver of this producer.
   *
   * @param[in] chunk  Chunk to publish. The publication takes ownership.
   * @param[in] stream Stream of the appending worker. Work that writes `chunk` may still be
   *                   pending on it. Any preparation of the chunk for its receivers is ordered on
   *                   it.
   * @param[in] mr     Memory resource for storage that the publication allocates while preparing
   *                   the chunk.
   *
   * @throw LogicError if `chunk` is null or finish() has been called.
   * @throw NotImplementedError if any receiver copies and a column of `chunk` has a position list.
   *        Plans compiled with ExchangeLayout::dense resolve position lists before every broadcast
   *        and gather.
   */
  virtual void append_to_all(std::unique_ptr<Table> chunk,
                             cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr) = 0;

  /**
   * @brief Publishes a chunk to one receiver of this producer.
   *
   * @param[in] receiver Receiver of the chunk. Must be one of the receivers passed to
   *                     ExchangeRuntime::make_publication().
   * @param[in] chunk    Chunk to publish. The publication takes ownership.
   * @param[in] stream   Stream of the appending worker. Work that writes `chunk` may still be
   *                     pending on it. Any preparation of the chunk for `receiver` is ordered on
   *                     it.
   * @param[in] mr       Memory resource for storage that the publication allocates while
   *                     preparing the chunk.
   *
   * @throw LogicError if `chunk` is null, finish() has been called, or `receiver` is not a
   *        receiver of this publication.
   * @throw NotImplementedError if `receiver` copies and a column of `chunk` has a position list.
   */
  virtual void append_to(SizeType receiver,
                         std::unique_ptr<Table> chunk,
                         cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr) = 0;

  /**
   * @brief Declares that this producer has published all of its chunks.
   *
   * Must be called exactly once, after every append has returned. The chunks become readable when
   * the stage barrier passed to ExchangeRuntime::make_publication() completes.
   *
   * @throw LogicError if called more than once.
   */
  virtual void finish() = 0;
};

/**
 * @brief A cursor over the chunks that every producer of an exchange published for one receiver.
 *
 * Each exchange source owns one input, and all host workers of the source's pipeline instance pull
 * chunks from it concurrently. For each producer, the receiver's delivery class decides whether it
 * borrows that producer's chunks in place or receives its own copies. The input must not outlive
 * the publications it reads from.
 */
class ExchangeInput {
 public:
  virtual ~ExchangeInput() = default;

  /**
   * @brief Returns a new chunk.
   *
   * Concurrent calls are allowed. Each chunk is returned by exactly one call, in an unspecified
   * order.
   *
   * A borrowed chunk reads the published chunk's buffers in the producer's memory, so it is valid
   * only while the publication lives, and the caller must not write into those buffers. Its table,
   * column, and position-list descriptors are new objects, although columns that shared a position
   * list still share one. Operations that allocate new buffers and point a descriptor at them, such
   * as Column::materialize(), therefore change only this chunk, never the published chunk or
   * another receiver's chunk.
   *
   * A copied chunk owns its storage in the receiver's GPU memory. The storage is allocated and
   * filled on `stream` and released in stream order on `stream`, so work on `stream` can read the
   * chunk without further synchronization.
   *
   * Every returned chunk keeps the published chunk's Table::source_row_range. Its
   * Table::exchange_chunk_id is unique within this input.
   *
   * @param[in] stream Stream of the calling worker.
   *
   * @return The chunk, or null once every chunk has been returned.
   */
  [[nodiscard]] virtual std::unique_ptr<Table> next(cuda::stream_ref stream) = 0;
};

/**
 * @brief Connects the producers of each exchange to its receivers.
 *
 * An exchange moves chunks from the instances of one pipeline to the instances of a pipeline in a
 * later stage. Each producer instance obtains an ExchangePublication from make_publication(), and
 * after the producer stage's barrier each receiving instance obtains an ExchangeInput from
 * make_input(). make_input() builds the receiver's chunk list from the producers' publications, so
 * it must run after every producer has finished and the producers' stage barrier has completed.
 * Producers and receivers are identified by their instance indices within their pipelines.
 * Operators use only these interfaces and never see where an instance runs or how chunks travel to
 * it, so a backend can change either without changing operators.
 *
 * The backend chooses, for each pair of producer and receiver, whether the receiver borrows or
 * copies (see ExchangeDeliveryClass). It performs every copy inside ExchangeInput::next(), so
 * copies overlap with the consuming stage's compute instead of delaying the stage barrier. The
 * runtime routes chunks but does not own them. Each publication holds its own chunks, and the
 * query keeps publications alive through the same pipeline dependencies that protect other
 * borrowed storage.
 *
 * Each query run uses one runtime. Calls to make_publication() and make_input(), and the
 * destruction of the publications and inputs they return, must not run concurrently with one
 * another. Every publication and input must be destroyed before the runtime that created it.
 */
class ExchangeRuntime {
 public:
  virtual ~ExchangeRuntime() = default;

  /**
   * @brief Creates the publication through which one producer instance sends chunks.
   *
   * @param[in]     exchange   Identifies the exchange. Its producers and receivers use the same ID.
   * @param[in]     producer   Instance index of the producer in its pipeline.
   * @param[in]     receivers  Instance indices of the receivers that this producer delivers to.
   *                           The span is read only during the call.
   * @param[in,out] completion Barrier of the producer's stage. The publication's chunks become
   *                           readable only after this barrier completes, and the backend may
   *                           register delivery work for the barrier to wait on. Must outlive the
   *                           publication.
   *
   * @return The publication, owned by the caller.
   *
   * @throw LogicError if `producer` already has a live publication for `exchange`.
   */
  [[nodiscard]] virtual std::unique_ptr<ExchangePublication> make_publication(
    ExchangeId exchange,
    SizeType producer,
    std::span<SizeType const> receivers,
    StageCompletion& completion) = 0;

  /**
   * @brief Creates the input through which one receiver reads the chunks of an exchange.
   *
   * Call this after every producer of `exchange` has called ExchangePublication::finish() and the
   * producers' stage barrier has completed. Every live publication of `exchange` must list
   * `receiver`. A receiver that no producer published a chunk for gets an input whose first
   * ExchangeInput::next() call returns null.
   *
   * @param[in] exchange Identifies the exchange, as passed to make_publication().
   * @param[in] receiver Instance index of the receiver in its pipeline.
   *
   * @return The input, owned by the caller. It is the only input for `receiver` in `exchange`.
   *
   * @throw LogicError if `exchange` has no live publication, a publication is not yet readable or
   *        does not list `receiver`, or `receiver` already has an input for `exchange`.
   */
  [[nodiscard]] virtual std::unique_ptr<ExchangeInput> make_input(ExchangeId exchange,
                                                                  SizeType receiver) = 0;
};

}  // namespace dbcompiler
