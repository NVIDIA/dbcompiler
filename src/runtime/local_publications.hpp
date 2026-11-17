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

#include "cuda_exchange.hpp"

#include <dbcompiler/runtime/exchange.hpp>

#include <functional>
#include <map>
#include <memory>
#include <span>
#include <vector>

namespace dbcompiler {

/**
 * @brief Holds the publications of the producers in this process, and delivers their chunks to
 *        the receivers in this process.
 *
 * "Local" describes where the chunks were produced, not where they go. A publication holds its
 * chunks for every receiver, including receivers in other processes, but delivers only to
 * receivers in this process. This is the part of an exchange backend that does not depend on how
 * many processes a run spans. CUDAExchangeBackend is this part alone. ClusterExchangeBackend adds
 * the chunks that other processes announce, and announces the chunks that this process publishes
 * for them.
 *
 * The owner supplies a router that gives the Route from each producer to each receiver. The route
 * decides how a publication prepares a chunk before recording it. When any receiver of a chunk
 * copies, the publication rejects position lists and compacts borrowed string characters, so the
 * copy moves only the chunk's own rows. This holds for a receiver in another process too. Its
 * chunks are staged into the runtime pools if they reference unregistered storage, preserving
 * their source-row coordinates. take_remote_bound() hands them to the owner for delivery.
 *
 * Calls to make_publication(), claim(), and take_remote_bound(), and the destruction of
 * publications, must not run concurrently with one another. Publications must be destroyed before
 * this object and its borrowed resources.
 */
class LocalPublications {
 public:
  /// How one receiver reads the chunks of one producer.
  struct Route {
    /// Whether the receiver's kernels read the producer's chunk in place or read a copy.
    ExchangeDeliveryClass delivery;
    /// Whether the receiver runs in another process. Only the owner can deliver to it.
    bool remote = false;
  };

  /// Gives the route from a producer instance to a receiver instance.
  using Router = std::function<Route(SizeType producer, SizeType receiver)>;

  /// A chunk that a producer in this process published, as one receiver in this process sees it.
  struct LocalChunk {
    /// Producer's instance index within its pipeline.
    SizeType producer;
    /// Position of the chunk among everything its producer published, counting chunks for every
    /// receiver. Receivers order their chunks by producer and then by this position, so every
    /// receiver of a broadcast sees the same chunks in the same order, wherever it runs.
    SizeType sequence;
    Table const* table;
    ExchangeDeliveryClass delivery;
  };

  /// A chunk that a producer in this process published for one receiver in another process.
  struct RemoteBoundChunk {
    ExchangeId exchange;
    /// Producer's instance index within its pipeline.
    SizeType producer;
    /// Position of the chunk among everything its producer published. See LocalChunk::sequence.
    SizeType sequence;
    /// Receiving instance's index in the consuming pipeline.
    SizeType receiver;
    Table const* table;
  };

  /**
   * @param[in] resources Resources that pipeline instances in this process use. The instance with
   *                      index `instance_idx` uses entry `instance_idx % resources.size()`, and a
   *                      copying receiver copies chunks into its entry's memory resource. The span
   *                      is read only during the call, but the memory resources are borrowed. They
   *                      must outlive this object and the chunks copied into them.
   * @param[in] router    Route between every producer in this process and each of its receivers.
   *                      Borrowing from another GPU requires that the receiving GPU can access the
   *                      producing GPU's memory pool.
   *
   * @throw LogicError if `resources` is empty.
   */
  LocalPublications(std::span<CUDAExchangeResource const> resources, Router router);
  ~LocalPublications();

  /**
   * @brief Creates the publication of a producer in this process. See
   *        ExchangeBackend::make_publication().
   */
  [[nodiscard]] std::unique_ptr<ExchangePublication> make_publication(
    ExchangeId exchange,
    SizeType producer,
    std::span<SizeType const> receivers,
    StageCompletion& completion);

  /**
   * @brief Whether any producer in this process has a live publication for `exchange`.
   */
  [[nodiscard]] bool has_publications(ExchangeId exchange) const;

  /**
   * @brief Claims the chunks that producers of `exchange` in this process published for
   *        `receiver`, without delivering them.
   *
   * The chunks are ordered by producer and then by sequence. They are empty when no producer of
   * `exchange` runs in this process. Each chunk points into its producer's publication, which must
   * outlive the chunk and every table delivered from it.
   *
   * This is used by CUDAExchangeBackend::make_input to claim the chunks and give them to the
   * CUDAExchangeInput. This is also used by ClusterExchangeBackend::make_input to claim the local
   * chunks first. Then, it takes the chunks that other ranks announced for this receiver and sorts
   * both sets together by (producer, sequence).
   *
   * Claiming is separate from delivery so that an owner can merge these chunks with chunks from
   * other processes before numbering them. ClusterExchangeBackend sorts both sets together by
   * producer and sequence, and uses each chunk's position in that order as its chunk ID.
   *
   * @param[in] exchange Exchange whose chunks to claim.
   * @param[in] receiver Instance index of a receiver in this process.
   *
   * @throw LogicError if a producer of `exchange` in this process has not passed its stage barrier
   *        or does not deliver to `receiver`, or if `receiver` already claimed its chunks of
   *        `exchange`.
   */
  [[nodiscard]] std::vector<LocalChunk> claim(ExchangeId exchange, SizeType receiver);

  /**
   * @brief Delivers one chunk from claim() to `receiver`.
   *
   * A borrowing receiver gets a view that reads the producer's buffers in place. A copying
   * receiver gets a copy in its own GPU's memory, allocated and made on `stream`, so the copy
   * overlaps with the consuming stage instead of running before it. Several workers may call this
   * concurrently.
   *
   * @param[in] chunk    Chunk that claim() returned for `receiver`.
   * @param[in] receiver Receiver that claimed `chunk`.
   * @param[in] chunk_id Position of the chunk in the receiver's input, stored as
   *                     Table::exchange_chunk_id. Must be unique within that input. Numbering in
   *                     producer and sequence order gives every receiver of a broadcast the same ID
   *                     for the same chunk, which operators such as the replicated semi join rely
   *                     on.
   * @param[in] stream   Stream of the calling worker.
   *
   * @return The delivered chunk, with the published chunk's Table::source_row_range. A borrowed
   *         view is valid only while the producer's publication lives.
   */
  [[nodiscard]] std::unique_ptr<Table> deliver(LocalChunk const& chunk,
                                               SizeType receiver,
                                               std::size_t chunk_id,
                                               cuda::stream_ref stream) const;

  /**
   * @brief Takes the chunks for receivers in other processes from every publication that became
   *        readable since the last call.
   *
   * The chunks of one publication are in sequence order. Each chunk points into its publication,
   * which must outlive every use of the chunk.
   *
   * This is used by ClusterExchangeBackend to groups the chunks by destination rank and turns each
   * one into an announcement.
   */
  [[nodiscard]] std::vector<RemoteBoundChunk> take_remote_bound();

 private:
  class Publication;

  std::vector<CUDAExchangeResource> resources_;
  Router router_;
  // Non-owning routing directory. Operators own publications and remove their entries on teardown.
  std::map<ExchangeId, std::map<SizeType, Publication*>> publications_;
};

/**
 * @brief Returns a router for a run in one process, which takes each pair's delivery class from
 *        `delivery`.
 *
 * @param[in] delivery      `delivery[producer_idx][receiver_idx]` is the class that a receiver on
 *                          resource `receiver_idx` uses for chunks from a producer on resource
 *                          `producer_idx`, where an instance's resource is its index modulo
 *                          `num_resources`.
 * @param[in] num_resources Number of resources the instances map onto.
 *
 * @throw LogicError if `delivery` does not have `num_resources` rows and columns.
 */
[[nodiscard]] LocalPublications::Router route_within_process(ExchangeDeliveryMatrix delivery,
                                                             SizeType num_resources);

}  // namespace dbcompiler
