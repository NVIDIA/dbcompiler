/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "cuda_exchange.hpp"
#include "remote_memory.hpp"
#include "run_placement.hpp"

#include <dbcompiler/runtime/cluster_control_plane.hpp>
#include <dbcompiler/runtime/exchange.hpp>

#include <memory>
#include <span>
#include <vector>

namespace dbcompiler {

/**
 * @brief Delivers exchange chunks between the ranks of a run that spans several processes.
 *
 * Each rank runs one of these over its own GPUs. Receivers in the same process borrow or copy as
 * the delivery matrix says, exactly as with CUDAExchangeBackend. A receiver in another process is
 * remote. Its chunks travel in two steps:
 *
 * 1. When the producer's stage ends, the query calls take_announcements(), which announces every
 *    chunk for a remote receiver: the chunk's shape, its control metadata, and a descriptor of
 *    each buffer. The query sends the announcements with its stage barrier, and each rank passes
 *    what it received to receive_announcements().
 * 2. During the consuming stage, a worker that draws an announced chunk from its input reads the
 *    buffers using the selected transport. NIXL returns an owned local copy. VMM returns views
 *    into peer pools mapped during cluster initialization.
 *
 * Every receiver orders its chunks by producer instance and then by the producer's publication
 * order, so all receivers of a broadcast see each chunk at the same position, wherever the
 * producer runs. Operators such as the replicated semi join rely on that.
 *
 * Announced chunks must stay alive until their readers are done. The query keeps every
 * publication with a remote receiver until the barrier that ends the consuming stage, which is
 * after every read of it has returned.
 */
class ClusterExchangeBackend final : public ExchangeBackend {
 public:
  /**
   * @param resources       This rank's GPUs, in the order of `placement.gpus`.
   * @param delivery        Delivery class for each pair of this rank's GPUs.
   * @param placement       The run's placement, which decides the rank of every instance.
   * @param remote_memory   Describes this rank's registered memory and reads other ranks'. Every
   *                        GPU's memory resource must allocate from registered memory.
   * @param control_plane   The run's cluster. A read is not posted, and its result not used, once
   *                        the cluster has failed, because a failed rank may already have freed
   *                        what it announced.
   *
   * @throw LogicError if `resources` does not match `placement.gpus` or `delivery` does not have
   *        one row and one column per entry of `resources`.
   */
  ClusterExchangeBackend(std::span<CUDAExchangeResource const> resources,
                         ExchangeDeliveryMatrix delivery,
                         RunPlacement const& placement,
                         RemoteMemory const& remote_memory,
                         ClusterControlPlane const& control_plane);
  ~ClusterExchangeBackend() override;

  std::unique_ptr<ExchangePublication> make_publication(ExchangeId exchange,
                                                        SizeType producer,
                                                        std::span<SizeType const> receivers,
                                                        StageCompletion& completion) override;
  std::unique_ptr<ExchangeInput> make_input(ExchangeId exchange, SizeType receiver) override;

  /**
   * @brief Announces the chunks for remote receivers of every publication that became readable
   *        since the last call, as one payload per rank.
   *
   * Element r holds what this rank announces to rank r. The element for this rank is always
   * empty of announcements, because a local receiver needs none.
   *
   * @throw NotImplementedError for a dense announcement if a column is encoded or has a position
   *        list, or if the transport raises LogicError while describing a buffer (for example,
   *        when the buffer is outside registered memory).
   */
  [[nodiscard]] std::vector<ClusterPayload> take_announcements();

  /**
   * @brief Records the announcements that `source_rank` addressed to this rank.
   *
   * @throw LogicError if the payload is malformed or names a receiver of another rank.
   */
  void receive_announcements(SizeType source_rank, std::span<std::byte const> payload);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dbcompiler
