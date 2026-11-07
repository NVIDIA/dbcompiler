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
 * remote. Its chunks are prepared as for a copying receiver and travel in two steps:
 *
 * 1. When the producer's stage ends, the query calls take_announcements(), which announces every
 *    chunk for a remote receiver: the chunk's shape, its control metadata, and a descriptor of
 *    each buffer. The query sends the announcements with its stage barrier, and each rank passes
 *    what it received to receive_announcements().
 * 2. During the consuming stage, a worker that draws an announced chunk from its input reads the
 *    buffers into its own GPU's memory and returns the owned copy. The read runs on that worker,
 *    so the other workers of the GPU keep processing chunks meanwhile.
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
   * @throw NotImplementedError if such a chunk has a compressed column, a column with a position
   *        list, or a buffer outside the registered memory.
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
