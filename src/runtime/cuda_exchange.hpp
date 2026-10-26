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

#include <dbcompiler/runtime/buffer_transport.hpp>
#include <dbcompiler/runtime/exchange.hpp>
#include <dbcompiler/runtime/topology.hpp>

#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace dbcompiler {

struct CUDAExchangeResource {
  GPUDeviceId device;
  rmm::device_async_resource_ref mr;
  BufferTransport const* transport = nullptr;
};

/// Delivery class for each ordered pair of exchange resources, indexed [producer][receiver].
using ExchangeDeliveryMatrix = std::vector<std::vector<ExchangeDeliveryClass>>;

/**
 * @brief Chooses the exchange layout for a plan compiled for `gpus`.
 *
 * Returns dense when any two of the GPUs are connected only by PCIe, because their receivers will
 * copy. Returns preserve for one GPU or for GPUs that are all connected by NVLink.
 */
[[nodiscard]] ExchangeLayout choose_exchange_layout(std::span<GPUDeviceId const> gpus,
                                                    MachineTopology const& topology);

/**
 * @brief Chooses the delivery class for every ordered pair of `gpus`.
 *
 * A plan with the preserve layout always borrows, because its chunks can reach shared storage
 * through position lists. For a dense plan, a requested class applies to every pair, including a
 * GPU paired with itself. Otherwise a receiver borrows from its own GPU and from GPUs connected to
 * it by NVLink, and copies from GPUs connected only by PCIe.
 *
 * @throw NotImplementedError if `requested` is copy and the plan has the preserve layout.
 */
[[nodiscard]] ExchangeDeliveryMatrix resolve_exchange_delivery(
  std::span<GPUDeviceId const> gpus,
  MachineTopology const& topology,
  ExchangeLayout layout,
  std::optional<ExchangeDeliveryClass> requested);

/**
 * @brief Delivers tables within a mutually accessible GPU group.
 *
 * Instance indices map round-robin onto resources. Each pair of producer and receiver resources
 * has a delivery class. A borrowing receiver reads the producer's chunks in place, which relies on
 * setup having enabled access to the group's pools. A copying receiver copies each chunk into its
 * own resource inside ExchangeInput::next, on the calling worker's stream, so copies overlap with
 * the consuming stage. A chunk for a copying receiver must have no position lists, which a plan
 * with the dense exchange layout guarantees. When any receiver of a chunk copies, the publication
 * first compacts the chunk's borrowed string characters on the producer, so receivers never gather
 * characters out of another GPU's memory. Publications and inputs must be destroyed before this
 * service and its borrowed resources.
 */
class CUDAExchangeRuntime final : public ExchangeRuntime {
 public:
  /**
   * @brief Constructs a runtime that uses `delivery` between every pair of resources.
   *
   * @param[in] resources Resources that pipeline instances use. The instance with index
   *                      `instance_idx` uses entry `instance_idx % resources.size()`, and a copying
   *                      receiver copies chunks into its entry's memory resource. An entry without
   *                      a transport copies through a CUDA transport that the runtime owns. The
   *                      span is read only during the call, but the memory resources and
   *                      transports are borrowed. They must outlive the runtime, and each memory
   *                      resource must also outlive the chunks copied into it.
   * @param[in] delivery  Delivery class for every pair of producer and receiver entries, including
   *                      an entry paired with itself. Borrowing from another GPU requires that the
   *                      receiving GPU can access the producing GPU's memory pool.
   *
   * @throw LogicError if `resources` is empty.
   */
  explicit CUDAExchangeRuntime(std::span<CUDAExchangeResource const> resources,
                               ExchangeDeliveryClass delivery = ExchangeDeliveryClass::borrow);

  /**
   * @brief Constructs a runtime that uses a separate delivery class for each pair of resources.
   *
   * resolve_exchange_delivery() builds such a matrix from the machine topology.
   *
   * @param[in] resources Resources that pipeline instances use, with the same meaning and lifetime
   *                      requirements as in the constructor that takes a single delivery class.
   * @param[in] delivery  `delivery[producer_idx][receiver_idx]` is the class that a receiver on
   *                      entry `receiver_idx` uses for chunks from a producer on entry
   *                      `producer_idx`. Must have one row and one column per entry of
   *                      `resources`.
   *
   * @throw LogicError if `resources` is empty or `delivery` does not have one row and one column
   *        per entry of `resources`.
   */
  CUDAExchangeRuntime(std::span<CUDAExchangeResource const> resources,
                      ExchangeDeliveryMatrix delivery);

  ~CUDAExchangeRuntime() override;

  std::unique_ptr<ExchangePublication> make_publication(ExchangeId exchange,
                                                        SizeType producer,
                                                        std::span<SizeType const> receivers,
                                                        StageCompletion& completion) override;

  std::unique_ptr<ExchangeInput> make_input(ExchangeId exchange, SizeType receiver) override;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dbcompiler
