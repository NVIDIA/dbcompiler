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

#include "cuda_exchange.hpp"

#include "local_publications.hpp"

#include <dbcompiler/error.hpp>

#include <atomic>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

class CUDAExchangeInput final : public ExchangeInput {
 public:
  CUDAExchangeInput(LocalPublications const& publications,
                    SizeType receiver,
                    std::vector<LocalPublications::LocalChunk> chunks)
    : publications_{publications}, receiver_{receiver}, chunks_{std::move(chunks)}
  {
  }

  std::unique_ptr<Table> next(cuda::stream_ref stream) override
  {
    // The constructor receives every chunk this receiver should see, so `chunks_` never changes
    // while workers read it.
    std::size_t const chunk_idx = next_.fetch_add(1, std::memory_order_relaxed);
    if (chunk_idx >= chunks_.size()) { return nullptr; }
    return publications_.deliver(chunks_[chunk_idx], receiver_, chunk_idx, stream);
  }

 private:
  LocalPublications const& publications_;
  SizeType receiver_;
  std::vector<LocalPublications::LocalChunk> chunks_;
  std::atomic<std::size_t> next_{0};
};

}  // namespace

ExchangeLayout choose_exchange_layout(std::span<GPUDeviceId const> gpus,
                                      MachineTopology const& topology)
{
  for (std::size_t first_idx = 0; first_idx < gpus.size(); ++first_idx) {
    for (std::size_t second_idx = first_idx + 1; second_idx < gpus.size(); ++second_idx) {
      if (!topology.nvlink_connected(gpus[first_idx], gpus[second_idx])) {
        return ExchangeLayout::dense;
      }
    }
  }
  return ExchangeLayout::preserve;
}

ExchangeDeliveryMatrix resolve_exchange_delivery(std::span<GPUDeviceId const> gpus,
                                                 MachineTopology const& topology,
                                                 ExchangeLayout layout,
                                                 std::optional<ExchangeDeliveryClass> requested)
{
  if (layout == ExchangeLayout::preserve) {
    DBCOMPILER_EXPECTS(requested != ExchangeDeliveryClass::copy,
                       "Copying exchange delivery needs a plan compiled with the dense exchange "
                       "layout",
                       NotImplementedError);
    requested = ExchangeDeliveryClass::borrow;
  }
  ExchangeDeliveryMatrix delivery(gpus.size());
  for (std::size_t producer_idx = 0; producer_idx < gpus.size(); ++producer_idx) {
    for (std::size_t receiver_idx = 0; receiver_idx < gpus.size(); ++receiver_idx) {
      GPUDeviceId const producer = gpus[producer_idx];
      GPUDeviceId const receiver = gpus[receiver_idx];
      bool const cheap_to_borrow =
        producer == receiver || topology.nvlink_connected(producer, receiver);
      delivery[producer_idx].push_back(requested.value_or(
        cheap_to_borrow ? ExchangeDeliveryClass::borrow : ExchangeDeliveryClass::copy));
    }
  }
  return delivery;
}

CUDAExchangeBackend::CUDAExchangeBackend(std::span<CUDAExchangeResource const> resources,
                                         ExchangeDeliveryClass delivery)
  : CUDAExchangeBackend{
      resources,
      ExchangeDeliveryMatrix(resources.size(),
                             std::vector<ExchangeDeliveryClass>(resources.size(), delivery))}
{
}

CUDAExchangeBackend::CUDAExchangeBackend(std::span<CUDAExchangeResource const> resources,
                                         ExchangeDeliveryMatrix delivery)
  : publications_{std::make_unique<LocalPublications>(
      resources,
      route_within_process(std::move(delivery), static_cast<SizeType>(resources.size())))}
{
}

CUDAExchangeBackend::~CUDAExchangeBackend() = default;

std::unique_ptr<ExchangePublication> CUDAExchangeBackend::make_publication(
  ExchangeId exchange,
  SizeType producer,
  std::span<SizeType const> receivers,
  StageCompletion& completion)
{ return publications_->make_publication(exchange, producer, receivers, completion); }

std::unique_ptr<ExchangeInput> CUDAExchangeBackend::make_input(ExchangeId exchange,
                                                               SizeType receiver)
{
  DBCOMPILER_EXPECTS(publications_->has_publications(exchange), "Exchange has no live producers");
  return std::make_unique<CUDAExchangeInput>(
    *publications_, receiver, publications_->claim(exchange, receiver));
}

}  // namespace dbcompiler
