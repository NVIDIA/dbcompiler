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

#include "stage_completion.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/cuda_transport.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

bool is_dense_string_with_borrowed_chars(Column const& column)
{
  return column.type().type_id() == DataType::STRING && column.data_spec().is_plain() &&
         column.pos_list() == nullptr && column.varlen_size() > 0 && !column.owns_varlen();
}

// A dense string view, such as a split-shuffle slice, can borrow a character buffer far larger
// than the characters its rows use. Replacing it with a compact owned copy on the producer means a
// copying receiver moves only the characters it needs and never reads another GPU's buffer.
void compact_borrowed_strings(Table& chunk,
                              cuda::stream_ref stream,
                              rmm::device_async_resource_ref mr)
{
  for (SizeType column_idx = 0; column_idx < chunk.num_columns(); ++column_idx) {
    Column& column = *chunk.column(column_idx);
    if (is_dense_string_with_borrowed_chars(column)) { column.gather_varlen(stream, mr); }
  }
}

// A position list can index storage that many chunks share, such as a join's whole build table.
// Copying the chunk would copy all of that storage, so plans resolve position lists before any
// exchange whose receivers may copy.
void require_no_position_lists(Table const& chunk)
{
  for (SizeType column_idx = 0; column_idx < chunk.num_columns(); ++column_idx) {
    DBCOMPILER_EXPECTS(chunk.column(column_idx)->pos_list() == nullptr,
                       "A copying exchange receiver needs chunks without position lists. Compile "
                       "the plan with the dense exchange layout.",
                       NotImplementedError);
  }
}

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

class CUDAExchangeRuntime::Impl {
 public:
  struct Destination {
    SizeType receiver;
    ExchangeDeliveryClass delivery;
    bool claimed = false;
  };

  class Publication final : public ExchangePublication {
   public:
    struct PublishedChunk {
      std::unique_ptr<Table> table;
      /// Empty means every configured receiver.
      std::optional<SizeType> receiver;
    };

    Publication(Impl& runtime,
                ExchangeId exchange,
                SizeType producer,
                std::span<SizeType const> receivers,
                StageCompletion& completion)
      : runtime_{runtime}, exchange_{exchange}, producer_{producer}, completion_{completion}
    {
      for (SizeType receiver : receivers) {
        ExchangeDeliveryClass const delivery = runtime.delivery_between(producer, receiver);
        destinations_.push_back({receiver, delivery});
        any_copying_receiver_ = any_copying_receiver_ || delivery == ExchangeDeliveryClass::copy;
      }
    }

    ~Publication() override
    {
      auto exchange = runtime_.publications_.find(exchange_);
      if (exchange == runtime_.publications_.end()) { return; }
      auto producer = exchange->second.find(producer_);
      if (producer != exchange->second.end() && producer->second == this) {
        exchange->second.erase(producer);
        if (exchange->second.empty()) { runtime_.publications_.erase(exchange); }
      }
    }

    void append_to_all(std::unique_ptr<Table> chunk,
                       cuda::stream_ref stream,
                       rmm::device_async_resource_ref mr) override
    {
      DBCOMPILER_EXPECTS(chunk != nullptr, "Exchange publication requires a table");
      DBCOMPILER_EXPECTS(!finished_, "Cannot append after exchange finalization");
      if (any_copying_receiver_) {
        require_no_position_lists(*chunk);
        compact_borrowed_strings(*chunk, stream, mr);
      }
      std::lock_guard lock{mutex_};
      chunks_.push_back({std::move(chunk), std::nullopt});
    }

    void append_to(SizeType receiver,
                   std::unique_ptr<Table> chunk,
                   cuda::stream_ref stream,
                   rmm::device_async_resource_ref mr) override
    {
      DBCOMPILER_EXPECTS(chunk != nullptr, "Exchange publication requires a table");
      DBCOMPILER_EXPECTS(!finished_, "Cannot append after exchange finalization");
      auto const destination = std::find_if(
        destinations_.begin(), destinations_.end(), [receiver](Destination const& destination) {
          return destination.receiver == receiver;
        });
      DBCOMPILER_EXPECTS(destination != destinations_.end(),
                         "Exchange publication receiver is not configured");
      if (destination->delivery == ExchangeDeliveryClass::copy) {
        require_no_position_lists(*chunk);
        compact_borrowed_strings(*chunk, stream, mr);
      }
      std::lock_guard lock{mutex_};
      chunks_.push_back({std::move(chunk), receiver});
    }

    void finish() override
    {
      DBCOMPILER_EXPECTS(!finished_, "Exchange publication finalized twice");
      finished_ = true;
      // Receivers may read only after every producer of the stage has completed its GPU work.
      completion_.defer_delivery([this] { published_ = true; });
    }

    Impl& runtime_;
    ExchangeId exchange_;
    SizeType producer_;
    StageCompletion& completion_;
    std::mutex mutex_;
    std::vector<PublishedChunk> chunks_;
    std::vector<Destination> destinations_;
    bool any_copying_receiver_ = false;
    std::atomic<bool> finished_{false};
    bool published_ = false;
  };

  class Input final : public ExchangeInput {
   public:
    struct Chunk {
      Table const* table;
      ExchangeDeliveryClass delivery;
    };

    Input(CUDAExchangeResource receiver, BufferTransport const& transport)
      : receiver_{receiver}, transport_{transport}
    {
    }

    std::unique_ptr<Table> next(cuda::stream_ref stream) override
    {
      // chunks_ starts empty, and CUDAExchangeRuntime::make_input grows it with push_back, one
      // entry per published chunk this receiver should see. At this point, `chunks_` has been fully
      // initialized.
      std::size_t const chunk_idx = next_.fetch_add(1, std::memory_order_relaxed);
      if (chunk_idx >= chunks_.size()) { return nullptr; }
      Chunk const& chunk = chunks_[chunk_idx];
      if (chunk.delivery == ExchangeDeliveryClass::copy) {
        // The producer stage's barrier completed every write to the chunk, and the publication
        // outlives the consuming pipeline, so the copy needs ordering only on this worker's
        // stream. The copy allocates on that stream, which therefore also orders its release.
        CUDADeviceGuard const guard{receiver_.device};
        CUDATransferContext const context{receiver_.device, stream};
        std::unique_ptr<Table> output =
          chunk.table->copy(stream, receiver_.mr, transport_, context);
        output->source_row_range  = chunk.table->source_row_range;
        output->exchange_chunk_id = chunk_idx;
        return output;
      }
      std::unique_ptr<Table> output = chunk.table->view();
      output->source_row_range      = chunk.table->source_row_range;
      output->exchange_chunk_id     = chunk_idx;
      // `positions` maps from the raw address of the original PositionList in producer's published
      // table, to a new PositionList view on this receiver's GPU. The new PositionList view borrows
      // the same bytes, but has its own metadata. This is needed because we want each receiver to
      // get its own descriptor, but the columns that shared a list keep sharing one.
      std::unordered_map<PositionList const*, std::shared_ptr<PositionList>> positions;
      for (SizeType column_idx = 0; column_idx < output->num_columns(); ++column_idx) {
        Column* column       = output->column(column_idx);
        auto const& original = column->pos_list();
        if (original == nullptr) { continue; }
        auto& local = positions[original.get()];
        if (local == nullptr) { local = original->view(); }
        column->reindex(local);
      }
      return output;
    }

    CUDAExchangeResource receiver_;
    BufferTransport const& transport_;
    std::vector<Chunk> chunks_;
    std::atomic<std::size_t> next_{0};
  };

  Impl(std::span<CUDAExchangeResource const> resources, ExchangeDeliveryMatrix delivery)
    : resources_{resources.begin(), resources.end()}, delivery_{std::move(delivery)}
  {
    DBCOMPILER_EXPECTS(!resources_.empty(), "CUDA exchange requires execution resources");
    DBCOMPILER_EXPECTS(delivery_.size() == resources_.size(),
                       "Exchange delivery matrix has incorrect row count");
    for (auto const& row : delivery_) {
      DBCOMPILER_EXPECTS(row.size() == resources_.size(),
                         "Exchange delivery matrix has incorrect column count");
    }
  }

  [[nodiscard]] ExchangeDeliveryClass delivery_between(SizeType producer, SizeType receiver) const
  { return delivery_[producer % resources_.size()][receiver % resources_.size()]; }

  [[nodiscard]] BufferTransport const& transport(CUDAExchangeResource const& resource) const
  { return resource.transport != nullptr ? *resource.transport : fallback_transport_; }

  std::vector<CUDAExchangeResource> resources_;
  ExchangeDeliveryMatrix delivery_;
  CUDATransport fallback_transport_;
  // Non-owning routing directory. Operators own publications and remove their entries on teardown.
  std::map<ExchangeId, std::map<SizeType, Publication*>> publications_;
};

CUDAExchangeRuntime::CUDAExchangeRuntime(std::span<CUDAExchangeResource const> resources,
                                         ExchangeDeliveryClass delivery)
  : CUDAExchangeRuntime{
      resources,
      ExchangeDeliveryMatrix(resources.size(),
                             std::vector<ExchangeDeliveryClass>(resources.size(), delivery))}
{
}

CUDAExchangeRuntime::CUDAExchangeRuntime(std::span<CUDAExchangeResource const> resources,
                                         ExchangeDeliveryMatrix delivery)
  : impl_{std::make_unique<Impl>(resources, std::move(delivery))}
{
}

CUDAExchangeRuntime::~CUDAExchangeRuntime() = default;

std::unique_ptr<ExchangePublication> CUDAExchangeRuntime::make_publication(
  ExchangeId exchange,
  SizeType producer,
  std::span<SizeType const> receivers,
  StageCompletion& completion)
{
  auto publication =
    std::make_unique<Impl::Publication>(*impl_, exchange, producer, receivers, completion);
  bool const inserted = impl_->publications_[exchange].emplace(producer, publication.get()).second;
  DBCOMPILER_EXPECTS(inserted, "Exchange producer already registered");
  return publication;
}

std::unique_ptr<ExchangeInput> CUDAExchangeRuntime::make_input(ExchangeId exchange,
                                                               SizeType receiver)
{
  CUDAExchangeResource const& resource = impl_->resources_[receiver % impl_->resources_.size()];
  auto input           = std::make_unique<Impl::Input>(resource, impl_->transport(resource));
  auto const producers = impl_->publications_.find(exchange);
  DBCOMPILER_EXPECTS(producers != impl_->publications_.end(), "Exchange has no live producers");
  for (auto const& [producer, publication] : producers->second) {
    DBCOMPILER_EXPECTS(publication->published_, "Exchange input requested before publication");
    bool found_receiver = false;
    for (auto& destination : publication->destinations_) {
      if (destination.receiver != receiver) { continue; }
      found_receiver = true;
      DBCOMPILER_EXPECTS(!destination.claimed, "Exchange receiver already has an input cursor");
      destination.claimed = true;
      for (auto const& chunk : publication->chunks_) {
        if (chunk.receiver.has_value() && *chunk.receiver != receiver) { continue; }
        input->chunks_.push_back({chunk.table.get(), destination.delivery});
      }
    }
    DBCOMPILER_EXPECTS(found_receiver, "Exchange producer does not target the requested receiver");
  }
  return input;
}

}  // namespace dbcompiler
