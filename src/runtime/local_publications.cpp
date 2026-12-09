/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "local_publications.hpp"

#include "stage_completion.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

namespace dbcompiler {

namespace {

// A dense string view, such as a split-shuffle slice, can borrow a character buffer far larger
// than the characters its rows use. Replacing it with a compact owned copy on the producer means a
// copying receiver moves only the characters it needs and never reads another GPU's buffer.
void compact_borrowed_strings(Table& chunk,
                              cuda::stream_ref stream,
                              rmm::device_async_resource_ref mr)
{
  for (SizeType column_idx = 0; column_idx < chunk.num_columns(); ++column_idx) {
    Column& column = *chunk.column(column_idx);
    if (column.has_borrowed_dense_string_chars()) { column.gather_varlen(stream, mr); }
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

class LocalPublications::Publication final : public ExchangePublication {
 public:
  struct PublishedChunk {
    std::unique_ptr<Table> table;
    /// Empty means every configured receiver.
    std::optional<SizeType> receiver;
  };

  struct Destination {
    SizeType receiver;
    Route route;
    bool claimed = false;
  };

  Publication(LocalPublications& owner,
              ExchangeId exchange,
              SizeType producer,
              std::span<SizeType const> receivers,
              StageCompletion& completion)
    : owner_{owner}, exchange_{exchange}, producer_{producer}, completion_{completion}
  {
    for (SizeType receiver : receivers) {
      Route const route = owner.router_(producer, receiver);
      destinations_.push_back({receiver, route});
      any_copying_receiver_ =
        any_copying_receiver_ || route.delivery == ExchangeDeliveryClass::copy;
      any_remote_receiver_ = any_remote_receiver_ || route.remote;
    }
  }

  ~Publication() override
  {
    auto exchange = owner_.publications_.find(exchange_);
    if (exchange == owner_.publications_.end()) { return; }
    auto producer = exchange->second.find(producer_);
    if (producer != exchange->second.end() && producer->second == this) {
      exchange->second.erase(producer);
      if (exchange->second.empty()) { owner_.publications_.erase(exchange); }
    }
  }

  void append_to_all(std::unique_ptr<Table> chunk,
                     cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr) override
  {
    DBCOMPILER_EXPECTS(chunk != nullptr, "Exchange publication requires a table");
    DBCOMPILER_EXPECTS(!finished_, "Cannot append after exchange finalization");
    chunk->own_remote_buffers(stream, mr);
    if (any_copying_receiver_) {
      require_no_position_lists(*chunk);
      compact_borrowed_strings(*chunk, stream, mr);
    }
    if (any_remote_receiver_) { prepare_remote_storage(chunk, stream, mr); }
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
    chunk->own_remote_buffers(stream, mr);
    if (destination->route.delivery == ExchangeDeliveryClass::copy) {
      require_no_position_lists(*chunk);
      compact_borrowed_strings(*chunk, stream, mr);
    }
    if (destination->route.remote) { prepare_remote_storage(chunk, stream, mr); }
    std::lock_guard lock{mutex_};
    chunks_.push_back({std::move(chunk), receiver});
  }

  // Input may still borrow host buffers or allocations outside the registered runtime pools.
  // Stage a publication once, before its completion event, and retain it through the remote lease.
  void prepare_remote_storage(std::unique_ptr<Table>& chunk,
                              cuda::stream_ref stream,
                              rmm::device_async_resource_ref mr)
  {
    // A buffer borrowed from another rank reports this rank's resource, although its bytes stay in
    // the peer's pool, so its location must be checked too. append_to() and append_to_all() already
    // make such buffers local, and this check keeps the decision correct without relying on that.
    auto const registered = [&](rmm::device_async_resource_ref resource, MemoryLocation location) {
      return location.kind() != MemoryLocation::Kind::remote_device &&
             std::any_of(
               owner_.resources_.begin(),
               owner_.resources_.end(),
               [&](CUDAExchangeResource const& candidate) { return candidate.mr == resource; });
    };
    bool needs_copy = false;
    for (SizeType column_idx = 0; column_idx < chunk->num_columns(); ++column_idx) {
      Column const& column = *chunk->column(column_idx);
      DBCOMPILER_EXPECTS(column.data_spec().is_plain() && column.pos_list() == nullptr,
                         "Remote exchange requires plain dense columns",
                         NotImplementedError);
      needs_copy = needs_copy ||
                   (column.data_size() != 0 &&
                    !registered(column.data_memory_resource(), column.data_location())) ||
                   (column.varlen_size() != 0 &&
                    !registered(column.varlen_memory_resource(), column.varlen_location())) ||
                   (column.validity_size() != 0 &&
                    !registered(column.validity_memory_resource(), column.validity_location()));
    }
    if (needs_copy) {
      auto replacement              = chunk->copy(stream, mr, /*copy_only_referenced_chars=*/true);
      replacement->source_row_range = chunk->source_row_range;
      // A host-backed source may be owned by this chunk. Finish the copy before releasing it.
      stream.sync();
      chunk = std::move(replacement);
    }
  }

  void finish() override
  {
    DBCOMPILER_EXPECTS(!finished_, "Exchange publication finalized twice");
    finished_ = true;
    // Receivers may read only after every producer of the stage has completed its GPU work.
    completion_.defer_delivery([this] { published_ = true; });
  }

  [[nodiscard]] static bool targets(PublishedChunk const& chunk, SizeType receiver)
  { return !chunk.receiver.has_value() || *chunk.receiver == receiver; }

  LocalPublications& owner_;
  ExchangeId exchange_;
  SizeType producer_;
  StageCompletion& completion_;
  std::mutex mutex_;
  std::vector<PublishedChunk> chunks_;
  std::vector<Destination> destinations_;
  bool any_copying_receiver_ = false;
  bool any_remote_receiver_  = false;
  std::atomic<bool> finished_{false};
  bool published_ = false;
  /// Whether take_remote_bound() has handed out this publication's chunks for other processes.
  bool remote_bound_taken_ = false;
};

LocalPublications::LocalPublications(std::span<CUDAExchangeResource const> resources, Router router)
  : resources_{resources.begin(), resources.end()}, router_{std::move(router)}
{ DBCOMPILER_EXPECTS(!resources_.empty(), "CUDA exchange requires execution resources"); }

LocalPublications::~LocalPublications() = default;

std::unique_ptr<ExchangePublication> LocalPublications::make_publication(
  ExchangeId exchange,
  SizeType producer,
  std::span<SizeType const> receivers,
  StageCompletion& completion)
{
  auto publication =
    std::make_unique<Publication>(*this, exchange, producer, receivers, completion);
  bool const inserted = publications_[exchange].emplace(producer, publication.get()).second;
  DBCOMPILER_EXPECTS(inserted, "Exchange producer already registered");
  return publication;
}

bool LocalPublications::has_publications(ExchangeId exchange) const
{ return publications_.contains(exchange); }

std::vector<LocalPublications::LocalChunk> LocalPublications::claim(ExchangeId exchange,
                                                                    SizeType receiver)
{
  std::vector<LocalChunk> chunks;
  auto const producers = publications_.find(exchange);
  if (producers == publications_.end()) { return chunks; }
  for (auto const& [producer, publication] : producers->second) {
    DBCOMPILER_EXPECTS(publication->published_, "Exchange input requested before publication");
    bool found_receiver = false;
    for (auto& destination : publication->destinations_) {
      if (destination.receiver != receiver) { continue; }
      found_receiver = true;
      DBCOMPILER_EXPECTS(!destination.claimed, "Exchange receiver already has an input cursor");
      destination.claimed = true;
      for (SizeType sequence = 0; sequence < publication->chunks_.size(); ++sequence) {
        auto const& chunk = publication->chunks_[sequence];
        if (!Publication::targets(chunk, receiver)) { continue; }
        chunks.push_back({producer, sequence, chunk.table.get(), destination.route.delivery});
      }
    }
    DBCOMPILER_EXPECTS(found_receiver, "Exchange producer does not target the requested receiver");
  }
  return chunks;
}

std::unique_ptr<Table> LocalPublications::deliver(LocalChunk const& chunk,
                                                  SizeType receiver,
                                                  std::size_t chunk_id,
                                                  cuda::stream_ref stream) const
{
  CUDAExchangeResource const& resource = resources_[receiver % resources_.size()];
  if (chunk.delivery == ExchangeDeliveryClass::copy) {
    // The producer stage's barrier completed every write to the chunk, and the publication
    // outlives the consuming pipeline, so the copy needs ordering only on this worker's
    // stream. The copy allocates on that stream, which therefore also orders its release.
    CUDADeviceGuard const guard{resource.device};
    std::unique_ptr<Table> output = chunk.table->copy(stream, resource.mr);
    output->source_row_range      = chunk.table->source_row_range;
    output->exchange_chunk_id     = chunk_id;
    return output;
  }
  std::unique_ptr<Table> output = chunk.table->view();
  output->source_row_range      = chunk.table->source_row_range;
  output->exchange_chunk_id     = chunk_id;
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

std::vector<LocalPublications::RemoteBoundChunk> LocalPublications::take_remote_bound()
{
  std::vector<RemoteBoundChunk> chunks;
  for (auto const& [exchange, producers] : publications_) {
    for (auto const& [producer, publication] : producers) {
      if (!publication->any_remote_receiver_ || !publication->published_ ||
          publication->remote_bound_taken_) {
        continue;
      }
      publication->remote_bound_taken_ = true;
      for (SizeType sequence = 0; sequence < publication->chunks_.size(); ++sequence) {
        auto const& chunk = publication->chunks_[sequence];
        for (auto const& destination : publication->destinations_) {
          if (destination.route.remote && Publication::targets(chunk, destination.receiver)) {
            chunks.push_back(
              {exchange, producer, sequence, destination.receiver, chunk.table.get()});
          }
        }
      }
    }
  }
  return chunks;
}

LocalPublications::Router route_within_process(ExchangeDeliveryMatrix delivery,
                                               SizeType num_resources)
{
  DBCOMPILER_EXPECTS(delivery.size() == num_resources,
                     "Exchange delivery matrix has incorrect row count");
  for (auto const& row : delivery) {
    DBCOMPILER_EXPECTS(row.size() == num_resources,
                       "Exchange delivery matrix has incorrect column count");
  }
  return [delivery = std::move(delivery)](SizeType producer, SizeType receiver) {
    return LocalPublications::Route{
      delivery[producer % delivery.size()][receiver % delivery.size()]};
  };
}

}  // namespace dbcompiler
