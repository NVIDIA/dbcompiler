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

#include <rmm/cuda_device.hpp>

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

// Copies a table into receiver-owned storage. Plain dense strings with borrowed character
// storage copy only their referenced characters; the receiver GPU must be able to read the source.
std::unique_ptr<Table> copy_table_compacting_borrowed_strings(Table const& source,
                                                              CUDAExchangeResource const& receiver,
                                                              BufferTransport const& transport,
                                                              TransferContext const& context)
{
  bool compact_borrowed_chars = false;
  for (SizeType column_idx = 0; column_idx < source.num_columns(); ++column_idx) {
    compact_borrowed_chars =
      compact_borrowed_chars || is_dense_string_with_borrowed_chars(*source.column(column_idx));
  }
  if (!compact_borrowed_chars) {
    return source.copy(receiver.stream, receiver.mr, transport, context);
  }

  std::vector<std::unique_ptr<Column>> output(source.num_columns());
  std::vector<SizeType> copied_column_indices;
  for (SizeType column_idx = 0; column_idx < source.num_columns(); ++column_idx) {
    Column const& column = *source.column(column_idx);
    if (!is_dense_string_with_borrowed_chars(column)) {
      copied_column_indices.push_back(column_idx);
      continue;
    }
    // A range view can reference a much larger character buffer. Copy its words and mask, then
    // compact only the referenced characters on the receiver, whose GPU can access the source.
    ColumnContents contents = column.view()->release();
    contents.data           = contents.data.copy(receiver.stream, receiver.mr, transport, context);
    contents.validity  = contents.validity.copy(receiver.stream, receiver.mr, transport, context);
    output[column_idx] = std::make_unique<Column>(std::move(contents));
    output[column_idx]->gather_varlen(receiver.stream, receiver.mr);
  }
  if (!copied_column_indices.empty()) {
    std::unique_ptr<Table> copied =
      source.view(copied_column_indices)->copy(receiver.stream, receiver.mr, transport, context);
    std::vector<std::unique_ptr<Column>> columns = copied->release();
    for (SizeType output_idx = 0; output_idx < copied_column_indices.size(); ++output_idx) {
      output[copied_column_indices[output_idx]] = std::move(columns[output_idx]);
    }
  }
  return std::make_unique<Table>(source.num_rows(), std::move(output));
}

}  // namespace

class CUDAExchangeRuntime::Impl {
 public:
  struct Destination {
    Destination(SizeType receiver, CUDAExchangeResource resource)
      : receiver{receiver}, resource{resource}
    {
    }
    ~Destination()
    {
      if (!copies.empty()) {
        rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{resource.device.value}};
        copies.clear();
      }
    }
    SizeType receiver;
    CUDAExchangeResource resource;
    std::unique_ptr<CUDATransferContext> context;
    bool claimed = false;
    std::vector<std::unique_ptr<Table>> copies;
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
        destinations_.push_back(std::make_unique<Destination>(
          receiver, runtime.resources_[receiver % runtime.resources_.size()]));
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
    void append_to_all(std::unique_ptr<Table> chunk) override
    {
      DBCOMPILER_EXPECTS(chunk != nullptr, "Exchange publication requires a table");
      std::lock_guard lock{mutex_};
      DBCOMPILER_EXPECTS(!finished_, "Cannot append after exchange finalization");
      chunks_.push_back({std::move(chunk), std::nullopt});
    }
    void append_to(SizeType receiver, std::unique_ptr<Table> chunk) override
    {
      DBCOMPILER_EXPECTS(chunk != nullptr, "Exchange publication requires a table");
      bool const configured = std::any_of(
        destinations_.begin(), destinations_.end(), [receiver](auto const& destination) {
          return destination->receiver == receiver;
        });
      DBCOMPILER_EXPECTS(configured, "Exchange publication receiver is not configured");
      std::lock_guard lock{mutex_};
      DBCOMPILER_EXPECTS(!finished_, "Cannot append after exchange finalization");
      chunks_.push_back({std::move(chunk), receiver});
    }
    void finish() override
    {
      DBCOMPILER_EXPECTS(!finished_, "Exchange publication finalized twice");
      finished_ = true;
      // The callback runs after every producer stream and finalizer has completed. No destination
      // source needs to exist for transfer progress, including when a later callback fails.
      completion_.defer_delivery([this] { deliver(); });
    }
    void deliver()
    {
      if (!runtime_.borrow_accessible_) {
        for (auto& destination : destinations_) {
          CUDADeviceGuard const guard{destination->resource.device};
          destination->context = std::make_unique<CUDATransferContext>(
            destination->resource.device, destination->resource.stream);
          completion_.register_context(*destination->context);
          BufferTransport const& transport = destination->resource.transport
                                               ? *destination->resource.transport
                                               : runtime_.fallback_transport_;
          destination->copies.reserve(chunks_.size());
          for (auto const& chunk : chunks_) {
            if (chunk.receiver.has_value() && *chunk.receiver != destination->receiver) {
              continue;
            }
            destination->copies.push_back(copy_table_compacting_borrowed_strings(
              *chunk.table, destination->resource, transport, *destination->context));
            destination->copies.back()->source_row_range = chunk.table->source_row_range;
          }
        }
      }
      published_ = true;
    }
    Impl& runtime_;
    ExchangeId exchange_;
    SizeType producer_;
    StageCompletion& completion_;
    std::mutex mutex_;
    std::vector<PublishedChunk> chunks_;
    std::vector<std::unique_ptr<Destination>> destinations_;
    bool finished_  = false;
    bool published_ = false;
  };

  class Input final : public ExchangeInput {
   public:
    struct Chunk {
      Table const* borrowed         = nullptr;
      std::unique_ptr<Table>* owned = nullptr;
    };
    std::unique_ptr<Table> next(rmm::cuda_stream_view stream) override
    {
      std::size_t const chunk_idx = next_.fetch_add(1, std::memory_order_relaxed);
      if (chunk_idx >= chunks_.size()) { return nullptr; }
      Chunk const& chunk = chunks_[chunk_idx];
      if (chunk.borrowed != nullptr) {
        std::unique_ptr<Table> output = chunk.borrowed->view();
        output->source_row_range      = chunk.borrowed->source_row_range;
        output->exchange_chunk_id     = chunk_idx;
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
      std::unique_ptr<Table> output = std::move(*chunk.owned);
      output->exchange_chunk_id     = chunk_idx;
      // Copies belong exclusively to this receiver. Their allocation stream has completed at the
      // barrier, and downstream work now orders their eventual release on its worker stream.
      for (SizeType column_idx = 0; column_idx < output->num_columns(); ++column_idx) {
        output->column(column_idx)->set_stream(stream);
      }
      return output;
    }
    std::vector<Chunk> chunks_;
    std::atomic<std::size_t> next_{0};
  };

  Impl(std::span<CUDAExchangeResource const> resources, bool borrow_accessible)
    : resources_{resources.begin(), resources.end()}, borrow_accessible_{borrow_accessible}
  { DBCOMPILER_EXPECTS(!resources_.empty(), "CUDA exchange requires execution resources"); }

  std::vector<CUDAExchangeResource> resources_;
  bool borrow_accessible_;
  CUDATransport fallback_transport_;
  // Non-owning routing directory. Operators own publications and remove their entries on teardown.
  std::map<ExchangeId, std::map<SizeType, Publication*>> publications_;
};

CUDAExchangeRuntime::CUDAExchangeRuntime(std::span<CUDAExchangeResource const> resources,
                                         bool borrow_accessible)
  : impl_{std::make_unique<Impl>(resources, borrow_accessible)}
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
  auto input           = std::make_unique<Impl::Input>();
  auto const producers = impl_->publications_.find(exchange);
  DBCOMPILER_EXPECTS(producers != impl_->publications_.end(), "Exchange has no live producers");
  for (auto const& [producer, publication] : producers->second) {
    DBCOMPILER_EXPECTS(publication->published_, "Exchange input requested before publication");
    bool found_receiver = false;
    for (auto& destination : publication->destinations_) {
      if (destination->receiver != receiver) { continue; }
      found_receiver = true;
      DBCOMPILER_EXPECTS(!destination->claimed, "Exchange receiver already has an input cursor");
      destination->claimed = true;
      if (impl_->borrow_accessible_) {
        for (auto const& chunk : publication->chunks_) {
          if (chunk.receiver.has_value() && *chunk.receiver != receiver) { continue; }
          input->chunks_.push_back({chunk.table.get(), nullptr});
        }
      } else {
        for (auto& chunk : destination->copies) {
          input->chunks_.push_back({nullptr, &chunk});
        }
      }
    }
    DBCOMPILER_EXPECTS(found_receiver, "Exchange producer does not target the requested receiver");
  }
  return input;
}

}  // namespace dbcompiler
