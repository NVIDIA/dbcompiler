/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cluster_exchange.hpp"

#include "byte_codec.hpp"
#include "local_publications.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/utilities/cuda_event.hpp>
#include <dbcompiler/utilities/device.hpp>
#include <dbcompiler/utilities/nvtx.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>

namespace dbcompiler {

namespace {

/// The three buffers of a plain dense column, in the order announcements list them.
constexpr std::size_t buffers_per_column = 3;

struct AnnouncedBuffer {
  std::uint64_t bytes = 0;
  /// Null for an empty buffer, which has nothing to read.
  std::shared_ptr<RemoteBufferDescriptor const> descriptor;
};

struct AnnouncedColumn {
  DataType type;
  /// Values, validity mask, and string characters.
  std::array<AnnouncedBuffer, buffers_per_column> buffers;
};

/// A chunk that another rank published for a receiver on this rank.
struct AnnouncedChunk {
  SizeType producer;
  SizeType sequence;
  SizeType num_rows;
  std::optional<Table::SourceRowRange> source_row_range;
  std::vector<AnnouncedColumn> columns;
};

void write_type(ByteWriter& writer, DataType const& type)
{
  writer.write(static_cast<std::uint8_t>(type.type_id()));
  writer.write(static_cast<std::uint8_t>(type.nullable()));
  writer.write(static_cast<std::int32_t>(type.scale()));
}

DataType read_type(ByteReader& reader)
{
  auto const type_id  = reader.read<std::uint8_t>();
  bool const nullable = reader.read<std::uint8_t>() != 0;
  auto const scale    = reader.read<std::int32_t>();
  DBCOMPILER_EXPECTS(type_id <= DataType::STRING, "Announcement holds an unknown column type");
  auto const id = static_cast<DataType::TypeId>(type_id);
  return id == DataType::DECIMAL64 ? DataType{id, scale, nullable} : DataType{id, nullable};
}

}  // namespace

class ClusterExchangeBackend::Impl {
 public:
  /// A receiving GPU and the stream on which remote reads allocate their destinations.
  struct Receiver {
    GPUDeviceId device;
    rmm::device_async_resource_ref mr;
    std::unique_ptr<rmm::cuda_stream> stream;
  };

  /// What this rank announces to one rank.
  struct Outbox {
    std::uint64_t count = 0;
    std::vector<std::byte> entries;
  };

  /// A receiver's chunk, local or announced, at its place in the receiver's order.
  struct InputEntry {
    SizeType producer;
    SizeType sequence;
    bool remote;
    std::size_t index;
  };

  class Input final : public ExchangeInput {
   public:
    Input(Impl& backend,
          SizeType receiver,
          std::vector<LocalPublications::LocalChunk> local_chunks,
          std::vector<AnnouncedChunk> remote_chunks,
          std::vector<InputEntry> entries)
      : backend_{backend},
        receiver_{receiver},
        local_chunks_{std::move(local_chunks)},
        remote_chunks_{std::move(remote_chunks)},
        entries_{std::move(entries)}
    {
    }
    std::unique_ptr<Table> next(cuda::stream_ref stream) override
    {
      std::size_t const chunk_idx = next_.fetch_add(1, std::memory_order_relaxed);
      if (chunk_idx >= entries_.size()) { return nullptr; }
      InputEntry const& entry = entries_[chunk_idx];
      if (!entry.remote) {
        return backend_.publications_.deliver(
          local_chunks_[entry.index], receiver_, chunk_idx, stream);
      }
      return backend_.read(remote_chunks_[entry.index], receiver_, chunk_idx, stream);
    }

   private:
    Impl& backend_;
    SizeType receiver_;
    std::vector<LocalPublications::LocalChunk> local_chunks_;
    std::vector<AnnouncedChunk> remote_chunks_;
    std::vector<InputEntry> entries_;
    std::atomic<std::size_t> next_{0};
  };

  Impl(std::span<CUDAExchangeResource const> resources,
       ExchangeDeliveryMatrix delivery,
       RunPlacement const& placement,
       RemoteMemory const& remote_memory,
       ClusterControlPlane const& control_plane)
    : placement_{placement},
      within_process_{
        route_within_process(std::move(delivery), static_cast<SizeType>(resources.size()))},
      remote_memory_{remote_memory},
      control_plane_{control_plane},
      publications_{resources, [this](SizeType producer, SizeType receiver) {
                      return route(producer, receiver);
                    }}
  {
    DBCOMPILER_EXPECTS(resources.size() == placement_.gpus.size(),
                       "Exchange resources do not match the run's GPUs");
    for (CUDAExchangeResource const& resource : resources) {
      CUDADeviceGuard const guard{resource.device};
      receivers_.push_back({resource.device, resource.mr, std::make_unique<rmm::cuda_stream>()});
    }
  }

  /// A remote receiver borrows when its transport can map the producer's buffers.
  [[nodiscard]] LocalPublications::Route route(SizeType producer, SizeType receiver) const
  {
    if (!placement_.is_local(receiver)) {
      return {remote_memory_.supports_borrow() ? ExchangeDeliveryClass::borrow
                                               : ExchangeDeliveryClass::copy,
              true};
    }
    return within_process_(producer, receiver);
  }

  void throw_if_cluster_failed() const
  {
    if (auto const failure = control_plane_.failure()) {
      throw ClusterError{"Stopped reading another rank's chunk because the cluster failed: " +
                         *failure};
    }
  }

  void write_buffer(ByteWriter& writer, void const* address, std::size_t bytes) const
  {
    writer.write(static_cast<std::uint64_t>(bytes));
    if (bytes != 0) { remote_memory_.describe(address, bytes, writer.output()); }
  }

  /// Appends the announcement of one chunk to `outbox`. Changing the encoding needs a new
  /// cluster_protocol_version, which ranks compare at join.
  void announce(LocalPublications::RemoteBoundChunk const& chunk, Outbox& outbox) const
  {
    ByteWriter writer{outbox.entries};
    Table const& table = *chunk.table;
    writer.write(static_cast<std::uint64_t>(chunk.exchange));
    writer.write(static_cast<std::uint64_t>(chunk.producer));
    writer.write(static_cast<std::uint64_t>(chunk.receiver));
    writer.write(static_cast<std::uint64_t>(chunk.sequence));
    writer.write(static_cast<std::uint64_t>(table.num_rows()));
    writer.write(static_cast<std::uint8_t>(table.source_row_range.has_value()));
    if (table.source_row_range.has_value()) {
      writer.write(static_cast<std::uint64_t>(table.source_row_range->chunk_id));
      writer.write(static_cast<std::uint64_t>(table.source_row_range->offset));
    }
    writer.write(static_cast<std::uint64_t>(table.num_columns()));
    for (SizeType column_idx = 0; column_idx < table.num_columns(); ++column_idx) {
      Column const& column = *table.column(column_idx);
      // Dense announcements need only the value, validity and character buffers.
      DBCOMPILER_EXPECTS(column.data_spec().is_plain() && column.pos_list() == nullptr,
                         "Exchange " + std::to_string(chunk.exchange) + " sends column " +
                           std::to_string(column_idx) +
                           " to another node, which needs plain values without a position list",
                         NotImplementedError);
      write_type(writer, column.type());
      try {
        write_buffer(writer, column.data(), column.data_size());
        write_buffer(writer, column.validity(), column.validity_size());
        write_buffer(writer, column.varlen(), column.varlen_size());
      } catch (LogicError const& error) {
        throw NotImplementedError{
          "Exchange " + std::to_string(chunk.exchange) + " sends column " +
          std::to_string(column_idx) +
          " to another node, but a buffer of the column is outside the registered device pool: " +
          error.what()};
      }
    }
  }

  [[nodiscard]] std::vector<ClusterPayload> take_announcements()
  {
    std::vector<Outbox> outboxes(placement_.num_ranks);
    for (LocalPublications::RemoteBoundChunk const& chunk : publications_.take_remote_bound()) {
      Outbox& outbox = outboxes[placement_.rank_of(chunk.receiver)];
      announce(chunk, outbox);
      ++outbox.count;
    }
    std::vector<ClusterPayload> payloads(placement_.num_ranks);
    for (SizeType destination = 0; destination < placement_.num_ranks; ++destination) {
      ByteWriter writer{payloads[destination]};
      writer.write(outboxes[destination].count);
      writer.write_bytes(outboxes[destination].entries);
    }
    return payloads;
  }

  void receive_announcements(SizeType source_rank, std::span<std::byte const> payload)
  {
    ByteReader reader{payload};
    auto const count = reader.read<std::uint64_t>();
    std::lock_guard const lock{mutex_};
    for (std::uint64_t announcement_idx = 0; announcement_idx < count; ++announcement_idx) {
      auto const exchange = static_cast<ExchangeId>(reader.read<std::uint64_t>());
      AnnouncedChunk chunk;
      chunk.producer      = static_cast<SizeType>(reader.read<std::uint64_t>());
      auto const receiver = static_cast<SizeType>(reader.read<std::uint64_t>());
      chunk.sequence      = static_cast<SizeType>(reader.read<std::uint64_t>());
      chunk.num_rows      = static_cast<SizeType>(reader.read<std::uint64_t>());
      if (reader.read<std::uint8_t>() != 0) {
        auto const chunk_id    = static_cast<std::size_t>(reader.read<std::uint64_t>());
        auto const offset      = static_cast<SizeType>(reader.read<std::uint64_t>());
        chunk.source_row_range = Table::SourceRowRange{chunk_id, offset};
      }
      DBCOMPILER_EXPECTS(placement_.rank_of(receiver) == placement_.rank,
                         "Rank " + std::to_string(source_rank) +
                           " announced a chunk for a receiver of another rank");
      DBCOMPILER_EXPECTS(placement_.rank_of(chunk.producer) == source_rank,
                         "Rank " + std::to_string(source_rank) +
                           " announced a chunk for a producer of another rank");
      auto const num_columns = reader.read<std::uint64_t>();
      for (std::uint64_t column_idx = 0; column_idx < num_columns; ++column_idx) {
        AnnouncedColumn& column =
          chunk.columns.emplace_back(AnnouncedColumn{read_type(reader), {}});
        for (AnnouncedBuffer& buffer : column.buffers) {
          buffer.bytes = reader.read<std::uint64_t>();
          if (buffer.bytes > 0) {
            buffer.descriptor = remote_memory_.deserialize_descriptor(reader.remaining());
          }
        }
      }
      inbox_[{exchange, receiver}].push_back(std::move(chunk));
    }
    DBCOMPILER_EXPECTS(reader.empty(),
                       "Rank " + std::to_string(source_rank) + " sent trailing announcement bytes");
  }

  [[nodiscard]] std::unique_ptr<ExchangeInput> make_input(ExchangeId exchange, SizeType receiver)
  {
    DBCOMPILER_EXPECTS(placement_.is_local(receiver), "Exchange receiver runs on another rank");
    std::vector<LocalPublications::LocalChunk> local_chunks =
      publications_.claim(exchange, receiver);
    std::vector<AnnouncedChunk> remote_chunks;
    {
      std::lock_guard const lock{mutex_};
      DBCOMPILER_EXPECTS(claimed_.insert({exchange, receiver}).second,
                         "Exchange receiver already has an input cursor");
      auto const announced = inbox_.find({exchange, receiver});
      if (announced != inbox_.end()) {
        remote_chunks = std::move(announced->second);
        inbox_.erase(announced);
      }
    }
    std::vector<InputEntry> entries;
    entries.reserve(local_chunks.size() + remote_chunks.size());
    for (std::size_t chunk_idx = 0; chunk_idx < local_chunks.size(); ++chunk_idx) {
      entries.push_back(
        {local_chunks[chunk_idx].producer, local_chunks[chunk_idx].sequence, false, chunk_idx});
    }
    for (std::size_t chunk_idx = 0; chunk_idx < remote_chunks.size(); ++chunk_idx) {
      entries.push_back(
        {remote_chunks[chunk_idx].producer, remote_chunks[chunk_idx].sequence, true, chunk_idx});
    }
    std::sort(entries.begin(), entries.end(), [](InputEntry const& left, InputEntry const& right) {
      return std::pair{left.producer, left.sequence} < std::pair{right.producer, right.sequence};
    });
    return std::make_unique<Input>(
      *this, receiver, std::move(local_chunks), std::move(remote_chunks), std::move(entries));
  }

  /// Delivers a chunk in the transport's mapped or locally owned storage.
  [[nodiscard]] std::unique_ptr<Table> read(AnnouncedChunk const& chunk,
                                            SizeType receiver,
                                            std::size_t chunk_id,
                                            cuda::stream_ref stream) const
  {
    throw_if_cluster_failed();
    Receiver const& target = receivers_[placement_.gpu_index(receiver)];
    CUDADeviceGuard const guard{target.device};
    std::vector<Buffer> payloads;
    if (remote_memory_.supports_borrow()) {
      ScopedRange range{"Borrow VMM exchange chunk"};
      int const source_rank = placement_.rank_of(chunk.producer);
      for (AnnouncedColumn const& column : chunk.columns) {
        for (AnnouncedBuffer const& buffer : column.buffers) {
          payloads.push_back(
            buffer.bytes == 0
              ? Buffer{}
              : remote_memory_.borrow(*buffer.descriptor, source_rank, buffer.bytes, target.mr));
        }
      }
    } else {
      payloads = copy_payloads(chunk, target, stream);
    }
    std::vector<std::unique_ptr<Column>> columns;
    columns.reserve(chunk.columns.size());
    for (std::size_t column_idx = 0; column_idx < chunk.columns.size(); ++column_idx) {
      std::size_t const first = column_idx * buffers_per_column;
      columns.push_back(std::make_unique<Column>(chunk.columns[column_idx].type,
                                                 chunk.num_rows,
                                                 std::move(payloads[first]),
                                                 std::move(payloads[first + 1]),
                                                 std::move(payloads[first + 2])));
    }
    auto output               = std::make_unique<Table>(chunk.num_rows, std::move(columns));
    output->source_row_range  = chunk.source_row_range;
    output->exchange_chunk_id = chunk_id;
    return output;
  }

  std::vector<Buffer> copy_payloads(AnnouncedChunk const& chunk,
                                    Receiver const& target,
                                    cuda::stream_ref stream) const
  {
    cuda::stream_ref const receive_stream{target.stream->value()};
    MemoryLocation const location = MemoryLocation::device(target.device);
    std::vector<std::unique_ptr<rmm::device_buffer>> destinations;
    std::vector<RemoteRead> reads;
    for (AnnouncedColumn const& column : chunk.columns) {
      for (AnnouncedBuffer const& buffer : column.buffers) {
        if (buffer.bytes == 0) {
          destinations.push_back(nullptr);
          continue;
        }
        auto const bytes  = static_cast<std::size_t>(buffer.bytes);
        auto& destination = destinations.emplace_back(
          std::make_unique<rmm::device_buffer>(bytes, receive_stream, target.mr));
        reads.push_back(RemoteRead{*buffer.descriptor, destination->data(), location, bytes});
      }
    }
    // The pool can hand out a block whose previous owner's release is still pending on another
    // stream. Stream order protects kernels but not a read that the host posts, so wait until
    // the allocations are usable. The receive stream carries nothing else, so this waits only
    // for those earlier releases.
    CudaEvent const allocated;
    allocated.record(receive_stream);
    allocated.synchronize();
    // The read returns or throws only after every read has finished, so no read can still be
    // writing to a destination when an exception frees them.
    remote_memory_.read(reads);
    throw_if_cluster_failed();
    std::vector<Buffer> buffers;
    buffers.reserve(destinations.size());
    for (auto& destination : destinations) {
      Buffer& buffer = buffers.emplace_back(std::move(destination));
      buffer.set_stream(stream);
    }
    return buffers;
  }

  RunPlacement placement_;
  /// Route between producers and receivers that both run on this rank.
  LocalPublications::Router within_process_;
  RemoteMemory const& remote_memory_;
  ClusterControlPlane const& control_plane_;
  LocalPublications publications_;
  std::vector<Receiver> receivers_;
  /// Guards the announced chunks and the receivers that have claimed their inputs.
  std::mutex mutex_;
  std::map<std::pair<ExchangeId, SizeType>, std::vector<AnnouncedChunk>> inbox_;
  std::set<std::pair<ExchangeId, SizeType>> claimed_;
};

ClusterExchangeBackend::ClusterExchangeBackend(std::span<CUDAExchangeResource const> resources,
                                               ExchangeDeliveryMatrix delivery,
                                               RunPlacement const& placement,
                                               RemoteMemory const& remote_memory,
                                               ClusterControlPlane const& control_plane)
  : impl_{std::make_unique<Impl>(
      resources, std::move(delivery), placement, remote_memory, control_plane)}
{
}

ClusterExchangeBackend::~ClusterExchangeBackend() = default;

std::unique_ptr<ExchangePublication> ClusterExchangeBackend::make_publication(
  ExchangeId exchange,
  SizeType producer,
  std::span<SizeType const> receivers,
  StageCompletion& completion)
{ return impl_->publications_.make_publication(exchange, producer, receivers, completion); }

std::unique_ptr<ExchangeInput> ClusterExchangeBackend::make_input(ExchangeId exchange,
                                                                  SizeType receiver)
{ return impl_->make_input(exchange, receiver); }

std::vector<ClusterPayload> ClusterExchangeBackend::take_announcements()
{ return impl_->take_announcements(); }

void ClusterExchangeBackend::receive_announcements(SizeType source_rank,
                                                   std::span<std::byte const> payload)
{ impl_->receive_announcements(source_rank, payload); }

}  // namespace dbcompiler
