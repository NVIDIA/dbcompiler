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

// These tests read memory that belongs to another process. The test process starts a peer by
// running its own executable with only NIXLTransportPeer.Serve selected and two pipe descriptors
// in the environment. The peer registers its pool, fills a few buffers, sends its metadata blob and
// buffer descriptors, and waits until the test process tells it to exit. On a machine with one GPU
// both processes share it. With several GPUs the peer uses the last one.

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/runtime/nixl_transport.hpp>
#include <dbcompiler/utilities/device.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

extern char** environ;

namespace {
using namespace dbcompiler;

constexpr char const* peer_pipes_variable = "DBCOMPILER_NIXL_TEST_PEER_PIPES";
constexpr std::size_t pool_bytes          = std::size_t{512} << 20;
std::vector<std::string> const backends{"UCX"};

/// The buffers the peer exposes: the value, validity, and character buffers of a small table, a
/// large buffer for slow reads, and a buffer in pinned host memory.
enum class PeerBuffer { values, validity, characters, large, host };
constexpr std::array all_peer_buffers{PeerBuffer::values,
                                      PeerBuffer::validity,
                                      PeerBuffer::characters,
                                      PeerBuffer::large,
                                      PeerBuffer::host};

std::size_t peer_buffer_bytes(PeerBuffer buffer)
{
  constexpr std::size_t row_count = std::size_t{1} << 20;
  switch (buffer) {
    case PeerBuffer::values: return row_count * sizeof(std::int64_t);
    case PeerBuffer::validity: return row_count / 8;
    case PeerBuffer::characters: return 3 * row_count + 5;
    case PeerBuffer::large: return std::size_t{256} << 20;
    case PeerBuffer::host: return row_count + 3;
  }
  return 0;
}

/// A distinct pattern of 64-bit words per buffer, so that a misplaced offset shows as a mismatch.
std::vector<std::byte> peer_buffer_contents(PeerBuffer buffer)
{
  std::size_t const bytes = peer_buffer_bytes(buffer);
  std::vector<std::byte> contents(bytes);
  std::uint64_t const salt = 0x9E3779B97F4A7C15ull * (static_cast<std::uint64_t>(buffer) + 1);
  for (std::size_t word_idx = 0; word_idx * sizeof(std::uint64_t) < bytes; ++word_idx) {
    std::uint64_t const word        = (word_idx * 0xD6E8FEB86659FD93ull) ^ salt;
    std::size_t const byte_idx      = word_idx * sizeof(std::uint64_t);
    std::size_t const bytes_to_copy = std::min(sizeof(std::uint64_t), bytes - byte_idx);
    std::memcpy(contents.data() + byte_idx, &word, bytes_to_copy);
  }
  return contents;
}

GPURuntimeOptions fixed_pool_options()
{
  GPURuntimeOptions options;
  options.pool_bytes                   = pool_bytes;
  options.pool_kind                    = DevicePoolKind::rmm;
  options.device_cache_percent_of_pool = 0;
  return options;
}

void write_all(int fd, void const* data, std::size_t bytes)
{
  auto const* cursor = static_cast<char const*>(data);
  while (bytes > 0) {
    ssize_t const written = write(fd, cursor, bytes);
    if (written <= 0) { throw SystemError{"NIXL test: pipe write failed"}; }
    cursor += written;
    bytes -= static_cast<std::size_t>(written);
  }
}

void read_all(int fd, void* data, std::size_t bytes)
{
  auto* cursor = static_cast<char*>(data);
  while (bytes > 0) {
    ssize_t const received = read(fd, cursor, bytes);
    if (received <= 0) { throw SystemError{"NIXL test: the other process closed its pipe"}; }
    cursor += received;
    bytes -= static_cast<std::size_t>(received);
  }
}

void send_message(int fd, std::span<std::byte const> payload)
{
  std::uint64_t const bytes = payload.size();
  write_all(fd, &bytes, sizeof(bytes));
  write_all(fd, payload.data(), payload.size());
}

std::vector<std::byte> receive_message(int fd)
{
  std::uint64_t bytes = 0;
  read_all(fd, &bytes, sizeof(bytes));
  std::vector<std::byte> payload(bytes);
  read_all(fd, payload.data(), payload.size());
  return payload;
}

std::span<std::byte const> as_bytes(std::string const& text)
{ return std::as_bytes(std::span{text.data(), text.size()}); }

std::vector<std::byte> read_device(rmm::device_buffer const& buffer,
                                   std::size_t offset,
                                   std::size_t bytes)
{
  std::vector<std::byte> contents(bytes);
  DBCOMPILER_CUDA_TRY(cudaMemcpy(contents.data(),
                                 static_cast<std::byte const*>(buffer.data()) + offset,
                                 bytes,
                                 cudaMemcpyDeviceToHost));
  return contents;
}

std::vector<std::byte> slice(std::vector<std::byte> const& contents,
                             std::size_t offset,
                             std::size_t bytes)
{
  return {contents.begin() + static_cast<std::ptrdiff_t>(offset),
          contents.begin() + static_cast<std::ptrdiff_t>(offset + bytes)};
}

/// Runs this executable again as the peer and connects to it through two pipes.
class PeerProcess {
 public:
  PeerProcess()
  {
    int to_peer[2];
    int from_peer[2];
    if (pipe(to_peer) != 0 || pipe(from_peer) != 0) {
      throw SystemError{"NIXL test: cannot create pipes"};
    }
    // The peer must not inherit this process's ends, or it would never see the end of its input.
    fcntl(to_peer[1], F_SETFD, FD_CLOEXEC);
    fcntl(from_peer[0], F_SETFD, FD_CLOEXEC);

    std::string executable = std::filesystem::read_symlink("/proc/self/exe").string();
    std::string filter     = "--gtest_filter=NIXLTransportPeer.Serve";
    std::string pipes = std::string{peer_pipes_variable} + "=" + std::to_string(to_peer[0]) + "," +
                        std::to_string(from_peer[1]);
    std::vector<char*> environment;
    for (char** entry = environ; *entry != nullptr; ++entry) {
      environment.push_back(*entry);
    }
    environment.push_back(pipes.data());
    environment.push_back(nullptr);
    std::array<char*, 3> arguments{executable.data(), filter.data(), nullptr};

    pid_ = fork();
    if (pid_ == 0) {
      execve(executable.c_str(), arguments.data(), environment.data());
      _exit(127);
    }
    close(to_peer[0]);
    close(from_peer[1]);
    if (pid_ < 0) { throw SystemError{"NIXL test: cannot start the peer process"}; }
    to_peer_   = to_peer[1];
    from_peer_ = from_peer[0];
  }

  ~PeerProcess()
  {
    if (to_peer_ >= 0) { close(to_peer_); }
    if (from_peer_ >= 0) { close(from_peer_); }
    if (pid_ > 0) { waitpid(pid_, nullptr, 0); }
  }

  int to_peer() const { return to_peer_; }
  int from_peer() const { return from_peer_; }

  /// Asks the peer to exit and returns whether it exited successfully.
  bool stop()
  {
    std::byte const exit_request{1};
    write_all(to_peer_, &exit_request, 1);
    int status = 0;
    waitpid(pid_, &status, 0);
    pid_ = -1;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
  }

 private:
  pid_t pid_     = -1;
  int to_peer_   = -1;
  int from_peer_ = -1;
};

/// The peer's side. The test is skipped unless this executable was started as a peer.
TEST(NIXLTransportPeer, Serve)
{
  char const* const pipes = std::getenv(peer_pipes_variable);
  if (pipes == nullptr) { GTEST_SKIP() << "Runs only as the peer process of NIXLTransportTest"; }
  int from_reader = -1;
  int to_reader   = -1;
  ASSERT_EQ(std::sscanf(pipes, "%d,%d", &from_reader, &to_reader), 2);

  int device_count = 0;
  DBCOMPILER_CUDA_TRY(cudaGetDeviceCount(&device_count));
  GPUDeviceId const device{device_count - 1};
  GPURuntime runtime{device, fixed_pool_options(), nullptr};
  std::span<std::byte> const pool = runtime.pool_allocation().value();
  auto agent = std::make_unique<NIXLAgent>("nixl-test-peer-" + std::to_string(getpid()), backends);
  agent->register_memory(pool.data(), pool.size(), MemoryLocation::device(device));

  CUDADeviceGuard const guard{device};
  std::vector<rmm::device_buffer> device_buffers;
  void* host_buffer = nullptr;
  std::vector<std::byte> descriptors;
  for (PeerBuffer buffer : all_peer_buffers) {
    std::vector<std::byte> const contents = peer_buffer_contents(buffer);
    if (buffer == PeerBuffer::host) {
      DBCOMPILER_CUDA_TRY(cudaMallocHost(&host_buffer, contents.size()));
      std::memcpy(host_buffer, contents.data(), contents.size());
      agent->register_memory(host_buffer, contents.size(), MemoryLocation::host());
      agent->describe(host_buffer, contents.size()).serialize(descriptors);
    } else {
      device_buffers.emplace_back(contents.data(), contents.size(), runtime.stream(), runtime.mr());
      // Pageable host uploads can remain asynchronous on coherent systems such as GH200. Keep
      // contents alive until its copy finishes, before the loop iteration releases its storage.
      runtime.stream().sync();
      agent->describe(device_buffers.back().data(), contents.size()).serialize(descriptors);
    }
  }

  send_message(to_reader, as_bytes(agent->local_metadata()));
  send_message(to_reader, descriptors);
  std::byte exit_request{};
  read_all(from_reader, &exit_request, 1);

  agent.reset();
  device_buffers.clear();
  runtime.synchronize();
  DBCOMPILER_CUDA_TRY(cudaFreeHost(host_buffer));
}

/// The reading side, shared by the tests of one process: a runtime on GPU 0 whose pool is
/// registered with an agent that has loaded the peer's metadata.
class NIXLTransportTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite()
  {
    peer_    = std::make_unique<PeerProcess>();
    runtime_ = std::make_unique<GPURuntime>(device, fixed_pool_options(), nullptr);
    agent_ = std::make_unique<NIXLAgent>("nixl-test-reader-" + std::to_string(getpid()), backends);
    std::span<std::byte> const pool = runtime_->pool_allocation().value();
    agent_->register_memory(pool.data(), pool.size(), MemoryLocation::device(device));

    std::vector<std::byte> const metadata = receive_message(peer_->from_peer());
    peer_name_                            = agent_->load_remote_metadata(
      std::string{reinterpret_cast<char const*>(metadata.data()), metadata.size()});
    std::vector<std::byte> const encoded = receive_message(peer_->from_peer());
    std::span<std::byte const> input{encoded};
    peer_buffers_.clear();
    while (!input.empty()) {
      peer_buffers_.push_back(NIXLBufferDescriptor::deserialize(input));
    }
  }

  static void TearDownTestSuite()
  {
    if (agent_ != nullptr && !peer_name_.empty()) {
      agent_->invalidate_remote_metadata(peer_name_);
    }
    agent_.reset();
    runtime_.reset();
    if (peer_ != nullptr) {
      EXPECT_TRUE(peer_->stop()) << "The peer process failed";
      peer_.reset();
    }
  }

  static NIXLBufferDescriptor const& peer_buffer(PeerBuffer buffer)
  { return peer_buffers_.at(static_cast<std::size_t>(buffer)); }

  /// Allocates a zeroed destination from the registered pool. The allocation is complete before
  /// any read is posted, because NIXL posts reads from the host rather than in stream order.
  static rmm::device_buffer zeroed_destination(std::size_t bytes)
  {
    CUDADeviceGuard const guard{device};
    rmm::device_buffer destination{bytes, runtime_->stream(), runtime_->mr()};
    DBCOMPILER_CUDA_TRY(cudaMemsetAsync(destination.data(), 0, bytes, runtime_->stream().get()));
    runtime_->stream().sync();
    return destination;
  }

  /// Reads `bytes` bytes at `source_offset` in `source` into `destination` at `destination_offset`.
  static NIXLRead read_into(NIXLBufferDescriptor const& source,
                            std::size_t source_offset,
                            rmm::device_buffer& destination,
                            std::size_t destination_offset,
                            std::size_t bytes)
  {
    return {source,
            source_offset,
            static_cast<std::byte*>(destination.data()) + destination_offset,
            MemoryLocation::device(device),
            bytes};
  }

  static constexpr GPUDeviceId device{0};
  static inline std::unique_ptr<PeerProcess> peer_;
  static inline std::unique_ptr<GPURuntime> runtime_;
  static inline std::unique_ptr<NIXLAgent> agent_;
  static inline std::string peer_name_;
  static inline std::vector<NIXLBufferDescriptor> peer_buffers_;
};

TEST_F(NIXLTransportTest, ReadsTableBuffersByDescriptor)
{
  ASSERT_EQ(peer_buffers_.size(), all_peer_buffers.size());
  EXPECT_EQ(peer_buffer(PeerBuffer::values).agent_name(), peer_name_);
  EXPECT_EQ(peer_buffer(PeerBuffer::host).memory_kind(), NIXLBufferDescriptor::MemoryKind::host);

  // An empty batch posts nothing, and its completion has already succeeded.
  EXPECT_EQ(agent_->read_async({}).status(), NIXLReadStatus::succeeded);

  struct Read {
    PeerBuffer source;
    std::size_t source_offset;
    std::size_t bytes;
  };
  // One batch reads whole buffers and a slice at an odd offset, from device and host memory. The
  // destinations start at an odd offset too.
  constexpr std::size_t destination_offset = 7;
  std::array const reads{
    Read{PeerBuffer::values, 0, peer_buffer_bytes(PeerBuffer::values)},
    Read{PeerBuffer::validity, 0, peer_buffer_bytes(PeerBuffer::validity)},
    Read{PeerBuffer::characters, 4099, (std::size_t{1} << 20) + 1},
    Read{PeerBuffer::host, 0, peer_buffer_bytes(PeerBuffer::host)},
  };
  std::vector<rmm::device_buffer> destinations;
  std::vector<NIXLRead> requests;
  for (Read const& read : reads) {
    destinations.push_back(zeroed_destination(destination_offset + read.bytes));
    requests.push_back(read_into(peer_buffer(read.source),
                                 read.source_offset,
                                 destinations.back(),
                                 destination_offset,
                                 read.bytes));
  }

  NIXLCompletion const completion = agent_->read_async(requests);
  completion.wait();
  EXPECT_EQ(completion.status(), NIXLReadStatus::succeeded);

  CUDADeviceGuard const guard{device};
  for (std::size_t read_idx = 0; read_idx < reads.size(); ++read_idx) {
    Read const& read = reads[read_idx];
    std::vector<std::byte> const expected =
      slice(peer_buffer_contents(read.source), read.source_offset, read.bytes);
    EXPECT_TRUE(read_device(destinations[read_idx], destination_offset, read.bytes) == expected)
      << "Read " << read_idx << " copied the wrong bytes";
  }
}

TEST_F(NIXLTransportTest, RejectsInvalidReadsBeforePostingAny)
{
  constexpr std::size_t bytes        = 64;
  rmm::device_buffer destination     = zeroed_destination(bytes);
  NIXLBufferDescriptor const& values = peer_buffer(PeerBuffer::values);
  NIXLRead const valid_read          = read_into(values, 0, destination, 0, bytes);
  auto read_batch = [&](std::vector<NIXLRead> const& reads) { agent_->read_async(reads).wait(); };

  // An address outside every region the peer registered. The valid read before it in the same
  // batch must not be posted either.
  NIXLBufferDescriptor const unregistered{values.agent_name(),
                                          0x1000,
                                          bytes,
                                          NIXLBufferDescriptor::MemoryKind::device,
                                          values.device_ordinal()};
  EXPECT_THROW(read_batch({valid_read, read_into(unregistered, 0, destination, 0, bytes)}),
               NIXLError);

  // An agent whose metadata was never loaded.
  NIXLBufferDescriptor const stranger{"nixl-test-stranger",
                                      values.address(),
                                      bytes,
                                      NIXLBufferDescriptor::MemoryKind::device,
                                      values.device_ordinal()};
  EXPECT_THROW(read_batch({read_into(stranger, 0, destination, 0, bytes)}), NIXLError);

  // A descriptor whose address plus offset wraps around to the peer's registered values buffer.
  // NIXL would accept the wrapped address, so read_async must reject the arithmetic itself.
  std::uint64_t const near_end      = UINT64_MAX - 7;
  std::size_t const wrapping_offset = (UINT64_MAX - near_end) + 1 + values.address();
  NIXLBufferDescriptor const wrapping{values.agent_name(),
                                      near_end,
                                      wrapping_offset + bytes,
                                      NIXLBufferDescriptor::MemoryKind::device,
                                      values.device_ordinal()};
  EXPECT_THROW(read_batch({read_into(wrapping, wrapping_offset, destination, 0, bytes)}),
               LogicError);

  // A destination outside the reader's registered pool.
  {
    CUDADeviceGuard const guard{device};
    void* unregistered_destination = nullptr;
    DBCOMPILER_CUDA_TRY(cudaMalloc(&unregistered_destination, bytes));
    NIXLRead const outside{
      values, 0, unregistered_destination, MemoryLocation::device(device), bytes};
    EXPECT_THROW(read_batch({outside}), NIXLError);
    DBCOMPILER_CUDA_TRY(cudaFree(unregistered_destination));
  }

  // A range past the end of the source buffer, and a read without a destination.
  EXPECT_THROW(read_batch({read_into(values, values.bytes() - 8, destination, 0, 16)}), LogicError);
  EXPECT_THROW(read_batch({{values, 0, nullptr, MemoryLocation::device(device), bytes}}),
               LogicError);

  CUDADeviceGuard const guard{device};
  EXPECT_TRUE(read_device(destination, 0, bytes) == std::vector<std::byte>(bytes))
    << "A rejected batch moved data";
}

TEST_F(NIXLTransportTest, DestroyingTheCompletionWaitsForOutstandingReads)
{
  NIXLBufferDescriptor const& large = peer_buffer(PeerBuffer::large);
  rmm::device_buffer destination    = zeroed_destination(large.bytes());
  NIXLRead const read               = read_into(large, 0, destination, 0, large.bytes());
  // Dropping the completion without waiting must not cancel the read, so every byte arrives.
  (void)agent_->read_async(std::span{&read, 1});
  CUDADeviceGuard const guard{device};
  EXPECT_TRUE(read_device(destination, 0, large.bytes()) ==
              peer_buffer_contents(PeerBuffer::large));
}

TEST_F(NIXLTransportTest, ManySmallReadsInOneBatchComplete)
{
  // Reads from one peer between the same memory kinds share one NIXL request.
  NIXLBufferDescriptor const& values = peer_buffer(PeerBuffer::values);
  constexpr std::size_t read_count   = 16000;
  constexpr std::size_t read_bytes   = 8;
  rmm::device_buffer destination     = zeroed_destination(read_count * read_bytes);
  std::vector<NIXLRead> reads;
  reads.reserve(read_count);
  for (std::size_t read_idx = 0; read_idx < read_count; ++read_idx) {
    reads.push_back(
      read_into(values, read_idx * read_bytes, destination, read_idx * read_bytes, read_bytes));
  }
  agent_->read_async(reads).wait();
  CUDADeviceGuard const guard{device};
  EXPECT_TRUE(read_device(destination, 0, read_count * read_bytes) ==
              slice(peer_buffer_contents(PeerBuffer::values), 0, read_count * read_bytes));
}

TEST_F(NIXLTransportTest, AgentDescribesOnlyRegisteredMemory)
{
  std::span<std::byte> const pool      = runtime_->pool_allocation().value();
  NIXLBufferDescriptor const described = agent_->describe(pool.data() + 64, 128);
  EXPECT_EQ(described.agent_name(), agent_->name());
  EXPECT_EQ(described.address(), reinterpret_cast<std::uintptr_t>(pool.data() + 64));
  EXPECT_EQ(described.bytes(), 128);
  EXPECT_EQ(described.memory_kind(), NIXLBufferDescriptor::MemoryKind::device);
  EXPECT_EQ(described.device_ordinal(), device.value);

  EXPECT_THROW((void)agent_->describe(pool.data() + pool.size() - 8, 16), LogicError);
  EXPECT_THROW((void)agent_->describe(pool.data(), 0), LogicError);
  EXPECT_THROW(agent_->register_memory(pool.data() + 4096, 4096, MemoryLocation::device(device)),
               LogicError);
}

TEST(NIXLAgentTest, RejectsAnUnavailableBackend)
{
  std::vector<std::string> const missing{"NIXL_TEST_NO_SUCH_BACKEND"};
  EXPECT_THROW(NIXLAgent("nixl-test-missing-backend", missing), NIXLError);
}

TEST(NIXLBufferDescriptorTest, RoundTripsThroughSerialization)
{
  std::vector<NIXLBufferDescriptor> const descriptors{
    {"rank-0", 0x7f0000001000ull, 4096, NIXLBufferDescriptor::MemoryKind::device, 3},
    {std::string(300, 'x'),
     0xffffffffffff0000ull,
     std::size_t{1} << 40,
     NIXLBufferDescriptor::MemoryKind::host,
     0},
    {"", 0, 0, NIXLBufferDescriptor::MemoryKind::device, 0}};
  std::vector<std::byte> encoded;
  for (NIXLBufferDescriptor const& descriptor : descriptors) {
    descriptor.serialize(encoded);
  }
  std::span<std::byte const> input{encoded};
  for (NIXLBufferDescriptor const& descriptor : descriptors) {
    EXPECT_EQ(NIXLBufferDescriptor::deserialize(input), descriptor);
  }
  EXPECT_TRUE(input.empty());
}

TEST(NIXLBufferDescriptorTest, RejectsTruncatedAndInvalidEncodings)
{
  std::vector<std::byte> encoded;
  NIXLBufferDescriptor{"rank-1", 0x1000, 64, NIXLBufferDescriptor::MemoryKind::host, 0}.serialize(
    encoded);
  for (std::size_t length = 0; length < encoded.size(); ++length) {
    std::span<std::byte const> truncated{encoded.data(), length};
    EXPECT_THROW((void)NIXLBufferDescriptor::deserialize(truncated), LogicError);
    EXPECT_EQ(truncated.size(), length) << "A failed decode must not consume input";
  }
  encoded.front() = std::byte{7};
  std::span<std::byte const> invalid{encoded};
  EXPECT_THROW((void)NIXLBufferDescriptor::deserialize(invalid), LogicError);
}

}  // namespace
