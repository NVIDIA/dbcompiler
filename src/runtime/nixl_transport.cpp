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

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/nixl_transport.hpp>

#include <nixl.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iterator>
#include <mutex>
#include <numeric>
#include <optional>
#include <shared_mutex>
#include <thread>
#include <utility>

namespace dbcompiler {
namespace {

NIXLError nixl_failure(nixl_status_t status, std::string const& operation)
{ return NIXLError{"NIXL " + operation + " failed: " + nixlEnumStrings::statusStr(status)}; }

void check_nixl(nixl_status_t status, std::string const& operation)
{
  if (status < NIXL_SUCCESS) { throw nixl_failure(status, operation); }
}

nixl_mem_t nixl_memory_type(MemoryLocation location)
{
  DBCOMPILER_EXPECTS(location.kind() != MemoryLocation::Kind::empty,
                     "NIXL memory requires a host or device placement");
  return location.kind() == MemoryLocation::Kind::device ? VRAM_SEG : DRAM_SEG;
}

nixl_mem_t nixl_memory_type(NIXLBufferDescriptor::MemoryKind kind)
{ return kind == NIXLBufferDescriptor::MemoryKind::device ? VRAM_SEG : DRAM_SEG; }

/// NIXL identifies device memory by CUDA ordinal and uses zero for host memory.
std::uint64_t nixl_device_id(MemoryLocation location)
{
  std::optional<GPUDeviceId> const device = location.device_id();
  return device ? static_cast<std::uint64_t>(device->value) : 0;
}

struct RegisteredRange {
  std::uintptr_t base;
  std::size_t bytes;
  MemoryLocation location;
};

nixl_reg_dlist_t registration_list(RegisteredRange const& range)
{
  nixl_reg_dlist_t list{nixl_memory_type(range.location)};
  list.addDesc(nixlBlobDesc{range.base, range.bytes, nixl_device_id(range.location)});
  return list;
}

nixlAgentConfig agent_config()
{
  nixlAgentConfig config;
  config.useProgThread = true;
  // Workers post reads from several threads. In this mode transfers share a reader lock while
  // registration and metadata changes take the writer lock.
  config.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
  return config;
}

template <typename Value>
void append_value(std::vector<std::byte>& output, Value value)
{
  auto const* const begin = reinterpret_cast<std::byte const*>(&value);
  output.insert(output.end(), begin, begin + sizeof(Value));
}

template <typename Value>
Value take_value(std::span<std::byte const>& input)
{
  DBCOMPILER_EXPECTS(input.size() >= sizeof(Value), "NIXLBufferDescriptor: truncated encoding");
  Value value;
  std::memcpy(&value, input.data(), sizeof(Value));
  input = input.subspan(sizeof(Value));
  return value;
}
}  // namespace

NIXLBufferDescriptor::NIXLBufferDescriptor(std::string agent_name,
                                           std::uint64_t address,
                                           std::size_t bytes,
                                           MemoryKind memory_kind,
                                           int device_ordinal)
  : agent_name_{std::move(agent_name)},
    address_{address},
    bytes_{bytes},
    memory_kind_{memory_kind},
    device_ordinal_{device_ordinal}
{
}

void NIXLBufferDescriptor::serialize(std::vector<std::byte>& output) const
{
  append_value(output, static_cast<std::uint8_t>(memory_kind_));
  append_value(output, static_cast<std::int32_t>(device_ordinal_));
  append_value(output, address_);
  append_value(output, static_cast<std::uint64_t>(bytes_));
  append_value(output, static_cast<std::uint32_t>(agent_name_.size()));
  auto const* const name = reinterpret_cast<std::byte const*>(agent_name_.data());
  output.insert(output.end(), name, name + agent_name_.size());
}

NIXLBufferDescriptor NIXLBufferDescriptor::deserialize(std::span<std::byte const>& input)
{
  // Decode from a copy so that a malformed encoding leaves the caller's input untouched.
  std::span<std::byte const> cursor = input;
  auto const memory_kind            = take_value<std::uint8_t>(cursor);
  DBCOMPILER_EXPECTS(memory_kind <= static_cast<std::uint8_t>(MemoryKind::device),
                     "NIXLBufferDescriptor: invalid memory kind");
  auto const device_ordinal = take_value<std::int32_t>(cursor);
  auto const address        = take_value<std::uint64_t>(cursor);
  auto const bytes          = take_value<std::uint64_t>(cursor);
  auto const name_bytes     = take_value<std::uint32_t>(cursor);
  DBCOMPILER_EXPECTS(cursor.size() >= name_bytes, "NIXLBufferDescriptor: truncated encoding");
  std::string agent_name{reinterpret_cast<char const*>(cursor.data()), name_bytes};
  input = cursor.subspan(name_bytes);
  return NIXLBufferDescriptor{std::move(agent_name),
                              address,
                              static_cast<std::size_t>(bytes),
                              static_cast<MemoryKind>(memory_kind),
                              device_ordinal};
}

bool NIXLBufferDescriptor::operator==(NIXLBufferDescriptor const& other) const
{
  return agent_name_ == other.agent_name_ && address_ == other.address_ && bytes_ == other.bytes_ &&
         memory_kind_ == other.memory_kind_ && device_ordinal_ == other.device_ordinal_;
}

struct NIXLAgent::Impl {
  explicit Impl(std::string agent_name, std::size_t num_workers)
    : name{std::move(agent_name)},
      agent{name, agent_config()},
      unfinished_batches_per_worker(num_workers, 0)
  {
  }

  std::string name;
  nixlAgent agent;
  // Guards the two lists below. NIXL synchronizes its own state.
  mutable std::shared_mutex mutex;
  std::vector<RegisteredRange> registered;
  std::vector<std::string> remote_agents;
  bool has_ucx = false;
  // The number of unfinished read batches assigned to each UCX worker, indexed by worker and
  // guarded by worker_mutex. A batch stays unfinished until this code observes that all of its
  // reads have finished. With UCX, each new batch is assigned to the worker with the lowest count.
  // Every backend keeps the counts, so that the destructor can detect batches still in flight.
  std::mutex worker_mutex;
  std::vector<std::size_t> unfinished_batches_per_worker;
};

namespace {
/**
 * One read batch's claim on a UCX worker. A new batch takes the worker that the fewest batches
 * hold, so concurrent batches use different workers whichever threads post them, and share only
 * when there are more batches than workers. Other backends ignore the worker, but the claim still
 * records that the batch has reads that nobody has seen finish.
 */
class WorkerLease {
 public:
  WorkerLease(std::mutex& mutex, std::vector<std::size_t>& unfinished_batches_per_worker)
    : mutex_{mutex}, unfinished_batches_per_worker_{unfinished_batches_per_worker}
  {
    std::lock_guard const lock{mutex_};
    auto const least = std::min_element(unfinished_batches_per_worker_.begin(),
                                        unfinished_batches_per_worker_.end());
    ++*least;
    worker_ =
      static_cast<std::size_t>(std::distance(unfinished_batches_per_worker_.begin(), least));
  }
  ~WorkerLease()
  {
    std::lock_guard const lock{mutex_};
    --unfinished_batches_per_worker_[worker_];
  }
  WorkerLease(WorkerLease const&)            = delete;
  WorkerLease& operator=(WorkerLease const&) = delete;

  [[nodiscard]] std::size_t worker() const { return worker_; }

 private:
  std::mutex& mutex_;
  std::vector<std::size_t>& unfinished_batches_per_worker_;
  std::size_t worker_ = 0;
};

/**
 * A read batch's worker lease, held until every request of the batch has finished. Each request
 * reports its own finish, so the worker is released by whichever observer sees the last one
 * finish: wait(), status(), or the completion's destructor. A completion that was waited for then
 * no longer refers to the agent, and a finished batch no longer counts against its worker.
 */
class BatchLease {
 public:
  BatchLease(std::mutex& mutex, std::vector<std::size_t>& unfinished_batches_per_worker)
    : lease_{std::in_place, mutex, unfinished_batches_per_worker}
  {
  }

  [[nodiscard]] std::size_t worker() const { return lease_->worker(); }

  /// Sets how many requests must finish, before any of them is posted. Zero releases the lease.
  void expect(std::size_t num_requests)
  {
    unfinished_.store(num_requests, std::memory_order_relaxed);
    if (num_requests == 0) { lease_.reset(); }
  }

  /// Called once by each request when it finishes. The last call releases the lease.
  void finish_one()
  {
    if (unfinished_.fetch_sub(1, std::memory_order_acq_rel) == 1) { lease_.reset(); }
  }

 private:
  std::optional<WorkerLease> lease_;
  std::atomic<std::size_t> unfinished_{0};
};

/**
 * One NIXL read request, from its creation until it is released. Every copy of the completion that
 * covers the read shares it. A posted request is released by whichever observer first sees it
 * finish, and a request that was never posted is released when the last owner drops it. A posted
 * request that is still in flight when the last owner drops it is waited for first, because NIXL
 * cancels an active request on release. The agent must outlive every request that is unfinished
 * or unreleased, which the caller of NIXLAgent::read_async guarantees by waiting for the
 * completion or destroying it before the agent. The batch must outlive the request.
 */
class ReadRequest {
 public:
  ReadRequest(nixlAgent& agent, BatchLease& batch) : agent_{agent}, batch_{batch} {}
  ~ReadRequest()
  {
    if (posted_) { drain(); }
    release();
  }
  ReadRequest(ReadRequest const&)            = delete;
  ReadRequest& operator=(ReadRequest const&) = delete;

  /// Creates the native request. NIXL checks both sides against registered memory here.
  void create(nixl_xfer_dlist_t const& local_descriptors,
              nixl_xfer_dlist_t const& remote_descriptors,
              std::string const& peer,
              nixl_opt_args_t const& options)
  {
    nixl_status_t const status = native().createXferReq(
      NIXL_READ, local_descriptors, remote_descriptors, peer, request_, &options);
    if (status != NIXL_SUCCESS) {
      request_ = nullptr;
      throw nixl_failure(status, "read request from agent " + peer);
    }
    peer_ = peer;
  }

  /**
   * Posts the created request, and aborts the process if NIXL fails to post it. The UCX backend
   * starts the request's reads one at a time and, when one fails, stops tracking the reads it has
   * already started. Nothing can then wait for those reads, so a caller that unwound and freed
   * their destinations could have that memory overwritten later.
   */
  void post()
  {
    std::lock_guard const lock{mutex_};
    nixl_status_t const status = native().postXferReq(request_);
    if (status < NIXL_SUCCESS) {
      std::fprintf(stderr,
                   "[dbcompiler] NIXL read post from agent %s failed: %s. Aborting, because reads "
                   "that NIXL already started cannot be waited for.\n",
                   peer_.c_str(),
                   nixlEnumStrings::statusStr(status).c_str());
      std::abort();
    }
    posted_ = true;
    if (status != NIXL_IN_PROG) { finish(status); }
  }

  NIXLReadStatus poll()
  {
    std::lock_guard const lock{mutex_};
    if (status_ == NIXLReadStatus::pending) {
      nixl_status_t const current = native().getXferStatus(request_);
      if (current != NIXL_IN_PROG) { finish(current); }
    }
    return status_;
  }

  /// Waits on the host until the read finishes. A failure stays recorded for later observers.
  void drain() noexcept
  {
    while (poll() == NIXLReadStatus::pending) {
      std::this_thread::yield();
    }
  }

  /// Waits on the host until the read finishes and throws if it failed.
  void wait()
  {
    drain();
    std::lock_guard const lock{mutex_};
    if (failure_) { std::rethrow_exception(failure_); }
  }

 private:
  nixlAgent& native() const { return agent_; }

  /// Records the final status of a posted read, releases its request, and reports the finish to
  /// the batch. Requires mutex_.
  void finish(nixl_status_t status)
  {
    if (status == NIXL_SUCCESS) {
      status_ = NIXLReadStatus::succeeded;
    } else {
      status_  = NIXLReadStatus::failed;
      failure_ = std::make_exception_ptr(nixl_failure(status, "read"));
    }
    release();
    batch_.finish_one();
  }

  /// Releases the request. It must not be active.
  void release() noexcept
  {
    if (request_ != nullptr) { static_cast<void>(native().releaseXferReq(request_)); }
    request_ = nullptr;
  }

  nixlAgent& agent_;
  BatchLease& batch_;
  std::mutex mutex_;
  nixlXferReqH* request_ = nullptr;
  std::string peer_;
  bool posted_           = false;
  NIXLReadStatus status_ = NIXLReadStatus::pending;
  std::exception_ptr failure_;
};

using ReadRequests = std::vector<std::shared_ptr<ReadRequest>>;

/// Waits for every read, even after one fails, and then reports the first failure.
void wait_for_all(ReadRequests const& reads)
{
  std::exception_ptr first_failure;
  for (std::shared_ptr<ReadRequest> const& read : reads) {
    try {
      read->wait();
    } catch (...) {
      if (!first_failure) { first_failure = std::current_exception(); }
    }
  }
  if (first_failure) { std::rethrow_exception(first_failure); }
}

}  // namespace

struct NIXLCompletion::Reads {
  Reads(std::mutex& worker_mutex, std::vector<std::size_t>& unfinished_batches_per_worker)
    : lease{worker_mutex, unfinished_batches_per_worker}
  {
  }

  // Declared first so that it outlives the requests below, which report to it as they finish.
  BatchLease lease;
  ReadRequests requests;
};

NIXLReadStatus NIXLCompletion::status() const
{
  bool any_pending = false;
  for (std::shared_ptr<ReadRequest> const& read : reads_->requests) {
    NIXLReadStatus const status = read->poll();
    if (status == NIXLReadStatus::failed) { return NIXLReadStatus::failed; }
    any_pending = any_pending || status == NIXLReadStatus::pending;
  }
  return any_pending ? NIXLReadStatus::pending : NIXLReadStatus::succeeded;
}

void NIXLCompletion::wait() const { wait_for_all(reads_->requests); }

NIXLAgent::NIXLAgent(std::string name,
                     std::span<std::string const> backends,
                     std::size_t num_ucx_workers)
  : impl_{std::make_unique<Impl>(std::move(name), num_ucx_workers)}
{
  DBCOMPILER_EXPECTS(num_ucx_workers > 0, "NIXLAgent requires at least one UCX worker");
  DBCOMPILER_EXPECTS(!backends.empty(), "NIXLAgent requires at least one backend");
  for (std::string const& backend : backends) {
    nixl_b_params_t parameters;
    nixl_mem_list_t memory_types;
    check_nixl(impl_->agent.getPluginParams(backend, memory_types, parameters),
               "lookup of backend " + backend);
    // Read batches that share a UCX worker take turns posting and progressing.
    if (backend == "UCX") {
      parameters["num_workers"] = std::to_string(num_ucx_workers);
      impl_->has_ucx            = true;
    }
    nixlBackendH* handle = nullptr;
    check_nixl(impl_->agent.createBackend(backend, parameters, handle),
               "initialization of backend " + backend);
  }
}

NIXLAgent::~NIXLAgent()
{
  // A batch holds its lease until every one of its reads has been seen to finish. Until then its
  // completion still polls through this agent, and its reads may still be writing into memory that
  // is about to be deregistered. Continuing would corrupt memory later, so the caller's mistake is
  // reported here instead.
  std::size_t unfinished_batches = 0;
  {
    std::lock_guard const lock{impl_->worker_mutex};
    unfinished_batches = std::accumulate(impl_->unfinished_batches_per_worker.begin(),
                                         impl_->unfinished_batches_per_worker.end(),
                                         std::size_t{0});
  }
  if (unfinished_batches > 0) {
    std::fprintf(stderr,
                 "[dbcompiler] NIXL agent %s was destroyed while %zu of its read completions had "
                 "been neither waited for nor destroyed. Aborting, because their reads still use "
                 "the agent. Wait for or destroy each completion before the agent.\n",
                 impl_->name.c_str(),
                 unfinished_batches);
    std::abort();
  }

  // A destructor cannot report failures, and one failure must not skip the remaining cleanup.
  for (std::string const& remote_agent : impl_->remote_agents) {
    static_cast<void>(impl_->agent.invalidateRemoteMD(remote_agent));
  }
  for (RegisteredRange const& range : impl_->registered) {
    static_cast<void>(impl_->agent.deregisterMem(registration_list(range)));
  }
}

std::string const& NIXLAgent::name() const { return impl_->name; }

void NIXLAgent::register_memory(void const* base, std::size_t bytes, MemoryLocation location)
{
  DBCOMPILER_EXPECTS(base != nullptr && bytes > 0, "NIXLAgent: cannot register an empty range");
  auto const start = reinterpret_cast<std::uintptr_t>(base);
  DBCOMPILER_EXPECTS(bytes <= UINTPTR_MAX - start, "NIXLAgent: registered range overflows");
  RegisteredRange const range{start, bytes, location};
  nixl_reg_dlist_t const list = registration_list(range);
  std::unique_lock const lock{impl_->mutex};
  for (RegisteredRange const& existing : impl_->registered) {
    DBCOMPILER_EXPECTS(start + bytes <= existing.base || existing.base + existing.bytes <= start,
                       "NIXLAgent: range overlaps registered memory");
  }
  check_nixl(impl_->agent.registerMem(list), "memory registration");
  impl_->registered.push_back(range);
}

NIXLBufferDescriptor NIXLAgent::describe(void const* address, std::size_t bytes) const
{
  DBCOMPILER_EXPECTS(address != nullptr && bytes > 0, "NIXLAgent: cannot describe an empty range");
  auto const start = reinterpret_cast<std::uintptr_t>(address);
  std::shared_lock const lock{impl_->mutex};
  for (RegisteredRange const& range : impl_->registered) {
    if (start < range.base || start - range.base > range.bytes ||
        bytes > range.bytes - (start - range.base)) {
      continue;
    }
    std::optional<GPUDeviceId> const device = range.location.device_id();
    return NIXLBufferDescriptor{
      impl_->name,
      start,
      bytes,
      device ? NIXLBufferDescriptor::MemoryKind::device : NIXLBufferDescriptor::MemoryKind::host,
      device ? device->value : 0};
  }
  throw LogicError{"NIXLAgent: described range is not inside registered memory"};
}

std::string NIXLAgent::local_metadata() const
{
  nixl_blob_t metadata;
  check_nixl(impl_->agent.getLocalMD(metadata), "metadata export");
  return metadata;
}

std::string NIXLAgent::load_remote_metadata(std::string const& metadata)
{
  std::string remote_agent;
  check_nixl(impl_->agent.loadRemoteMD(metadata, remote_agent), "metadata load");
  std::unique_lock const lock{impl_->mutex};
  if (std::find(impl_->remote_agents.begin(), impl_->remote_agents.end(), remote_agent) ==
      impl_->remote_agents.end()) {
    impl_->remote_agents.push_back(remote_agent);
  }
  return remote_agent;
}

void NIXLAgent::invalidate_remote_metadata(std::string const& agent_name)
{
  check_nixl(impl_->agent.invalidateRemoteMD(agent_name),
             "metadata invalidation of agent " + agent_name);
  std::unique_lock const lock{impl_->mutex};
  std::erase(impl_->remote_agents, agent_name);
}

namespace {
/// The reads of one batch from one peer, from one memory kind into one memory kind.
struct ReadGroup {
  std::string const* peer;
  nixl_mem_t remote_type;
  nixl_mem_t local_type;
  nixl_xfer_dlist_t local_descriptors;
  nixl_xfer_dlist_t remote_descriptors;
};

/// The source range's address in the owning process. A descriptor comes from another process, so
/// its address arithmetic is checked rather than trusted.
std::uint64_t source_address(NIXLRead const& read)
{
  DBCOMPILER_EXPECTS(read.source_offset <= read.source.bytes() &&
                       read.bytes <= read.source.bytes() - read.source_offset,
                     "NIXLAgent::read_async: read extends past its source buffer");
  std::uint64_t const base = read.source.address();
  DBCOMPILER_EXPECTS(
    read.source_offset <= UINT64_MAX - base && read.bytes <= UINT64_MAX - base - read.source_offset,
    "NIXLAgent::read_async: remote address range overflows");
  return base + read.source_offset;
}

std::uintptr_t destination_address(NIXLRead const& read)
{
  DBCOMPILER_EXPECTS(
    read.destination != nullptr && read.destination_location.kind() != MemoryLocation::Kind::empty,
    "NIXLAgent::read_async: nonempty read requires a destination and its placement");
  auto const base = reinterpret_cast<std::uintptr_t>(read.destination);
  DBCOMPILER_EXPECTS(read.bytes <= UINTPTR_MAX - base,
                     "NIXLAgent::read_async: destination address range overflows");
  return base;
}
}  // namespace

NIXLCompletion NIXLAgent::read_async(std::span<NIXLRead const> reads) const
{
  // Validate the whole batch and group it by peer and memory kinds before creating any request.
  std::vector<ReadGroup> groups;
  for (NIXLRead const& read : reads) {
    std::uint64_t const source = source_address(read);
    if (read.bytes == 0) { continue; }
    std::uintptr_t const destination = destination_address(read);
    nixl_mem_t const remote_type     = nixl_memory_type(read.source.memory_kind());
    nixl_mem_t const local_type      = nixl_memory_type(read.destination_location);
    auto group = std::find_if(groups.begin(), groups.end(), [&](ReadGroup const& candidate) {
      return *candidate.peer == read.source.agent_name() && candidate.remote_type == remote_type &&
             candidate.local_type == local_type;
    });
    if (group == groups.end()) {
      groups.push_back(ReadGroup{&read.source.agent_name(),
                                 remote_type,
                                 local_type,
                                 nixl_xfer_dlist_t{local_type},
                                 nixl_xfer_dlist_t{remote_type}});
      group = std::prev(groups.end());
    }
    group->local_descriptors.addDesc(
      nixlBasicDesc{destination, read.bytes, nixl_device_id(read.destination_location)});
    group->remote_descriptors.addDesc(
      nixlBasicDesc{static_cast<std::uintptr_t>(source),
                    read.bytes,
                    static_cast<std::uint64_t>(read.source.device_ordinal())});
  }

  // NIXL checks both sides against registered memory when it creates a request, so creating every
  // request before posting any rejects a bad descriptor before data moves. If creating throws, the
  // requests created so far release themselves. Posting never throws, because a failed post
  // aborts the process.
  // The batch names its leased UCX worker. Leaving the choice to NIXL would bind each thread to a
  // worker, cached by the engine's address, which a later agent can reuse.
  auto posted = std::make_shared<NIXLCompletion::Reads>(impl_->worker_mutex,
                                                        impl_->unfinished_batches_per_worker);
  nixl_opt_args_t options{};
  if (impl_->has_ucx) {
    options.customParam = "worker_id=" + std::to_string(posted->lease.worker());
  }
  posted->requests.reserve(groups.size());
  for (ReadGroup const& group : groups) {
    posted->requests.push_back(std::make_shared<ReadRequest>(impl_->agent, posted->lease));
    posted->requests.back()->create(
      group.local_descriptors, group.remote_descriptors, *group.peer, options);
  }
  // A request can finish while it is being posted, so the count is set before the first post.
  posted->lease.expect(posted->requests.size());
  for (std::shared_ptr<ReadRequest> const& request : posted->requests) {
    request->post();
  }
  return NIXLCompletion{std::move(posted)};
}

}  // namespace dbcompiler
