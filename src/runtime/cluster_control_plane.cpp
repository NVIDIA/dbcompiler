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

// The control plane is a star of TCP connections around rank 0. Every message is a frame: a
// version byte, a kind byte, the body's length as eight little-endian bytes, and the body. Rank 0
// gathers hellos into a welcome, collects one barrier message per rank and answers each with a
// release, and forwards aborts. Each process runs one control thread that owns its sockets once
// the bootstrap is over. Callers hand it barrier requests and aborts through shared state and an
// eventfd, and it hands back releases and failures through a condition variable.

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/cluster_control_plane.hpp>

#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

namespace dbcompiler {
namespace {

using Clock    = std::chrono::steady_clock;
using Deadline = Clock::time_point;

/// Version of the frame format. Every frame starts with it, so that a rank built from another
/// version of the format is reported instead of misread.
constexpr std::uint8_t control_protocol_version = 1;
constexpr std::size_t frame_header_bytes        = 10;
/// A larger frame is treated as corrupt. A stage's announcements are a few megabytes.
constexpr std::uint64_t max_frame_body_bytes = std::uint64_t{1} << 30;
/// Until a connection has shown the job token, its frames are hellos, which are small.
constexpr std::uint64_t max_hello_body_bytes = std::uint64_t{64} << 20;
constexpr std::size_t receive_chunk_bytes    = std::size_t{256} << 10;
/// How long a departing rank keeps writing frames it has queued, such as the release of a final
/// barrier, before it closes its connections anyway.
constexpr std::chrono::seconds departure_flush_timeout{10};
/// How long a rank waits for one address of rank 0 to accept a connection. Without a limit, an
/// address that silently drops packets, such as an IPv6 address behind a firewall, would use up the
/// bootstrap timeout before a working address of rank 0 is tried. An attempt that runs out of time
/// is retried in the next round.
constexpr std::chrono::seconds connect_attempt_timeout{5};

enum class FrameKind : std::uint8_t {
  hello   = 1,  ///< A rank to rank 0: rank, world size, token, host name, blob.
  welcome = 2,  ///< Rank 0 to a rank: every rank's blob.
  reject  = 3,  ///< Rank 0 to a process that may not join: the reason.
  barrier = 4,  ///< A rank to rank 0: barrier number and payloads by destination.
  release = 5,  ///< Rank 0 to a rank: barrier number and payloads by source.
  abort   = 6,  ///< Either direction: the failure message.
  leave   = 7,  ///< Either direction: the sender is closing its connection on purpose.
};

std::string error_text(int error) { return std::system_category().message(error); }

std::string milliseconds_text(std::chrono::milliseconds duration)
{ return std::to_string(duration.count()) + " ms"; }

std::chrono::milliseconds time_until(Deadline deadline)
{
  auto const remaining =
    std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
  return std::chrono::milliseconds{std::max<std::int64_t>(remaining, 0)};
}

int poll_timeout(Deadline deadline)
{
  std::int64_t const remaining = time_until(deadline).count();
  return static_cast<int>(std::min<std::int64_t>(remaining, std::numeric_limits<int>::max()));
}

std::string local_host_name()
{
  char name[256] = {};
  if (::gethostname(name, sizeof(name) - 1) != 0) { return "unknown host"; }
  return name;
}

/// Appends the low `bytes` bytes of `value`, least significant first.
void append_little_endian(std::vector<std::byte>& output, std::uint64_t value, std::size_t bytes)
{
  for (std::size_t byte_idx = 0; byte_idx < bytes; ++byte_idx) {
    output.push_back(static_cast<std::byte>((value >> (8 * byte_idx)) & 0xFF));
  }
}

std::uint64_t read_little_endian(std::byte const* input, std::size_t bytes)
{
  std::uint64_t value = 0;
  for (std::size_t byte_idx = 0; byte_idx < bytes; ++byte_idx) {
    value |= std::to_integer<std::uint64_t>(input[byte_idx]) << (8 * byte_idx);
  }
  return value;
}

/// Builds one frame. The header is written first and its length is filled in by finish().
class FrameWriter {
 public:
  explicit FrameWriter(FrameKind kind)
  {
    bytes_.push_back(static_cast<std::byte>(control_protocol_version));
    bytes_.push_back(static_cast<std::byte>(kind));
    bytes_.resize(frame_header_bytes);
  }

  void put_u32(std::uint32_t value) { append_little_endian(bytes_, value, sizeof(value)); }
  void put_u64(std::uint64_t value) { append_little_endian(bytes_, value, sizeof(value)); }

  void put_bytes(std::span<std::byte const> bytes)
  {
    put_u64(bytes.size());
    bytes_.insert(bytes_.end(), bytes.begin(), bytes.end());
  }

  void put_string(std::string_view text) { put_bytes(std::as_bytes(std::span{text})); }

  [[nodiscard]] std::vector<std::byte> finish() &&
  {
    std::vector<std::byte> length;
    append_little_endian(length, bytes_.size() - frame_header_bytes, sizeof(std::uint64_t));
    std::copy(length.begin(), length.end(), bytes_.begin() + 2);
    return std::move(bytes_);
  }

 private:
  std::vector<std::byte> bytes_;
};

/// Reads the fields of one frame body in order. A body that ends early or has bytes left over is
/// malformed.
class FrameReader {
 public:
  explicit FrameReader(std::span<std::byte const> body) : remaining_{body} {}

  std::uint32_t take_u32() { return static_cast<std::uint32_t>(take_integer(4)); }
  std::uint64_t take_u64() { return take_integer(8); }

  ClusterPayload take_bytes()
  {
    std::uint64_t const bytes = take_u64();
    if (bytes > remaining_.size()) { throw ClusterError{"a control message ended early"}; }
    ClusterPayload payload{remaining_.begin(),
                           remaining_.begin() + static_cast<std::ptrdiff_t>(bytes)};
    remaining_ = remaining_.subspan(bytes);
    return payload;
  }

  std::string take_string()
  {
    ClusterPayload const bytes = take_bytes();
    return {reinterpret_cast<char const*>(bytes.data()), bytes.size()};
  }

  void expect_end() const
  {
    if (!remaining_.empty()) {
      throw ClusterError{"a control message has unexpected trailing bytes"};
    }
  }

 private:
  std::uint64_t take_integer(std::size_t bytes)
  {
    if (remaining_.size() < bytes) { throw ClusterError{"a control message ended early"}; }
    std::uint64_t const value = read_little_endian(remaining_.data(), bytes);
    remaining_                = remaining_.subspan(bytes);
    return value;
  }

  std::span<std::byte const> remaining_;
};

struct Frame {
  FrameKind kind;
  std::vector<std::byte> body;
};

class FileDescriptor {
 public:
  FileDescriptor() = default;
  explicit FileDescriptor(int fd) : fd_{fd} {}
  ~FileDescriptor() { reset(); }
  FileDescriptor(FileDescriptor&& other) noexcept : fd_{std::exchange(other.fd_, -1)} {}
  FileDescriptor& operator=(FileDescriptor&& other) noexcept
  {
    if (this != &other) {
      reset();
      fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
  }

  [[nodiscard]] int get() const { return fd_; }

  void reset()
  {
    if (fd_ >= 0) { ::close(fd_); }
    fd_ = -1;
  }

 private:
  int fd_ = -1;
};

void configure_connection(int fd)
{
  int const enabled = 1;
  // Control messages are small and latency matters more than packet count.
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled));
  // A host that disappears without closing its connections, for example after a power loss, is
  // noticed after about two minutes instead of the kernel's default of more than two hours.
  int const idle_seconds     = 60;
  int const interval_seconds = 10;
  int const probe_count      = 6;
  ::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &enabled, sizeof(enabled));
  ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle_seconds, sizeof(idle_seconds));
  ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &interval_seconds, sizeof(interval_seconds));
  ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &probe_count, sizeof(probe_count));
}

/// Waits until `fd` reports one of `events` or the deadline passes, and returns the reported
/// events, or zero on timeout.
short wait_for(int fd, short events, Deadline deadline)
{
  while (true) {
    pollfd entry{fd, events, 0};
    int const ready = ::poll(&entry, 1, poll_timeout(deadline));
    if (ready > 0) { return entry.revents; }
    if (ready == 0) { return 0; }
    if (errno != EINTR) { throw ClusterError{"poll failed: " + error_text(errno)}; }
  }
}

/// One nonblocking control connection with a queue of frames to write and a buffer of bytes
/// received but not yet taken as frames.
class Connection {
 public:
  enum class State { open, closed };

  Connection(FileDescriptor fd, std::uint64_t max_body_bytes)
    : fd_{std::move(fd)}, max_body_bytes_{max_body_bytes}
  {
  }

  [[nodiscard]] int fd() const { return fd_.get(); }
  [[nodiscard]] bool has_outgoing() const { return !outgoing_.empty(); }
  [[nodiscard]] std::string const& close_reason() const { return close_reason_; }
  void set_max_body_bytes(std::uint64_t bytes) { max_body_bytes_ = bytes; }

  void send(std::vector<std::byte> frame) { outgoing_.push_back(std::move(frame)); }

  /// Writes queued frames until the socket would block. Returns closed if the peer is gone, in
  /// which case the queue is dropped.
  State flush()
  {
    while (!outgoing_.empty()) {
      std::vector<std::byte> const& frame = outgoing_.front();
      ssize_t const written               = ::send(
        fd_.get(), frame.data() + outgoing_offset_, frame.size() - outgoing_offset_, MSG_NOSIGNAL);
      if (written < 0) {
        int const error = errno;
        if (error == EINTR) { continue; }
        if (error == EAGAIN || error == EWOULDBLOCK) { return State::open; }
        close_reason_ = error_text(error);
        outgoing_.clear();
        outgoing_offset_ = 0;
        return State::closed;
      }
      outgoing_offset_ += static_cast<std::size_t>(written);
      if (outgoing_offset_ == frame.size()) {
        outgoing_.pop_front();
        outgoing_offset_ = 0;
      }
    }
    return State::open;
  }

  /// Reads once without blocking. Returns closed once the peer has closed the connection or it
  /// failed. Frames that arrived before that remain available from take_frame().
  State receive()
  {
    std::size_t const previous_bytes = received_.size();
    received_.resize(previous_bytes + receive_chunk_bytes);
    ssize_t received = 0;
    do {
      received = ::recv(fd_.get(), received_.data() + previous_bytes, receive_chunk_bytes, 0);
    } while (received < 0 && errno == EINTR);
    int const error = errno;
    received_.resize(previous_bytes + static_cast<std::size_t>(std::max<ssize_t>(received, 0)));
    if (received > 0) { return State::open; }
    if (received == 0) {
      close_reason_ = "the connection was closed";
      return State::closed;
    }
    if (error == EAGAIN || error == EWOULDBLOCK) { return State::open; }
    close_reason_ = error_text(error);
    return State::closed;
  }

  /// Returns the next complete frame, if one has arrived.
  ///
  /// @throw ClusterError if the frame has another protocol version or exceeds the size limit.
  std::optional<Frame> take_frame()
  {
    std::size_t const available = received_.size() - consumed_;
    if (available < frame_header_bytes) { return std::nullopt; }
    std::byte const* const header = received_.data() + consumed_;
    auto const version            = std::to_integer<std::uint8_t>(header[0]);
    if (version != control_protocol_version) {
      throw ClusterError{"the peer speaks control protocol version " + std::to_string(version) +
                         ", but this process speaks version " +
                         std::to_string(control_protocol_version) +
                         ". Every rank must run the same build"};
    }
    std::uint64_t const body_bytes = read_little_endian(header + 2, sizeof(std::uint64_t));
    if (body_bytes > max_body_bytes_) {
      throw ClusterError{"the peer sent a control message of " + std::to_string(body_bytes) +
                         " bytes, more than the limit of " + std::to_string(max_body_bytes_)};
    }
    if (available - frame_header_bytes < body_bytes) { return std::nullopt; }
    auto const body_begin =
      received_.begin() + static_cast<std::ptrdiff_t>(consumed_ + frame_header_bytes);
    Frame frame{static_cast<FrameKind>(std::to_integer<std::uint8_t>(header[1])),
                {body_begin, body_begin + static_cast<std::ptrdiff_t>(body_bytes)}};
    consumed_ += frame_header_bytes + body_bytes;
    if (consumed_ == received_.size()) {
      received_.clear();
      consumed_ = 0;
    } else if (consumed_ > received_.size() / 2) {
      received_.erase(received_.begin(),
                      received_.begin() + static_cast<std::ptrdiff_t>(consumed_));
      consumed_ = 0;
    }
    return frame;
  }

 private:
  FileDescriptor fd_;
  std::uint64_t max_body_bytes_;
  std::deque<std::vector<std::byte>> outgoing_;
  std::size_t outgoing_offset_ = 0;
  std::vector<std::byte> received_;
  std::size_t consumed_ = 0;
  std::string close_reason_;
};

/// Listens on `port` on every interface, preferring a dual-stack IPv6 socket that also accepts
/// IPv4 connections.
FileDescriptor listen_on(std::uint16_t port)
{
  std::string failures;
  for (int const family : {AF_INET6, AF_INET}) {
    FileDescriptor fd{::socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0)};
    if (fd.get() < 0) {
      failures += " " + error_text(errno) + ";";
      continue;
    }
    // Lets a new job reuse the port while connections of an earlier one linger in TIME_WAIT.
    int const enabled = 1;
    ::setsockopt(fd.get(), SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled));
    int bound = 0;
    if (family == AF_INET6) {
      int const v6_only = 0;
      ::setsockopt(fd.get(), IPPROTO_IPV6, IPV6_V6ONLY, &v6_only, sizeof(v6_only));
      sockaddr_in6 address{};
      address.sin6_family = AF_INET6;
      address.sin6_addr   = in6addr_any;
      address.sin6_port   = htons(port);
      bound = ::bind(fd.get(), reinterpret_cast<sockaddr const*>(&address), sizeof(address));
    } else {
      sockaddr_in address{};
      address.sin_family      = AF_INET;
      address.sin_addr.s_addr = htonl(INADDR_ANY);
      address.sin_port        = htons(port);
      bound = ::bind(fd.get(), reinterpret_cast<sockaddr const*>(&address), sizeof(address));
    }
    if (bound != 0) {
      int const error = errno;
      if (error == EADDRINUSE) {
        throw ClusterError{"rank 0 cannot listen on port " + std::to_string(port) +
                           " because another process uses it, perhaps another job. Choose "
                           "another MASTER_PORT"};
      }
      failures += " " + error_text(error) + ";";
      continue;
    }
    if (::listen(fd.get(), SOMAXCONN) != 0) {
      failures += " " + error_text(errno) + ";";
      continue;
    }
    return fd;
  }
  throw ClusterError{"rank 0 cannot listen on port " + std::to_string(port) + ":" + failures};
}

/// Whether a connection to a local port without a listener has connected to itself, which TCP
/// allows when the chosen source port equals the destination port.
bool connected_to_itself(int fd)
{
  sockaddr_storage local{};
  sockaddr_storage peer{};
  socklen_t local_bytes = sizeof(local);
  socklen_t peer_bytes  = sizeof(peer);
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&local), &local_bytes) != 0 ||
      ::getpeername(fd, reinterpret_cast<sockaddr*>(&peer), &peer_bytes) != 0) {
    return false;
  }
  return local_bytes == peer_bytes && std::memcmp(&local, &peer, local_bytes) == 0;
}

/// Tries each address of `address` once, for at most `connect_attempt_timeout` each, and returns a
/// connected socket, or nothing with the last error in `last_error`.
std::optional<FileDescriptor> try_connect(std::string const& address,
                                          std::uint16_t port,
                                          Deadline deadline,
                                          std::string& last_error)
{
  addrinfo hints{};
  hints.ai_family           = AF_UNSPEC;
  hints.ai_socktype         = SOCK_STREAM;
  addrinfo* addresses       = nullptr;
  std::string const service = std::to_string(port);
  int const resolved        = ::getaddrinfo(address.c_str(), service.c_str(), &hints, &addresses);
  if (resolved != 0) {
    last_error = "cannot resolve " + address + ": " + ::gai_strerror(resolved);
    // A name that does not exist will not appear by waiting, but a resolver that is not ready yet
    // might.
    if (resolved != EAI_AGAIN) { throw ClusterError{last_error}; }
    return std::nullopt;
  }
  std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)> const owner{addresses, &::freeaddrinfo};
  for (addrinfo const* candidate = addresses; candidate != nullptr;
       candidate                 = candidate->ai_next) {
    FileDescriptor fd{
      ::socket(candidate->ai_family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0)};
    if (fd.get() < 0) {
      last_error = error_text(errno);
      continue;
    }
    if (::connect(fd.get(), candidate->ai_addr, candidate->ai_addrlen) != 0) {
      if (errno != EINPROGRESS) {
        last_error = error_text(errno);
        continue;
      }
      Deadline const attempt_deadline =
        std::min(deadline, Deadline{Clock::now() + connect_attempt_timeout});
      if (wait_for(fd.get(), POLLOUT, attempt_deadline) == 0) {
        last_error = "the connection attempt timed out";
        continue;
      }
    }
    int error             = 0;
    socklen_t error_bytes = sizeof(error);
    ::getsockopt(fd.get(), SOL_SOCKET, SO_ERROR, &error, &error_bytes);
    if (error != 0) {
      last_error = error_text(error);
      continue;
    }
    if (connected_to_itself(fd.get())) {
      last_error = error_text(ECONNREFUSED);
      continue;
    }
    configure_connection(fd.get());
    return fd;
  }
  return std::nullopt;
}

/// Parses the decimal value of an environment variable.
long parse_variable(char const* name, std::string const& text, long min_value, long max_value)
{
  long value                           = 0;
  char const* const end                = text.data() + text.size();
  auto const [parsed_end, parse_error] = std::from_chars(text.data(), end, value);
  if (parse_error != std::errc{} || parsed_end != end || value < min_value || value > max_value) {
    throw ClusterError{std::string{name} + "=" + text + " is not an integer from " +
                       std::to_string(min_value) + " to " + std::to_string(max_value)};
  }
  return value;
}

std::string read_variable(char const* name)
{
  char const* const value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    throw ClusterError{std::string{name} +
                       " is not set. Start every rank with scripts/launch_cluster.py, or set "
                       "RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR, MASTER_PORT, and "
                       "DBCOMPILER_JOB_TOKEN"};
  }
  return value;
}

/// The cluster of a single-node run. It has no connections, and its barriers return at once.
class SingleRankCluster final : public ClusterControlPlane {
 public:
  explicit SingleRankCluster(std::span<std::byte const> bootstrap_blob)
    : blobs_{ClusterPayload{bootstrap_blob.begin(), bootstrap_blob.end()}}
  {
  }

  [[nodiscard]] int rank() const override { return 0; }
  [[nodiscard]] int world_size() const override { return 1; }
  [[nodiscard]] int local_rank() const override { return 0; }
  [[nodiscard]] std::span<ClusterPayload const> bootstrap_blobs() const override { return blobs_; }

  void abort(std::string const& reason) noexcept override
  {
    try {
      std::lock_guard const lock{mutex_};
      if (!failure_) { failure_ = "rank 0 aborted: " + reason; }
    } catch (...) {
    }
  }

  [[nodiscard]] std::optional<std::string> failure() const override
  {
    std::lock_guard const lock{mutex_};
    return failure_;
  }

 private:
  std::vector<ClusterPayload> exchange(std::vector<ClusterPayload> outgoing) override
  {
    std::lock_guard const lock{mutex_};
    if (failure_) { throw ClusterError{*failure_}; }
    return outgoing;
  }

  std::vector<ClusterPayload> blobs_;
  mutable std::mutex mutex_;
  std::optional<std::string> failure_;
};

/**
 * What rank 0 and the other ranks share: the state that callers and the control thread exchange,
 * and the control thread's loop. The derived classes implement the two roles and run the
 * bootstrap in their constructors before they start the control thread.
 */
class ConnectedCluster : public ClusterControlPlane {
 public:
  ~ConnectedCluster() override = default;

  [[nodiscard]] int rank() const override { return environment_.rank; }
  [[nodiscard]] int world_size() const override { return environment_.world_size; }
  [[nodiscard]] int local_rank() const override { return environment_.local_rank; }
  [[nodiscard]] std::span<ClusterPayload const> bootstrap_blobs() const override { return blobs_; }

  void abort(std::string const& reason) noexcept override
  {
    try {
      std::string message = "rank " + std::to_string(rank()) + " aborted: " + reason;
      {
        std::lock_guard const lock{mutex_};
        if (failure_) { return; }
        failure_      = message;
        unsent_abort_ = std::move(message);
      }
      changed_.notify_all();
      wake();
    } catch (...) {
    }
  }

  [[nodiscard]] std::optional<std::string> failure() const override
  {
    std::lock_guard const lock{mutex_};
    return failure_;
  }

 protected:
  ConnectedCluster(ClusterEnvironment environment, ClusterControlPlaneOptions const& options)
    : environment_{std::move(environment)},
      options_{options},
      host_name_{local_host_name()},
      connections_(static_cast<std::size_t>(environment_.world_size)),
      wakeup_{::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)}
  {
    if (wakeup_.get() < 0) { throw ClusterError{"cannot create an eventfd: " + error_text(errno)}; }
  }

  /// Starts the control thread. Derived constructors call it once the bootstrap has finished.
  void start()
  {
    control_thread_ = std::thread{[this] { run(); }};
  }

  /// Has the control thread tell every peer that this rank leaves, write what it has queued, and
  /// exit. Derived destructors call it first, while their members still exist.
  void stop() noexcept
  {
    if (!control_thread_.joinable()) { return; }
    {
      std::lock_guard const lock{mutex_};
      stop_requested_ = true;
    }
    wake();
    control_thread_.join();
  }

  // The following run on the control thread.

  /// Handles this rank's entry into barrier `number`.
  virtual void on_barrier_request(std::uint64_t number, std::vector<ClusterPayload> outgoing) = 0;
  /// Tells the other ranks about an abort of this rank, which failure() already reports.
  virtual void on_local_abort(std::string const& message) = 0;
  virtual void on_frame(int peer, Frame frame)            = 0;
  /// Handles a connection that closed or failed. The connection is dropped afterwards.
  virtual void on_closed(int peer, std::string const& reason) = 0;
  /// Queues a leave frame on every connection.
  virtual void on_stop() = 0;

  /// Records the cluster's first failure and ends a waiting barrier. Returns false if the cluster
  /// had already failed.
  bool record_failure(std::string message)
  {
    {
      std::lock_guard const lock{mutex_};
      if (failure_) { return false; }
      failure_ = std::move(message);
    }
    changed_.notify_all();
    return true;
  }

  [[nodiscard]] bool has_failed() const
  {
    std::lock_guard const lock{mutex_};
    return failure_.has_value();
  }

  /// Hands the payloads addressed to this rank to the caller waiting in barrier `number`.
  void complete_barrier(std::uint64_t number, std::vector<ClusterPayload> incoming)
  {
    {
      std::lock_guard const lock{mutex_};
      if (!barrier_in_progress_ || number != barriers_entered_) { return; }
      barrier_result_ = std::move(incoming);
    }
    changed_.notify_all();
  }

  void send_to(int peer, std::vector<std::byte> frame)
  {
    if (auto& connection = connections_[static_cast<std::size_t>(peer)]) {
      connection->send(std::move(frame));
    }
  }

  ClusterEnvironment environment_;
  ClusterControlPlaneOptions options_;
  std::string host_name_;
  std::vector<ClusterPayload> blobs_;
  /// Connections indexed by peer rank: every other rank's on rank 0, and rank 0's on the others.
  /// Only the control thread touches them once it runs.
  std::vector<std::unique_ptr<Connection>> connections_;

 private:
  struct BarrierRequest {
    std::uint64_t number;
    std::vector<ClusterPayload> outgoing;
  };

  std::vector<ClusterPayload> exchange(std::vector<ClusterPayload> outgoing) override
  {
    // exchange() runs on the thread that called barrier(). It never touches a socket. It hands the
    // outgoing payloads to the control thread, wakes that thread, and then sleeps until the control
    // thread posts either the incoming payloads or a failure.

    // Post the barrier request to the control thread.
    std::unique_lock lock{mutex_};
    DBCOMPILER_EXPECTS(!barrier_in_progress_, "ClusterControlPlane: only one barrier at a time");
    if (failure_ || control_thread_ended_) {
      throw ClusterError{failure_.value_or("the control thread failed")};
    }
    std::uint64_t const number = ++barriers_entered_;
    barrier_in_progress_       = true;
    unsent_barrier_            = BarrierRequest{number, std::move(outgoing)};

    // Wake the control thread.
    lock.unlock();
    wake();
    lock.lock();

    // Wait for the control thread through `changed_` until it posts the barrier result or a
    // failure.
    auto const finished = [this] {
      return barrier_result_.has_value() || failure_.has_value() || control_thread_ended_;
    };
    bool timed_out = false;
    if (options_.barrier_timeout) {
      timed_out = !changed_.wait_for(lock, *options_.barrier_timeout, finished);
    } else {
      changed_.wait(lock, finished);
    }
    barrier_in_progress_ = false;
    unsent_barrier_.reset();
    if (barrier_result_) {
      std::vector<ClusterPayload> incoming = std::move(*barrier_result_);
      barrier_result_.reset();
      return incoming;
    }
    if (timed_out) {
      lock.unlock();
      abort("barrier " + std::to_string(number) + " timed out after " +
            milliseconds_text(*options_.barrier_timeout));
      lock.lock();
    }
    throw ClusterError{failure_.value_or("the control thread failed")};
  }

  void wake() noexcept
  {
    std::uint64_t const one = 1;
    ssize_t const written   = ::write(wakeup_.get(), &one, sizeof(one));
    (void)written;
  }

  void run() noexcept
  {
    try {
      // The bootstrap may have read frames that followed the welcome, such as an early abort.
      for (std::size_t peer = 0; peer < connections_.size(); ++peer) {
        if (connections_[peer] != nullptr) { process_frames(static_cast<int>(peer)); }
      }
      while (true) {
        std::optional<BarrierRequest> barrier;
        std::optional<std::string> abort_message;
        bool stopping = false;
        {
          std::lock_guard const lock{mutex_};
          barrier       = std::exchange(unsent_barrier_, std::nullopt);
          abort_message = std::exchange(unsent_abort_, std::nullopt);
          stopping      = stop_requested_;
        }
        if (abort_message) { on_local_abort(*abort_message); }
        if (barrier) { on_barrier_request(barrier->number, std::move(barrier->outgoing)); }
        if (stopping) {
          on_stop();
          flush_before_departure();
          return;
        }
        poll_once();
      }
    } catch (...) {
      abandon(std::current_exception());
    }
  }

  /// Ends the control thread after an unexpected error, such as a failed allocation. Nothing reads
  /// or writes this rank's connections afterwards, so the other ranks must learn of the failure
  /// now: they are sent the reason if possible, and every connection is closed in any case, which
  /// they treat as an abort.
  void abandon(std::exception_ptr error) noexcept
  {
    try {
      std::string message = "the control thread of rank " + std::to_string(rank()) + " failed";
      try {
        std::rethrow_exception(error);
      } catch (std::exception const& exception) {
        message += std::string{": "} + exception.what();
      } catch (...) {
      }
      record_failure(message);
      on_local_abort(message);
      flush_before_departure();
    } catch (...) {
    }
    for (std::unique_ptr<Connection>& connection : connections_) {
      connection.reset();
    }
    {
      std::lock_guard const lock{mutex_};
      control_thread_ended_ = true;
    }
    changed_.notify_all();
  }

  /// Waits for the wakeup or for socket activity, and handles what arrived.
  void poll_once()
  {
    std::vector<pollfd> entries{{wakeup_.get(), POLLIN, 0}};
    std::vector<int> peers;
    for (std::size_t peer = 0; peer < connections_.size(); ++peer) {
      if (Connection const* connection = connections_[peer].get()) {
        short const events = POLLIN | (connection->has_outgoing() ? POLLOUT : 0);
        entries.push_back({connection->fd(), events, 0});
        peers.push_back(static_cast<int>(peer));
      }
    }
    if (::poll(entries.data(), entries.size(), -1) < 0) {
      if (errno == EINTR) { return; }
      throw ClusterError{"poll failed: " + error_text(errno)};
    }
    if (entries[0].revents != 0) {
      std::uint64_t wakeups = 0;
      ssize_t const drained = ::read(wakeup_.get(), &wakeups, sizeof(wakeups));
      (void)drained;
    }
    for (std::size_t entry_idx = 1; entry_idx < entries.size(); ++entry_idx) {
      int const peer      = peers[entry_idx - 1];
      short const revents = entries[entry_idx].revents;
      auto& connection    = connections_[static_cast<std::size_t>(peer)];
      if (connection == nullptr || revents == 0) { continue; }
      bool const write_failed =
        (revents & POLLOUT) != 0 && connection->flush() == Connection::State::closed;
      // A peer that cannot be written to may still have sent something worth reading, such as
      // the abort that explains why it is gone.
      if (!write_failed && (revents & (POLLIN | POLLHUP | POLLERR)) == 0) { continue; }
      bool const read_failed = connection->receive() == Connection::State::closed;
      if (process_frames(peer) && (write_failed || read_failed)) {
        close_connection(peer, connection->close_reason());
      }
    }
  }

  /// Handles every complete frame that a connection has received. Returns false if a malformed
  /// frame made it drop the connection.
  bool process_frames(int peer)
  {
    Connection& connection = *connections_[static_cast<std::size_t>(peer)];
    try {
      while (std::optional<Frame> frame = connection.take_frame()) {
        on_frame(peer, std::move(*frame));
      }
    } catch (ClusterError const& error) {
      close_connection(peer, std::string{"it sent a malformed control message: "} + error.what());
      return false;
    }
    return true;
  }

  void close_connection(int peer, std::string const& reason)
  {
    on_closed(peer, reason);
    connections_[static_cast<std::size_t>(peer)].reset();
  }

  /// Writes the frames still queued, such as a final release and the leave frames, then closes
  /// the sending side so that every peer reads them before the end of the stream.
  void flush_before_departure()
  {
    Deadline const deadline = Clock::now() + departure_flush_timeout;
    while (true) {
      std::vector<pollfd> entries;
      std::vector<std::size_t> peers;
      for (std::size_t peer = 0; peer < connections_.size(); ++peer) {
        if (connections_[peer] != nullptr && connections_[peer]->has_outgoing()) {
          entries.push_back({connections_[peer]->fd(), POLLOUT, 0});
          peers.push_back(peer);
        }
      }
      if (entries.empty()) { break; }
      int const ready = ::poll(entries.data(), entries.size(), poll_timeout(deadline));
      if (ready == 0 || (ready < 0 && errno != EINTR)) { break; }
      for (std::size_t entry_idx = 0; entry_idx < entries.size(); ++entry_idx) {
        auto& connection = connections_[peers[entry_idx]];
        if (entries[entry_idx].revents != 0 && connection->flush() == Connection::State::closed) {
          connection.reset();
        }
      }
    }
    for (auto const& connection : connections_) {
      if (connection != nullptr) { ::shutdown(connection->fd(), SHUT_WR); }
    }
  }

  FileDescriptor wakeup_;
  std::thread control_thread_;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  // Guarded by mutex_.
  std::optional<std::string> failure_;
  std::optional<std::string> unsent_abort_;
  std::optional<BarrierRequest> unsent_barrier_;
  std::optional<std::vector<ClusterPayload>> barrier_result_;
  std::uint64_t barriers_entered_ = 0;
  bool barrier_in_progress_       = false;
  bool stop_requested_            = false;
  /// Set when the control thread gave up after an unexpected error.
  bool control_thread_ended_ = false;
};

/// Rank 0, which gathers the hellos, matches barriers, routes payloads, and forwards aborts.
class CoordinatorCluster final : public ConnectedCluster {
 public:
  CoordinatorCluster(ClusterEnvironment environment,
                     std::span<std::byte const> bootstrap_blob,
                     ClusterControlPlaneOptions const& options)
    : ConnectedCluster{std::move(environment), options},
      host_names_(static_cast<std::size_t>(world_size())),
      departed_(static_cast<std::size_t>(world_size()), false)
  {
    gather(bootstrap_blob);
    start_round(1);
    start();
  }

  ~CoordinatorCluster() override { stop(); }

 private:
  /// Payloads of the barrier that some ranks have entered and others have not.
  struct Round {
    std::uint64_t number = 0;
    std::vector<bool> arrived;
    int arrived_count = 0;
    /// Indexed by destination, then by source.
    std::vector<std::vector<ClusterPayload>> payloads;
  };

  [[nodiscard]] std::string describe(int peer) const
  {
    return "rank " + std::to_string(peer) + " on host " +
           host_names_[static_cast<std::size_t>(peer)];
  }

  void gather(std::span<std::byte const> bootstrap_blob)
  {
    std::size_t const rank_count = static_cast<std::size_t>(world_size());
    blobs_.resize(rank_count);
    blobs_[0]               = ClusterPayload{bootstrap_blob.begin(), bootstrap_blob.end()};
    host_names_[0]          = host_name_;
    Deadline const deadline = Clock::now() + options_.bootstrap_timeout;
    // Opens a nonblocking listening socket on the master port on every network interface.
    FileDescriptor const listener = listen_on(environment_.master_port);
    // unidentified holds connections that have been accepted but haven't sent their hello yet. A
    // TCP connection doesn't say which rank it belongs to, and ranks can connect in any order. A
    // connection only gets its rank's slot once its hello has been read.
    std::vector<std::unique_ptr<Connection>> unidentified;
    int joined_count = 1;
    while (joined_count < world_size()) {
      if (Clock::now() >= deadline) { throw_missing_ranks(); }
      // Polls the listener plus every unidentified connection.
      // - The listener is the socket bound to the master port. It never carries data. It becomes
      // readable when a new process has connected and the code calls accept_all, which turns each
      // waiting connection into its own socket and adds it to unidentified.
      // - An unidentified connection is a socket to a process that has connected but whose hello
      // hasn't fully arrived yet. It becomes readable when more of its bytes arrive.
      std::vector<pollfd> entries{{listener.get(), POLLIN, 0}};
      for (auto const& connection : unidentified) {
        entries.push_back({connection->fd(), POLLIN, 0});
      }
      if (::poll(entries.data(), entries.size(), poll_timeout(deadline)) < 0 && errno != EINTR) {
        throw ClusterError{"poll failed: " + error_text(errno)};
      }
      if (entries[0].revents != 0) { accept_all(listener.get(), unidentified); }
      for (std::size_t entry_idx = 1; entry_idx < entries.size(); ++entry_idx) {
        if (entries[entry_idx].revents == 0) { continue; }
        std::unique_ptr<Connection>& connection = unidentified[entry_idx - 1];
        Connection::State const state           = connection->receive();
        std::optional<Frame> hello;
        try {
          hello = connection->take_frame();
        } catch (ClusterError const& error) {
          reject(*connection, error.what());
          connection.reset();
          continue;
        }
        if (hello) {
          // If the hello is accepted, rank 0 stores the connection, blob, and host name at index
          // peer_rank.
          if (admit(connection, std::move(*hello))) { ++joined_count; }
          connection.reset();
        } else if (state == Connection::State::closed) {
          connection.reset();
        }
      }
      std::erase(unidentified, nullptr);
    }

    // Once every rank has joined, rank 0 encodes one welcome frame: the rank count, then each blob
    // in rank order, its own included. It sends those same bytes to rank 1, rank 2, and so on, one
    // at a time.
    FrameWriter welcome{FrameKind::welcome};
    welcome.put_u32(static_cast<std::uint32_t>(rank_count));
    for (ClusterPayload const& blob : blobs_) {
      welcome.put_bytes(blob);
    }
    std::vector<std::byte> const welcome_frame = std::move(welcome).finish();
    for (int peer = 1; peer < world_size(); ++peer) {
      Connection& connection = *connections_[static_cast<std::size_t>(peer)];
      connection.send(welcome_frame);
      while (connection.has_outgoing()) {
        if (connection.flush() == Connection::State::closed) {
          throw ClusterError{describe(peer) + " closed its connection during the bootstrap: " +
                             connection.close_reason()};
        }
        if (connection.has_outgoing() && wait_for(connection.fd(), POLLOUT, deadline) == 0) {
          throw ClusterError{"rank 0 could not send the bootstrap reply to " + describe(peer) +
                             " within " + milliseconds_text(options_.bootstrap_timeout)};
        }
      }
    }
  }

  static void accept_all(int listener, std::vector<std::unique_ptr<Connection>>& unidentified)
  {
    while (true) {
      int const fd = ::accept4(listener, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
      if (fd < 0) {
        int const error = errno;
        if (error == EINTR || error == ECONNABORTED) { continue; }
        if (error == EAGAIN || error == EWOULDBLOCK) { return; }
        throw ClusterError{"rank 0 cannot accept a connection: " + error_text(error)};
      }
      configure_connection(fd);
      unidentified.push_back(
        std::make_unique<Connection>(FileDescriptor{fd}, max_hello_body_bytes));
    }
  }

  /// Sends a reject frame and gives up on the connection. Nothing waits for the frame to leave,
  /// because a reject is small enough for the socket buffer.
  static void reject(Connection& connection, std::string const& reason)
  {
    FrameWriter frame{FrameKind::reject};
    frame.put_string(reason);
    connection.send(std::move(frame).finish());
    connection.flush();
  }

  /// Rejects the offending connection and every rank that has joined, then throws.
  [[noreturn]] void abandon_bootstrap(Connection& offender, std::string const& reason)
  {
    reject(offender, reason);
    for (auto const& connection : connections_) {
      if (connection != nullptr) { reject(*connection, reason); }
    }
    throw ClusterError{reason};
  }

  [[noreturn]] void throw_missing_ranks() const
  {
    std::string missing;
    int missing_count = 0;
    for (int peer = 1; peer < world_size(); ++peer) {
      if (connections_[static_cast<std::size_t>(peer)] == nullptr) {
        missing += (missing.empty() ? "" : ", ") + std::to_string(peer);
        ++missing_count;
      }
    }
    throw ClusterError{"rank 0 waited " + milliseconds_text(options_.bootstrap_timeout) +
                       " on port " + std::to_string(environment_.master_port) + ", but " +
                       (missing_count == 1 ? "rank " : "ranks ") + missing + " did not join"};
  }

  /// Validates a hello. Returns true and keeps the connection if the rank joined, or rejects it
  /// and returns false if it belongs to another job or is not a hello. Throws if the hello comes
  /// from this job but disagrees with it.
  bool admit(std::unique_ptr<Connection>& connection, Frame hello)
  {
    if (hello.kind != FrameKind::hello) {
      reject(*connection, "the first control message must be a hello");
      return false;
    }
    std::uint32_t peer_rank       = 0;
    std::uint32_t peer_world_size = 0;
    std::string token;
    std::string host;
    ClusterPayload blob;
    try {
      FrameReader reader{hello.body};
      peer_rank       = reader.take_u32();
      peer_world_size = reader.take_u32();
      token           = reader.take_string();
      host            = reader.take_string();
      blob            = reader.take_bytes();
      reader.expect_end();
    } catch (ClusterError const& error) {
      reject(*connection, std::string{"malformed hello: "} + error.what());
      return false;
    }
    if (token != environment_.job_token) {
      reject(*connection,
             "the job token does not match, so rank 0 on port " +
               std::to_string(environment_.master_port) + " belongs to another job");
      return false;
    }
    if (peer_world_size != static_cast<std::uint32_t>(world_size())) {
      abandon_bootstrap(*connection,
                        "rank " + std::to_string(peer_rank) + " on host " + host +
                          " was started with world size " + std::to_string(peer_world_size) +
                          ", but rank 0 with world size " + std::to_string(world_size()));
    }
    if (peer_rank == 0 || peer_rank >= static_cast<std::uint32_t>(world_size())) {
      abandon_bootstrap(*connection,
                        "a process on host " + host + " claims rank " + std::to_string(peer_rank) +
                          ", which is not between 1 and " + std::to_string(world_size() - 1));
    }
    if (connections_[peer_rank] != nullptr) {
      abandon_bootstrap(*connection,
                        "rank " + std::to_string(peer_rank) + " joined twice, from hosts " +
                          host_names_[peer_rank] + " and " + host);
    }
    connection->set_max_body_bytes(max_frame_body_bytes);
    connections_[peer_rank] = std::move(connection);
    blobs_[peer_rank]       = std::move(blob);
    host_names_[peer_rank]  = std::move(host);
    return true;
  }

  void start_round(std::uint64_t number)
  {
    std::size_t const rank_count = static_cast<std::size_t>(world_size());
    round_.number                = number;
    round_.arrived.assign(rank_count, false);
    round_.arrived_count = 0;
    round_.payloads.assign(rank_count, std::vector<ClusterPayload>(rank_count));
  }

  /// Fails the cluster and tells every connected rank, unless it had already failed.
  void fail_cluster(std::string const& message)
  {
    if (record_failure(message)) { broadcast_abort(message); }
  }

  void broadcast_abort(std::string const& message)
  {
    FrameWriter frame{FrameKind::abort};
    frame.put_string(message);
    std::vector<std::byte> const encoded = std::move(frame).finish();
    for (int peer = 1; peer < world_size(); ++peer) {
      send_to(peer, encoded);
    }
  }

  // arrive() is how rank 0 records that one rank has entered the current barrier. It stores that
  // rank's outgoing payloads in the round's routing table. When the last rank arrives, it calls
  // release(), which delivers everything.
  void arrive(int source, std::uint64_t number, std::vector<ClusterPayload> payloads_by_destination)
  {
    if (has_failed()) { return; }
    if (number != round_.number || round_.arrived[static_cast<std::size_t>(source)]) {
      fail_cluster(describe(source) + " entered barrier " + std::to_string(number) +
                   " while the cluster was at barrier " + std::to_string(round_.number));
      return;
    }
    for (int peer = 0; peer < world_size(); ++peer) {
      if (departed_[static_cast<std::size_t>(peer)]) {
        fail_cluster(describe(peer) + " left the cluster before barrier " + std::to_string(number));
        return;
      }
    }
    round_.arrived[static_cast<std::size_t>(source)] = true;
    ++round_.arrived_count;
    for (std::size_t destination = 0; destination < payloads_by_destination.size(); ++destination) {
      round_.payloads[destination][static_cast<std::size_t>(source)] =
        std::move(payloads_by_destination[destination]);
    }
    if (round_.arrived_count == world_size()) { release(); }
  }

  void release()
  {
    for (int destination = 1; destination < world_size(); ++destination) {
      std::vector<ClusterPayload>& payloads =
        round_.payloads[static_cast<std::size_t>(destination)];
      FrameWriter frame{FrameKind::release};
      frame.put_u64(round_.number);
      frame.put_u32(static_cast<std::uint32_t>(
        std::count_if(payloads.begin(), payloads.end(), [](ClusterPayload const& payload) {
          return !payload.empty();
        })));
      for (std::size_t source = 0; source < payloads.size(); ++source) {
        if (payloads[source].empty()) { continue; }
        frame.put_u32(static_cast<std::uint32_t>(source));
        frame.put_bytes(payloads[source]);
      }
      send_to(destination, std::move(frame).finish());
    }
    std::uint64_t const number               = round_.number;
    std::vector<ClusterPayload> own_payloads = std::move(round_.payloads[0]);
    start_round(number + 1);
    complete_barrier(number, std::move(own_payloads));
  }

  void on_barrier_request(std::uint64_t number, std::vector<ClusterPayload> outgoing) override
  { arrive(0, number, std::move(outgoing)); }

  void on_local_abort(std::string const& message) override { broadcast_abort(message); }

  void on_frame(int peer, Frame frame) override
  {
    switch (frame.kind) {
      case FrameKind::barrier: {
        FrameReader reader{frame.body};
        std::uint64_t const number = reader.take_u64();
        std::uint32_t const count  = reader.take_u32();
        std::vector<ClusterPayload> payloads(static_cast<std::size_t>(world_size()));
        for (std::uint32_t segment_idx = 0; segment_idx < count; ++segment_idx) {
          std::uint32_t const destination = reader.take_u32();
          if (destination >= payloads.size() || destination == static_cast<std::uint32_t>(peer)) {
            throw ClusterError{"a barrier names destination rank " + std::to_string(destination)};
          }
          payloads[destination] = reader.take_bytes();
        }
        reader.expect_end();
        arrive(peer, number, std::move(payloads));
        return;
      }
      case FrameKind::abort: {
        FrameReader reader{frame.body};
        std::string message = reader.take_string();
        reader.expect_end();
        fail_cluster(message);
        return;
      }
      case FrameKind::leave:
        departed_[static_cast<std::size_t>(peer)] = true;
        if (round_.arrived_count > 0) {
          fail_cluster(describe(peer) + " left the cluster before barrier " +
                       std::to_string(round_.number));
        }
        return;
      default:
        throw ClusterError{"unexpected control message kind " +
                           std::to_string(static_cast<int>(frame.kind))};
    }
  }

  void on_closed(int peer, std::string const& reason) override
  {
    if (departed_[static_cast<std::size_t>(peer)]) { return; }
    departed_[static_cast<std::size_t>(peer)] = true;
    fail_cluster(describe(peer) + " lost its control connection: " + reason);
  }

  void on_stop() override
  {
    std::vector<std::byte> const leave = FrameWriter{FrameKind::leave}.finish();
    for (int peer = 1; peer < world_size(); ++peer) {
      send_to(peer, leave);
    }
  }

  std::vector<std::string> host_names_;
  /// Ranks that left on purpose or lost their connection.
  std::vector<bool> departed_;
  Round round_;
};

/// A rank other than 0, which forwards its barriers and aborts to rank 0.
class MemberCluster final : public ConnectedCluster {
 public:
  MemberCluster(ClusterEnvironment environment,
                std::span<std::byte const> bootstrap_blob,
                ClusterControlPlaneOptions const& options)
    : ConnectedCluster{std::move(environment), options}
  {
    join(bootstrap_blob);
    start();
  }

  ~MemberCluster() override { stop(); }

 private:
  [[nodiscard]] std::string coordinator() const
  {
    return "rank 0 at " + environment_.master_address + ":" +
           std::to_string(environment_.master_port);
  }

  void join(std::span<std::byte const> bootstrap_blob)
  {
    Deadline const deadline = Clock::now() + options_.bootstrap_timeout;
    auto connection =
      std::make_unique<Connection>(connect_to_coordinator(deadline), max_frame_body_bytes);

    // Send the hello, which holds the rank, the world size, the job token, the host name, and the
    // bootstrap blob.
    FrameWriter hello{FrameKind::hello};
    hello.put_u32(static_cast<std::uint32_t>(rank()));
    hello.put_u32(static_cast<std::uint32_t>(world_size()));
    hello.put_string(environment_.job_token);
    hello.put_string(host_name_);
    hello.put_bytes(bootstrap_blob);
    connection->send(std::move(hello).finish());

    // Wait for one reply from rank 0. Rank 0 replies only after every rank has joined.
    std::optional<Frame> reply;
    try {
      while (!reply) {
        short const events = POLLIN | (connection->has_outgoing() ? POLLOUT : 0);
        short const ready  = wait_for(connection->fd(), events, deadline);
        if (ready == 0) {
          throw ClusterError{"no bootstrap reply within " +
                             milliseconds_text(options_.bootstrap_timeout) +
                             ", so some other rank probably did not join"};
        }
        if ((ready & POLLOUT) != 0 && connection->flush() == Connection::State::closed) {
          throw ClusterError{connection->close_reason()};
        }
        if ((ready & (POLLIN | POLLHUP | POLLERR)) != 0) {
          Connection::State const state = connection->receive();
          reply                         = connection->take_frame();
          if (!reply && state == Connection::State::closed) {
            throw ClusterError{"the connection closed during the bootstrap: " +
                               connection->close_reason()};
          }
        }
      }
    } catch (ClusterError const& error) {
      throw ClusterError{"rank " + std::to_string(rank()) + " could not join " + coordinator() +
                         ": " + error.what()};
    }

    // Interpret the reply, and then appends each blob, in rank order, into blobs_.
    FrameReader reader{reply->body};
    if (reply->kind == FrameKind::reject) {
      throw ClusterError{coordinator() + " rejected rank " + std::to_string(rank()) + ": " +
                         reader.take_string()};
    }
    if (reply->kind != FrameKind::welcome) {
      throw ClusterError{coordinator() + " answered the hello with an unexpected message"};
    }
    std::uint32_t const count = reader.take_u32();
    if (count != static_cast<std::uint32_t>(world_size())) {
      throw ClusterError{coordinator() + " reports " + std::to_string(count) + " ranks, not " +
                         std::to_string(world_size())};
    }
    for (std::uint32_t blob_idx = 0; blob_idx < count; ++blob_idx) {
      blobs_.push_back(reader.take_bytes());
    }
    reader.expect_end();
    connections_[0] = std::move(connection);
  }

  /// Connects to rank 0, retrying until it listens or the deadline passes.
  FileDescriptor connect_to_coordinator(Deadline deadline) const
  {
    std::string last_error = "no attempt was made";
    std::chrono::milliseconds retry_delay{50};
    while (true) {
      std::optional<FileDescriptor> fd;
      try {
        fd =
          try_connect(environment_.master_address, environment_.master_port, deadline, last_error);
      } catch (ClusterError const& error) {
        throw ClusterError{"rank " + std::to_string(rank()) + " could not reach " + coordinator() +
                           ": " + error.what()};
      }
      if (fd) { return std::move(*fd); }
      if (Clock::now() >= deadline) {
        throw ClusterError{"rank " + std::to_string(rank()) + " could not connect to " +
                           coordinator() + " within " +
                           milliseconds_text(options_.bootstrap_timeout) + ": " + last_error};
      }
      std::this_thread::sleep_for(std::min(retry_delay, time_until(deadline)));
      retry_delay = std::min(retry_delay * 2, std::chrono::milliseconds{1000});
    }
  }

  /// Fails the cluster from this rank's side and tells rank 0 if it can still be reached.
  void fail(std::string const& message)
  {
    if (!record_failure(message)) { return; }
    FrameWriter frame{FrameKind::abort};
    frame.put_string(message);
    send_to(0, std::move(frame).finish());
  }

  void on_barrier_request(std::uint64_t number, std::vector<ClusterPayload> outgoing) override
  {
    if (has_failed()) { return; }
    if (coordinator_left_) {
      record_failure(coordinator() + " left the cluster before barrier " + std::to_string(number));
      return;
    }
    if (connections_[0] == nullptr) {
      record_failure(disconnection_);
      return;
    }
    pending_barrier_ = number;
    own_payload_     = std::move(outgoing[static_cast<std::size_t>(rank())]);

    // The body of the frame has this layout:
    // u64 barrier number
    // u32 segment count
    // repeated: u32 destination rank, u64 length, payload bytes
    FrameWriter frame{FrameKind::barrier};
    frame.put_u64(number);
    std::uint32_t segment_count = 0;
    for (int destination = 0; destination < world_size(); ++destination) {
      if (destination != rank() && !outgoing[static_cast<std::size_t>(destination)].empty()) {
        ++segment_count;
      }
    }
    frame.put_u32(segment_count);
    for (int destination = 0; destination < world_size(); ++destination) {
      ClusterPayload const& payload = outgoing[static_cast<std::size_t>(destination)];
      if (destination == rank() || payload.empty()) { continue; }
      frame.put_u32(static_cast<std::uint32_t>(destination));
      frame.put_bytes(payload);
    }

    // Send the frame to rank 0.
    send_to(0, std::move(frame).finish());
  }

  void on_local_abort(std::string const& message) override
  {
    FrameWriter frame{FrameKind::abort};
    frame.put_string(message);
    send_to(0, std::move(frame).finish());
  }

  void on_frame(int, Frame frame) override
  {
    switch (frame.kind) {
      case FrameKind::release: {
        FrameReader reader{frame.body};
        std::uint64_t const number = reader.take_u64();
        if (pending_barrier_ != number) {
          fail("rank " + std::to_string(rank()) + " received the release of barrier " +
               std::to_string(number) + " while it was not waiting for it");
          return;
        }
        std::vector<ClusterPayload> incoming(static_cast<std::size_t>(world_size()));
        std::uint32_t const count = reader.take_u32();
        for (std::uint32_t segment_idx = 0; segment_idx < count; ++segment_idx) {
          std::uint32_t const source = reader.take_u32();
          if (source >= incoming.size() || source == static_cast<std::uint32_t>(rank())) {
            throw ClusterError{"a release names source rank " + std::to_string(source)};
          }
          incoming[source] = reader.take_bytes();
        }
        reader.expect_end();
        incoming[static_cast<std::size_t>(rank())] = std::move(own_payload_);
        pending_barrier_.reset();
        complete_barrier(number, std::move(incoming));
        return;
      }
      case FrameKind::abort: {
        FrameReader reader{frame.body};
        std::string message = reader.take_string();
        reader.expect_end();
        record_failure(std::move(message));
        return;
      }
      case FrameKind::leave:
        coordinator_left_ = true;
        if (pending_barrier_) {
          record_failure(coordinator() + " left the cluster before barrier " +
                         std::to_string(*pending_barrier_));
        }
        return;
      default:
        throw ClusterError{"unexpected control message kind " +
                           std::to_string(static_cast<int>(frame.kind))};
    }
  }

  void on_closed(int, std::string const& reason) override
  {
    if (coordinator_left_) { return; }
    disconnection_ = "rank " + std::to_string(rank()) + " lost its control connection to " +
                     coordinator() + ": " + reason;
    record_failure(disconnection_);
  }

  void on_stop() override { send_to(0, FrameWriter{FrameKind::leave}.finish()); }

  std::optional<std::uint64_t> pending_barrier_;
  ClusterPayload own_payload_;
  bool coordinator_left_ = false;
  /// Why the connection to rank 0 failed, once it has.
  std::string disconnection_;
};

}  // namespace

ClusterEnvironment ClusterEnvironment::from_environment()
{
  ClusterEnvironment environment;
  environment.world_size =
    static_cast<int>(parse_variable("WORLD_SIZE", read_variable("WORLD_SIZE"), 1, 1 << 20));
  environment.rank =
    static_cast<int>(parse_variable("RANK", read_variable("RANK"), 0, environment.world_size - 1));
  environment.local_rank = static_cast<int>(
    parse_variable("LOCAL_RANK", read_variable("LOCAL_RANK"), 0, environment.world_size - 1));
  environment.master_address = read_variable("MASTER_ADDR");
  environment.master_port    = static_cast<std::uint16_t>(
    parse_variable("MASTER_PORT", read_variable("MASTER_PORT"), 1, 65535));
  environment.job_token = read_variable("DBCOMPILER_JOB_TOKEN");
  return environment;
}

std::vector<ClusterPayload> ClusterControlPlane::barrier(std::vector<ClusterPayload> outgoing)
{
  DBCOMPILER_EXPECTS(outgoing.size() == static_cast<std::size_t>(world_size()),
                     "ClusterControlPlane::barrier needs one payload per rank");
  return exchange(std::move(outgoing));
}

void ClusterControlPlane::barrier()
{ (void)barrier(std::vector<ClusterPayload>(static_cast<std::size_t>(world_size()))); }

std::unique_ptr<ClusterControlPlane> ClusterControlPlane::single_rank(
  std::span<std::byte const> bootstrap_blob)
{ return std::make_unique<SingleRankCluster>(bootstrap_blob); }

std::unique_ptr<ClusterControlPlane> ClusterControlPlane::connect(
  ClusterEnvironment const& environment,
  std::span<std::byte const> bootstrap_blob,
  ClusterControlPlaneOptions const& options)
{
  if (environment.world_size < 1 || environment.rank < 0 ||
      environment.rank >= environment.world_size || environment.local_rank < 0) {
    throw ClusterError{"rank " + std::to_string(environment.rank) + " with world size " +
                       std::to_string(environment.world_size) + " does not describe a cluster"};
  }
  if (environment.world_size == 1) { return single_rank(bootstrap_blob); }
  if (environment.master_address.empty() || environment.master_port == 0 ||
      environment.job_token.empty()) {
    throw ClusterError{"a cluster needs rank 0's address and port and a job token"};
  }
  if (environment.rank == 0) {
    return std::make_unique<CoordinatorCluster>(environment, bootstrap_blob, options);
  }
  return std::make_unique<MemberCluster>(environment, bootstrap_blob, options);
}

}  // namespace dbcompiler
