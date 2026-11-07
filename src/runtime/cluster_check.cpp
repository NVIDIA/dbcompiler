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

// cluster_check joins the cluster that scripts/launch_cluster.py describes, runs barriers that
// carry a payload between every pair of ranks, checks every payload, and reports how long the
// bootstrap and the barriers took. It uses no GPU, so it is the first program to run on a new set
// of hosts, for example to learn whether a firewall blocks the master port.

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/cluster_control_plane.hpp>

#include <unistd.h>

#include <charconv>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace dbcompiler;

constexpr char const* usage =
  "usage: cluster_check [--barriers N] [--payload-bytes B] [--abort-rank R] "
  "[--timeout-seconds S]\n"
  "\n"
  "Joins the cluster described by RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR, MASTER_PORT, and\n"
  "DBCOMPILER_JOB_TOKEN, as scripts/launch_cluster.py sets them, and runs N barriers (default "
  "100)\n"
  "in which every rank sends B bytes (default 4096) to every rank. Rank 0 reports the hosts and\n"
  "the timing. --abort-rank makes rank R abort halfway, after which every rank must exit with an\n"
  "error. --timeout-seconds bounds the bootstrap and each barrier (default 60).\n";

struct Arguments {
  std::uint64_t barrier_count = 100;
  std::size_t payload_bytes   = 4096;
  std::optional<int> abort_rank;
  std::chrono::seconds timeout{60};
};

template <typename Value>
bool parse(std::string_view text, Value& value)
{
  auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc{} && end == text.data() + text.size();
}

std::optional<Arguments> parse_arguments(int argc, char** argv)
{
  Arguments arguments;
  for (int argument_idx = 1; argument_idx < argc; ++argument_idx) {
    std::string_view const flag{argv[argument_idx]};
    if (argument_idx + 1 >= argc) { return std::nullopt; }
    std::string_view const value{argv[++argument_idx]};
    bool parsed = false;
    if (flag == "--barriers") {
      parsed = parse(value, arguments.barrier_count);
    } else if (flag == "--payload-bytes") {
      parsed = parse(value, arguments.payload_bytes);
    } else if (flag == "--abort-rank") {
      int rank             = 0;
      parsed               = parse(value, rank);
      arguments.abort_rank = rank;
    } else if (flag == "--timeout-seconds") {
      std::int64_t seconds = 0;
      parsed               = parse(value, seconds) && seconds > 0;
      arguments.timeout    = std::chrono::seconds{seconds};
    }
    if (!parsed) { return std::nullopt; }
  }
  return arguments;
}

/// The payload that `source` sends to `destination` in barrier `barrier_number`, with a pattern
/// that differs for every barrier and pair of ranks.
ClusterPayload payload_for(std::uint64_t barrier_number,
                           int source,
                           int destination,
                           std::size_t bytes)
{
  ClusterPayload payload(bytes);
  std::uint64_t const seed = barrier_number * 1000003 + static_cast<std::uint64_t>(source) * 1009 +
                             static_cast<std::uint64_t>(destination);
  for (std::size_t byte_idx = 0; byte_idx < bytes; ++byte_idx) {
    payload[byte_idx] = static_cast<std::byte>((seed * 131 + byte_idx * 7) & 0xFF);
  }
  return payload;
}

std::string host_name()
{
  char name[256] = {};
  if (gethostname(name, sizeof(name) - 1) != 0) { return "unknown host"; }
  return name;
}

int run(Arguments const& arguments)
{
  ClusterEnvironment const environment = ClusterEnvironment::from_environment();
  ClusterControlPlaneOptions options;
  options.bootstrap_timeout = arguments.timeout;
  options.barrier_timeout   = arguments.timeout;
  std::string const blob_text =
    host_name() + " (local rank " + std::to_string(environment.local_rank) + ")";
  std::span<std::byte const> const blob =
    std::as_bytes(std::span{blob_text.data(), blob_text.size()});

  auto const bootstrap_start = std::chrono::steady_clock::now();
  std::unique_ptr<ClusterControlPlane> const cluster =
    ClusterControlPlane::connect(environment, blob, options);
  auto const bootstrap_end = std::chrono::steady_clock::now();
  int const rank           = cluster->rank();
  int const world_size     = cluster->world_size();
  if (rank == 0) {
    std::cout << "cluster_check: " << world_size << " ranks joined in "
              << std::chrono::duration_cast<std::chrono::milliseconds>(bootstrap_end -
                                                                       bootstrap_start)
                   .count()
              << " ms" << std::endl;
    std::span<ClusterPayload const> const blobs = cluster->bootstrap_blobs();
    for (int peer = 0; peer < world_size; ++peer) {
      ClusterPayload const& peer_blob = blobs[static_cast<std::size_t>(peer)];
      std::cout << "  rank " << peer << ": "
                << std::string_view{reinterpret_cast<char const*>(peer_blob.data()),
                                    peer_blob.size()}
                << std::endl;
    }
  }

  auto const barriers_start = std::chrono::steady_clock::now();
  for (std::uint64_t barrier_number = 1; barrier_number <= arguments.barrier_count;
       ++barrier_number) {
    if (arguments.abort_rank == rank && barrier_number == arguments.barrier_count / 2 + 1) {
      cluster->abort("requested by --abort-rank");
    }
    std::vector<ClusterPayload> outgoing;
    for (int destination = 0; destination < world_size; ++destination) {
      outgoing.push_back(payload_for(barrier_number, rank, destination, arguments.payload_bytes));
    }
    std::vector<ClusterPayload> const incoming = cluster->barrier(std::move(outgoing));
    for (int source = 0; source < world_size; ++source) {
      if (incoming[static_cast<std::size_t>(source)] !=
          payload_for(barrier_number, source, rank, arguments.payload_bytes)) {
        std::string const message =
          "rank " + std::to_string(rank) + " received a wrong payload from rank " +
          std::to_string(source) + " in barrier " + std::to_string(barrier_number);
        cluster->abort(message);
        throw ClusterError{message};
      }
    }
  }
  auto const barriers_end = std::chrono::steady_clock::now();
  double const barriers_ms =
    std::chrono::duration<double, std::milli>(barriers_end - barriers_start).count();
  if (rank == 0) {
    std::cout << "cluster_check: " << arguments.barrier_count << " barriers with "
              << arguments.payload_bytes << "-byte payloads between every pair of ranks took "
              << barriers_ms << " ms, "
              << (arguments.barrier_count > 0
                    ? 1000 * barriers_ms / static_cast<double>(arguments.barrier_count)
                    : 0.0)
              << " us per barrier" << std::endl;
  }
  std::cout << "cluster_check: rank " << rank << " passed" << std::endl;
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  std::optional<Arguments> const arguments = parse_arguments(argc, argv);
  if (!arguments) {
    std::cerr << usage;
    return 2;
  }
  try {
    return run(*arguments);
  } catch (std::exception const& error) {
    std::cerr << "cluster_check: " << error.what() << std::endl;
    return 1;
  }
}
