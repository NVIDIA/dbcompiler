/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "byte_codec.hpp"
#include "remote_memory.hpp"

#include <dbcompiler/error.hpp>
#include <dbcompiler/runtime/cluster_runtime.hpp>
#include <dbcompiler/runtime/fabric_memory_resource.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>

#include <algorithm>
#include <array>
#include <iostream>

#ifdef DBCOMPILER_ENABLE_NIXL
#include <dbcompiler/runtime/nixl_transport.hpp>
#endif

#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace dbcompiler {

namespace {

/// Version of every message the ranks exchange: this hello blob, the stage barriers, and the
/// chunk announcements those carry. Ranks compare it when they join, so a change to any of these
/// layouts bumps it, and ranks built from sources with different layouts fail before any run.
constexpr std::uint8_t cluster_protocol_version = 4;

#ifdef DBCOMPILER_ENABLE_NIXL

/// Lets the exchange hold a NIXL descriptor without depending on NIXL.
struct NIXLRemoteDescriptor final : RemoteBufferDescriptor {
  explicit NIXLRemoteDescriptor(NIXLBufferDescriptor descriptor) : nixl{std::move(descriptor)} {}
  NIXLBufferDescriptor nixl;
};

class NIXLRemoteMemory final : public RemoteMemory {
 public:
  explicit NIXLRemoteMemory(std::unique_ptr<NIXLAgent> agent) : agent_{std::move(agent)} {}

  void describe(void const* address,
                std::size_t bytes,
                std::vector<std::byte>& output) const override
  { agent_->describe(address, bytes).serialize(output); }

  std::shared_ptr<RemoteBufferDescriptor const> deserialize_descriptor(
    std::span<std::byte const>& input) const override
  { return std::make_shared<NIXLRemoteDescriptor const>(NIXLBufferDescriptor::deserialize(input)); }

  void read(std::span<RemoteRead const> reads) const override
  {
    std::vector<NIXLRead> nixl_reads;
    nixl_reads.reserve(reads.size());
    for (RemoteRead const& read : reads) {
      // Every descriptor this process reads from came from deserialize_descriptor().
      auto const& source = static_cast<NIXLRemoteDescriptor const&>(read.source);
      nixl_reads.push_back(
        NIXLRead{source.nixl, 0, read.destination, read.destination_location, read.bytes});
    }
    // read_async() posts nothing when it throws, and wait() returns or throws only after every
    // posted read has finished, so the destinations stay safe to free either way.
    agent_->read_async(nixl_reads).wait();
  }

 private:
  std::unique_ptr<NIXLAgent> agent_;
};

/// The facts about a rank that every rank must share, and its NIXL identity.
struct Hello {
  std::vector<std::string> gpu_models;
  std::vector<std::string> nixl_backends;
  std::string agent_name;
  std::string agent_metadata;
};

std::vector<std::byte> encode(Hello const& hello)
{
  std::vector<std::byte> blob;
  ByteWriter writer{blob};
  writer.write(cluster_protocol_version);
  writer.write(static_cast<std::uint64_t>(hello.gpu_models.size()));
  for (std::string const& model : hello.gpu_models) {
    writer.write_string(model);
  }
  writer.write(static_cast<std::uint64_t>(hello.nixl_backends.size()));
  for (std::string const& backend : hello.nixl_backends) {
    writer.write_string(backend);
  }
  writer.write_string(hello.agent_name);
  writer.write_string(hello.agent_metadata);
  return blob;
}

Hello decode(std::span<std::byte const> blob, int rank)
{
  ByteReader reader{blob};
  if (reader.read<std::uint8_t>() != cluster_protocol_version) {
    throw ClusterError{"Rank " + std::to_string(rank) +
                       " joined with another build. Run the same build on every rank."};
  }
  Hello hello;
  auto const num_gpus = reader.read<std::uint64_t>();
  for (std::uint64_t gpu_idx = 0; gpu_idx < num_gpus; ++gpu_idx) {
    hello.gpu_models.push_back(reader.read_string());
  }
  auto const num_backends = reader.read<std::uint64_t>();
  for (std::uint64_t backend_idx = 0; backend_idx < num_backends; ++backend_idx) {
    hello.nixl_backends.push_back(reader.read_string());
  }
  hello.agent_name     = reader.read_string();
  hello.agent_metadata = reader.read_string();
  return hello;
}

std::string join_names(std::vector<std::string> const& names)
{
  std::string joined;
  for (std::string const& name : names) {
    joined += (joined.empty() ? "" : ", ") + name;
  }
  return "[" + joined + "]";
}

/// Placement assumes that every rank contributes the same GPUs, and NIXL connects two agents only
/// over a backend that both of them initialized.
void require_same_shape(Hello const& own, Hello const& other, int own_rank, int other_rank)
{
  auto const mismatch = [&](std::string const& what,
                            std::string const& own_value,
                            std::string const& other_value) {
    return ClusterError{"Rank " + std::to_string(other_rank) + " has " + what + " " + other_value +
                        ", but rank " + std::to_string(own_rank) + " has " + own_value +
                        ". Every rank must contribute the same GPUs and NIXL backends."};
  };
  if (other.gpu_models != own.gpu_models) {
    throw mismatch("GPUs", join_names(own.gpu_models), join_names(other.gpu_models));
  }
  if (other.nixl_backends != own.nixl_backends) {
    throw mismatch("NIXL backends", join_names(own.nixl_backends), join_names(other.nixl_backends));
  }
}

std::string gpu_model(GPURuntime const& runtime)
{
  cudaDeviceProp properties{};
  DBCOMPILER_CUDA_TRY(cudaGetDeviceProperties(&properties, runtime.device().value));
  return std::string{properties.name} + " (sm_" + std::to_string(properties.major) +
         std::to_string(properties.minor) + ")";
}
#else
/// Reports an unavailable NIXL transport before waiting for peer ranks.
[[noreturn]] void throw_without_nixl()
{
  throw NotImplementedError{
    "The NIXL transport requires NIXL support. Configure the build with "
    "-DDBCOMPILER_ENABLE_NIXL=ON."};
}
#endif

}  // namespace

struct ClusterRuntime::Impl {
  // Declared in the order that keeps destruction safe: the agent deregisters the pools before
  // the control plane closes, and both go before the runtimes that own the pools.
  std::vector<std::shared_ptr<GPURuntime>> runtimes;
  std::unique_ptr<ClusterControlPlane> control_plane;
  std::unique_ptr<RemoteMemory> remote_memory;
  SizeType num_threads = 1;
  bool has_ucx         = false;
  mutable std::mutex run_mutex;
};

ClusterRuntime::ClusterRuntime(std::unique_ptr<Impl> impl) : impl_{std::move(impl)} {}

ClusterRuntime::~ClusterRuntime() = default;

std::unique_ptr<ClusterRuntime> ClusterRuntime::create(ClusterEnvironment const& environment,
                                                       std::span<GPUDeviceId const> devices,
                                                       GPURuntimeOptions const& gpu_options,
                                                       ClusterRuntimeOptions const& options,
                                                       NumaNodeRuntimeOptions const& host_options)
{
#ifndef DBCOMPILER_ENABLE_NIXL
  if (environment.world_size > 1 && options.transport == ClusterTransport::nixl) {
    throw_without_nixl();
  }
#endif
  std::array const requested{static_cast<std::byte>(gpu_options.pool_kind),
                             static_cast<std::byte>(options.transport),
                             static_cast<std::byte>(cluster_protocol_version)};
  auto control_plane = ClusterControlPlane::connect(environment, requested, options.control_plane);
  try {
    for (auto const& peer : control_plane->bootstrap_blobs()) {
      DBCOMPILER_EXPECTS(
        peer == ClusterPayload(requested.begin(), requested.end()),
        "Cluster ranks must request the same GPU pool kind, transport, and protocol version",
        ClusterError);
    }
    GPURuntimeOptions selected = gpu_options;
    std::vector<std::shared_ptr<GPURuntime>> runtimes;
    if (options.transport == ClusterTransport::vmm && environment.world_size > 1) {
      DBCOMPILER_EXPECTS(selected.pool_kind == DevicePoolKind::automatic ||
                           selected.pool_kind == DevicePoolKind::rmm_fabric,
                         "VMM transport requires rmm_fabric GPU pools");
      selected.pool_kind = DevicePoolKind::rmm_fabric;
    }
    if (selected.pool_kind == DevicePoolKind::automatic) {
      selected.pool_kind = DevicePoolKind::rmm_fabric;
      bool available     = true;
      try {
        runtimes = GPURuntime::create_group(devices, selected, host_options);
      } catch (FabricUnavailableError const& error) {
        available = false;
        std::cerr << "[dbcompiler] " << error.what() << '\n';
      }
      auto const votes      = control_plane->barrier(std::vector<ClusterPayload>(
        environment.world_size, ClusterPayload{static_cast<std::byte>(available)}));
      bool const use_fabric = std::all_of(votes.begin(), votes.end(), [](auto const& vote) {
        return vote == ClusterPayload{std::byte{1}};
      });
      if (!use_fabric) {
        runtimes.clear();
        selected.pool_kind = DevicePoolKind::rmm;
        runtimes           = GPURuntime::create_group(devices, selected, host_options);
      }
      std::cerr << "[dbcompiler] automatic cluster pool: "
                << (use_fabric ? "rmm_fabric" : "rmm (FABRIC unavailable on at least one rank)")
                << '\n';
    } else {
      try {
        runtimes = GPURuntime::create_group(devices, selected, host_options);
      } catch (FabricUnavailableError const& error) {
        throw FabricUnavailableError{"Rank " + std::to_string(environment.rank) + ": " +
                                     error.what()};
      } catch (CUDAError const& error) {
        throw CUDAError{"Rank " + std::to_string(environment.rank) + ": " + error.what()};
      }
    }
    return join_connected(environment, std::move(runtimes), options, std::move(control_plane));
  } catch (std::exception const& error) {
    if (control_plane) { control_plane->abort(error.what()); }
    throw;
  }
}

std::unique_ptr<ClusterRuntime> ClusterRuntime::join_connected(
  ClusterEnvironment const& environment,
  std::vector<std::shared_ptr<GPURuntime>> runtimes,
  ClusterRuntimeOptions const& options,
  std::unique_ptr<ClusterControlPlane> control_plane)
{
  // Keep the control plane alive until initialization errors have been sent to peers.
  std::unique_ptr<Impl> impl;
  try {
    DBCOMPILER_EXPECTS(!runtimes.empty(), "A cluster rank needs at least one GPU");
    for (auto const& runtime : runtimes) {
      DBCOMPILER_EXPECTS(runtime != nullptr, "A cluster rank needs non-null runtimes");
    }
    impl           = std::make_unique<Impl>();
    impl->runtimes = std::move(runtimes);
    DBCOMPILER_EXPECTS(control_plane != nullptr, "Cluster initialization needs a control plane");
    impl->control_plane = std::move(control_plane);
    impl->num_threads = options.num_threads.value_or(static_cast<SizeType>(impl->runtimes.size()));
    DBCOMPILER_EXPECTS(
      impl->num_threads >= impl->runtimes.size(),
      "ClusterRuntimeOptions::num_threads must provide at least one thread per GPU");
    if (environment.world_size == 1) {
      return std::unique_ptr<ClusterRuntime>{new ClusterRuntime{std::move(impl)}};
    }
    if (options.transport == ClusterTransport::vmm) {
      impl->remote_memory = map_peer_pools(*impl->control_plane, impl->runtimes);
      return std::unique_ptr<ClusterRuntime>{new ClusterRuntime{std::move(impl)}};
    }
#ifdef DBCOMPILER_ENABLE_NIXL
    DBCOMPILER_EXPECTS(!options.nixl_backends.empty(), "A cluster needs at least one NIXL backend");
    impl->has_ucx = std::find(options.nixl_backends.begin(), options.nixl_backends.end(), "UCX") !=
                    options.nixl_backends.end();
    Hello hello;
    hello.nixl_backends = options.nixl_backends;
    hello.agent_name    = "rank" + std::to_string(environment.rank);
    // UCX gets one communication worker per execution thread. The workers are created once here,
    // because replacing the agent later would register every pool again.
    auto agent = std::make_unique<NIXLAgent>(
      hello.agent_name, std::span{options.nixl_backends}, impl->num_threads);
    for (auto const& runtime : impl->runtimes) {
      auto const pool = runtime->pool_allocation();
      DBCOMPILER_EXPECTS(
        pool.has_value(),
        "A run across nodes registers each GPU's memory pool once, which needs the "
        "fixed-size pool. Use DevicePoolKind::rmm or DevicePoolKind::rmm_fabric.");
      hello.gpu_models.push_back(gpu_model(*runtime));
      // Peers can read only memory registered before they load the metadata, so every pool is
      // registered before the hello leaves.
      agent->register_memory(pool->data(), pool->size(), MemoryLocation::device(runtime->device()));
    }
    hello.agent_metadata              = agent->local_metadata();
    std::vector<std::byte> const blob = encode(hello);
    std::vector<ClusterPayload> const blobs =
      impl->control_plane->barrier(std::vector<ClusterPayload>(environment.world_size, blob));
    for (int rank = 0; rank < environment.world_size; ++rank) {
      if (rank == environment.rank) { continue; }
      Hello const peer = decode(blobs[rank], rank);
      require_same_shape(hello, peer, environment.rank, rank);
      std::string const name = agent->load_remote_metadata(peer.agent_metadata);
      if (name != peer.agent_name) {
        throw ClusterError{"Rank " + std::to_string(rank) + " sent NIXL metadata of agent " + name +
                           " instead of " + peer.agent_name};
      }
    }
    impl->remote_memory = std::make_unique<NIXLRemoteMemory>(std::move(agent));
    return std::unique_ptr<ClusterRuntime>{new ClusterRuntime{std::move(impl)}};
#else
    (void)options;
    throw_without_nixl();
#endif
  } catch (std::exception const& error) {
    if (impl && impl->control_plane) {
      impl->control_plane->abort(error.what());
    } else if (control_plane) {
      control_plane->abort(error.what());
    }
    throw;
  } catch (...) {
    if (impl && impl->control_plane) {
      impl->control_plane->abort("Unknown exception during cluster initialization");
    } else if (control_plane) {
      control_plane->abort("Unknown exception during cluster initialization");
    }
    throw;
  }
}

int ClusterRuntime::rank() const { return impl_->control_plane->rank(); }

int ClusterRuntime::world_size() const { return impl_->control_plane->world_size(); }

std::span<std::shared_ptr<GPURuntime> const> ClusterRuntime::runtimes() const
{ return impl_->runtimes; }

SizeType ClusterRuntime::num_threads() const { return impl_->num_threads; }

ClusterControlPlane& ClusterRuntime::control_plane() const { return *impl_->control_plane; }

RemoteMemory const* ClusterRuntime::remote_memory() const { return impl_->remote_memory.get(); }

void ClusterRuntime::warn_if_run_exceeds_threads(SizeType num_threads) const
{
  if (!impl_->has_ucx || num_threads <= impl_->num_threads) { return; }
  std::cerr << "[dbcompiler] rank " << rank() << ": this run uses " << num_threads
            << " execution threads, but the cluster created UCX communication workers for "
            << impl_->num_threads
            << ". The extra threads share workers, so their reads from other ranks may be slower. "
               "Create the session or cluster with num_threads="
            << num_threads << " to avoid this.\n";
}

std::unique_lock<std::mutex> ClusterRuntime::acquire_run() const
{ return std::unique_lock{impl_->run_mutex}; }

}  // namespace dbcompiler
