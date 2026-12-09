/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dbcompiler/runtime/cluster_control_plane.hpp>
#include <dbcompiler/runtime/gpu_runtime.hpp>
#include <dbcompiler/types.hpp>

#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace dbcompiler {

class GPURuntime;
class RemoteMemory;

/** @brief Selects how an exchange consumes buffers published by another rank. */
enum class ClusterTransport { nixl, vmm };

/// How a process joins a cluster that runs queries across several nodes.
struct ClusterRuntimeOptions {
  /**
   * @brief Backends to initialize for a multi-rank run using NIXL.
   *
   * "UCX" works on any machine, including two processes that share one GPU, and moves device
   * memory through the host when the network cannot reach it directly. "LIBFABRIC" reaches the
   * full bandwidth of AWS EFA. Multi-rank NIXL runs require the same backend list on every rank.
   */
  std::vector<std::string> nixl_backends{"UCX"};
  /**
   * @brief Execution threads that each run on this rank uses, including the caller.
   *
   * Defaults to one thread per GPU on this rank and must provide at least that many. Runs default
   * to this count. Ranks may use different counts.
   *
   * When a multi-rank NIXL run uses the UCX backend, joining the cluster creates one UCX
   * communication worker per configured thread. A run that uses more threads shares these workers.
   */
  std::optional<SizeType> num_threads;
  ClusterControlPlaneOptions control_plane;
  /// VMM exposes peer FABRIC pools to consuming GPU kernels.
  ClusterTransport transport = ClusterTransport::vmm;
};

/**
 * @brief This process's part in running queries across several nodes.
 *
 * A multi-node run has one process per node, called a rank, which owns all of the GPUs it
 * contributes. Every rank contributes the same number of identical GPUs.
 * CompiledQuery::execute with a cluster runs one query across all ranks: each rank runs the
 * instances on its own GPUs, the ranks meet at a barrier after every stage, and exchanges read
 * other ranks' chunks with the selected transport. Every rank must call execute for the same
 * queries in the same order, and rank 0 receives each result.
 *
 * With several ranks, creation first connects the control plane, then creates the GPU runtimes
 * with fixed-size GPU pools. Ranks exchange NIXL registration metadata or CUDA FABRIC handles
 * according to the selected transport.
 *
 * Runs on one cluster execute one at a time, because barriers are matched by their order. After
 * any failed run the control plane stays failed, and the cluster must be joined again. A rank
 * whose run failed also retires its GPU runtimes. Later work on them throws ClusterError.
 */
class ClusterRuntime {
 public:
  /**
   * @brief Creates GPU runtimes and joins a cluster.
   *
   * With NIXL, automatic pools try FABRIC on every rank. If any GPU lacks support or authorization,
   * all ranks use ordinary fixed RMM pools. No NVLink topology check is performed. Other failures,
   * including out-of-memory, abort initialization. Explicit pool kinds never fall back.
   * Multi-rank VMM requires a FABRIC pool on every GPU. Both `automatic` and `rmm_fabric` select
   * FABRIC, and initialization fails if it is unavailable. All ranks must request the same
   * transport and pool kind. A single rank can use an ordinary RMM pool with either transport
   * and skips peer connections and mappings.
   *
   * @param environment This process's rank and connection settings.
   * @param devices This rank's GPUs, in the order used for execution.
   * @param gpu_options Device memory pool and input cache settings for each GPU.
   * @param options Transport, NIXL backends, execution threads, and control-plane timeouts.
   * @param host_options Host memory pool settings for each CPU NUMA node.
   *
   * @throw LogicError if `options.num_threads` is less than the number of `devices`.
   * @throw ClusterError if ranks disagree about pool kind, transport, protocol version, GPU count,
   *        or GPU model, if a multi-rank NIXL run has different backend lists across ranks, or if
   *        the cluster cannot form.
   * @throw NotImplementedError if a multi-rank run selects NIXL in a build without NIXL.
   * @throw NIXLError if a backend cannot be initialized or memory cannot be registered.
   */
  [[nodiscard]] static std::unique_ptr<ClusterRuntime> create(
    ClusterEnvironment const& environment,
    std::span<GPUDeviceId const> devices,
    GPURuntimeOptions const& gpu_options       = {},
    ClusterRuntimeOptions const& options       = {},
    NumaNodeRuntimeOptions const& host_options = {});

  /**
   * @brief Releases peer mappings or the NIXL agent before leaving the control plane.
   *
   * Every run ends with a barrier after which no rank reads another rank's memory, so a rank may
   * leave once its last run has returned.
   */
  ~ClusterRuntime();
  ClusterRuntime(ClusterRuntime const&)            = delete;
  ClusterRuntime& operator=(ClusterRuntime const&) = delete;

  [[nodiscard]] int rank() const;
  [[nodiscard]] int world_size() const;

  /**
   * @brief This rank's GPU runtimes, in the device order passed to create().
   */
  [[nodiscard]] std::span<std::shared_ptr<GPURuntime> const> runtimes() const;

  /**
   * @brief Execution threads per run on this rank: ClusterRuntimeOptions::num_threads, or one per
   * GPU when that was not set.
   */
  [[nodiscard]] SizeType num_threads() const;

  /**
   * @brief The control plane that carries barriers and aborts between the ranks.
   */
  [[nodiscard]] ClusterControlPlane& control_plane() const;

  /**
   * @brief How ranks read each other's memory, or null for a cluster of one rank.
   *
   * The returned pointer is borrowed and stays valid until this cluster is destroyed.
   */
  [[nodiscard]] RemoteMemory const* remote_memory() const;

  /**
   * @brief Prints a warning when a run on this rank uses more threads than num_threads().
   *
   * The extra threads share UCX communication workers, so their reads from other ranks may be
   * slower. Without the UCX backend, or with a single rank, this prints nothing.
   */
  void warn_if_run_exceeds_threads(SizeType num_threads) const;

  /**
   * @brief Waits until no other run holds the cluster and returns a lock that reserves it.
   */
  [[nodiscard]] std::unique_lock<std::mutex> acquire_run() const;

 private:
  [[nodiscard]] static std::unique_ptr<ClusterRuntime> join_connected(
    ClusterEnvironment const& environment,
    std::vector<std::shared_ptr<GPURuntime>> runtimes,
    ClusterRuntimeOptions const& options,
    std::unique_ptr<ClusterControlPlane> control_plane);

  struct Impl;
  explicit ClusterRuntime(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace dbcompiler
