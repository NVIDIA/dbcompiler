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

#pragma once

#include <dbcompiler/runtime/cluster_control_plane.hpp>

#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace dbcompiler {

class GPURuntime;
class RemoteMemory;

/// How a process joins a cluster that runs queries across several nodes.
struct ClusterRuntimeOptions {
  /**
   * @brief NIXL backends that every rank initializes.
   *
   * "UCX" works on any machine, including two processes that share one GPU, and moves device
   * memory through the host when the network cannot reach it directly. "LIBFABRIC" reaches the
   * full bandwidth of AWS EFA. Every rank must list the same backends, which joining checks.
   */
  std::vector<std::string> nixl_backends{"UCX"};
  ClusterControlPlaneOptions control_plane;
};

/**
 * @brief This process's part in running queries across several nodes.
 *
 * A multi-node run has one process per node, called a rank, which owns all of the GPUs it
 * contributes. Every rank contributes the same number of identical GPUs.
 * CompiledQuery::execute with a cluster runs one query across all ranks: each rank runs the
 * instances on its own GPUs, the ranks meet at a barrier after every stage, and exchanges read
 * other ranks' chunks over the network with NIXL. Every rank must call execute for the same
 * queries in the same order, and rank 0 receives each result.
 *
 * Joining registers each GPU's whole memory pool with NIXL once, so the runtimes must use the
 * fixed-size pool, which has one address range. It then meets the other ranks through the
 * control plane and loads their NIXL metadata.
 *
 * Runs on one cluster execute one at a time, because barriers are matched by their order. After
 * any failed run the control plane stays failed, and the cluster must be joined again.
 */
class ClusterRuntime {
 public:
  /**
   * @brief Joins the cluster that `environment` describes, contributing `runtimes`.
   *
   * With a world size of one this opens no connection and needs no NIXL.
   *
   * @param environment Where this process sits in the cluster, usually from
   *                    ClusterEnvironment::from_environment().
   * @param runtimes    This rank's GPUs, in the order that RunPlacement uses, from one
   *                    GPURuntime::create_group call.
   * @param options     NIXL backends and control-plane timeouts.
   *
   * @throw LogicError if a runtime is null or, across several ranks, lacks the fixed-size pool.
   * @throw ClusterError if the cluster cannot form, or ranks disagree about their GPU count,
   *        GPU model, or NIXL backends.
   * @throw NotImplementedError if the world size exceeds one and the library was built without
   *        NIXL.
   * @throw NIXLError if a backend cannot be initialized or memory cannot be registered.
   */
  [[nodiscard]] static std::unique_ptr<ClusterRuntime> join(
    ClusterEnvironment const& environment,
    std::vector<std::shared_ptr<GPURuntime>> runtimes,
    ClusterRuntimeOptions const& options = {});

  /**
   * @brief Releases the NIXL agent and then leaves the control plane.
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
   * @brief This rank's GPU runtimes, in the order they were passed to join().
   */
  [[nodiscard]] std::span<std::shared_ptr<GPURuntime> const> runtimes() const;

  /**
   * @brief The control plane that carries barriers and aborts between the ranks.
   */
  [[nodiscard]] ClusterControlPlane& control_plane() const;

  /**
   * @brief How ranks read each other's memory, or null for a cluster of one rank.
   */
  [[nodiscard]] RemoteMemory const* remote_memory() const;

  /**
   * @brief Waits until no other run holds the cluster and returns a lock that reserves it.
   */
  [[nodiscard]] std::unique_lock<std::mutex> acquire_run() const;

 private:
  struct Impl;
  explicit ClusterRuntime(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace dbcompiler
