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

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace dbcompiler {

/// Bytes that one rank sends to another through the control plane. The control plane does not
/// interpret them.
using ClusterPayload = std::vector<std::byte>;

/**
 * @brief Where this process sits in a cluster and how it reaches rank 0.
 *
 * A multi-node run has one process per node, called a rank. The launcher,
 * scripts/launch_cluster.py, describes each rank through environment variables named as PyTorch's
 * launcher names them, so a scheduler that already knows those names can start the engine without a
 * change.
 */
struct ClusterEnvironment {
  /// This process's rank, from 0 to world_size - 1. Rank 0 coordinates the cluster.
  int rank = 0;
  /// Number of ranks in the cluster.
  int world_size = 1;
  /// Position of this rank among the ranks on its host. It is zero when each host runs one rank,
  /// which is the normal layout, and is nonzero only when a development run places several ranks
  /// on one host.
  int local_rank = 0;
  /// Host name or address at which rank 0 accepts control connections.
  std::string master_address;
  /// TCP port at which rank 0 accepts control connections.
  std::uint16_t master_port = 0;
  /// Random value that the ranks of one job share, so that ranks of two jobs using the same port
  /// cannot join each other by accident. It is not a defense against a hostile user.
  std::string job_token;

  /**
   * @brief Reads `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR`, `MASTER_PORT`, and
   * `DBCOMPILER_JOB_TOKEN`.
   *
   * These six variables are the whole contract between a launcher and the engine. Nothing else in
   * the environment affects how the cluster forms.
   *
   * @throw ClusterError if a variable is missing, empty, or out of range.
   */
  [[nodiscard]] static ClusterEnvironment from_environment();
};

/// Timeouts of the control plane.
struct ClusterControlPlaneOptions {
  /// How long rank 0 waits for every other rank to join, and how long every other rank keeps
  /// trying to reach rank 0 and then waits for the gathered reply.
  std::chrono::milliseconds bootstrap_timeout = std::chrono::minutes{5};
  /// How long a barrier waits for the other ranks. Barriers wait without a limit by default.
  /// Tests set a limit so that a bug fails the test instead of hanging it. A barrier that times
  /// out aborts the cluster.
  std::optional<std::chrono::milliseconds> barrier_timeout;
};

/**
 * @brief The control plane that one process uses to cooperate with the other ranks of a cluster.
 *
 * Every rank holds a TCP connection to rank 0 and nothing else. The connection carries three
 * kinds of exchange: the bootstrap when the control plane is created, one barrier per stage, and
 * aborts. It never carries table data.
 *
 * The bootstrap is an all-gather of one opaque blob per rank. Multi-node execution puts each
 * rank's NIXL agent metadata there, so after the bootstrap every rank can load every peer's
 * metadata.
 *
 * A barrier returns once every rank has entered it, and it can carry payloads. Each rank hands the
 * barrier one payload per destination rank. Rank 0 collects them and its release gives every rank
 * the payloads addressed to it. This is how a stage's announcements of remote chunks reach their
 * readers.
 *
 * Any rank can abort the cluster. Rank 0 forwards the reason to every rank, and every pending and
 * later barrier on every rank then throws ClusterError with that reason. A rank whose connection
 * closes, for example because its process died, aborts the cluster the same way.
 *
 * Single-node runs use single_rank(), which opens no connection and whose barriers return at
 * once.
 */
class ClusterControlPlane {
 public:
  /**
   * @brief Destroys the control plane without a barrier.
   *
   * Other ranks learn that this rank left, and their later barriers fail. A process whose memory
   * peers may still read must therefore end with an explicit barrier before it releases that
   * memory, and must destroy it only afterwards. No barrier may be in progress.
   */
  virtual ~ClusterControlPlane() = default;

  ClusterControlPlane(ClusterControlPlane const&)            = delete;
  ClusterControlPlane& operator=(ClusterControlPlane const&) = delete;

  /**
   * @brief A cluster of one rank, which opens no connection and whose barriers return at once.
   *
   * A single rank has no peers to tell anything, so callers normally leave `bootstrap_blob`
   * empty. A blob passed here becomes the only entry of bootstrap_blobs(), which matches what
   * connect() returns for a world size of one. Code that reads bootstrap_blobs() therefore works
   * the same for one rank and for many.
   */
  [[nodiscard]] static std::unique_ptr<ClusterControlPlane> single_rank(
    std::span<std::byte const> bootstrap_blob = {});

  /**
   * @brief Joins the cluster that `environment` describes and gathers every rank's blob.
   *
   * Rank 0 listens on the master port on every network interface and waits for the other ranks.
   * Every other rank connects to the master address, retrying until rank 0 is listening, and
   * sends its rank, the job token, and `bootstrap_blob`. The call returns on every rank once all
   * ranks have joined. A world size of one returns single_rank(bootstrap_blob) without opening a
   * socket.
   *
   * @param bootstrap_blob What this rank tells every other rank as it joins. The control plane
   *        does not interpret these bytes. After the call, bootstrap_blobs() holds the blob of
   *        every rank. The blob is meant for whatever each rank must know about its peers before
   *        the first barrier. Multi-node execution, for example, puts the NIXL agent metadata there,
   *        because a rank can read a peer's memory only after it has loaded that peer's metadata.
   *        Sending it here adds no message, since joining already takes one round trip to rank 0
   *        and back. The blob may be empty.
   *
   * @throw ClusterError if a rank cannot join within the bootstrap timeout, the master port is in
   *        use, the job token or world size disagree, or two processes claim the same rank.
   */
  [[nodiscard]] static std::unique_ptr<ClusterControlPlane> connect(
    ClusterEnvironment const& environment,
    std::span<std::byte const> bootstrap_blob,
    ClusterControlPlaneOptions const& options = {});

  [[nodiscard]] virtual int rank() const       = 0;
  [[nodiscard]] virtual int world_size() const = 0;
  [[nodiscard]] virtual int local_rank() const = 0;

  /**
   * @brief The blob each rank passed when it joined, indexed by rank, including this rank's own.
   */
  [[nodiscard]] virtual std::span<ClusterPayload const> bootstrap_blobs() const = 0;

  /**
   * @brief Waits until every rank has entered this barrier and exchanges payloads through rank 0.
   *
   * Every rank must call barrier the same number of times, and one thread at a time.
   *
   * @param outgoing One payload per rank. Element r is delivered to rank r and may be empty.
   *
   * @return One payload per rank. Element r is what rank r addressed to this rank in the same
   *         barrier.
   *
   * @throw LogicError if `outgoing` does not hold one payload per rank.
   * @throw ClusterError if any rank aborted, left, or lost its connection, or the barrier timed
   *        out. Every later barrier throws as well.
   */
  [[nodiscard]] std::vector<ClusterPayload> barrier(std::vector<ClusterPayload> outgoing);

  /**
   * @brief A barrier without payloads.
   */
  void barrier();

  /**
   * @brief Fails the cluster with `reason`.
   *
   * Every rank's pending and later barriers throw ClusterError naming this rank and the reason.
   * Only the first failure of a cluster is kept. It is safe to call from any thread at any time,
   * including while another thread waits in a barrier, whose wait then ends.
   */
  virtual void abort(std::string const& reason) noexcept = 0;

  /**
   * @brief The reason the cluster failed, or nothing while it is healthy.
   */
  [[nodiscard]] virtual std::optional<std::string> failure() const = 0;

 protected:
  ClusterControlPlane() = default;

 private:
  /// Implements barrier() after its argument has been checked.
  virtual std::vector<ClusterPayload> exchange(std::vector<ClusterPayload> outgoing) = 0;
};

}  // namespace dbcompiler
