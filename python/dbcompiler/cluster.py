# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where this process sits in a run that spans several nodes."""

from __future__ import annotations

from collections.abc import Sequence

import dbcompiler._native


class Cluster:
    """This process's place among the ranks of a multi-node run, and how the ranks connect.

    A multi-node run has one process per node, called a rank, which owns the GPUs it contributes.
    ``scripts/launch_cluster.py`` starts the ranks and describes each one through the environment
    variables ``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``, ``MASTER_ADDR``, ``MASTER_PORT``, and
    ``DBCOMPILER_JOB_TOKEN``, which :meth:`from_environment` reads.

    Creating a cluster connects nothing. Pass it to :class:`Session`, which joins the other ranks
    once its GPUs and memory pools exist. Every rank then compiles and executes the same queries
    in the same order, and rank 0 receives each result.
    """

    __slots__ = ("_environment", "_nixl_backends", "_barrier_timeout", "_transport")

    def __init__(
        self,
        rank: int,
        world_size: int,
        master_address: str,
        master_port: int,
        job_token: str,
        *,
        local_rank: int = 0,
        transport: str = "vmm",
        nixl_backends: Sequence[str] = ("UCX",),
        barrier_timeout: float | None = None,
    ):
        """Describes a cluster explicitly, for example in a test.

        Args:
            rank: This process's rank, from 0 to ``world_size - 1``. Rank 0 coordinates.
            world_size: Number of ranks.
            master_address: Host name or address where rank 0 accepts control connections.
            master_port: TCP port where rank 0 accepts control connections.
            job_token: Value that every rank of one job shares, so that two jobs using the same
                port cannot join each other by accident.
            local_rank: Position of this rank among the ranks on its host.
            transport: Defaults to "vmm" for direct GPU reads of FABRIC pools. Use "nixl" for transfers.
            nixl_backends: Backends to initialize for a multi-rank run with ``transport="nixl"``,
                in order of preference. All participating NIXL ranks must use the same list.
                ``"UCX"`` works anywhere, including two ranks on one GPU, and stages device
                memory through the host when the network cannot reach it directly.
                ``"LIBFABRIC"`` reaches full AWS EFA bandwidth.
            barrier_timeout: Seconds a stage barrier waits for the other ranks before failing the
                run. ``None`` waits without a limit.
        """
        self._environment = dbcompiler._native.ClusterEnvironment(
            rank, world_size, local_rank, master_address, master_port, job_token
        )
        self._configure_transport(transport, nixl_backends)
        self._barrier_timeout = barrier_timeout

    def _configure_transport(self, transport: str, nixl_backends: Sequence[str]) -> None:
        if transport not in ("nixl", "vmm"):
            raise ValueError("transport must be nixl or vmm")
        self._transport = transport
        self._nixl_backends = list(nixl_backends)
        if transport == "nixl" and not self._nixl_backends:
            raise ValueError("nixl_backends must name at least one backend")

    @classmethod
    def from_environment(
        cls,
        *,
        transport: str = "vmm",
        nixl_backends: Sequence[str] = ("UCX",),
        barrier_timeout: float | None = None,
    ) -> Cluster:
        """Reads this rank's place from the variables that ``scripts/launch_cluster.py`` sets.

        Omitting ``transport`` selects VMM even when ``nixl_backends`` is supplied. For NIXL
        over AWS EFA, pass ``transport="nixl", nixl_backends=["LIBFABRIC"]``.

        Raises:
            RuntimeError: If a variable is missing, empty, or out of range.
        """
        cluster = cls.__new__(cls)
        cluster._environment = dbcompiler._native.ClusterEnvironment.from_environment()
        cluster._configure_transport(transport, nixl_backends)
        cluster._barrier_timeout = barrier_timeout
        return cluster

    @property
    def rank(self) -> int:
        """This process's rank. Rank 0 receives query results."""
        return self._environment.rank

    @property
    def world_size(self) -> int:
        """Number of ranks."""
        return self._environment.world_size

    @property
    def local_rank(self) -> int:
        """Position of this rank among the ranks on its host."""
        return self._environment.local_rank

    @property
    def transport(self) -> str:
        """How this rank reads remote exchange buffers."""
        return self._transport

    @property
    def nixl_backends(self) -> list[str]:
        """Configured backend list, used only for multi-rank runs with ``transport="nixl"``."""
        return list(self._nixl_backends)

    def select_gpus(self, gpus: Sequence[int], gpus_per_rank: int | None = None) -> list[int]:
        """Chooses this rank's GPUs from the GPUs of its host.

        Ranks on separate hosts each take the first ``gpus_per_rank`` entries of ``gpus``. When
        several ranks share a host, local rank ``L`` takes the ``gpus_per_rank`` entries that
        start at position ``L * gpus_per_rank``, wrapping around, so two ranks on a two-GPU host
        with one GPU each take one GPU apiece, and two ranks on a one-GPU host share it.

        Args:
            gpus: The host's GPUs, in order.
            gpus_per_rank: GPUs each rank uses. Defaults to all of ``gpus``.
        """
        gpus = list(gpus)
        if not gpus or any(gpu < 0 for gpu in gpus) or len(set(gpus)) != len(gpus):
            raise ValueError("gpus must be nonempty, non-negative, and contain no duplicates")
        count = len(gpus) if gpus_per_rank is None else gpus_per_rank
        if count <= 0 or count > len(gpus):
            raise ValueError("gpus_per_rank must be between 1 and the number of gpus")
        start = self.local_rank * count
        return [gpus[(start + offset) % len(gpus)] for offset in range(count)]

    def _join_request(self):
        return dbcompiler._native.ClusterJoinRequest(
            self._environment, self._nixl_backends, self._barrier_timeout, self._transport
        )

    def __repr__(self) -> str:
        return (
            f"Cluster(rank={self.rank}, world_size={self.world_size}, "
            f"local_rank={self.local_rank}, transport={self.transport!r}, "
            f"nixl_backends={self._nixl_backends})"
        )
