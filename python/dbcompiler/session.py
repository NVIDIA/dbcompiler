# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session facade: catalog management, plan compilation, execution, and cudf conversion."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal, TypedDict

import dbcompiler._native
from dbcompiler.cluster import Cluster
from dbcompiler.plan import PlanNode

_default_soft_row_limit = 200_000_000

DevicePoolKind = dbcompiler._native.DevicePoolKind

SchemaEntry = tuple[str, object] | tuple[str, object, object]
"""``(name, DataType)`` for a dense column, or ``(name, DataType, ColumnEncoding)``."""


class ColumnStorageStats(TypedDict):
    """Retained payload sizes for one in-memory catalog column."""

    name: str
    value_bytes: int
    varlen_bytes: int
    position_list_bytes: int
    validity_bytes: int
    total_bytes: int


class TableStorageStats(TypedDict):
    """Retained payload sizes for one in-memory catalog table."""

    num_rows: int
    num_partitions: int
    columns: list[ColumnStorageStats]


class IOCacheStats(TypedDict):
    """Activity of the I/O cache on one CPU NUMA node.

    The I/O cache keeps the column chunks that file scans read in pinned host memory, so that a
    later scan of the same chunk reads no file. ``hits``, ``misses``, and ``evictions`` are
    cumulative since the session was created. The other sizes report the current state.
    """

    numa_node: int
    """ID of the CPU NUMA node that holds the cache."""
    hits: int
    """Column chunk requests served from memory."""
    misses: int
    """Column chunk requests that read the chunk from its file."""
    evictions: int
    """Chunks dropped to stay within the budget that ``DBCOMPILER_IO_CACHE_BYTES`` sets."""
    resident_bytes: int
    """Bytes of the chunks currently held."""
    num_entries: int
    """Chunks currently held."""
    staging_pool_bytes: int
    """Current size of the node's pinned pool, which holds the chunks and grows on demand."""


class LinkUnitTimings(TypedDict):
    """How long one link unit of a compiled query took to compile and link, and where it comes from.

    A link unit is one nvJitLink invocation. Each operator that runs generated code owns one code
    container, which holds one or more link units.
    """

    container_idx: int
    """Index of the unit's container among the query's containers, by pipeline then operator."""
    pipeline_idx: int
    """Pipeline of the operator that owns the container, in execution order."""
    operator_idx: int
    """Position of that operator within its pipeline, where 0 is the pipeline's source."""
    unit_idx: int
    """Position of the unit within its container."""
    kernel_names: list[str]
    """Precompiled kernel objects the unit links, such as ``"project_kernel"``."""
    compile_ms: float
    """Sum of the unit's fragment compile times. Fragments may compile in parallel."""
    fatbin_load_ms: float
    jitlink_ms: float
    """Elapsed time of the unit's nvJitLink call."""
    module_load_ms: float
    """Time spent loading the linked code, summed over the GPUs it was loaded on."""
    ltoir_size: int
    kernel_object_size: int
    cubin_size: int


class _ArrowDeviceArrayCapsules:
    """Minimal producer of the Arrow C device data interface PyCapsule protocol."""

    __slots__ = ("_schema_capsule", "_array_capsule")

    def __init__(self, schema_capsule, array_capsule):
        self._schema_capsule = schema_capsule
        self._array_capsule = array_capsule

    def __arrow_c_device_array__(self, requested_schema=None, **kwargs):
        return self._schema_capsule, self._array_capsule


class Table:
    """GPU-resident result-table handle.

    ``to_cudf`` moves the device buffers into a cudf DataFrame and consumes the handle, so the
    conversion cost stays out of any timing around ``CompiledQuery.execute``.
    """

    __slots__ = ("_session", "_core")

    def __init__(self, session: Session, core):
        self._session = session
        self._core = core

    @property
    def device(self) -> int:
        """CUDA device that produced this result."""
        return self._core.device

    @property
    def num_rows(self) -> int:
        return self._core.num_rows

    @property
    def num_columns(self) -> int:
        return self._core.num_columns

    @property
    def is_valid(self) -> bool:
        return self._core.is_valid

    def to_cudf(
        self,
        column_names: Sequence[str] | None = None,
        *,
        row_limit: int | None = None,
    ):
        """Converts to a ``cudf.DataFrame`` (zero-copy via the Arrow C device interface).

        When ``row_limit`` is provided, only that many leading logical rows are materialized and
        exported.

        One-shot: the underlying device buffers are moved out, so the handle is consumed and
        further use raises.
        """
        import cudf
        import cupy
        import pylibcudf

        if column_names is None:
            column_names = [f"column{column_idx}" for column_idx in range(self.num_columns)]
        else:
            column_names = list(column_names)
        if isinstance(row_limit, bool) or (
            row_limit is not None and not isinstance(row_limit, int)
        ):
            raise TypeError("row_limit must be a non-negative integer or None")
        if row_limit is not None and row_limit < 0:
            raise ValueError("row_limit must be a non-negative integer or None")
        with cupy.cuda.Device(self.device):
            capsules = self._core._arrow_device_capsules(column_names, row_limit)
            table = pylibcudf.Table.from_arrow(_ArrowDeviceArrayCapsules(*capsules))
            return cudf.DataFrame.from_pylibcudf(table, metadata={"columns": column_names})



class CompiledQuery:
    """A plan lowered to JIT-compiled GPU code; ``execute`` can be called any number of times.

    Referenced tables may be removed and re-registered with different data, but their schemas must
    match those used for compilation.
    """

    __slots__ = ("_session", "_core")

    def __init__(self, session: Session, core):
        self._session = session
        self._core = core

    @property
    def link_timings(self) -> list[LinkUnitTimings]:
        """How long each link unit took to compile and link, ordered by container and then unit.

        A query cannot finish compiling before its slowest link, so the largest ``jitlink_ms`` is
        a lower bound on its compile latency. The entries are durations of work, not a schedule.
        A container's units may link in parallel, so summing entries gives host CPU time rather
        than elapsed time.
        """
        return self._core.link_timings

    @property
    def exchange_layout(self) -> Literal["preserve", "dense"]:
        """Column shape this query gives broadcast and gather chunks, fixed when it was compiled.

        ``"dense"`` queries resolve position lists before broadcast and gather, so their runs may
        copy chunks between GPUs. ``"preserve"`` queries always borrow. See
        :meth:`Session.compile_async`.
        """
        return self._core.exchange_layout

    def execute(
        self,
        num_threads: int | None = None,
        *,
        gpu: int | None = None,
        gpus: Sequence[int] | None = None,
        num_instances: int | None = None,
        num_hash_partitions: int | None = None,
        exchange_delivery: Literal["borrow", "copy"] | None = None,
    ) -> Table | None:
        """Execute the compiled query.

        This method synchronizes the CUDA stream before returning. The elapsed wall-clock time
        therefore includes all GPU work launched by the query.

        The scan morsel granularity is fixed when the data is loaded: in-memory tables emit one
        chunk per appended partition, and file-backed tables emit one chunk per Parquet row group.

        Args:
            num_threads: Total execution threads, including the caller. Defaults to the
                session's ``num_threads``, or to one per selected GPU when the session sets none.
                Must provide at least one per selected GPU. Library helper threads are outside
                this budget.
            gpu: Select one enabled CUDA device. Cannot be combined with gpus.
            gpus: Ordered enabled GPU selection. Instances and workers map to it round-robin.
                Omitting both gpu and gpus selects the session's first GPU for compatibility.
            num_instances: Parallel instance count, defaulting to the selected GPU count.
            num_hash_partitions: Exchange hash partition count, defaulting to num_instances.
            exchange_delivery: How a receiver obtains chunks from a GPU on the same rank. ``"borrow"``
                reads the producer's memory in place, and ``"copy"`` copies each chunk into the
                receiver's GPU before reading it. A query whose ``exchange_layout`` is
                ``"preserve"`` always borrows, and requesting ``"copy"`` for it raises
                NotImplementedError. For a ``"dense"`` query, a receiver by default borrows from
                its own GPU and from NVLink-connected GPUs and copies from GPUs linked only by
                PCIe. Setting it applies to every pair of GPUs, including a receiver on the
                producer's GPU. Across ranks, VMM borrows and NIXL copies.

        Cooperative plans use explicit exchange nodes such as BroadcastNode and GatherNode. A
        multi-instance result needs a gathered continuation at instance 0. Host input must be
        covered by GPUs near its NUMA homes. One query at a time uses each selected runtime.

        In a session with a :class:`Cluster` of several ranks, every rank must call this with the
        same arguments. The query runs on every rank's GPUs, so ``gpu`` and ``gpus`` must be
        ``None``. ``num_instances`` and ``num_hash_partitions`` count across all ranks and default
        to the total GPU count, while ``num_threads`` is this rank's budget. With the NIXL UCX
        backend, a run that exceeds the session's thread budget prints a warning because the
        extra threads share UCX communication workers. Each rank scans its own share of a
        file-backed table's row groups, and all of an in-memory table that it loaded itself.
        If any rank fails, every rank raises.

        Returns:
            A handle to the GPU-resident result table, or ``None`` on every rank of a cluster
            except rank 0.
        """
        core = self._core.execute(
            self._session._core, num_threads, gpu,
            None if gpus is None else list(gpus), num_instances, num_hash_partitions,
            exchange_delivery,
        )
        return None if core is None else Table(self._session, core)


class PendingQuery:
    """A plan whose GPU code is still compiling, returned by :meth:`Session.compile_async`.

    Compilation continues on the session's compile threads without any help from the caller. Call
    ``result`` to wait for it and get the :class:`CompiledQuery`. Dropping a pending query without
    calling ``result`` blocks until its compilation finishes and discards the outcome.
    """

    __slots__ = ("_session", "_core")

    def __init__(self, session: Session, core):
        self._session = session
        self._core = core

    def done(self) -> bool:
        """Returns whether compilation has finished, successfully or not, without waiting."""
        return self._core.done()

    def result(self) -> CompiledQuery:
        """Waits for compilation, loads the code on every enabled GPU, and returns the query.

        Other Python threads keep running while this waits. Unlike
        ``concurrent.futures.Future.result``, this can be called only once, even if compilation
        failed.

        Raises:
            RuntimeError: If compiling or linking failed, or if the query was already retrieved.
        """
        return CompiledQuery(self._session, self._core.result())


class Session:
    """Owns a catalog, shared host pools per CPU NUMA node, and a GPURuntime per enabled GPU, and
    a JIT compile service.

    Results and exported cudf data retain the native resources they need after the session is
    released.
    """

    __slots__ = ("_core", "_cluster")

    def __init__(
        self,
        pool_percent_of_total_memory: int = 90,
        device_cache_percent_of_pool: int = 80,
        *,
        pool_kind: DevicePoolKind = DevicePoolKind.AUTOMATIC,
        gpus: Iterable[int] | None = None,
        compile_threads: int | None = None,
        num_threads: int | None = None,
        cluster: Cluster | None = None,
        staging_pool_bytes: int | None = None,
    ):
        """Configure the device-memory pool and input-cache budget.

        Args:
            pool_percent_of_total_memory: Percentage of total device memory assigned to the session
                pool. The default leaves 10% for external allocators such as cudf.
            device_cache_percent_of_pool: Percentage of the session pool available to input buffers
                cached for :class:`~dbcompiler.plan.TableScanNode`. Set to 0 to disable caching.
                Pinned entries cannot be evicted, so this value must leave enough pool capacity for
                query scratch.
            pool_kind: Allocator behind each GPU's pool. ``RMM_FABRIC`` uses exportable CUDA VMM
                memory and requires FABRIC support and IMEX authorization. ``RMM`` uses RMM's
                ``pool_memory_resource``, and ``CUDA_ASYNC`` uses a CUDA stream-ordered memory pool.
                Multi-rank VMM requires ``RMM_FABRIC``, which ``AUTOMATIC`` selects.
                With NIXL, ``AUTOMATIC`` tries ``RMM_FABRIC`` and falls back to ``RMM`` on all
                ranks if any selected GPU lacks FABRIC support or authorization. It does not
                check NVLink connectivity or fall back on out-of-memory errors. Without a cluster,
                it selects ``RMM`` when ``device_cache_percent_of_pool`` is zero and ``CUDA_ASYNC``
                otherwise.
            gpus: Identical CUDA devices to enable, with mutual peer capability. Defaults to the
                current device. Budgets apply separately to each GPU. Compilation links once and
                prepares the same binary on every enabled GPU.
            compile_threads: Maximum number of host threads that compile and link this session's
                plans. Every pending compilation of the session shares them. Defaults to one per
                hardware thread.
            num_threads: Execution threads that each query uses, including the caller, unless
                :meth:`CompiledQuery.execute` chooses another count. Must provide at least one
                per enabled GPU. Without a cluster, or with a cluster of one rank, it defaults to
                one per GPU that each run selects. In a cluster of several ranks, every run uses
                all enabled GPUs, so it defaults to one per enabled GPU. With the NIXL UCX backend it creates
                one UCX communication worker per thread when it joins, so that threads read from
                other ranks without waiting for the lock.
            cluster: Runs every query across the ranks of a multi-node cluster, with ``gpus`` as
                this rank's GPUs. Creating the session joins the other ranks, which must create
                their sessions with the same GPU count and transport. The default VMM transport
                maps FABRIC pools. NIXL requires a NIXL-enabled build, fixed GPU pools, and
                matching backend lists. Multi-rank queries default to dense exchange.
            staging_pool_bytes: Initial size, in bytes, of the pinned host pool that file scans
                read through and that the I/O cache keeps its column chunks in. Each CPU NUMA node
                near an enabled GPU gets its own pool of this size, rounded down to whole huge
                pages. It defaults to the smaller of 8 GiB and 10% of the node's RAM. The pool
                grows on demand, but growing it populates and pins the new memory in the middle of
                a query. Creating the session does not create the pools.
                :meth:`create_staging_pools` does, and otherwise the first execution that scans
                a file. A size below one huge page or above the node's RAM makes that creation
                raise.
        """
        if isinstance(compile_threads, bool) or (
            compile_threads is not None and not isinstance(compile_threads, int)
        ):
            raise TypeError("compile_threads must be a positive integer or None")
        if compile_threads is not None and compile_threads <= 0:
            raise ValueError("compile_threads must be a positive integer or None")
        if isinstance(num_threads, bool) or (
            num_threads is not None and not isinstance(num_threads, int)
        ):
            raise TypeError("num_threads must be a positive integer or None")
        if num_threads is not None and num_threads <= 0:
            raise ValueError("num_threads must be a positive integer or None")
        if not isinstance(pool_kind, DevicePoolKind):
            raise TypeError("pool_kind must be a DevicePoolKind")
        if isinstance(staging_pool_bytes, bool) or (
            staging_pool_bytes is not None and not isinstance(staging_pool_bytes, int)
        ):
            raise TypeError("staging_pool_bytes must be a positive integer or None")
        if staging_pool_bytes is not None and staging_pool_bytes <= 0:
            raise ValueError("staging_pool_bytes must be a positive integer or None")
        self._cluster = cluster
        self._core = dbcompiler._native.Session(
            pool_percent_of_total_memory,
            device_cache_percent_of_pool,
            pool_kind,
            None if gpus is None else list(gpus),
            0 if compile_threads is None else compile_threads,
            num_threads,
            None if cluster is None else cluster._join_request(),
            staging_pool_bytes,
        )

    @property
    def cluster(self) -> Cluster | None:
        """The cluster this session runs across, if any."""
        return self._cluster

    @property
    def gpus(self) -> tuple[int, ...]:
        """Enabled CUDA device IDs, in selection order."""
        return tuple(self._core.gpus)

    def barrier(self) -> None:
        """Wait until every rank of this session's cluster reaches the barrier.

        All ranks must call barriers and execute queries in the same order. The barrier uses
        the cluster's configured timeout and raises if the cluster has failed. Pending GPU work
        and asynchronous compilation must be completed separately.

        Sessions without a cluster, or with only one rank, return immediately.
        """
        self._core.barrier()

    def abort_cluster(self, reason: str) -> None:
        """Fail a multi-rank session and wake peers waiting at a barrier with the given reason.

        A local or single-rank session returns immediately.
        """
        self._core.abort_cluster(reason)

    def cache_stats(self, *, gpu: int | None = None) -> dict[str, int]:
        """Counters for the selected GPU's input cache (the first GPU by default).

        ``hits``, ``misses``, ``evictions``, and ``fallbacks`` are cumulative.
        ``resident_bytes`` and ``num_entries`` report current occupancy.
        """
        return self._core.cache_stats(gpu)

    def io_cache_stats(self) -> list[IOCacheStats]:
        """Counters for the I/O cache of file scans, one entry per CPU NUMA node.

        The entries cover the nodes near the session's GPUs, ordered by each node's first GPU.
        GPUs near the same node share one cache, so there can be fewer entries than GPUs. The
        cache's counters and occupancy are zero on a node whose cache no file scan has used, and
        on every node when ``DBCOMPILER_IO_CACHE=0`` disables the cache. ``staging_pool_bytes`` is
        zero until the node's pool is created.

        Call this between executions rather than from another thread while a query runs. A file
        scan can grow the pool, and ``staging_pool_bytes`` is read without waiting for that growth.
        """
        return self._core.io_cache_stats()

    def create_staging_pools(self) -> None:
        """Creates the pinned host pools that file scans read through, if they do not exist yet.

        Each CPU NUMA node near an enabled GPU gets one pool of the session's
        ``staging_pool_bytes``. Creating a pool populates and pins all of that memory, which takes
        time proportional to its size. Without this call, the first execution that scans a file
        creates its node's pool, and that execution's time includes the cost. Call it before
        timing queries on file-backed tables. Sessions that only register or compile such tables
        do not need the pools.

        Raises an error when the pool size is below one huge page or above the node's RAM, or when
        the node cannot supply the memory. A failed call changes no registered table and may be
        repeated.
        """
        self._core.create_staging_pools()

    def register_table(self, table_name: str, schema: Iterable[SchemaEntry]) -> None:
        """Declares a table from :data:`SchemaEntry` columns."""
        self._core.register_table(table_name, list(schema))

    def maintain_dictionaries(self, *, max_cardinality: int = 65536) -> None:
        """Automatically globalize low-cardinality local STRING dictionaries after loading.

        Scans every registered table. The limit applies to the union of partition dictionaries,
        not to each partition independently. Over-limit columns remain local. Plain strings,
        unsupported encodings, file-backed tables, and empty tables are skipped.
        Run after loading and before the first compile or compile_async call on this session.
        Once compilation starts, maintenance is rejected, even if compilation fails.
        Other errors propagate; columns already completed in this call remain global.
        """
        if isinstance(max_cardinality, bool) or not isinstance(max_cardinality, int):
            raise TypeError("max_cardinality must be a positive integer")
        if max_cardinality <= 0:
            raise ValueError("max_cardinality must be a positive integer")
        self._core.maintain_dictionaries(max_cardinality)

    def unregister_table(self, table_name: str) -> None:
        """Removes a table and releases its catalog storage.

        Do not call this while a query is executing or while a result that borrows the table is
        alive. The operation synchronizes the runtimes and invalidates the table's input-cache
        entries on every enabled GPU. Entries for other tables remain cached.
        """
        self._core.unregister_table(table_name)

    def register_file_table(
        self,
        table_name: str,
        schema: Iterable[SchemaEntry],
        paths: Iterable[str],
    ) -> None:
        """Declares a table whose data are file-backed, in files written by ``parquet_writer``.

        The files may be custom Parquet or vanilla Parquet, all in the same format. Registration
        parses and validates the file metadata. Every execution streams the files by row group and
        decodes projected columns on the device. A declared
        :class:`ColumnEncoding` raises ``NotImplementedError``; the scan only yields dense columns.
        """
        self._core.register_file_table(
            table_name,
            list(schema),
            [str(path) for path in paths],
        )

    def load_parquet(
        self,
        table_name: str,
        paths: Iterable[str],
        schema: Iterable[SchemaEntry] | None = None,
        soft_row_limit: int = _default_soft_row_limit,
        residency: str = "device",
        *,
        gpu: int | None = None,
        gpus: Iterable[int] | None = None,
    ) -> None:
        """Loads parquet files into ``table_name``, registering it first when ``schema`` is given.

        The parquet files must contain every registered column name; columns are cast to the
        registered types and encoded as the registered ``ColumnEncoding`` asks while loading.

        ``residency`` is ``"device"`` or ``"host"``. Partitions rotate over ``gpus``. When neither
        ``gpu`` nor ``gpus`` is specified, loading uses the session's first GPU. Host partitions
        live on the CPU NUMA node near their assigned GPU and can be scanned by any participating
        GPU near that node. Device partitions live on their assigned GPU. Appending continues the
        rotation from the current partition count. Partition sizes still follow
        ``soft_row_limit``.

        For host residency, each rank of a cluster Session loads one consecutive run of the row
        groups, numbered across the ordered files of this call. The runs are balanced by row
        count, so each rank's rows are within one row group of an even split, and data stored in
        key order keeps contiguous keys on every rank. Every rank must supply the same files,
        schema, projection and soft row limit. Empty shards keep their registered schema. Supply
        shared input rather than rank-local file lists. Non-cluster sessions and device residency
        load every supplied row group.

        Loading temporarily routes the selected GPUs' default RMM allocations through this
        session's pools, including cuDF reader scratch buffers. Defaults are restored on return
        or failure. Session loads are serialized. Other threads must not allocate through or
        change these GPUs' default RMM resources during loading.

        ``gpu`` is a compatibility shorthand for a one-element group. Specify at most one of
        ``gpu`` and ``gpus``. Executing a complete scan requires covering every partition's home;
        cooperative execution uses explicit exchange plans over the selected GPU group.
        """
        if gpu is not None and gpus is not None:
            raise ValueError("Specify either gpu or gpus")
        selected_gpus = None if gpus is None else list(gpus)
        if selected_gpus is not None and (
            not selected_gpus or len(set(selected_gpus)) != len(selected_gpus)
        ):
            raise ValueError("gpus must be nonempty and contain no duplicates")
        if schema is not None:
            self.register_table(table_name, schema)
        self._core.load_parquet(
            table_name, [str(path) for path in paths], soft_row_limit, residency, gpu, selected_gpus
        )

    def table_partition_locations(self, table_name: str) -> list[dict[str, object]]:
        """Return each partition's host NUMA home, GPU, and whether any host home is unknown."""
        return self._core.table_partition_locations(table_name)

    def table_schema(self, table_name: str) -> list[tuple[str, object, object]]:
        """Returns ``(name, DataType, ColumnEncoding)`` triples, as :meth:`register_table` takes."""
        return self._core.table_schema(table_name)

    def table_storage_stats(self, table_name: str) -> TableStorageStats:
        """Returns retained payload bytes for an in-memory table and each column.

        Value and position-list sizes include every payload slot in their codec trees and any
        decoder-required padding. Allocator rounding is excluded. A shared buffer is attributed
        to each column referencing it.
        """
        return self._core.table_storage_stats(table_name)

    def compile_async(
        self, plan: PlanNode, *, exchange_layout: Literal["preserve", "dense"] | None = None
    ) -> PendingQuery:
        """Starts compiling ``plan`` to GPU code and returns without waiting for the code.

        The plan is validated and lowered before this returns, so a malformed plan raises here.
        Compiling and linking, which take nearly all of the time, continue on the session's
        compile threads. One Python thread can therefore keep several plans compiling at once.

        ``exchange_layout`` fixes the column shape of the chunks that broadcast and gather
        deliver. ``"dense"`` resolves position lists before those exchanges, so that runs can copy
        chunks between GPUs without copying the storage the lists point into. ``"preserve"``
        keeps the shape and makes runs borrow. Multi-rank sessions require ``"dense"``. Compiling
        with ``exchange_layout="preserve"`` across ranks raises ``NotImplementedError``. For a local
        or single-rank session, the default is ``"dense"`` if any pair of selected GPUs is
        connected only by PCIe, and ``"preserve"`` otherwise.

        Raises:
            RuntimeError: If the plan does not match the registered schemas, for example because
                it reads a column that its table does not have.
            NotImplementedError: If the plan uses a node or column encoding that cannot be
                compiled yet.
        """
        return PendingQuery(
            self,
            dbcompiler._native.compile_plan_async(self._core, plan._native, exchange_layout),
        )

    def compile(
        self, plan: PlanNode, *, exchange_layout: Literal["preserve", "dense"] | None = None
    ) -> CompiledQuery:
        """Compiles ``plan`` to GPU code and waits for it, like ``compile_async(plan).result()``."""
        return self.compile_async(plan, exchange_layout=exchange_layout).result()
