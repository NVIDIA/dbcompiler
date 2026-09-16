# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Session facade: catalog management, plan compilation, execution, and cudf conversion."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TypedDict

import dbcompiler._native
from dbcompiler.plan import PlanNode

_default_soft_row_limit = 200_000_000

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
        capsules = self._core._arrow_device_capsules(
            self._session._core, column_names, row_limit
        )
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

    def execute(self, num_threads: int = 1) -> Table:
        """Execute the compiled query.

        This method synchronizes the CUDA stream before returning. The elapsed wall-clock time
        therefore includes all GPU work launched by the query.

        The scan morsel granularity is fixed when the data is loaded: in-memory tables emit one
        chunk per appended partition, and file-backed tables emit one chunk per Parquet row group.

        Args:
            num_threads: Number of worker threads that process chunks concurrently.

        Returns:
            A handle to the GPU-resident result table.
        """
        return Table(
            self._session,
            self._core.execute(self._session._core, num_threads),
        )


class Session:
    """Owns CUDA/JIT state, the device memory pool, the input cache, and the catalog.

    Compiled queries and result-table handles retain their session automatically. Keep the session
    alive until every cudf DataFrame exported from its results has been released.
    """

    __slots__ = ("_core",)

    def __init__(
        self,
        pool_percent_of_total_memory: int = 90,
        device_cache_percent_of_pool: int = 80,
        *,
        use_rmm_pool: bool = False,
    ):
        """Configure the device-memory pool and input-cache budget.

        Args:
            pool_percent_of_total_memory: Percentage of total device memory assigned to the session
                pool. The default leaves 10% for external allocators such as cudf.
            device_cache_percent_of_pool: Percentage of the session pool available to input buffers
                cached for :class:`~dbcompiler.plan.TableScanNode`. Set to 0 to disable caching.
                Pinned entries cannot be evicted, so this value must leave enough pool capacity for
                query scratch.
            use_rmm_pool: Use RMM's pool_memory_resource. The TPC-H runner enables this only for
                file input.
        """
        self._core = dbcompiler._native.Session(
            pool_percent_of_total_memory, device_cache_percent_of_pool, use_rmm_pool
        )

    def cache_stats(self) -> dict[str, int]:
        """Counters for the device input cache.

        ``hits``, ``misses``, ``evictions``, and ``fallbacks`` are cumulative.
        ``resident_bytes`` and ``num_entries`` report current occupancy.
        """
        return self._core.cache_stats()

    def register_table(self, table_name: str, schema: Iterable[SchemaEntry]) -> None:
        """Declares a table from :data:`SchemaEntry` columns."""
        self._core.register_table(table_name, list(schema))

    def unregister_table(self, table_name: str) -> None:
        """Removes a table and releases its catalog storage.

        Do not call this while a query is executing or while a result that borrows the table is
        alive. The operation synchronizes the session stream and invalidates the table's input-cache
        entries. Entries for other tables remain cached.
        """
        self._core.unregister_table(table_name)

    def register_file_table(
        self,
        table_name: str,
        schema: Iterable[SchemaEntry],
        paths: Iterable[str],
    ) -> None:
        """Declares a table whose data are file-backed (NVComp-Parquet).

        Registration parses and validates the file metadata. Every execution streams the files
        by row group and decompresses projected columns on the device. A declared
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
    ) -> None:
        """Loads parquet files into ``table_name``, registering it first when ``schema`` is given.

        The parquet files must contain every registered column name; columns are cast to the
        registered types and encoded as the registered ``ColumnEncoding`` asks while loading.

        ``residency`` is ``"device"`` or ``"host"``; a host-resident table lives in
        device-accessible host memory, which a query reads over the interconnect.
        """
        if schema is not None:
            self.register_table(table_name, schema)
        self._core.load_parquet(
            table_name, [str(path) for path in paths], soft_row_limit, residency
        )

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

    def compile(self, plan: PlanNode) -> CompiledQuery:
        """Lowers ``plan`` to JIT-compiled GPU code (see ``compile_plan`` in the C++ driver)."""
        return CompiledQuery(self, dbcompiler._native.compile_plan(self._core, plan._native))
