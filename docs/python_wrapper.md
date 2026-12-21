# Python Interface

The Python interface binds the query plan and the C++ runtime validates that plan, compiles GPU code, and executes it. This division keeps Python convenient for experimentation and benchmarking while preserving the behavior of the C++ engine. The interface is intentionally plan-oriented rather than early-evaluated. Building a plan records what a query means without doing work immediately. The same plan can then be compiled once and executed repeatedly, making compilation cost visible and allowing callers to benchmark or retune execution without regenerating code.

## Mental model

A query moves through five objects:

1. A `Session` owns the catalog and GPU resources shared by the query.
2. A `TableScanNode` identifies a catalog table and the columns the query may read.
3. Expressions and plan nodes describe the computation over those columns.
4. `Session.compile()` turns the plan into a reusable `CompiledQuery`.
5. `CompiledQuery.execute()` returns a GPU-resident `Table`, which can be transferred to cudf when Python needs to inspect or continue processing the result.

The following example groups orders by status and computes a total and row count:

```python
import dbcompiler as dbc

orders_schema = [
    ("status", dbc.int32()),
    ("price", dbc.decimal64(2)),
]

session = dbc.Session()
session.load_parquet("orders", paths=["orders.parquet"], schema=orders_schema)
scan = dbc.TableScanNode("orders", orders_schema)

aggregation = dbc.AggregationNode(
    input=scan,
    predicate=scan.column("price") > dbc.lit_decimal64(10_000, 2),
    keys=[scan.column("status")],
    aggregates=[
        dbc.sum(scan.column("price")).alias("total_price"),
        dbc.count().alias("order_count"),
    ],
)
plan = dbc.SortNode(aggregation, ["status"])

compiled = session.compile(plan)
result = compiled.execute()
frame = result.to_cudf(plan.result_column_names)
```

## Running SQL queries

After loading a table, use `Session.plan_sql()` to bind a SQL query to its catalog schema. The returned plan can be compiled once and executed repeatedly. For example, using the `orders` table above:

```python
plan = session.plan_sql("SELECT o.price AS amount FROM orders AS o WHERE o.status = 1")
compiled = session.compile(plan)
result = compiled.execute()
frame = result.to_cudf(plan.result_column_names)
```

The Python wrapper delegates parsing and binding to C++. The binder looks up registered tables in the session catalog and resolves column names, table aliases and CTEs within the query scope. It lowers equality joins, filtering, CASE, grouping, aggregate subqueries, ordering and top-N queries to the same plan nodes as the Python API. SQL support includes the 22 TPC-H queries. SUBSTRING uses one-based byte positions and constant bounds, as in the native expression API. Unsupported shapes such as joins without equality keys and LIMIT without ORDER BY raise `NotImplementedError`.

Prepare the local SQL files as described in [Run SQL queries](run_instructions.md#run-sql-queries), then run `queries.tpch_sql` from the repository root to check all 22 queries on one GPU. The script compares each result row in order with the corresponding Parquet reference. Pass the scale factor used to generate the references so Q11 uses the corresponding threshold.

```bash
python -m queries.tpch_sql dataset/datasets/sf100_chunk1g dataset/references --scale-factor 100
```

## The session is the ownership boundary

`Session` owns the catalog, one shared `NumaNodeRuntime` per used CPU NUMA node, and one core C++ `GPURuntime` for each enabled GPU. Each runtime owns its device pool, input cache, streams, events, and reusable workers. Result handles and exported Arrow/cudf data keep their native resources alive after the Python session is released.

`Session(gpus=[0, 1])` enables both GPUs. Omitting `gpus` preserves single-GPU use on the current CUDA device. Selected GPUs must be identical and support mutual peer access. Each GPU has its own pool, with the configured percentages applied separately. By default, each pool reserves 90% of that GPU's total memory.

`load_parquet(..., gpus=[0, 1])` places successive partitions round-robin over that ordered GPU group. Omitting the loading group uses the session's first GPU. Device input stays on the assigned GPU; with `residency="host"`, each partition has one copy on the CPU NUMA node near that GPU. Several selected GPUs near one node give that node several turns. Appending continues from the existing partition count. `gpu=1` remains a shorthand for `gpus=[1]`, and the two arguments are mutually exclusive. `session.table_partition_locations(name)` reports the recorded placement of each partition.

`compiled.execute(gpu=1, num_threads=4)` executes on GPU 1 with four nearby host workers. Omitting GPU selection uses the session’s first GPU. An explicit exchange plan can instead use `execute(gpus=[0, 1], num_instances=2, num_threads=8)`. Instance count defaults to the number of selected GPUs. A run requires at least one instance and one thread per selected GPU; instances and the total host-worker budget are assigned round-robin over the ordered GPU list. Scans claim only device-local input and host partitions on their nearby CPU node. Unknown host homes and incomplete input coverage fail before execution. Queries on disjoint GPU groups can execute concurrently, while each runtime serves one query at a time. Plan nodes contain no GPU IDs.

Compilation links each unit once and prepares its binary on every enabled GPU. Switching execution between prepared GPUs does not compile or link again. `result.device` reports the producing GPU, `result.to_cudf()` converts on that GPU, and entry points restore the caller's previous CUDA device. Use that GPU's context when subsequently operating on the exported cudf frame. `session.cache_stats(gpu=1)` reports GPU 1's cache; omitting `gpu` selects the first runtime.

Tables have separate registration and loading concepts because compilation needs a schema, not data. `register_table()` is enough to make a plan type-checkable, so an application may compile after registering a schema but before loading its data. `load_parquet()` is the convenience path for the in-memory benchmarks that optionally registers a schema and then populates the table in the catalog. `register_file_table()` validates the metadata and leaves the data on disk. Each execution streams one row group at a time to the GPU through pinned host memory. In the snippet above, `load_parquet()` first registers status and price in the session catalog, then loads their data.

This separation is also why a compiled query belongs to a session even though generated code is data-independent: execution still needs the session's catalog and allocation policy.

`load_parquet(residency=...)` stores the table in `"device"` memory by default. `"host"` uses device-accessible host memory backed by transparent huge pages; scratch allocations remain on the device.

## An explicit broadcast join

With `probe` and `build` loaded as host input over the session's two-GPU group, the physical plan can filter build rows, broadcast them, join locally, and gather the final rows:

```python
probe = dbc.TableScanNode("probe", [("key", dbc.int32()), ("value", dbc.int32())])
build_scan = dbc.TableScanNode("build", [("key", dbc.int32()), ("enabled", dbc.int32())])
filtered = dbc.FilterNode(build_scan, build_scan.column("enabled") > dbc.lit(0))
build = dbc.BroadcastNode(filtered)
joined = dbc.InnerJoinNode(
    probe, build,
    left_keys=[probe.column("key")],
    right_keys=[build.column("key")],
)
plan = dbc.ConcatenateNode(dbc.GatherNode(joined))
compiled = session.compile(plan)
result = compiled.execute(gpus=[0, 1], num_instances=2, num_threads=8)
frame = result.to_cudf(plan.result_column_names)
```

Each scan partitions work across instances, and each build instance receives every filtered build chunk. Probe rows are scanned once and use their instance's join build. Gather sends the joined rows to the first selected GPU, where `ConcatenateNode` returns them as one owning table with unspecified row order. Reversing `gpus` changes that output GPU; changing `num_instances` reuses the same compiled plan, including several instances per GPU. A broadcast source preserves chunks, while the join build performs its own concatenation. `MaterializeNode` can explicitly request receiver-local buffers when needed.

The physical plan supplies the communication choices. Lowering validates local operator contracts but does not infer row distribution or choose a communication strategy. Local operators process their own instance's rows.

`ShuffleNode` is a peer of `BroadcastNode` and `GatherNode`. Hash shuffle is a many-to-many exchange: every producer can send to every receiver, but each row goes to exactly one receiver. Both join inputs can therefore be co-partitioned instead of replicating one side:

```python
probe = dbc.TableScanNode("probe", probe_schema)
build = dbc.TableScanNode("build", build_schema)
probe = dbc.ShuffleNode(probe, dbc.HashPartitioner([probe.column("key")]))
build = dbc.ShuffleNode(build, dbc.HashPartitioner([build.column("key")]))
joined = dbc.InnerJoinNode(
    probe, build,
    left_keys=[probe.column("key")],
    right_keys=[build.column("key")],
)
result = session.compile(dbc.ConcatenateNode(dbc.GatherNode(joined))).execute(
    gpus=[0, 1], num_instances=4, num_hash_partitions=257
)
```

The runtime chooses the partition count independently of the compiled plan. Hash partition `p` is sent to instance `p % num_instances`, so equal keys meet even when `num_hash_partitions` and `num_instances` differ. The implementation stable-sorts compact `(partition ID, row index)` pairs by partition ID before gathering each partition into dense owning columns. This keeps payload writes contiguous, although gathering still performs indirect source reads. `SplitPartitioner()` instead gives every producer's complete input stream one near-equal contiguous piece per receiver, with piece sizes differing by at most one row. Split is for balancing value-independent work and does not co-locate equal keys. Both variants compact string data, produce self-contained output, and leave row order across producers and chunks unspecified. Range partitioning is not implemented.

Materializing selected columns before broadcast lets the producer resolve them into dense buffers near their original host storage. Receivers can then copy the dense device values for their local join builds. Q10, Q15, Q18, and Q20 list their string columns in `MaterializeNode(..., compact_columns=...)` before their final gathers so that each producer copies only the character bytes of its selected rows along with their string values.

`SemiJoinNode` and `AntiJoinNode` accept `replicated_build=True` with `build_strategy=dbc.JoinBuildStrategy.BUILD_LEFT` and an immediate `BroadcastNode` as the left input. Each instance probes its partition of the right input. The emit stage ORs the match masks for each original left row, then selects matched rows for semi join or unmatched rows for anti join. Each selected original row is emitted once across all instances, including distinct rows with equal values. An empty right input preserves all left rows for anti join. Both ordinary and RLE probes support this mode.

The TPC-H plans in `queries/python/single_gpu/` and `queries/python/multi_gpu/` each cover Q1–22. In the multi-GPU plans, Q4 broadcasts filtered orders and combines per-row match masks before emitting each matching order once. Q21 broadcasts candidate lineitems for build-left anti and semi joins, combines their match masks across instances, and gathers supplier counts before the final aggregation and sort. Q1 and Q6 use ordinary aggregations around a gather to combine local sums and counts before any final arithmetic. Q19 broadcasts qualifying parts, while Q12 and Q14 broadcast qualifying lineitems. In each case, disjoint probe scans feed local aggregates, followed by gather and a final aggregation. Q2, Q15, and Q17 combine global minima, revenues, or quantity statistics before dependent joins. Q11 computes its threshold after combining part values. Q10 broadcasts merged revenue to disjoint customer scans.

The shared runner selects these plans with `--plan multi-gpu --gpus 0 1`. Existing query plans remain the default. `--num-instances` defaults to the selected GPU count and must provide at least one instance per selected GPU. The total `--num-threads` budget configures execution independently of the plan.

## Running across nodes

The same plans run across several nodes, with one Python process per node, called a rank. `scripts/launch_cluster.py` starts the ranks and describes each one through environment variables. `dbc.Cluster.from_environment()` reads them, and passing the cluster to `Session` makes the session join the other ranks once its GPUs exist:

```python
cluster = dbc.Cluster.from_environment()
session = dbc.Session(gpus=cluster.select_gpus([0, 1]), num_threads=8, cluster=cluster)
session.register_file_table("lineitem", schema, ["/data/lineitem.parquet"])
compiled = session.compile(plan)
result = compiled.execute(num_instances=8)
if cluster.rank == 0:
    frame = result.to_cudf(names)
```

Every rank runs the same script: it registers the same tables, file tables under the same paths, compiles the same plans, and executes them in the same order with the same arguments. Ranks check at their first barrier that their plans, options, and files agree. Rank 0 receives each result, and `execute` returns `None` on every other rank. The query runs on all of every rank's GPUs, so `execute` takes no `gpu` or `gpus`. `num_instances` and `num_hash_partitions` count across all ranks, and `num_threads` is this rank's budget. Each rank scans its own share of a file table's row groups, while an in-memory table holds what its rank loaded, and the rank scans all of it.

The default multi-rank VMM transport maps FABRIC pools for direct GPU reads and requires FABRIC support and IMEX authorization. To use NIXL, select `transport="nixl"`. NIXL requires the extension built with `DBCOMPILER_ENABLE_NIXL=ON` and a fixed GPU pool, which is registered once for network reads. With NIXL, the default `DevicePoolKind.AUTOMATIC` tries `RMM_FABRIC` and falls back to `RMM` on all ranks if any selected GPU lacks FABRIC support or authorization. It does not check NVLink connectivity, and other errors such as OOM do not trigger fallback. Explicit `RMM_FABRIC` never falls back; explicit `RMM` selects the ordinary cudaMalloc-backed pool. Every rank must contribute the same number of identical GPUs and select the same transport. NIXL ranks must list the same backends. `"UCX"` works on any machine, including two ranks that share a GPU, and `"LIBFABRIC"` reaches the full bandwidth of AWS EFA.

A multi-rank plan that would need one node to read another node's operators raises `NotImplementedError` with the exchange it needs. So does a plan with `StringToIdNode` or `IdToStringNode`, because each rank maintains its own dictionaries, and the same string can have different IDs on different ranks. If any rank fails, every rank raises, and the sessions must be created again. `Cluster.select_gpus` helps when several ranks share a host: local rank `L` takes the `L`-th group of `gpus_per_rank` GPUs.

For host-memory input, every rank calls `session.load_parquet("input", paths, schema=schema, residency="host", gpus=session.gpus)`. A cluster Session automatically assigns each row group to exactly one rank before reading data. Supply the same ordered paths and loading options on every rank, rather than pre-sharding the file lists. Non-cluster sessions and device residency load every supplied row group. Host loading uses the cuDF reader. Memory must fit both the retained host input and the GPU scratch needed to read and encode each chunk. `soft_row_limit` bounds chunk rows except for a single larger row group.

`queries/tpch.py` takes `--cluster`, `--cluster-transport`, `--nixl-backends`, and `--gpus-per-rank`, as [the run instructions](run_instructions.md#running-a-query-across-ranks) show. [The runtime documentation](runtime.md#running-across-nodes) describes how the ranks place instances and move chunks.

## A column's encoding is part of its schema

A schema entry is `(name, DataType)` for a plain column or `(name, DataType, ColumnEncoding)` for an encoded column. `load_parquet()` creates that encoding, and compilation uses the same declaration.

```python
schema = [
    ("l_shipdate", dbc.date(), dbc.ColumnEncoding(values="for_bitpack")),
    ("l_quantity", dbc.decimal64(2), dbc.ColumnEncoding(has_pos_list=True, codes="for_bitpack")),
]
session.load_parquet("lineitem", paths=["lineitem.parquet"], schema=schema)
```

Codec strings use the C++ notation, such as `"for_bitpack"` or `"rle(linear,plain)"`, and are parsed by C++. `Session.table_schema()` returns `(name, DataType, ColumnEncoding)` entries that can be passed back to `register_table()`.

`register_file_table()` currently accepts only plain schemas. Compilation decodes a column only as far as its consumers need and rejects an encoding no decode can serve them, naming the column and the consumer; supported combinations are listed in `docs/compression.md`.

## Column References

A column reference expression is specified by either `node.column(name)` or `node.column(index)`. `node.column(name)` resolves a unique output name to a positional reference, while `node.column(index)` addresses any output by its zero-based position. Names are optional and may be duplicated; missing names raise `KeyError`, ambiguous names raise `ValueError`, and positions remain available in both cases.

A column reference belongs to the node that created it. Each operator accepts references only from its immediate input, so an expression cannot accidentally bypass an intervening filter, join, or aggregation even when the ancestor happens to have a column at the same position and with the same type. Unary operators accept one input scope. Semi, anti, and inner joins accept left keys from their left input and right keys from their right input. Their `residual_predicate` may reference either or both immediate inputs.

Resolution in Python is a convenience and an early correctness check, not a trust boundary. Compilation resolves scan names against the catalog again and validates every positional reference and exact type before GPU execution.

## Expressions

Python operators such as `+`, `<=`, `&`, and `|` construct expression nodes. They do not evaluate data or apply Python's coercion rules. Each operation asks the C++ engine for its result type immediately, so a type mismatch is reported where the expression is written. Native expression construction is deferred until a plan node consumes the expression, when join input sides and immediate-input ownership are known; the C++ constructors repeat the same checks as a backstop.

Literal helpers make storage semantics visible.
- A plain Python integer used in an expression becomes an `INT32` literal. `lit_int64()`, `lit_date()`, and `lit_decimal64()` select meanings that Python's `int` type cannot express on its own. In particular, a decimal literal takes a raw integer and a scale, matching DBCompiler's fixed-point representation and avoiding an implicit floating-point conversion.
- Python strings become typed `STRING` literals. String expressions support `==`, `!=`, `.starts_with("forest")`, and `.ends_with("BRASS")`. `.substring(start, length)` returns up to `length` bytes from the one-based `start`, as in SQL. `.string_match("A", "B", "C")` matches case-sensitive literal byte sequences in order, like `%A%B%C%`, with no limit on the number of segments.
- `~expression` implements SQL `NOT` for a BOOL expression and preserves its nullability.
- `cast_decimal64(expression, scale)` converts non-nullable INT32 or INT64 from scale zero and rescales non-nullable DECIMAL64.
- `if_then_else(condition, then_value, else_value)` lazily selects one of two matching non-nullable fixed-width expressions.

The `sum()`, `avg()`, `min()`, `max()`, and `count()` helpers create aggregate descriptors rather than ordinary expressions. `count()` represents `COUNT(*)` and therefore has no input expression. MIN and MAX accept non-nullable DECIMAL64 or DECIMAL128 and preserve the width and scale. Expressions and aggregates can be named with `.alias(name)` to be used with `node.column(name)` later. An unnamed output remains addressable by its zero-based position.

The Python classes deliberately add syntax rather than semantics. Type promotion, null behavior, decimal scale rules, and supported operations remain C++ engine decisions. Keeping one source of truth prevents Python and C++ queries from silently disagreeing.

## Outer joins

`LeftOuterJoinNode` preserves left rows and makes right-side outputs nullable. `build_strategy` only selects the buffered input.

## GroupJoin strategies

`DistinctBuildKeyGroupJoinNode` groups a left outer join by its unique left keys. `group_keys` must match the join keys. It counts right-side matches and emits zero for unmatched left rows.

`GroupJoinStrategy.GENERIC` builds the preserved keys and updates their count states while scanning the non-preserved input. `GroupJoinStrategy.PREAGGREGATE` aggregates the non-preserved input into a packed key/state table and probes it with preserved rows, avoiding intermediate extraction and a second join table. `PREAGGREGATE` requires no residual predicate, exactly one COUNT aggregate, and non-nullable fixed-width equality keys whose total packed width does not exceed 64 bits.

`GENERIC` is the default; Q13 explicitly selects `PREAGGREGATE`. `preaggregate_hash_function` and `preaggregate_cardinality_upper_bound` tune only `PREAGGREGATE`. The upper-bound table must have at least as many rows as the non-preserved input has distinct equality keys; supplying it enables eager accumulation and sizes the packed table from the group bound instead of the raw input cardinality.

```python
customer_counts = dbc.DistinctBuildKeyGroupJoinNode(
    left=customer,
    right=qualifying_orders,
    left_keys=[customer.column("c_custkey")],
    right_keys=[qualifying_orders.column("o_custkey")],
    group_keys=[customer.column("c_custkey")],
    aggregates=[dbc.count(qualifying_orders.column("o_orderkey")).alias("c_count")],
    strategy=dbc.GroupJoinStrategy.PREAGGREGATE,
    preaggregate_hash_function=dbc.GroupbyHashFunction.IDENTITY,
    preaggregate_cardinality_upper_bound=customer,
)
```

## Compilation and execution are separate

`Session.compile(plan)` validates the plan and performs the JIT compilation. The resulting `CompiledQuery` is a program, not a completed execution: it contains generated code and reusable metadata, but no table contents or mutable state from a run.

Compiling has a quick part and a slow part. Validating and lowering the plan is quick, and it is the only part that reads the catalog. Compiling and linking the generated GPU code takes nearly all of the time. Each link runs on a single host thread, so one query keeps only a few cores busy. `Session.compile_async(plan)` finishes the quick part before it returns, so a malformed plan raises there. It then returns a `PendingQuery` while the slow part continues in the background. `PendingQuery.done()` reports whether compilation has finished without waiting. `PendingQuery.result()` waits, loads the code on every enabled GPU, and returns the `CompiledQuery`. It releases the GIL while it waits.

Starting several compilations before waiting on any of them keeps more cores busy, and one Python thread is enough:

```python
pending = [session.compile_async(plan) for plan in plans]
compiled = [query.result() for query in pending]
```

All of a session's compilations share one pool of host threads, so compiling many plans at once does not start more threads than the pool allows. `Session(compile_threads=N)` limits the pool to `N` threads. By default, it has one thread per hardware thread. Dropping a `PendingQuery` without calling `result()` blocks until its compilation finishes.

`CompiledQuery.execute()` creates fresh execution state each time. This has three useful consequences:

- A benchmark can report compilation and execution separately.
- One compiled query can run repeatedly without retaining mutable state from an earlier execution.
- Run-specific tuning such as the worker-thread count can change between executions without recompiling.

The Python call synchronizes the selected runtime's streams before returning, so wall-clock timing around `execute()` includes the completed GPU work. `execute(num_threads=N)` uses the runtime's pooled worker threads and CUDA streams to pull morsels concurrently. For file-backed tables this overlaps row-group reads, host-to-device copies, decompression, and downstream operators.

The distinction follows a general design rule: a setting belongs to compilation when changing it could change the generated program's code, and it belongs to execution when it only changes how a particular run uses the machine.

## Profiling timed TPC-H executions

The TPC-H runner marks the complete timed execution loop with the NVTX range `Timed TPC-H Q<number>` in the `DBCompiler` domain. Each execution keeps its nested `Run TPC-H Q<number>` range and its one-based run number as the payload. The outer range starts after session setup, input loading, and compilation, and ends before result conversion and verification. Each `execute()` call waits for the selected GPUs' work to finish before its range closes.

With Nsight Systems installed, use [NVTX capture control](https://docs.nvidia.com/nsight-systems/UserGuide/#profiling-from-the-cli) to collect all timed runs in one report:

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=nvtx --nvtx-capture='Timed TPC-H Q14@DBCompiler' \
  --capture-range-end=stop --output=q14-timed \
  python queries/tpch.py 14 ~/dataset/sf1k_chunk1g ~/dataset/sf1k_reference \
    --plan multi-gpu --gpus 0 1 --input-location host --compression compressed \
    --scan-chunk-rows 50000000 --num-threads 8 --num-runs 5
```

This captures CUDA activity from the process's worker threads on both selected GPUs. Initialization and loading still run before capture begins. `--capture-range-end=stop` stops collection when the loop ends while allowing reference verification and cleanup to finish. All requested executions, including the first, are captured. Change `Q14` in the range selector when profiling a different query. CPU sampling and context-switch tracing are disabled in this example.

## TMA shared-memory staging

Plans can ask supported kernels to stage selected input columns in shared memory. `FilterNode` and computed `ProjectNode` use `preload_columns`; `InnerJoinNode` and `SingletonJoinNode` use `left_preload_columns`; and `AggregationNode` separates `mapping_preload_columns` for keys and predicates from `aggregate_preload_columns` for measures.

`SemiJoinNode` and `AntiJoinNode` expose both logical sides. `BUILD_RIGHT` may stage `left_preload_columns`, while `BUILD_LEFT` may stage `right_preload_columns`; columns on the build side are rejected. For `DistinctBuildKeyGroupJoinNode`, `GENERIC` likewise accepts staging only on its non-preserved probe side. `PREAGGREGATE` may stage aggregation inputs on the non-preserved side and probe keys on the preserved side.

Column names or positions are resolved against the corresponding input schema. `tile_rows` defaults to `dbc.DEFAULT_PRELOAD_TILE_ROWS` and must be a positive multiple of 128.

```python
totals = dbc.AggregationNode(
    input=filtered,
    keys=[filtered.column("l_returnflag")],
    aggregates=[dbc.sum(filtered.column("l_extendedprice"))],
    mapping_preload_columns=["l_returnflag"],
    aggregate_preload_columns=["l_extendedprice"],
    tile_rows=512,
)
```

Invalid, duplicate, unread, nullable, or non-stageable columns are rejected instead of silently ignored.

## Layering

The interface has three responsibilities with deliberately narrow boundaries:

- The pure-Python package provides the `Session` class, output schemas, column resolution, a typed expression-description layer, conversion to bound expression nodes, aggregate helpers, and cudf handoff.
- The extension binds typed plans and engine-owned objects.
- The C++ plan driver validates, compiles, and executes plans for both Python and native callers.

Keeping lowering in C++ is the central design choice. Supporting a new plan node should extend the C++ driver first. Python should only expose that capability and make it pleasant to express. Otherwise, native and Python queries would acquire different optimization, validation, and failure behavior.
