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

## The session is the ownership boundary

`Session` owns the catalog, one shared `NumaNodeRuntime` per used CPU NUMA node, and one core C++ `GPURuntime` for each enabled GPU. Each runtime owns its device pool, input cache, streams, events, and reusable workers. Result handles and exported Arrow/cudf data keep their native resources alive after the Python session is released.

`Session(gpus=[0, 1])` enables both GPUs. Omitting `gpus` preserves single-GPU use on the current CUDA device. Selected GPUs must be identical and support mutual peer access. Each GPU has its own pool, with the configured percentages applied separately. By default, each pool reserves 90% of that GPU's total memory.

`load_parquet(..., gpus=[0, 1])` places successive partitions round-robin over that ordered GPU group. Omitting the loading group uses the session's first GPU. Device input stays on the assigned GPU; with `residency="host"`, each partition has one copy on the CPU NUMA node near that GPU. Several selected GPUs near one node give that node several turns. Appending continues from the existing partition count. `gpu=1` remains a shorthand for `gpus=[1]`, and the two arguments are mutually exclusive. `session.table_partition_locations(name)` reports the recorded placement of each partition.

`compiled.execute(gpu=1, num_threads=4)` executes on GPU 1 with four nearby host workers and defaults to the session’s first GPU. Scans require all device input on that GPU and all host input on its nearby CPU node. Unknown host homes and incomplete input coverage fail before execution. A query uses one GPU for now; executing a complete scan over input spread across CPU NUMA nodes requires the later stage scheduler. Separate host threads can execute queries on different GPUs concurrently, while a runtime serves one query at a time. Plan nodes contain no GPU IDs.

Compilation links each unit once and prepares its binary on every enabled GPU. Switching execution between prepared GPUs does not compile or link again. `result.device` reports the producing GPU, `result.to_cudf()` converts on that GPU, and entry points restore the caller's previous CUDA device. Use that GPU's context when subsequently operating on the exported cudf frame. `session.cache_stats(gpu=1)` reports GPU 1's cache; omitting `gpu` selects the first runtime.

Tables have separate registration and loading concepts because compilation needs a schema, not data. `register_table()` is enough to make a plan type-checkable, so an application may compile after registering a schema but before loading its data. `load_parquet()` is the convenience path for the in-memory benchmarks that optionally registers a schema and then populates the table in the catalog. A build configured with `DBCOMPILER_ENABLE_PARQUET=ON` also provides `register_file_table()`: it validates NVCOMP-Parquet metadata but leaves the data on disk, and every execution streams one row group at a time through pinned host staging into device consumption. In the snippet above, `load_parquet()` first registers status and price in the session catalog, then loads their data.

This separation is also why a compiled query belongs to a session even though generated code is data-independent: execution still needs the session's catalog and allocation policy.

`load_parquet(residency=...)` stores the table in `"device"` memory by default. `"host"` uses device-accessible host memory backed by transparent huge pages; scratch allocations remain on the device.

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

The `sum()`, `avg()`, `min()`, `max()`, and `count()` helpers create aggregate descriptors rather than ordinary expressions. `count()` represents `COUNT(*)` and therefore has no input expression. MIN and MAX currently accept non-nullable DECIMAL64 and preserve its scale. Expressions and aggregates can be named with `.alias(name)` to be used with `node.column(name)` later. An unnamed output remains addressable by its zero-based position.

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

`CompiledQuery.execute()` creates fresh execution state each time. This has three useful consequences:

- A benchmark can report compilation and execution separately.
- One compiled query can run repeatedly without retaining mutable state from an earlier execution.
- Run-specific tuning such as the worker-thread count can change between executions without recompiling.

The Python call synchronizes the selected runtime's streams before returning, so wall-clock timing around `execute()` includes the completed GPU work. `execute(num_threads=N)` uses the runtime's pooled worker threads and CUDA streams to pull morsels concurrently. For NVCOMP-Parquet this overlaps row-group reads, host-to-device copies, decompression, and downstream operators.

The distinction follows a general design rule: a setting belongs to compilation when changing it could change the generated program's code, and it belongs to execution when it only changes how a particular run uses the machine.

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
