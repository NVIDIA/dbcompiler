# Python Interface

The Python interface makes DBCompiler's query compiler usable from Python without creating a second query engine. Python describes a typed query plan and manages its inputs; the existing C++ runtime validates that plan, compiles GPU code, and executes it. This division keeps Python convenient for experimentation and benchmarking while preserving the behavior of the C++ engine.

The interface is intentionally plan-oriented rather than DataFrame-oriented. Building a plan records what a query means without doing work immediately. The same plan can then be compiled once and executed repeatedly, making compilation cost visible and allowing callers to benchmark or retune execution without regenerating code.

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

When a plan node consumes an expression, Python converts that tree to the immutable C++ representation with every column reference scoped to the plan node's immediate input, so the compiler can reason about the entire query.

## The session is the ownership boundary

`Session` groups the state that must agree for the lifetime of a query: the catalog schema and data, JIT initialization, the CUDA stream, and the device memory resource. Making that state explicit avoids process-wide catalogs and hidden allocator choices, and it gives every compiled query and result a clear owner.

A session reserves an RMM device pool when it is created. By default, the initial pool uses 50% of free device memory and can grow as needed; the remaining headroom allows libraries such as cudf to coexist in the same process. The session must outlive its compiled queries, result handles, and cudf objects backed by its allocations.

Tables have separate registration and loading concepts because compilation needs a schema, not data. `register_table()` is enough to make a plan type-checkable, so an application may compile after registering a schema but before loading its data. `load_parquet()` is the convenience path that optionally registers a schema and then populates the table.

This separation is also why a compiled query belongs to a session even though generated code is data-independent: execution still needs the session's catalog and allocation policy.

## Plan nodes own named, typed output schemas

`TableScanNode` carries the typed projection it produces. The projection documents which columns are available above the scan, prevents accidental reads of unrelated data, and fixes their order for the expression tree.

`node.column(name)` resolves a unique output name to a typed positional reference, while `node.column(index)` addresses any output by its zero-based position. Names are optional and may be duplicated; missing names raise `KeyError`, ambiguous names raise `ValueError`, and positions remain available in both cases.

A column reference belongs to the node that created it. Each operator accepts references only from its immediate input, so an expression cannot accidentally bypass an intervening filter, join, or aggregation even when the ancestor happens to have a column at the same position and with the same type. Unary operators accept one input scope. Semi, anti, and inner joins accept left keys from their left input and right keys from their right input. Their `residual_predicate` may reference either or both immediate inputs.

Resolution in Python is a convenience and an early correctness check, not a trust boundary. Compilation resolves scan names against the catalog again and validates every positional reference and exact type before GPU execution.

Projections are currently explicit rather than inferred from expressions. This makes data access easy to audit and avoids hiding a planner pass behind the Python API. Automatic minimal projection can be added later without changing the meaning of existing plans.

`ProjectNode(input, columns)` selects or reorders output columns, using the same name-or-position syntax as `column()`. A project is logically explicit, but lowering can push one directly into a join so an unused build column is never buffered. `MaterializeNode(input, columns)` is the corresponding streaming storage-layout hint: it preserves the complete input schema and resolves only the named columns. For example, `dense_matches = dbc.MaterializeNode(matches, ["orderpriority"])` resolves that column at this boundary while leaving every other output late-materialized. `ReusableMaterializeNode(input)` is an explicit pipeline and sharing boundary: reuse that exact node object in multiple parents to evaluate its input once per execution and give each parent an independent borrowing stream over the materialized chunks.

## Expressions are typed query nodes

Python operators such as `+`, `<=`, `&`, and `|` construct expression nodes. They do not evaluate data or apply Python's coercion rules. Each operation asks the C++ engine for its result type immediately, so a type mismatch is reported where the expression is written. Native expression construction is deferred until a plan node consumes the expression, when join input sides and immediate-input ownership are known; the C++ constructors repeat the same checks as a backstop.

Literal helpers make storage semantics visible. A plain Python integer used in an expression becomes an `INT32` literal; `lit_int64()`, `lit_date()`, and `lit_decimal64()` select meanings that Python's `int` type cannot express on its own. In particular, a decimal literal takes a raw integer and a scale, matching DBCompiler's fixed-point representation and avoiding an implicit floating-point conversion. Python strings become typed `STRING` literals. String expressions support `==`, `!=`, and literal search methods including `part.column("p_name").contains("green")`, `.starts_with("forest")`, and `.ends_with("BRASS")`. `cast_decimal64(expression, scale)` converts non-nullable INT32 or INT64 from scale zero and rescales non-nullable DECIMAL64; downscaling truncates toward zero and scale changes are limited to 18 decimal places. `if_then_else(condition, then_value, else_value)` lazily selects one of two matching non-nullable fixed-width expressions; compound conditions and the selected branch retain short-circuit evaluation.

The `sum()`, `avg()`, `min()`, `max()`, and `count()` helpers create aggregate descriptors rather than ordinary expressions. `count()` represents `COUNT(*)` and therefore has no input expression. MIN and MAX currently accept non-nullable DECIMAL64 and preserve its scale. Expressions and aggregates can be named with `.alias(name)`; an unnamed output remains addressable by its zero-based position.

The Python classes deliberately add syntax rather than semantics. Type promotion, null behavior, decimal scale rules, and supported operations remain C++ engine decisions. Keeping one source of truth prevents Python and C++ queries from silently disagreeing.

## Compilation and execution are separate

`Session.compile(plan)` validates the plan and performs the expensive JIT work. The resulting `CompiledQuery` is a program, not a partially completed execution: it contains generated code and reusable metadata, but no table contents or mutable state from a run.

`CompiledQuery.execute()` creates fresh execution state each time. This has three useful consequences:

- A benchmark can report compilation and execution separately.
- One compiled query can run repeatedly without retaining mutable state from an earlier execution.
- Run-specific tuning, currently the scan chunk size, can change between executions without recompiling.

The Python call synchronizes the session's stream before returning, so wall-clock timing around `execute()` includes the completed GPU work. Conversion to a Python analytics object remains separate from that timing.

The distinction follows a general design rule: a setting belongs to compilation when changing it could change the generated program's correctness, and it belongs to execution when it only changes how a particular run uses the machine.

## Results stay on the GPU until requested

Execution returns a `dbcompiler.Table` instead of eagerly constructing a `cudf.DataFrame`. This preserves the engine's native result, avoids imposing cudf conversion on callers that only need execution timing, and keeps the boundary usable by future consumers.

`Table.to_cudf()` transfers the result's device buffers to cudf without a host round trip. Ownership moves with those buffers, so conversion is intentionally one-shot: a converted handle reports itself spent, and using it again raises rather than returning an empty result that could pass for a real one. Each call to `execute()` returns a new handle.

Plan nodes record optional output names alongside their types and positions. Direct column expressions retain their input name, while `.alias(name)` names a computed expression or aggregate. `PlanNode.result_column_names` preserves unique names and assigns `column0`, `column1`, and so on to unnamed or duplicate outputs for conversion to cudf.

## Layering

The interface has three responsibilities with deliberately narrow boundaries:

- The pure-Python package provides the `Session` facade, named output schemas, column resolution, a typed expression-description layer, conversion to bound expression nodes, aggregate helpers, and cudf handoff.
- The extension binds typed plans and engine-owned objects. It contains no query-lowering policy.
- The C++ plan driver validates, compiles, and executes plans for both Python and native callers.

Keeping lowering in C++ is the central design choice. Supporting a new plan node should extend the shared driver first; Python should only expose that capability and make it pleasant to express. Otherwise, native and Python queries would acquire different optimization, validation, and failure behavior.

The binding is similarly kept thin so Python ergonomics can evolve without changing engine ownership. Named output schemas and column lookup are Python concerns, while aggregate result types and every other semantic type rule remain C++ compiler decisions.
