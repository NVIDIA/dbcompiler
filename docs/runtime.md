# Query Runtime: Compilation, Execution, and Operator Lifetime

This document describes the design of the query runtime layer that sits between the plan AST and the operator pipelines: how a plan becomes a reusable compiled artifact, how one run of that artifact is orchestrated, and — the central problem — how operator lifetime is managed when late-materialized data makes tables reference storage owned by operators in other pipelines.

The driver in `include/dbcompiler/runtime/driver.hpp` already separates the compiled query from the run and already thinks in pipelines. What it does not yet do is track which pipeline depends on which — with only scans and aggregations to translate, a query is a single pipeline and the question does not arise, so every operator is simply kept until the run finishes. Joins are what make the question unavoidable, and the rest of this document is about answering it before then.

## Motivation

The hand-written C++ queries (`queries/*.cpp`) manage operator lifetime implicitly: every operator is a local variable in `main()`, so everything trivially outlives everything else. That is correct but has two costs. First, it is not reusable — each query re-implements orchestration, which is what the plan driver exists to centralize. Second, it holds every operator's state until the end of the query, even when a join build table or hash map is dead weight after its last consumer finishes. On large inputs that is real device memory held for no reason.

The lifetime problem is not hypothetical bookkeeping; it is written into the operator contracts. DBCompiler uses late materialization: a filter or join probe emits tables whose columns reference input data through position lists rather than copying, and join probe outputs reference build-side rows *in place*. `JoinBuildMultiChunkOperator` states it directly: build chunks are "referenced in place (never copied), so this operator must outlive consumption of any output composed over them." A table can therefore outlive its own pipeline while silently depending on an operator from an earlier one. The runtime's job is to make that dependency explicit, safe, and as short-lived as the data allows.

## The two-class split: program versus run

`CompiledQuery` is the immutable program. It owns everything that is expensive to produce and shareable across runs: the JIT-compiled code containers, the emitter metadata (aggregate state sizes, key mappings, output column types), the pipeline blueprint (which operators to construct, with which parameters, in which order), and the dependency-graph *template* described below, which depends only on the plan and is computed once at lowering time.

`QueryExecution` is one run of that program. It owns the per-run mutable state: the live operator instances (hash tables, stored chunks, match masks — all the heavyweight residue), the graph's runtime reference counts, and the intermediate tables in flight. It is created by `CompiledQuery::execute()`, holds a const reference to its compiled query, and is destroyed when the run's result has been extracted and every pipeline swept.

Which parameters land on which side follows one rule: **the blueprint holds what the compiled code requires to be correct; the run holds what the machine and the data make optimal.** A groupby's preload column set is baked into its emitted fragments, so constructing the operator with a different set miscompiles the reads — that belongs to the program. Scan chunk size, worker-thread count, the CUDA stream, and the memory resource change nothing about the generated code; they trade throughput against footprint for one particular execution, and they belong to the run. The rule is not merely tidy: a plan may be compiled before a single partition is loaded, and `execute` may be handed a different catalog than `compile_plan` saw, so the compiler genuinely cannot know the data sizes that make a chunk size good.

The relationship is one-to-many: compile once, run any number of times, sequentially (the benchmarking loop) or concurrently on different streams (code containers are shareable across operator instances; the catalog is read-only during execution). Folding run state into `CompiledQuery` would break exactly these properties — it would make the compiled object single-flight, let one run's residue linger into the next, and blur the contract that each execution constructs fresh operators. Keeping the run state in its own object also gives failure handling for free: if a pipeline throws mid-query, the execution object's destructor unwinds all surviving pipelines by plain RAII.

`QueryExecution` is deliberately not part of the public API. Because results that escape a run are always self-contained (see below), no caller needs to keep an execution alive after `execute()` returns. It becomes a public type only if the runtime later grows async or stepped execution — a decision that can be deferred without breaking anything, and one that never affects the Python wrapper, whose surface stays `compile(plan)` / `execute()`.

## Lifetime is tracked per pipeline, not per operator

The design rests on one structural fact about today's operator set: **only pipeline sinks own storage that other tables reference in place.** Source operators emit views of Catalog storage, so their outputs depend on the catalog (owned by the caller), not on the operator. Streaming operators — filter, project, local groupby, join probes — keep their mutable buffers local to `execute()`; their outputs either own fresh buffers, pass through their input's dependencies, or reference some *other* pipeline's sink. Nothing ever depends on a streaming operator or a source after its pipeline drains.

This licenses a major simplification: the unit of lifetime management is the *pipeline*, not the operator. A pipeline's persistent residue is exactly its sink's state, so the runtime tracks a handful of pipeline nodes instead of a graph over every operator. The non-sink operators of a drained pipeline are configuration structs holding no device memory; keeping them grouped with their sink and destroying the whole pipeline at once costs nothing that matters.

Because the whole scheme rests on that structural fact, it is promoted from observation to enforced contract: every operator declares its output provenance (self-contained, pass-through, or references-operator-state), and lowering asserts that operator-state references and stateful residue occur only at sink positions. An operator that later changes from copying to referencing in place then fails loudly at lowering time instead of becoming a use-after-free.

## The dependency graph: execution edges and provenance edges

Cross-pipeline dependencies come in two kinds with genuinely different lifetimes, and the graph keeps them distinct:

- An **execution edge** means "pipeline Q reads pipeline P's state *while Q runs*" — a probe reading a build's hash map, an emit source reading a match mask. It is released the moment Q drains.
- A **provenance edge** means "tables produced by Q reference storage owned by P's sink *in place*" — probe outputs composed over build chunks. It is released only when the referencing data is resolved: materialized, gathered by an aggregation's finalize, or dropped.

Collapsing the two into one edge type fails in one direction or the other. Treating everything as provenance pins state too long: a match mask is only read during emit, and would otherwise be held until a downstream aggregation finalizes. Treating everything as execution frees too early: the build table would be destroyed at probe drain while stored chunks downstream still point into it. The distinction also enables a refinement that matters for memory: a build sink's residue splits into its hash map (execution-only, droppable at probe drain) and its build chunks (provenance, held until resolution) — so the large hash map can be released mid-query even though the chunks live on.

Both edge sets are known at lowering time. Execution edges are literally the constructor pointers the driver wires between operators; provenance edges fall out of a small static pass that propagates each operator's declared output provenance through the plan. Nothing about the graph is discovered at runtime; only the reference counts move.

## Deterministic destruction at pipeline boundaries

Destruction happens only at sweep points: after a pipeline has drained and its sink has finalized, the runtime releases that pipeline's execution edges and whatever provenance its sink resolved, then destroys every pipeline node whose reference count reached zero. Operators are never destroyed while any pipeline is executing, so the scheme needs no locking and behaves identically on every run.

The consequence is that a build pipeline dies at the boundary after the pipeline that resolved its last reference — typically mid-query, well before later joins or the final sort run — rather than at the end of the query as in the `main()`-scoped style. Releasing even earlier, mid-pipeline, is deliberately out of scope: it would require per-chunk reference counting on the hot path and destruction concurrent with running operators, to save at most the tail of one pipeline's runtime after the boundary sweeps have already freed the heavyweight state.

## Escaping results are always self-contained

Any table that leaves a run — returned to a C++ caller or handed to the Python wrapper — must depend on nothing but the catalog, or nothing at all. Sinks that already materialize (the global groupby gathers its string data into fresh buffers at finalize) satisfy this for free; for a plan whose final output would otherwise be late-materialized, the driver appends a materialize step before releasing the result.

This invariant is what keeps the Python story sane. A Python result handle pins only the session (catalog and memory pool), never engine internals; the alternative — result handles co-owning execution state — would let a forgotten Python variable silently pin a multi-gigabyte hash table until garbage collection happens to run. Inside a run, the same materialize mechanism doubles as an explicit memory knob: inserting a materialize at a pipeline boundary cuts a provenance edge early, trading one copy now for releasing a large build table sooner — a planner decision the graph makes visible instead of an accident of scoping.

## Layering over the chunk drivers

`execute_single_thread` and `execute_multi_thread` (`include/dbcompiler/runtime/execute.hpp`) are pure intra-pipeline mechanism: they borrow an already-constructed `[source, streaming..., sink]` span, pull chunks through it, and finalize every operator when the source is exhausted. They own nothing and know nothing about other pipelines. `QueryExecution::run()` is the inter-pipeline layer above them: it walks pipelines in dependency order, lazily constructs each pipeline's operators (wiring pointers to surviving residues from earlier pipelines), dispatches to a chunk driver, and performs the boundary sweep when the driver returns. The borrowed-span signatures are exactly the right ownership boundary; the chunk drivers need no changes.

Single- versus multi-threaded is a per-pipeline choice, as the hand-written queries already demonstrate — a scan-and-decompress pipeline benefits where a small build pipeline does not. By the rule above it is a run parameter, not a compiled-in one: thread count is a property of the machine, and the same compiled query should be runnable on a busy host and an idle one without recompiling. The blueprint may still record which driver *suits* each pipeline, since that judgement follows from the plan's shape, but the run decides, and it may override.

One known cliff is recorded here so it stays a decision rather than a surprise: `execute_multi_thread` serializes whole calls on a process-wide mutex, which is irrelevant to a sequential `run()` but rules out executing independent pipelines concurrently (for example, two join builds in parallel). Lifting that would require reworking both the executor serialization and the boundary-sweep model, and is explicitly out of scope for this design.
