# Query Runtime: Compilation, Execution, and Operator Lifetime

This document describes the design of the query runtime layer that sits between the plan AST and the operator pipelines: how a plan becomes a reusable compiled artifact, how one run of that artifact is orchestrated, and — the central problem — how operator lifetime is managed when late-materialized data makes tables reference storage owned by operators in other pipelines.

The driver in `include/dbcompiler/runtime/driver.hpp` separates the compiled query from each execution and uses an explicit physical-pipeline builder to lower scans, filters, joins, aggregations, and sorts. The compiled pipelines record both the earlier endpoints needed during execution and the storage retained by completed sinks. At deterministic pipeline boundaries, the runtime destroys unreachable endpoints and can discard a join build's lookup structures when only retained row storage still requires the endpoint.

## Motivation

The hand-written C++ queries (`queries/*.cpp`) manage operator lifetime implicitly: every operator is a local variable in `main()`, so everything trivially outlives everything else. That is correct but has two costs. First, it is not reusable — each query re-implements orchestration, which is what the plan driver exists to centralize. Second, it holds every operator's state until the end of the query, even when a join build table or hash map is dead weight after its last consumer finishes. On large inputs that is real device memory held for no reason.

The lifetime problem is not hypothetical bookkeeping; it is written into the operator contracts. DBCompiler uses late materialization: a filter or join probe emits tables whose columns reference input data through position lists rather than copying, and join probe outputs reference build-side rows *in place*. `JoinBuildMultiChunkOperator` states it directly: build chunks are "referenced in place (never copied), so this operator must outlive consumption of any output composed over them." A table can therefore outlive its own pipeline while silently depending on an operator from an earlier one. The runtime's job is to make that dependency explicit, safe, and as short-lived as the data allows.

## The two-class split: program versus run

`CompiledQuery` is the immutable program. It owns everything that is expensive to produce and shareable across runs: the JIT-compiled code containers, the emitter metadata (aggregate state sizes, key mappings, output column types), the pipeline blueprint (which operators to construct, with which parameters, in which order), and the dependency-graph *template* described below, which depends only on the plan and is computed once at lowering time.

`QueryExecution` is one run of that program. It owns the per-run mutable state: the live operator instances (hash tables, stored chunks, match masks — all the heavyweight residue), the graph's runtime reference counts, and the intermediate tables in flight. It is created by `CompiledQuery::execute()`, holds a view of its compiled query's pipelines, and is destroyed when the run's result has been extracted and every pipeline swept.

Which parameters land on which side follows one rule: **the blueprint holds what the compiled code requires to be correct; the run holds the optimal parameters for one execution.** A groupby's preload column set is baked into its emitted fragments, so it belongs to the program — it travels with the fragment sources into the code container, and every operator made from the blueprint stages what the container records rather than taking a set of its own. Worker-thread count, the CUDA stream, and the memory resource change nothing about the generated code; they trade throughput against footprint for one particular execution, so they belong to the run.

Scan morsel granularity is instead a property of the catalog data: an in-memory scan emits one catalog partition at a time, while a file-backed scan emits one Parquet row group at a time. A plan may be compiled before any partitions are loaded and `execute` may receive a different compatible catalog than `compile_plan` saw, so that catalog — not the compiled program or execution options — determines the scan granularity.

The relationship is one-to-many: compile once, run any number of times, sequentially (the benchmarking loop) or concurrently on different streams (code containers are shareable across operator instances; the catalog is read-only during execution). Folding run state into `CompiledQuery` would break exactly these properties — it would make the compiled object single-flight, let one run's residue linger into the next, and blur the contract that each execution constructs fresh operators. Keeping the run state in its own object also gives failure handling for free: if a pipeline throws mid-query, the execution object's destructor unwinds all surviving pipelines by plain RAII.

`QueryExecution` is deliberately not part of the public API. Because results that escape a run are always self-contained (see below), no caller needs to keep an execution alive after `execute()` returns. It becomes a public type only if the runtime later grows async or stepped execution — a decision that can be deferred without breaking anything, and one that never affects the Python wrapper, whose surface stays `compile(plan)` / `execute()`.

## Lifetime is tracked per pipeline, not per operator

The design relies on one structural fact: **only pipeline sinks own storage that emitted tables may borrow after pipeline completion.** Sources emit views of caller-owned Catalog storage. A streaming operator may retain private state through drain/finalize, but its outputs own their storage, preserve input provenance, or borrow an earlier pipeline sink; they never borrow storage owned by the streaming operator itself.

This licenses a major simplification: the unit of lifetime management is the *pipeline*, not the operator. A pipeline's persistent residue is exactly its sink's state, so the runtime tracks a handful of pipeline nodes instead of a graph over every operator. Once a pipeline has drained and finalized, `QueryExecution` destroys its source and streaming operators and retains only the sink endpoint for later consumers.

Lowering is the single source of truth for storage ownership. Per-column provenance travels beside each `ColumnDescriptor`, allowing projection to preserve the corresponding edges and selected materialization to cut only the edges for columns it actually resolves. Whenever an operator reads storage owned by an earlier pipeline, lowering also adds that owner to the current pipeline's execution dependencies. When a completed sink keeps borrowed views, lowering records the same owners as retained provenance dependencies. The physical pipeline builder validates that every recorded dependency names an earlier completed pipeline.

## Two dependency lifetimes

A compiled pipeline can depend on an earlier pipeline for either of two durations. The distinction is based on when the dependency ends, not on whether the consumer reaches the data through an endpoint method or a table view:

- An **execution dependency** keeps the earlier endpoint alive until the consuming pipeline has executed, drained, and finalized. It covers endpoint access, such as probing a join build, and reads from input buffers owned by that endpoint.
- A **retained provenance dependency** keeps the earlier endpoint alive after the consuming pipeline finishes because the consumer's sink stored table views into the earlier endpoint's buffers. It ends when the consuming endpoint is destroyed.

The same owner can appear in both categories. A join-build sink that receives borrowed rows reads those rows while building its hash table, then keeps the rows in its buffered chunks. Its execution dependency ends when the build pipeline completes; its retained provenance dependency remains with the completed build endpoint. The runtime therefore counts the categories separately rather than removing an ID that occurs in both lists.

A cached scan buffer is owned by the scan pipeline's per-run pin set. Lowering therefore records the scan pipeline as the buffer's storage owner. Self-dependencies are omitted because a pipeline retains its own state; downstream borrowers receive a normal dependency on the scan, keeping the pin alive until the last borrower is gone.

Each operator blueprint reports the earlier endpoints and storage owners it may use while its pipeline is constructed, executed, drained, or finalized. Lowering obtains storage owners from the per-column provenance carried beside each `ColumnDescriptor`, and the physical builder deduplicates the union of those declarations for the pipeline. If the terminal sink keeps borrowed storage, lowering also records the owners as retained provenance. All dependencies are determined during lowering and must refer to completed pipelines with smaller IDs; execution changes only the corresponding counters.

## Deterministic destruction at pipeline boundaries

After a pipeline drains and finalizes, `QueryExecution` releases its execution dependencies and sweeps completed endpoints in descending pipeline-ID order. Draining is intra-pipeline: operators are visited source to sink, and each drained table passes through the remaining not-yet-drained suffix before its producer finalizes. An endpoint with no incoming execution or retained dependencies can then be destroyed. Destruction releases the endpoint's own retained provenance dependencies, which may make an earlier owner reclaimable during the same sweep.

If no execution dependency remains but retained storage or an unextracted final result still prevents destruction, the runtime calls `release_execution_state()` once. The default implementation preserves everything; a join build releases its hash table and Bloom filter while keeping its buffered or concatenated build rows valid. This decision is conservative at endpoint granularity: any remaining execution dependency blocks the hook, including a build-left emitter that still calls the build endpoint only to read chunks. Distinguishing lookup users from chunk readers would require finer-grained dependency declarations.

All lifetime decisions occur after the pipeline driver's execution and finalization calls return. The runtime never changes endpoint lifetime from the per-chunk path, so the tracker needs no hot-path synchronization. Reclaiming within a pipeline would require finer-grained references and concurrent cleanup for a smaller memory-lifetime reduction.

## Escaping results are always self-contained

Any table that leaves a run — returned to a C++ caller or handed to the Python wrapper — must depend on nothing but the catalog, or nothing at all. Sinks that materialize their output, such as global group-by, satisfy this directly. Global sort needs special handling because concatenating multiple chunks creates owning buffers while the single-chunk path can pass its input through unchanged. Lowering records every operator-owned input buffer as an execution dependency of the sort pipeline so it remains valid through finalization, and configures the single-chunk path to gather those columns. STRING columns also gather their variable-length bytes and rewrite their views. Compilation clears provenance only after both runtime paths are known to produce independent output and rejects any root whose final per-column provenance is non-empty.

Cached input follows the same final-result rule. Its provenance names the scan pipeline, so a result cannot escape while it still points into the cache. Sinks clear that dependency when they gather independent output.

This invariant is what keeps the Python story sane. A Python result handle pins only the session (catalog and memory pool), never engine internals; the alternative — result handles co-owning execution state — would let a forgotten Python variable silently pin a multi-gigabyte hash table until garbage collection happens to run. Inside a run, materializing a fixed-width column can end a provenance dependency, trading one copy now for releasing a large build table sooner. STRING is deliberately conservative: resolving its fixed-width StringView words changes layout but keeps the whole-column dependency until an operator explicitly gathers varlen too. Per-buffer provenance could release the data owner more precisely, but is not required for correctness.

## Layering over the chunk drivers

`execute_single_thread` and `execute_multi_thread` (`include/dbcompiler/runtime/execute.hpp`) are pure intra-pipeline mechanism: they borrow an already-constructed `[source, streaming..., sink]` span, pull normal chunks through it, then drain and finalize operators from source to sink. A drain output resumes at the following operator instead of restarting from the source. The drivers own nothing and know nothing about other pipelines. `QueryExecution::run()` is the inter-pipeline layer above them: it walks pipelines in dependency order, lazily constructs each pipeline's operators (wiring pointers to surviving residues from earlier pipelines), dispatches to a chunk driver, and performs the boundary sweep when the driver returns.

Single- versus multi-threaded is a per-pipeline choice, as the hand-written queries already demonstrate — a scan-and-decompress pipeline benefits where a small build pipeline does not. By the rule above it is a run parameter, not a compiled-in one: thread count is a property of the machine, and the same compiled query should be runnable on a busy host and an idle one without recompiling. The blueprint may still record which driver *suits* each pipeline, since that judgement follows from the plan's shape, but the run decides, and it may override.

One known cliff is recorded here so it stays a decision rather than a surprise: `execute_multi_thread` serializes whole calls on a process-wide mutex, which is irrelevant to a sequential `run()` but rules out executing independent pipelines concurrently (for example, two join builds in parallel). Lifting that would require reworking both the executor serialization and the boundary-sweep model, and is explicitly out of scope for this design.

## Example: resolving storage through a continuation

Suppose pipeline P owns column buffers, pipeline Q finishes with a result containing views into those buffers, and pipeline R transfers Q's result into a global group-by. Q has a retained provenance dependency on P because its completed sink still holds the views.

While R runs, its result emitter has an execution dependency on Q, and the operators that read the transferred rows have an execution dependency on P supplied from the rows' per-column provenance. R does not call P's endpoint; the dependency exists because it reads P's storage. When R finishes, its group-by result is independent and both execution dependencies end. The sweep can then destroy Q, release Q's retained dependency on P, and reclaim P once no other consumer remains.
