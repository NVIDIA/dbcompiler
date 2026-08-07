# JIT Compilation

DBCompiler uses runtime code generation to remove runtime type dispatches and fuse expression evaluations into operator kernels. Two approaches fit under this umbrella:

1. **Precompiled kernels with runtime logic (current).** The kernel control flow (e.g. hash map) is compiled ahead of time to LTO-IR and shipped as object files. Runtime JIT compilation fragments (predicates, hashers, comparators, aggregation functions) are compiled at runtime via NVRTC or libNVVM and linked with the precompiled kernels using nvJitLink.
2. **Whole-operator fusion (future work).** Multiple operators along a pipeline segment are emitted as a single GPU kernel compiled from scratch at runtime, eliminating intermediate materialization between operators.

The sections below describe the precompiled-kernel approach in detail. See [Operators](operators.md) for how this fits into the execution model.

## Ahead-of-time: kernel LTO-IR objects

Each operator has one or more `.cu` kernel files that are compiled to LTO-IR object files at build time by CMake. These kernels declare `extern "C" __device__` function stubs for the runtime JIT compilation fragments and call them as needed. For example, the filter kernel declares:

```cuda
extern "C" __device__ uint32_t filter_predicate(
    ColumnLayout const* cols, void const* shared_base, SizeType local_idx, SizeType global_idx);
```

This dual-index ABI allows buffers staged into the shared-memory tile read at `local_idx`, everything else from global memory at `global_idx`, and `ColumnLayout` carries the per-buffer compression metadata so the fragment can decode bitpacked data in place. The kernel itself handles tile iteration, TMA staging, warp-level ballot, and atomic output compaction. It calls `filter_predicate()` per row but does not define it -- that symbol is resolved at link time. Zero means false and any nonzero value means true.

LLVM-backed Boolean fragments use a 32-bit result at the external boundary even though LLVM represents their internal conditions as `i1`. libNVVM and nvcc/NVRTC lower a C++ `bool` boundary differently enough that an `i1` definition linked to an nvcc-built declaration can remain an out-of-line indirect call under LTO. Using an exact 32-bit ABI on every producer and consumer lets nvJitLink inline the fragment; LLVM emitters zero-extend only the final result.

## Authoring fragments: FragmentBuilder

Fragment sources are generated, not hand-written. `FragmentBuilder` (`include/dbcompiler/codegen/fragment_builder.hpp`) emits the `extern "C"` wrapper, the includes, and one typed local per column the fragment reads; the caller supplies only the body, as verbatim CUDA over those locals. This keeps slot indices, element casts, staging, and codec decoding out of query code:

```cpp
FragmentBuilder{FragmentKind::filter_predicate}
  .set_columns(FragmentSide::primary, descriptors, preload_columns)
  .bind("shipdate", 6)
  .set_body("  return shipdate <= 10471;")
  .render("filter_predicate.cu");
```

How a column is reached -- which `ColumnLayout` slot, from the staged tile or global memory, decoded or read directly, gathered through a position list or not -- is resolved from its `ColumnDescriptor` by `resolve_access` (`include/dbcompiler/codegen/access_plan.hpp`). That same routing core backs the LLVM backend's `DualIndexAccess`, so the IR and source-text paths cannot derive access differently for the same column. Because fragments are compiled per query after the schema is known, all of this is decided on the host and spliced in as constants.

`bind` hoists a column's read into a named local at the top of the fragment. Where the body must control *when* a read happens -- a predicate whose conjuncts short-circuit most-selective-first, so later columns load only for surviving rows -- use `value_expression(column_idx)` and place the read yourself. A bound STRING column yields both its 8-byte StringView word and its varlen base as `<name>_chars`.

Fragments that read no input columns (`aggregate_init`, `aggregate_merge`) and writes to a fragment's output columns (which go through the interleaved `void**` array, not `ColumnLayout`) stay plain source.

## Runtime: JIT compilation and linking

Each operator family has a code container deriving from `CodeContainer` (`include/dbcompiler/operator/base.hpp`). A container owns one or more `LinkUnit`s. Each unit is one nvJitLink invocation that pairs a set of JIT-compiled sources with the precompiled kernel objects they link against. Container constructors only capture the units' inputs. The actual compilation happens when `CodeContainer::compile()` (or `compile_in_parallel`) runs, which drives each unit's `LTOIRModule` (`include/dbcompiler/ltoir_module.hpp`) through these steps:

1. **NVRTC compile** -- Each runtime CUDA source string is compiled to LTO-IR using NVRTC with the `-dlto` flag, targeting the current device's compute capability (`-arch=sm_XX`). Every fragment is force-included with the shared JIT prelude (`--pre-include=dbcompiler/nvrtc/jit_prelude.cuh`), so all fragment translation units start with an identical include sequence and share one precompiled header. The precompiled header is created once per process (`--create-pch`) and consumed by each fragment compile with `--use-pch` from NVRTC's in-memory PCH heap. Creation failure falls back to automatic `--pch`, and a failed compile is retried once without PCH options, so a PCH problem can never fail a fragment.
2. **libNVVM compile** -- Each runtime LLVM bitcode buffer is compiled to LTO-IR using libNVVM with `-gen-lto` (`-arch=compute_XX`). Bitcode is produced by the LLVM codegen entry points under `include/dbcompiler/llvm/` walking an `Expression` AST and serializing the resulting `llvm::Module`; see [Expression AST and LLVM IR emission](#expression-ast-and-llvm-ir-emission) below.
3. **Load kernel objects** -- The precompiled kernel LTO-IR object files are read from disk.
4. **nvJitLink** -- All LTO-IR inputs (NVRTC outputs + libNVVM outputs + kernel objects) are linked together with the `-lto` flag. This resolves the `extern "C" __device__` stubs against the runtime definitions and produces a cubin.
5. **Module load** -- The cubin is loaded into a `CUmodule` via the CUDA driver API. Kernel function handles are extracted with `cuModuleGetFunction` (exposed via `LTOIRModule::get_function`).

`LTOIRModule`'s source-taking constructor accepts both `NvrtcSource` and `NvvmSource` vectors. In practice a single predicate uses one path or the other -- hand-written CUDA source goes through NVRTC, AST-built predicates go through libNVVM -- but the two streams of LTO-IR can be mixed if needed.

`JitTimings` records the duration of each phase plus the sizes of the LTO-IR inputs and resulting cubin for profiling. The compile phases sum the per-source host times, which can exceed wall time under parallel compilation.

### Parallel compilation

`compile_in_parallel` (`include/dbcompiler/runtime/compile.hpp`) compiles a batch of code containers on multiple host threads. It does not call `CodeContainer::compile()`. Instead, it gathers every container's link units and directly drives the units' private per-source compile tasks and link step that `compile()` wraps serially. Every NVRTC/libNVVM source across all link units goes into one flat task pool, so a unit with many sources spreads across workers instead of serializing on one thread. There is no barrier between compiling and linking. The worker that finishes a unit's last source immediately links, loads, and resolves that unit. Units are dispensed in descending kernel-object size (a proxy for LTO link codegen time) so the longest link, which bounds the batch, starts as early as possible. Worker threads adopt the caller's current CUDA context.

Multi-kernel operators (`LocalGroupbyCodeContainer`, `GlobalGroupbyCodeContainer`) create one link unit per kernel, pairing each kernel object with copies of exactly the fragments its kernel references, so the links run concurrently instead of as one monolithic link. Fragments referenced by several kernels are compiled once per unit, and the NVVM constructors pass the whole groupby bitcode to every unit, relying on LTO dead-stripping.

## Expression AST and LLVM IR emission

`ExpressionCompiler` (`include/dbcompiler/llvm/expression_compiler.hpp`) is the AST lowering pass. It is an `ExpressionVisitor` that turns a validated `Expression` tree into LLVM IR for one expression, emitting into the current `IRBuilder` insertion point and returning the SSA value for the expression it just compiled.

The LLVM dependency is pinned to **21.1.0 exact** in `conda/env-{x86_64,aarch64}.yml` to match the bitcode version libNVVM in the conda env (CUDA 13.2) accepts. Bumping LLVM here without confirming the installed libNVVM accepts the new bitcode version will break IR compatibility at runtime even when the C++ build succeeds.
