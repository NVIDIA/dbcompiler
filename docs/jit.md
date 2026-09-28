# JIT Compilation

DBCompiler uses runtime code generation to remove runtime type dispatches and fuse expression evaluations into operator kernels. Two approaches fit under this umbrella:

1. **Precompiled kernels with runtime logic (current).** The kernel control flow (e.g. hash map) is compiled ahead of time to LTO-IR and shipped as object files. Runtime JIT compilation fragments (predicates, hashers, comparators, aggregation functions) are compiled at runtime via NVRTC or libNVVM and linked with the precompiled kernels using nvJitLink.
2. **Whole-operator fusion (future work).** Multiple operators along a pipeline segment are emitted as a single GPU kernel compiled from scratch at runtime, eliminating intermediate materialization between operators.

The sections below describe the precompiled-kernel approach in detail. See [Operators](operators.md) for how this fits into the execution model.

## Ahead-of-time: kernel LTO-IR objects

Each operator has one or more `.cu` kernel files that are compiled to LTO-IR object files at build time. These kernels declare `extern "C" __device__` function stubs for the runtime JIT compilation fragments and call them as needed. For example, the filter kernel declares:

```cuda
extern "C" __device__ uint32_t filter_predicate(
    ColumnLayout const* cols, void const* shared_base, SizeType local_idx, SizeType global_idx);
```

This dual-index ABI allows buffers staged into the shared-memory tile read at `local_idx`, everything else from global memory at `global_idx`, and `ColumnLayout` carries the per-buffer compression metadata so the fragment can decode bitpacked data in place. The kernel itself handles tile iteration, TMA staging, warp-level ballot, and atomic output compaction. It calls `filter_predicate()` per row but does not define it -- that symbol is resolved at link time. Zero means false and any nonzero value means true.

LLVM-backed Boolean fragments use a 32-bit result at the external boundary even though LLVM represents their internal conditions as `i1`. libNVVM and nvcc/NVRTC lower a C++ `bool` boundary differently enough that an `i1` definition linked to an nvcc-built declaration may not inline properly under LTO. Using an exact 32-bit ABI on every producer and consumer lets nvJitLink inline the fragment; LLVM emitters zero-extend only the final result.

## Authoring runtime fragments

A runtime fragment supplies the small piece of query-specific device logic that a precompiled operator kernel calls. DBCompiler can generate that logic as LLVM IR from an `Expression` tree or as CUDA source with `FragmentBuilder`. The two paths differ in how the computation is described, but they share the same description of the input columns and the same rules for reading them.

### Describe columns before planning access

The operator-facing input to code generation is a list of `ColumnDescriptor`s. A descriptor records a column's data type, whether rows reach it through a position list, and how its value and position-list streams are encoded. It is the stable contract between plan lowering, runtime layout construction, and either code-generation backend.

Code generation turns those descriptors, together with the preload choice, into `AccessPlan`s. An access plan is a derived implementation detail: it contains concrete `ColumnLayout` slot numbers, whether a read comes from shared or global memory, which codec to decode, and whether the row first gathers through a position list. Keeping this conversion inside code generation means callers do not reproduce layout arithmetic or accidentally compile a fragment for a different physical layout.

For plans, `compile_plan` validates each consumer's `TmaPreloadConfig` before code generation. Both backends then record the choice on the generated source (`NvrtcSource`/`NvvmSource::preload_columns`), the code container adopts it, and the operator stages the same columns.

Conceptually, both backends follow the same path:

```text
ColumnDescriptor list + preload choice
               |
       +-------+-------+
       |               |
       v               v
  LLVM emitter    FragmentBuilder
       |               |
       +-------+-------+
               |
      shared access resolution
               |
               v
 generated code with fixed routing
```

### LLVM fragments

An operator-specific LLVM emitter accepts expressions and physical input descriptors, resolves column access, walks each `Expression` tree with `ExpressionCompiler`, and serializes the resulting `llvm::Module` to bitcode. The generated IR contains constant slot and routing decisions, while the linked precompiled kernel supplies the runtime buffer pointers and row indices through `ColumnLayout`. This boundary also leaves the descriptors available for checking that every column reference has a valid index and the same type as the physical input column at runtime. An `AccessPlan` alone cannot provide that check because it intentionally contains routing information rather than schema types.

### NVRTC fragments

`FragmentBuilder` (`include/dbcompiler/codegen/fragment_builder.hpp`) generates the `extern "C"` fragment around a small CUDA body supplied by the caller. It accepts the same descriptors plus any preload columns, then uses the shared access resolver to hide slot indices, element casts, staging, position-list gathers, and codec decoding from query code:

```cpp
FragmentBuilder{FragmentKind::filter_predicate}
  .set_columns(FragmentSide::primary, descriptors, preload_columns)
  .bind("shipdate", 6)
  .set_body("  return shipdate <= 10471;")
  .render("filter_predicate.cu");
```

`bind` reads a column into a named local at the top of the fragment. When the body must control when a read occurs, such as a predicate that checks its most selective conjunct before loading another column, use `value_expression(column_idx)` at the desired point instead. Binding a STRING column also provides its variable-length byte base as `<name>_chars`.

Fragments that read no input columns, such as `aggregate_init` and `aggregate_merge`, need no input descriptors. Output writes use their own output layout and are handled separately from input access.

## Runtime: JIT compilation and linking

Each operator family has a code container deriving from `CodeContainer` (`include/dbcompiler/operator/base.hpp`). A container owns one or more `LinkUnit`s. Each unit is one nvJitLink invocation that pairs a set of JIT-compiled sources with the precompiled kernel objects they link against. Container constructors only capture the units' inputs. The actual compilation happens when `CodeContainer::compile()` (or `compile_in_parallel`) runs, which drives each unit's `LTOIRModule` (`include/dbcompiler/ltoir_module.hpp`) through these steps:

1. **NVRTC compile** -- Each runtime CUDA source string is compiled to LTO-IR using NVRTC with the `-dlto` flag, targeting the current device's compute capability (`-arch=sm_XX`). Every fragment is force-included with the shared JIT prelude (`--pre-include=dbcompiler/nvrtc/jit_prelude.cuh`), so all fragment translation units start with an identical include sequence and share one precompiled header. The precompiled header is created once per process (`--create-pch`) and consumed by each fragment compile with `--use-pch` from NVRTC's in-memory PCH heap. Creation failure falls back to automatic `--pch`, and a failed compile is retried once without PCH options, so a PCH problem can never fail a fragment.
2. **libNVVM compile** -- Each runtime LLVM bitcode buffer is compiled to LTO-IR using libNVVM with `-gen-lto` (`-arch=compute_XX`). Bitcode is produced by the LLVM codegen entry points under `include/dbcompiler/llvm/` walking an `Expression` AST and serializing the resulting `llvm::Module`; see [Expression AST and LLVM IR emission](#expression-ast-and-llvm-ir-emission) below.
3. **Load kernel objects** -- The precompiled kernel LTO-IR object files are read from disk.
4. **nvJitLink** -- All LTO-IR inputs (NVRTC outputs + libNVVM outputs + kernel objects) are linked together with the `-lto` flag. This resolves the `extern "C" __device__` stubs against the runtime definitions and produces a cubin.
5. **Module load** -- The linked cubin is retained and loaded into one `CUmodule` per prepared GPU. `DeviceKernel` stores separate function handles and carries configured attributes to each loaded copy. Its launch accessor selects the prepared handle for the calling thread's device. Preparing another GPU never calls NVRTC, libNVVM, or nvJitLink again.

`LTOIRModule`'s source-taking constructor accepts both `NvrtcSource` and `NvvmSource` vectors. In practice a single predicate uses one path or the other -- hand-written CUDA source goes through NVRTC, AST-built predicates go through libNVVM -- but the two streams of LTO-IR can be mixed if needed.

`JitTimings` records phase durations, input and cubin sizes, link counts, and device-module load counts. Identical GPUs share the compilation target selected during JIT initialization. Different compute capabilities are rejected. The compile phases sum the per-source host times, which can exceed wall time under parallel compilation.

### Parallel compilation

`compile_in_parallel` (`include/dbcompiler/runtime/compile.hpp`) compiles a batch of code containers on multiple host threads. It does not call `CodeContainer::compile()`. Instead, it gathers every container's link units and directly drives the units' private per-source compile tasks and link step that `compile()` wraps serially. Every NVRTC/libNVVM source across all link units goes into one flat task pool, so a unit with many sources spreads across workers instead of serializing on one thread. There is no barrier between compiling and linking. The worker that finishes a unit's last source immediately links, loads, and resolves that unit. Units are dispensed in descending kernel-object size (a proxy for LTO link codegen time) so the longest link, which bounds the batch, starts as early as possible. Worker threads adopt the caller's current CUDA context.

Multi-kernel operators (`LocalGroupbyCodeContainer`, `GlobalGroupbyCodeContainer`) create one link unit per kernel, pairing each kernel object with copies of exactly the fragments its kernel references, so the links run concurrently instead of as one monolithic link. Fragments referenced by several kernels are compiled once per unit, and the NVVM constructors pass the whole groupby bitcode to every unit, relying on LTO dead-stripping.

## Expression AST and LLVM IR emission

`ExpressionCompiler` (`include/dbcompiler/llvm/expression_compiler.hpp`) is the AST lowering pass. It is an `ExpressionVisitor` that turns a validated `Expression` tree into LLVM IR for one expression, emitting into the current `IRBuilder` insertion point and returning the SSA value for the expression it just compiled.

The LLVM dependency is pinned to **21.1.0 exact** in `conda/env-{x86_64,aarch64}.yml` to match the bitcode version libNVVM in the conda env (CUDA 13.2) accepts. Bumping LLVM here without confirming the installed libNVVM accepts the new bitcode version will break IR compatibility at runtime even when the C++ build succeeds.
