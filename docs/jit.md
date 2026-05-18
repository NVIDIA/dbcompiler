# JIT Compilation

DBCompiler uses runtime code generation to remove runtime type dispatches and fuse expression evaluations into operator kernels. Two approaches fit under this umbrella:

1. **Precompiled kernels with runtime logic (current).** The kernel control flow (e.g. hash map) is compiled ahead of time to LTO-IR and shipped as object files. Runtime JIT compilation fragments (predicates, hashers, comparators, aggregation functions) are compiled at runtime via NVRTC or libNVVM and linked with the precompiled kernels using nvJitLink.
2. **Whole-operator fusion (future work).** Multiple operators along a pipeline segment are emitted as a single GPU kernel compiled from scratch at runtime, eliminating intermediate materialization between operators.

The sections below describe the precompiled-kernel approach in detail. See [Operators](operators.md) for how this fits into the execution model.

## Ahead-of-time: kernel LTO-IR objects

Each operator has one or more `.cu` kernel files that are compiled to LTO-IR object files at build time by CMake. These kernels declare `extern "C" __device__` function stubs for the runtime JIT compilation fragments and call them as needed. For example, the filter kernel declares:

```cuda
extern "C" __device__ bool filter_predicate(void const* const* columns, SizeType row_idx);
```

The kernel itself handles grid-stride iteration, warp-level ballot, and atomic output compaction. It calls `filter_predicate()` per row but does not define it -- that symbol is resolved at link time.

## Runtime: JIT compilation and linking

When an operator is constructed, `LTOIRModule` (`include/dbcompiler/ltoir_module.hpp`) performs these steps:

1. **NVRTC compile** -- Each runtime CUDA source string is compiled to LTO-IR using NVRTC with the `-dlto` flag, targeting the current device's compute capability (`-arch=sm_XX`).
2. **libNVVM compile** -- Each runtime LLVM bitcode buffer is compiled to LTO-IR using libNVVM with `-gen-lto` (`-arch=compute_XX`). Bitcode is produced by `LlvmIrEmitter` walking an `Expression` AST and serializing the resulting `llvm::Module`; see [Expression AST and LLVM IR emission](#expression-ast-and-llvm-ir-emission) below.
3. **Load kernel objects** -- The precompiled kernel LTO-IR object files are read from disk.
4. **nvJitLink** -- All LTO-IR inputs (NVRTC outputs + libNVVM outputs + kernel objects) are linked together with the `-lto` flag. This resolves the `extern "C" __device__` stubs against the runtime definitions and produces a cubin.
5. **Module load** -- The cubin is loaded into a `CUmodule` via the CUDA driver API. Kernel function handles are extracted with `cuModuleGetFunction` (exposed via `LTOIRModule::get_function`).

`LTOIRModule`'s constructor takes both `NvrtcSource` and `NvvmSource` vectors. In practice a single predicate uses one path or the other -- hand-written CUDA source goes through NVRTC, AST-built predicates go through libNVVM -- but the two streams of LTO-IR can be mixed if needed.

`JitTimings` records the wall-clock duration of each phase plus the sizes of the LTO-IR inputs and resulting cubin for profiling.

## Expression AST and LLVM IR emission

`ExpressionCompiler` (`include/dbcompiler/plan/expression_compiler.hpp`) is the AST lowering pass. It is an `ExpressionVisitor` that turns a validated `Expression` tree into LLVM IR for one expression, emitting into the current `IRBuilder` insertion point and returning the SSA value for the expression it just compiled.

The LLVM dependency is pinned to **21.1.0 exact** in `conda/env-{x86_64,aarch64}.yml` to match the bitcode version libNVVM in the conda env (CUDA 13.2) accepts. Bumping LLVM here without confirming the installed libNVVM accepts the new bitcode version will break IR compatibility at runtime even when the C++ build succeeds.

v1 AST scope: `Literal` (INT32), `ColumnRef` (INT32 data loads, no position-list indirection), `BinaryExpression` (arithmetic, comparison, logical), and `UnaryExpression` direct null tests on column references. General NULL propagation, string columns, and chained-filter position list reads are not yet supported by the emitter.

## Status


The AST emitter is **restricted to INT32 columns** in its current form. It rejects every unsupported shape — **non-INT32 columns**, **position-list indirection**, **string columns**, **type mismatches on logical / arithmetic operands** — at construction or emission time with **explicit exceptions** (`LogicError` / `NotImplementedError`). No silent miscompile.
