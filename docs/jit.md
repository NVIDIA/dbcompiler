# JIT Compilation

DBCompiler uses runtime code generation to remove runtime type dispatches and fuse expression evaluations into operator kernels. Two approaches fit under this umbrella:

1. **Precompiled kernels with runtime logic (current).** The kernel control flow (e.g. stream compaction) is compiled ahead of time to LTO-IR and shipped as object files. Runtime JIT compilation fragments (predicates, hashers, comparators, aggregation functions) are compiled at runtime via NVRTC or libNVVM and linked with the precompiled kernels using nvJitLink.
2. **Whole-operator fusion (future work).** Multiple operators along a pipeline segment are emitted as a single GPU kernel compiled from scratch at runtime, eliminating intermediate materialization between operators.

The sections below describe the precompiled-kernel approach in detail. See [Operators](operators.md) for how this fits into the execution model.

## Ahead-of-time: kernel LTO-IR objects

Each operator has one or more `.cu` kernel files that are compiled to LTO-IR object files at build time by CMake. These kernels declare `extern "C" __device__` function stubs for the runtime JIT compilation fragments and call them as needed. For example, the filter kernel declares:

```cuda
extern "C" __device__ bool filter_predicate(void const* const* columns, SizeType row_idx);
```

The kernel itself handles grid-stride iteration, warp-level ballot, and atomic output compaction. It calls `filter_predicate()` per row but does not define it -- that symbol is resolved at link time.

## Runtime: JIT compilation and linking

When an operator is constructed, `LTOIRModule` (`include/dbcompiler/ltoir_module.hpp`) performs four steps:

1. **NVRTC compile** -- Each runtime source string (predicate, hasher, etc.) is compiled to LTO-IR using NVRTC with the `-dlto` flag, targeting the current device's compute capability. libNVVM could also produce compatible LTO-IR, but that path is not implemented yet.
2. **Load kernel objects** -- The precompiled kernel LTO-IR object files are read from disk.
3. **nvJitLink** -- All LTO-IR inputs (NVRTC outputs + kernel objects) are linked together with the `-lto` flag. This resolves the `extern "C" __device__` stubs against the runtime definitions and produces a cubin.
4. **Module load** -- The cubin is loaded into a `CUmodule` via the CUDA driver API. Kernel function handles are extracted with `cuModuleGetFunction` (exposed via `LTOIRModule::get_function`).

`JitTimings` records the wall-clock duration of each phase plus the sizes of the LTO-IR inputs and resulting cubin for profiling.
