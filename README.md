# DBCompiler

DBCompiler is a proof-of-concept GPU-accelerated query engine backend for OLAP workloads. It takes a physical plan as input, lowers it into pipelines, and executes them on the GPU.

There are two defining features of this project:

- It uses JIT compilation to generate code for expressions. The generated code is inlined into operator kernels through LTO-IR.
- It can operate directly on lightweight encoded data like bitpacking, dictionary encoding and RLE.

## Environment Setup

First, make sure [miniforge](https://github.com/conda-forge/miniforge#unix-like-platforms-macos-linux--wsl) is installed on the system. Verify by running `mamba --version`.

To install all dependencies for this project, run the following command in the project root. It picks the environment file that matches the machine architecture: `conda/env-x86_64.yml` on x86-64 systems or `conda/env-aarch64.yml` on ARM64 systems.

```bash
mamba env create -f conda/env-$(uname -m).yml
```

After the dependencies are installed, we can enable the environment with

```bash
conda activate dbcompiler
```

## Dataset Generation

With the environment enabled, run the following command in the directory where the dataset should be stored. This generates a scale-factor 100 (SF100) TPC-H dataset in Parquet format with approximately 1 GB row groups. The dataset requires approximately 33 GB of disk space. This subdirectory is the `<dataset_dir>` used in the later commands.
```bash
pip install tpchgen-cli
tpchgen-cli parquet -s 100 --output-dir sf100_chunk1g --row-group-bytes=1000000000
```

To generate reference solutions for verification, run the following command in the DBCompiler project root. `dataset_dir` points to the dataset directory generated using the command above, and `reference_dir` is the path where the reference solution should be stored.
```bash
python scripts/gen_tpch_reference.py -o <reference_dir> --scale-factor 100 <dataset_dir>
```

## Build and Run

In the project root, run the following command, which compiles the CMake project through scikit-build-core and keeps its build tree under `build/skbuild-*`:
```bash
pip install --no-build-isolation -e .
```
The install is editable: edits to the Python sources take effect immediately, and after changing C++ sources rerun the same command, which rebuilds only what changed.

Then, the following command runs a single TPC-H query with the input held in GPU memory in compressed form and verifies it against the reference solution. `<query_number>` is an integer from 1 to 22.
```bash
python queries/tpch.py --scale-factor 100 --compression compressed <query_number> <dataset_dir> <reference_dir>
```

The project supports directly operating on host (CPU) memory input on NVLink-C2C systems like GH200/GB200/GB300. To get representative performance, configure the system using a Linux kernel with 64 KB pages and disable the access-counter based page migration (set `uvm_perf_access_counter_migration_enable=0`). Then, run the following command in the project root.
```bash
python queries/tpch.py --scale-factor 100 --compression compressed --input-location host <query_number> <dataset_dir> <reference_dir>
```

See [Detailed Building and Running Instructions](docs/run_instructions.md) for the C++ build, tests, Parquet support, and multi-GPU runs.

## Documentation

- [Operators and Execution Model](docs/operators.md)
- [JIT Compilation](docs/jit.md)
- [Compression](docs/compression.md)
- [String Representation](docs/strings.md)
- [Query Runtime and Operator Lifetime](docs/runtime.md)
- [Python Interface](docs/python_wrapper.md)

## Contributions

This project is currently not accepting contributions.

## License and Dependencies

DBCompiler is released as source code only under the [Apache License, Version 2.0](LICENSE). Building and running DBCompiler requires separately licensed NVIDIA dependencies, including proprietary CUDA Toolkit components, libNVVM, NVRTC, nvJitLink, nvPTXCompiler, nvCOMP, and the NVIDIA Management Library (NVML). These proprietary dependencies are not included in this source release and are not covered by DBCompiler's Apache-2.0 license. See [Third-Party Notices](THIRD_PARTY_NOTICES.md#proprietary-nvidia-dependencies) for details.
