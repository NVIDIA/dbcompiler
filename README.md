# DBCompiler

GPU OLAP query engine backend through runtime code generation.

## Environment Setup (with conda/mamba)

First, make sure [miniforge](https://github.com/conda-forge/miniforge#unix-like-platforms-macos-linux--wsl) is installed on the system. We can verity that by running `mamba --version`.

To install all dependencies for this project, run the following command in the project root.
```bash
mamba env create -f conda/env-x86_64.yml
```

After the dependencies are installed, we can enable the environment with
```bash
conda activate dbcompiler
```

## Environment Setup (with devcontainer)

Follow the instruction [here](https://github.com/trailofbits/claude-code-devcontainer?tab=readme-ov-file#prerequisites) to set up Devcontainer with Claude Code.

Then, run
```
devc rebuild
devc shell
```

Note: if you wish to run Claude Code with unrestricted autorun in the devcontainer, please understand the consequences [here](https://agent-security-readiness.nvidia.com/devcontainer.html).

## Dataset Generation

With the environment enabled, run the following command in the directory where the dataset should be stored. This generates a scale-factor 100 (SF100) TPC-H dataset in Parquet format with approximately 1 GB row groups. The dataset requires approximately 33 GB of disk space.

```bash
tpchgen-cli parquet -s 100 --output-dir sf100_chunk1g --row-group-bytes=1000000000
```

## Building

```bash
# Configure (only needed the first time, or after editing CMakeLists.txt / yml files)
cmake -S . -B build

# Build the library and all test binaries
cmake --build build -j

# Run all tests
ctest --test-dir build

# Run specific test with verbose output
ctest --test-dir build -V -R FilterTest
```

## Building with NVCOMP-Parquet Support

NVCOMP-Parquet support requires nvCOMP 6.0 for CUDA 13. Set `DBCOMPILER_NVCOMP_ROOT` to the package directory containing `include/` and `lib/libnvcomp_static.a`, then configure and build from the project root:

```bash
cmake -S . -B build \
  -DDBCOMPILER_ENABLE_PARQUET=ON \
  -DDBCOMPILER_NVCOMP_ROOT=/path/to/nvcomp_build
cmake --build build -j
```

This also builds `build/parquet_writer`, which converts standard Parquet files to the NVCOMP-Parquet format consumed by the Parquet scan.

## Converting a Dataset to NVCOMP-Parquet

Run the conversion script from the project root after building with NVCOMP-Parquet support. It converts every Parquet file in the input dataset while preserving the original file names in a separate output directory.

```bash
./scripts/convert_to_nvcomp_parquet.sh /path/to/sf100_chunk1g /path/to/sf100_chunk1g_nvcomp
```

Run `./build/parquet_writer` without arguments to see its full usage, including the optional data-page-size argument.

## Build and Run with Python

The Python interface binds the plan-node API (see [Python Interface](docs/python_wrapper.md)). Install it with pip, which drives the same CMake project through scikit-build-core and keeps its build tree under `build/skbuild-*`:

```bash
pip install --no-build-isolation -e .
```

The install is editable: edits to the Python sources take effect immediately, and after changing C++ sources rerun the same command, which rebuilds only what changed.

To enable NVCOMP-Parquet in the Python extension, pass the same CMake options used by the C++ build:

```bash
CMAKE_ARGS="-DDBCOMPILER_ENABLE_PARQUET=ON -DDBCOMPILER_NVCOMP_ROOT=/path/to/nvcomp_build" \
  pip install --no-build-isolation -e .
```

Python query plans live in `queries/` next to their C++ siblings. The shared TPC-H runner loads the required table projections, compiles and times the selected plan, and verifies it against the reference output:

```bash
python queries/tpch.py <1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22> <dataset_dir> <reference_dir>
```

Use `--input-location host` to keep input in host memory without caching, or `--input-location cache` to cache projected columns on the device across executions. Use `--input-location file` to stream a converted NVCOMP-Parquet dataset on every execution.

The default `--plan single-gpu` uses the existing query plans with one selected GPU. Use `--plan multi-gpu` for the separate Q1–7, Q10–12, Q14–15, Q17, and Q19 plans in `queries/multi_gpu/`.

Q4 hash-shuffles filtered orders and lineitems by order key before a distributed semi join. Q1 and Q6 combine local aggregates through gather. Q19 broadcasts filtered parts, while Q12 and Q14 broadcast filtered lineitems; each join probes disjoint input and gathers local aggregates to finish the result. Plans with global minima, maxima, or thresholds gather and combine the required aggregates before dependent joins. Q10 broadcasts merged revenue to local customer scans. These plans work with one or several GPUs. For example:

```bash
python queries/tpch.py 1 ~/dataset/sf1k_chunk1g ~/dataset/sf1k_reference \
  --plan multi-gpu --gpus 0 1 --input-location host --compression compressed \
  --num-threads 8
```

`--gpus` selects the ordered GPU group for both loading and execution. Omitting it keeps the current CUDA device. IDs refer to the devices visible to CUDA, so `CUDA_VISIBLE_DEVICES` still filters and renumbers them when set. Host partitions rotate over the selected GPUs' nearby CPU NUMA nodes, and the runtime sets CPU affinity during loading and execution; `numactl` is not required. `--num-instances` defaults to the selected GPU count and must provide at least one instance per selected GPU. Instances map round-robin to the group, and the gathered result uses the first GPU. Reload input for each GPU group when comparing one- and two-GPU runs so scans retain local host storage.

Python physical plans can use `BroadcastNode`, `ShuffleNode`, and `GatherNode` for cooperative multi-GPU joins. Hash shuffle routes equal keys to the same instance without replicating payloads. Split shuffle balances each producer's rows without using their values. `query.execute` accepts `gpus`, `num_instances`, `num_hash_partitions`, and `num_threads`; plan nodes carry no GPU IDs. See [the Python interface](docs/python_wrapper.md) for explicit broadcast- and shuffle-join examples.

`--scale-factor SF` names the dataset's TPC-H scale factor, which only Q11 depends on: its FRACTION substitution parameter is 0.0001 / SF, and the reference must be generated with the same scale factor (`scripts/gen_tpch_reference.py --scale-factor SF`).

Q3 validation allows full rows to exchange positions only when the reference revenue and order date are exactly equal. Order keys, priorities, and row counts must still match, and revenue retains the usual numeric tolerance. If `LIMIT 10` selects different orders from a boundary tie, the runner uses DuckDB to read all tied boundary candidates from the input Parquet and validate the selected rows. This extra check runs after timing and does not change the reference files.

`--num-threads N` sets the total execution thread budget, including the caller. It defaults to one thread per selected GPU and must provide at least that many. Increasing `--num-instances` does not create extra threads. For in-memory input, `--scan-chunk-rows N` sets the soft row limit for catalog partitions; it has no effect on file-backed input.

## Documentation

- [Operators and Execution Model](docs/operators.md)
- [JIT Compilation](docs/jit.md)
- [String Representation](docs/strings.md)
- [Query Runtime and Operator Lifetime](docs/runtime.md)
- [Python Wrapper](docs/python_wrapper.md)
