# Detailed Building and Running Instructions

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

## Building with the NIXL Transport

The NIXL transport reads buffers that belong to other processes and is the groundwork for multi-node execution. NIXL is not packaged for conda, so `scripts/build_nixl.sh` builds it from source against the environment's UCX and installs it into `$CONDA_PREFIX/nixl`, which is where CMake looks by default. The build takes a few minutes and needs network access to fetch NIXL:

```bash
conda activate dbcompiler
scripts/build_nixl.sh
cmake -S . -B build -DDBCOMPILER_ENABLE_NIXL=ON
cmake --build build -j
```

`--cuda-arch 120` limits NIXL's device code to one GPU architecture and shortens the build. On a node with AWS EFA, add `--libfabric /opt/amazon/efa` to also build the LIBFABRIC backend against the EFA installer's libfabric. Pass `-DDBCOMPILER_NIXL_ROOT=<prefix>` to CMake if NIXL was installed elsewhere with `--prefix`. The script replaces its installation directory on every run, so it accepts only a missing or empty directory, or one it installed into before.

## Launching a Cluster

A multi-node run starts one process per node with `scripts/launch_cluster.py`. It takes the hosts in rank order, starts the command on every host over ssh with the cluster's environment variables set, prefixes every output line with its rank, and stops the remaining processes as soon as one fails, exiting with the failing rank's status. ssh must log in without a password prompt. Every host runs the command in the launcher's working directory, so the build must be at the same path on every host unless `--workdir` names another directory. `--setup` runs shell commands on every host first, typically to activate the conda environment. The hosts `localhost`, `127.0.0.1`, and `::1` start their process directly without ssh, which runs a whole cluster on one machine for development.

`build/cluster_check` checks that a set of hosts can form a cluster. It joins, runs barriers that carry payloads between every pair of ranks, verifies the payloads, and prints the hosts and the timing on rank 0. It uses no GPU, so it is the first thing to run on new hosts:

```bash
scripts/launch_cluster.py --hosts localhost,localhost -- build/cluster_check
```

```bash
scripts/launch_cluster.py --hosts node-a,node-b \
  --setup 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate dbcompiler' \
  -- build/cluster_check
```

Rank 0 listens on `--port`, 29600 by default, which every host must be able to reach. The other ranks connect to `--master-addr`, which defaults to the first host. Pass it explicitly when the first host is `localhost` and others are remote, or when the first host is an alias from `~/.ssh/config` that the other hosts cannot resolve. `--env NAME=VALUE` sets another variable on every rank, and `--env NAME` passes on the launcher's own value, for example `--env UCX_TLS`. `LOCAL_RANK` counts the earlier entries of the host list with the same name, so it is zero unless a host is listed more than once. Run `scripts/launch_cluster.py --help` for every option.

## Converting a Dataset to NVCOMP-Parquet

Run the conversion script from the project root after building with NVCOMP-Parquet support. It converts every Parquet file in the input dataset while preserving the original file names in a separate output directory.

```bash
./scripts/convert_to_nvcomp_parquet.sh /path/to/sf100_chunk1g /path/to/sf100_chunk1g_nvcomp
```

Run `./build/parquet_writer` without arguments to see its full usage, including the optional data-page-size argument.

To enable NVCOMP-Parquet in the Python extension, pass the same CMake options used by the C++ build:

```bash
CMAKE_ARGS="-DDBCOMPILER_ENABLE_PARQUET=ON -DDBCOMPILER_NVCOMP_ROOT=/path/to/nvcomp_build" \
  pip install --no-build-isolation -e .
```

## Run with Python

Python query plans live in `queries/`. The shared TPC-H runner loads the required table projections, compiles and times the selected plan, and verifies it against the reference output:

```bash
python queries/tpch.py <1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22> <dataset_dir> <reference_dir>
```

Use `--input-location host` to keep input in host memory without caching, or `--input-location cache` to cache projected columns on the device across executions. Use `--input-location file` to stream a converted NVCOMP-Parquet dataset on every execution.

The default `--plan single-gpu` uses the existing query plans with one selected GPU. Use `--plan multi-gpu` for the separate Q1–22 plans in `queries/multi_gpu/`. For example:

```bash
python queries/tpch.py <query_number> <dataset_dir> <reference_dir> \
  --plan multi-gpu --gpus 0 1 --input-location host --compression compressed \
  --num-threads 8
```

`--gpus` selects the ordered GPU group for both loading and execution. Omitting it keeps the current CUDA device. IDs refer to the devices visible to CUDA, so `CUDA_VISIBLE_DEVICES` still filters and renumbers them when set. Host partitions rotate over the selected GPUs' nearby CPU NUMA nodes, and the runtime sets CPU affinity during loading and execution; `numactl` is not required. `--num-instances` defaults to the selected GPU count and must provide at least one instance per selected GPU. Instances map round-robin to the group, and the gathered result uses the first GPU. Reload input for each GPU group when comparing one- and two-GPU runs so scans retain local host storage.

`--exchange-delivery borrow` or `copy` forces how every exchange receiver obtains chunks from every GPU, including its own. By default receivers borrow chunks in place on the same GPU and over NVLink and copy them over PCIe, as `docs/runtime.md` explains. Copying needs a plan that resolves position lists before broadcast and gather, so `--exchange-delivery copy` compiles the query with the dense exchange layout. Otherwise the selected GPUs choose the layout: dense when any two are linked only by PCIe. Neither choice changes results, only timing and memory.

Python physical plans can use `BroadcastNode`, `ShuffleNode`, and `GatherNode` for cooperative multi-GPU joins. Hash shuffle routes equal keys to the same instance without replicating payloads. Split shuffle balances each producer's rows without using their values. `query.execute` accepts `gpus`, `num_instances`, `num_hash_partitions`, and `num_threads`; plan nodes carry no GPU IDs. See [the Python interface](python_wrapper.md) for explicit broadcast- and shuffle-join examples.

`--scale-factor SF` names the dataset's TPC-H scale factor, which only Q11 depends on: its FRACTION substitution parameter is 0.0001 / SF, and the reference must be generated with the same scale factor (`scripts/gen_tpch_reference.py --scale-factor SF`).

Q3 validation allows full rows to exchange positions only when the reference revenue and order date are exactly equal. Order keys, priorities, and row counts must still match, and revenue retains the usual numeric tolerance. If `LIMIT 10` selects different orders from a boundary tie, the runner uses DuckDB to read all tied boundary candidates from the input Parquet and validate the selected rows. This extra check runs after timing and does not change the reference files.

`--num-threads N` sets the total execution thread budget, including the caller. It defaults to one thread per selected GPU and must provide at least that many. Increasing `--num-instances` does not create extra threads. For in-memory input, `--scan-chunk-rows N` sets the soft row limit for catalog partitions; it has no effect on file-backed input.
