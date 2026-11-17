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

## Scale Out

### Launching a Cluster

A multi-node run starts one process, called a rank, on every node with `scripts/launch_cluster.py`, and each rank drives all of the GPUs that the command selects on its node. The launcher takes the hosts in rank order, starts the command on every host over ssh with the cluster's environment variables set, prefixes every output line with its rank, and stops the remaining processes as soon as one fails, exiting with the failing rank's status. ssh must log in without a password prompt. Every host runs the command in the launcher's working directory, so the build must be at the same path on every host unless `--workdir` names another directory. `--setup` runs shell commands on every host first, typically to activate the conda environment.

Run the launcher on the node that becomes rank 0, and list that node as `localhost`, which starts its process directly without ssh. A bash array keeps the cluster's options in one place for every command that follows:

```bash
cluster_command=(
  python scripts/launch_cluster.py
  --hosts localhost,10.0.0.2,10.0.0.3,10.0.0.4
  --master-addr 10.0.0.1
  --port 29600
  --setup 'source ~/conda/etc/profile.d/conda.sh && conda activate dbcompiler'
  --env DBCOMPILER_IO_CACHE=1
  --env DBCOMPILER_IO_CACHE_BYTES=96G
)
```

Rank 0 listens on `--port`, 29600 by default, which every host must be able to reach. The other ranks connect to `--master-addr`, which defaults to the first host. Pass it explicitly when the first host is `localhost`, as above, or an alias from `~/.ssh/config` that the other hosts cannot resolve. `--env NAME=VALUE` sets another variable on every rank, and `--env NAME` passes on the launcher's own value. Run `scripts/launch_cluster.py --help` for every option.

`build/cluster_check` checks that the hosts can form a cluster. It joins, runs barriers that carry payloads between every pair of ranks, verifies the payloads, and prints the hosts and the timing on rank 0. It uses no GPU, so it is the first thing to run on new hosts:

```bash
"${cluster_command[@]}" -- build/cluster_check
```

### Launching with Slurm

Obtain an allocation using your cluster's submission workflow, then activate the `dbcompiler` environment and run the launcher once from the repository root. It requires `srun` and `scontrol`, starts one rank per allocated node, and sets the cluster variables. All nodes need the same working directory and dependency paths. Two-node TCP bootstrap and abort checks have been validated with Slurm.

```bash
bash scripts/launch_slurm.sh
```

The default command is `build/cluster_check`, which checks TCP bootstrap and barriers only. The first node is the master on port 29600; use `--master-addr` or `--port` to override them. Do not wrap the launcher in another `srun`.

The check succeeds when every rank prints `cluster_check: rank N passed` and the launcher exits with status 0. Run `bash scripts/launch_slurm.sh --help` for launcher options.

### Running a Query Across Ranks

A query runs across ranks from the TPC-H runner, which needs the Python extension built with NIXL support. NVCOMP-Parquet support is additionally required for `--input-location file`; host input reads ordinary Parquet without it. To build with support for both input paths:

```bash
CMAKE_ARGS="-DDBCOMPILER_ENABLE_PARQUET=ON -DDBCOMPILER_NVCOMP_ROOT=/path/to/nvcomp_build -DDBCOMPILER_ENABLE_NIXL=ON" \
  pip install --no-build-isolation -e .
```

Every rank runs the same command, and `--cluster` makes it join the ranks that the launcher started. The runner needs the multi-gpu plans. With `--input-location file`, every node needs the same NVCOMP-Parquet files under the same path, for example on its local NVMe drive. Each rank scans only its share of the row groups, but the share depends on the number of ranks, so every node keeps the whole dataset. Only rank 0 reads the reference directory and verifies the result. `--gpus` lists the GPUs that the rank uses on each node. On nodes with several GPUs, list them all, for example `--gpus 0 1 2 3`. `--num-instances` counts across all ranks and defaults to the total GPU count, and `--num-threads` is per rank.

This runs Q4 at scale factor 1000 on four AWS nodes with one GPU each, connected by EFA:

```bash
"${cluster_command[@]}" \
  --env LD_PRELOAD=/lib/x86_64-linux-gnu/libibverbs.so.1:/lib/x86_64-linux-gnu/libefa.so.1 -- env -u UCX_TLS python queries/tpch.py 4 /path/to/dataset "/path/to/reference" --cluster --nixl-backends LIBFABRIC --scale-factor 1000 --plan multi-gpu --gpus 0 --num-instances 4 --input-location file --pool-percent 95 --num-threads 8
```

File input reads each rank's row groups from disk on every run. The I/O cache keeps them in pinned host memory between runs, and `DBCOMPILER_IO_CACHE_BYTES` raises its budget from the default of 48 GiB per CPU NUMA node. Size it to hold the node's share of the columns that the query reads, so that runs after the first one read no files.

`--nixl-backends` names the NIXL backends that every rank initializes, `UCX` by default. On AWS EFA, use `LIBFABRIC`, which needs NIXL built with `--libfabric /opt/amazon/efa`. The conda environment ships its own `libibverbs` and `libefa`, so `LD_PRELOAD` makes every rank load the system's copies, which the EFA installer's libfabric was built against. The rank on `localhost` inherits the launcher's shell environment, while the ranks reached over ssh start from a login shell. `env -u UCX_TLS` runs on every rank and removes a `UCX_TLS` that the launcher's shell exported, for example for the local testing described below. Adding `--env NIXL_LOG_LEVEL=INFO` makes NIXL log which backends it loads, which helps when ranks fail to connect.

On nodes connected by InfiniBand or plain Ethernet, keep the default `UCX` backend and drop `LD_PRELOAD` and `env -u UCX_TLS`. UCX reads its own variables, such as `UCX_TLS`, which `--env UCX_TLS=...` sets on every rank. On a node whose locked-memory limit is too low for InfiniBand, `UCX_TLS=tcp,cuda_copy,cuda_ipc,self` keeps UCX off it.

### Host Input Across Ranks

Use `--cluster --input-location host` to load ordinary Parquet into CPU memory before query compilation and timing. Every rank reads the same file metadata but loads only its row groups, assigned by their index modulo the rank count. Host partitions rotate over the selected GPUs’ nearby NUMA nodes. The runner prints each rank's loaded rows, partitions, and stored bytes per table. Both `--compression plain` and `compressed` are supported by this path; cross-node exchanges deliver plain dense values, while local input retains its configured encoding. Dictionary maintenance stays rank-local, so cluster Q16 groups by string values rather than dictionary IDs.

Build the Python extension with `DBCOMPILER_ENABLE_NIXL=ON`. Host input does not require NVCOMP-Parquet conversion or `DBCOMPILER_ENABLE_PARQUET`. Input stays in host memory, but decoding during loading and query intermediate results still need GPU memory. `--scan-chunk-rows` limits loading chunks by row count, with one oversized row group permitted. Whole-stage exchange output is retained; spilling is not implemented.

### Testing on One Machine

For development, listing `localhost` more than once runs several ranks on one machine, for example `scripts/launch_cluster.py --hosts localhost,localhost -- build/cluster_check`. `LOCAL_RANK` counts the earlier entries of the host list with the same name, and `--gpus-per-rank` uses it to split `--gpus` among the ranks of one host, so `--gpus 0 1 --gpus-per-rank 1` gives each of two local ranks its own GPU. Ranks can also share one GPU. Each then needs less than half of its memory, through `--pool-percent`, and the ranks' I/O caches share the host's memory, through `DBCOMPILER_IO_CACHE_BYTES`:

```bash
scripts/launch_cluster.py --hosts localhost,localhost --env DBCOMPILER_IO_CACHE_BYTES=12G -- \
  python queries/tpch.py 4 /path/to/dataset /path/to/reference \
  --scale-factor 100 --plan multi-gpu --gpus 0 --input-location file \
  --cluster --pool-percent 40 --num-threads 8
```
