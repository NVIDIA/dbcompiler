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

## Building with Parquet Support

Parquet support builds the Parquet file scan and `parquet_writer`. Reading ordinary Parquet into memory through cuDF does not need it. Parquet support requires nvCOMP 6.0 for CUDA 13. Set `DBCOMPILER_NVCOMP_ROOT` to the package directory containing `include/` and `lib/libnvcomp_static.a`, then configure and build from the project root:

```bash
cmake -S . -B build \
  -DDBCOMPILER_ENABLE_PARQUET=ON \
  -DDBCOMPILER_NVCOMP_ROOT=/path/to/nvcomp_build
cmake --build build -j
```

This also builds `build/parquet_writer`, which converts standard Parquet files to one of the two formats the Parquet scan reads. Custom Parquet, the default, is a Parquet container whose pages use dbcompiler's own encoding, so only dbcompiler can read it. Vanilla Parquet is standard Parquet that any reader opens, with page layouts that a GPU decodes in one parallel pass.

## Building with the NIXL Transport

The NIXL transport reads buffers that belong to other processes and is the groundwork for multi-node execution. NIXL is not packaged for conda, so `scripts/build_nixl.sh` builds it from source against the environment's UCX and installs it into `$CONDA_PREFIX/nixl`, which is where CMake looks by default. The build takes a few minutes and needs network access to fetch NIXL:

```bash
conda activate dbcompiler
scripts/build_nixl.sh
cmake -S . -B build -DDBCOMPILER_ENABLE_NIXL=ON
cmake --build build -j
```

`--cuda-arch 120` limits NIXL's device code to one GPU architecture and shortens the build. On a node with AWS EFA, add `--libfabric /opt/amazon/efa` to also build the LIBFABRIC backend against the EFA installer's libfabric. Pass `-DDBCOMPILER_NIXL_ROOT=<prefix>` to CMake if NIXL was installed elsewhere with `--prefix`. The script replaces its installation directory on every run, so it accepts only a missing or empty directory, or one it installed into before.

## Generating TPC-H Data and Reference Results

Run data generation and reference queries on a compute node with the `dbcompiler` environment activated. Install `tpchgen-cli` if needed (`python -m pip install tpchgen-cli`). The generation script uses four independent processes with eight threads each by default. Each process exits after one part, keeping long-running generator memory growth bounded.

For a single-file dataset, omit the part options:

```bash
python scripts/gen_tpch_data.py /path/to/sf1_chunk1g --scale-factor 1
```

For a partitioned SF8K dataset with 1 GB target row groups:

```bash
python scripts/gen_tpch_data.py /path/to/sf8k_chunk1g --scale-factor 8000 \
  --table-parts lineitem=128,orders=32,partsupp=16,part=8,customer=8,supplier=4 \
  --jobs 4 --threads 8 --row-group-bytes 1000000000
```

Tables with one part are written as `<table>.parquet`. Partitioned tables are written as `<table>/<table>.<part>.parquet`. `--parts N` sets the default for all tables except nation and region, and `--table-parts` overrides individual tables. The Python query runners and reference generator also accept a single file inside a table subdirectory, as in the existing SF8K dataset. They sort the file list identically on every rank and reject a table that mixes root-level and subdirectory files. Host loading continues to assign row groups across ranks, independently of file boundaries. Input loading remains outside query execution timing.

Generation requires an empty output directory unless `--resume` is supplied. Repeat the same scale factor, part counts and row-group size with `--resume` to reuse completed parts; the generator version must also match. Interrupted temporary parts are regenerated. A manifest prevents readers from accepting a dataset before all parts are complete. After a hard job termination, confirm the old job has ended before removing its `.generation.lock` and resuming. Datasets produced by other tools can be read without this manifest, but their completeness must be checked separately.

Generate all 22 reference results, or select queries with `--queries 4,6,18`:

```bash
python scripts/gen_tpch_reference.py /path/to/sf8k_chunk1g \
  -o /path/to/sf8k_reference --scale-factor 8000 \
  --threads 32 --memory-limit 600GB --temp-directory /path/to/large-scratch
```

Choose memory and scratch limits appropriate for the compute node. Large reference queries can spill substantial intermediate data to disk. Each query is computed once and exported as CSV and Parquet; incomplete exports use `.inprogress` suffixes. Reference file names remain `q01.parquet` through `q22.parquet`, so the query command is unchanged. The legacy C++ TPC-H executables still expect single-file table input; partition discovery is supported by the Python runners.

## Converting a Parquet Dataset

Run the conversion script from the project root after building with Parquet support. It converts all Parquet files belonging to the eight TPC-H tables while preserving file names and table subdirectories. Before conversion, it checks that all tables are present and rejects unfinished input or missing parts recorded in the generation manifest. Without a manifest, it cannot detect missing parts. The output directory must be outside the input directory. The output is custom Parquet unless you pass `--format=vanilla`.

```bash
./scripts/convert_parquet_dataset.sh /path/to/sf100_chunk1g /path/to/sf100_chunk1g_custom
```

Run `./build/parquet_writer` without arguments to see its full usage, including the optional data-page-size argument.

To write standard Parquet in the GPU-friendly profile instead, pass `--format=vanilla`. The Parquet scan reads both formats, so either dataset works with `--input-location file`. `scripts/check_vanilla_parquet.py` compares the converted files with the source files using pyarrow, DuckDB and cuDF.

```bash
./scripts/convert_parquet_dataset.sh /path/to/sf100_chunk1g /path/to/sf100_vanilla --format=vanilla
python -I scripts/check_vanilla_parquet.py /path/to/sf100_chunk1g /path/to/sf100_vanilla
```

To enable Parquet support in the Python extension, pass the same CMake options used by the C++ build:

```bash
CMAKE_ARGS="-DDBCOMPILER_ENABLE_PARQUET=ON -DDBCOMPILER_NVCOMP_ROOT=/path/to/nvcomp_build" \
  pip install --no-build-isolation -e .
```

## Run with Python

Python query plans live in `queries/`. The shared TPC-H runner loads the required table projections, compiles and times the selected plan, and verifies it against the reference output:

```bash
python queries/tpch.py <1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22> <dataset_dir> <reference_dir>
```

Use `--input-location host` to keep input in host memory without caching, or `--input-location cache` to cache projected columns on the device across executions. Use `--input-location file` to stream a dataset converted by `parquet_writer`.

The default `--plan single-gpu` uses the existing query plans with one selected GPU. Use `--plan multi-gpu` for the separate Q1–22 plans in `queries/multi_gpu/`. For example:

```bash
python queries/tpch.py <query_number> <dataset_dir> <reference_dir> \
  --plan multi-gpu --gpus 0 1 --input-location host --compression compressed \
  --num-threads 8
```

`--gpus` selects the ordered GPU group for both loading and execution. Omitting it keeps the current CUDA device. IDs refer to the devices visible to CUDA, so `CUDA_VISIBLE_DEVICES` still filters and renumbers them when set. Host partitions rotate over the selected GPUs' nearby CPU NUMA nodes, and the runtime sets CPU affinity during loading and execution; `numactl` is not required. `--num-instances` defaults to the selected GPU count and must provide at least one instance per selected GPU. Instances map round-robin to the group, and the gathered result uses the first GPU. Reload input for each GPU group when comparing one- and two-GPU runs so scans retain local host storage.

Within each rank, `--exchange-delivery borrow` or `copy` sets delivery for every GPU pair, including instances on the same GPU. The default borrows on the same GPU and over NVLink and copies over PCIe. Across ranks, VMM borrows and NIXL copies. The runner selects dense layout for `--exchange-delivery copy` so broadcast and gather resolve position lists. Multi-rank plans require the dense exchange layout. For a single rank, the default layout follows the selected GPUs’ topology.

Python physical plans can use `BroadcastNode`, `ShuffleNode`, and `GatherNode` for cooperative multi-GPU joins. Hash shuffle routes equal keys to the same instance without replicating payloads. Split shuffle balances each producer's rows without using their values. `query.execute` accepts `gpus`, `num_instances`, `num_hash_partitions`, and `num_threads`; plan nodes carry no GPU IDs. See [the Python interface](python_wrapper.md) for explicit broadcast- and shuffle-join examples.

Use `--scale-factor SF` for the dataset and its reference (`scripts/gen_tpch_reference.py --scale-factor SF`). Q11 uses 0.0001 / SF for its FRACTION substitution parameter.

`--num-threads N` sets the total execution thread budget, including the caller. It defaults to one thread per selected GPU and must provide at least that many. Increasing `--num-instances` does not create extra threads. For in-memory input, `--scan-chunk-rows N` sets the soft row limit for catalog partitions; it has no effect on file-backed input.

### Power Runs

`queries/tpch_power_run.py` runs several rounds of all 22 queries in one session, four by default, and reports every execution's time. `--queries` selects a subset, and `--reference-dir` verifies every result. It loads compressed input into host memory by default. With `--input-location file` it streams a dataset converted by `parquet_writer` instead and runs the plain plans:

```bash
DBCOMPILER_IO_CACHE_BYTES=96G python queries/tpch_power_run.py <converted_dataset_dir> \
  --scale-factor <SF> --input-location file --staging-pool-bytes 96G
```

All queries of a file-backed power run share one I/O cache per CPU NUMA node, so round 1 reads each column chunk from its file once and later rounds read no files. That holds only while the cache budget, `DBCOMPILER_IO_CACHE_BYTES` per node, covers every chunk the workload reads.

Round 1 also pays for growing the pinned pool that holds the cached chunks, because growth populates and pins new memory inside a timed query. `--staging-pool-bytes` sets each node's initial pool size, which is created during loading and counted in `load_ms`. Setting it to the cache budget, or to the size of the data the node will cache if that is smaller, keeps pool growth out of round 1. `staging_pool_bytes` in each query's line shows the pools' total size after the query. Run the script with `--help` for the remaining options.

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

For multi-rank queries, the default VMM transport works with `DBCOMPILER_ENABLE_NIXL=OFF`. Build the Python extension with `DBCOMPILER_ENABLE_NIXL=ON` to use `--cluster-transport nixl`. File input requires `DBCOMPILER_ENABLE_PARQUET=ON`. The following command enables both NIXL and file input.

```bash
CMAKE_ARGS="-DDBCOMPILER_ENABLE_PARQUET=ON -DDBCOMPILER_NVCOMP_ROOT=/path/to/nvcomp_build -DDBCOMPILER_ENABLE_NIXL=ON" \
  pip install --no-build-isolation -e .
```

Every rank runs the same command, and `--cluster` makes it join the ranks that the launcher started. The runner needs the multi-gpu plans. With `--input-location file`, every node needs the same files converted by `parquet_writer` under the same path, for example on its local NVMe drive. Each rank scans only its share of the row groups, but the share depends on the number of ranks, so every node keeps the whole dataset. Only rank 0 reads the reference directory and verifies the result. `--gpus` lists the GPUs that the rank uses on each node. On nodes with several GPUs, list them all, for example `--gpus 0 1 2 3`. `--num-instances` counts across all ranks and defaults to the total GPU count, and `--num-threads` is per rank.

This runs Q4 at scale factor 1000 on four AWS nodes with one GPU each, connected by EFA:

```bash
"${cluster_command[@]}" \
  --env LD_PRELOAD=/lib/x86_64-linux-gnu/libibverbs.so.1:/lib/x86_64-linux-gnu/libefa.so.1 -- env -u UCX_TLS python queries/tpch.py 4 /path/to/dataset "/path/to/reference" --cluster --cluster-transport nixl --nixl-backends LIBFABRIC --scale-factor 1000 --plan multi-gpu --gpus 0 --num-instances 4 --input-location file --pool-percent 95 --num-threads 8
```

File input reads each rank's row groups from disk on every run. The I/O cache keeps them in pinned host memory between runs, and `DBCOMPILER_IO_CACHE_BYTES` raises its budget from the default of 48 GiB per CPU NUMA node. Size it to hold the node's share of the columns that the query reads, so that runs after the first one read no files.

`--nixl-backends` names the NIXL backends that every rank initializes, `UCX` by default. On AWS EFA, use `LIBFABRIC`, which needs NIXL built with `--libfabric /opt/amazon/efa`. The conda environment ships its own `libibverbs` and `libefa`, so `LD_PRELOAD` makes every rank load the system's copies, which the EFA installer's libfabric was built against. The rank on `localhost` inherits the launcher's shell environment, while the ranks reached over ssh start from a login shell. `env -u UCX_TLS` runs on every rank and removes a `UCX_TLS` that the launcher's shell exported, for example for the local testing described below. Adding `--env NIXL_LOG_LEVEL=INFO` makes NIXL log which backends it loads, which helps when ranks fail to connect.

On nodes connected by InfiniBand or plain Ethernet, select `--cluster-transport nixl` with its default `UCX` backend and drop `LD_PRELOAD` and `env -u UCX_TLS`. UCX reads its own variables, such as `UCX_TLS`, which `--env UCX_TLS=...` sets on every rank. On a node whose locked-memory limit is too low for InfiniBand, `UCX_TLS=tcp,cuda_copy,cuda_ipc,self` keeps UCX off it.

### Host Input Across Ranks

Use `--cluster --input-location host` to load ordinary Parquet into CPU memory before query compilation and timing. Every rank reads the same file metadata but loads only its own consecutive run of row groups, balanced by row count, so tables stored in key order keep contiguous keys on each rank. Host partitions rotate over the selected GPUs’ nearby NUMA nodes. The runner prints each rank's loaded rows, partitions, and stored bytes per table. This path supports both `--compression plain` and `compressed`. Local input retains its configured encoding. Exchanges across ranks require the dense layout. Dictionary maintenance stays rank-local, so cluster Q16 groups by string values rather than dictionary IDs.

For direct GPU reads across ranks in an IMEX-enabled NVLink domain, pass `--cluster --cluster-transport vmm` to the query or power runner. In Python use `Cluster.from_environment(transport="vmm")`. Every rank must select the same transport. VMM requires FABRIC pools and fails at startup if a participating GPU cannot map a peer pool. Multi-rank runs use dense exchange.

To isolate transport cost, use the same physical plan, dense exchange layout, and `--pool-kind rmm_fabric` for both runs. Switch `--cluster-transport` between `vmm` and `nixl`. Each query plan specifies which columns to materialize for both transports.

On an IMEX-enabled cluster with CUDA FABRIC support, add `--pool-kind rmm_fabric` to use a fixed RMM GPU pool backed by exportable CUDA VMM memory. The Python equivalent is `Session(..., pool_kind=DevicePoolKind.RMM_FABRIC)`. The selected local GPUs can access the pool. When using NIXL, each rank registers its pool with the transport. Unsupported hardware or missing export authorization fails explicitly, without falling back to `cudaMalloc`. With multi-rank VMM, `--pool-kind automatic` selects `rmm_fabric`, and startup fails if FABRIC is unavailable. With the NIXL transport, `--cluster --pool-kind automatic` tries FABRIC and coordinates a fallback to ordinary RMM on all ranks if any selected GPU lacks FABRIC capability or authorization. It does not check NVLink connectivity. OOM and other initialization errors remain errors. Explicit `--pool-kind rmm_fabric` never falls back. Without `--cluster`, the default allocator is unchanged. FABRIC-capable allocations enable a transport to use cross-node NVLink, but do not force UCX to choose that path. Check IMEX access, cross-node handle import, and UCX transport diagnostics on the allocated compute nodes before claiming NVLink transport. Host input sharding and encoding are unchanged. On the tested GB200 IMEX allocation, the following environment selects CUDA IPC for cross-node GPU reads and TCP for control traffic:

```bash
export UCX_TLS=cuda_ipc,cuda_copy,tcp,self
export UCX_CUDA_IPC_ENABLE_MNNVL=y
export UCX_CUDA_IPC_ENABLE_GET_ZCOPY=y
```

Combine these settings with `--cluster --cluster-transport nixl --nixl-backends UCX --pool-kind rmm_fabric`. To verify the selected path, temporarily set `UCX_LOG_LEVEL=info UCX_PROTO_INFO=y` and look for inter-node `ucp_get` from CUDA memory into CUDA memory with `zero-copy | cuda_ipc/cuda`. Merely seeing `cuda_ipc` in the available endpoint lanes does not confirm it carries the reads. This transport selection is specific to nodes in a working NVLink/IMEX domain; omit it for ordinary RDMA clusters.

With the NIXL UCX backend, each rank creates one UCX communication worker per execution thread (`--num-threads`, defaulting to the number of selected GPUs) when it joins the cluster, and every query reuses them. No separate communication-worker setting is needed.

Host input reads ordinary Parquet without conversion by `parquet_writer` or enabling `DBCOMPILER_ENABLE_PARQUET`. Input stays in host memory, but decoding during loading and query intermediate results still need GPU memory. `--scan-chunk-rows` limits loading chunks by row count, with one oversized row group permitted. The runtime retains whole-stage exchange output in memory and does not implement spilling.

### Testing on One Machine

For development, listing `localhost` more than once runs several ranks on one machine, for example `scripts/launch_cluster.py --hosts localhost,localhost -- build/cluster_check`. `LOCAL_RANK` counts the earlier entries of the host list with the same name, and `--gpus-per-rank` uses it to split `--gpus` among the ranks of one host, so `--gpus 0 1 --gpus-per-rank 1` gives each of two local ranks its own GPU. Ranks can also share one GPU. Each then needs less than half of its memory, through `--pool-percent`, and the ranks' I/O caches share the host's memory, through `DBCOMPILER_IO_CACHE_BYTES`:

```bash
scripts/launch_cluster.py --hosts localhost,localhost --env DBCOMPILER_IO_CACHE_BYTES=12G -- \
  python queries/tpch.py 4 /path/to/dataset /path/to/reference \
  --scale-factor 100 --plan multi-gpu --gpus 0 --input-location file \
  --cluster --cluster-transport nixl --pool-percent 40 --num-threads 8
```
