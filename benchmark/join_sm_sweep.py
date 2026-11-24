#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a join SM sweep: python benchmark/join_sm_sweep.py --output-dir /tmp/join-results.

Requires the dbcompiler environment, matplotlib, an idle Hopper-or-newer discrete GPU,
and MPS with -S / sm_partition support. Sweeps all available chunk counts (8 SMs each);
the final partition may receive leftover SMs. Each run measures and plots fresh results.
The binary path, GPU index, and clock targets are fixed below for this repository/machine.
Locks clocks for the entire sweep, including the no-MPS baseline. Requires root or
passwordless/cached sudo. Start with automatic clocks: cleanup resets clocks to automatic
and restores persistence mode. Existing custom clock locks are not preserved.
Writes clock-actions.json. Dynamic-MPS data is rejected.
Protocol: https://docs.nvidia.com/deploy/mps/595/when-to-use-mps.html#static-sm-partitioning
"""

import argparse
from contextlib import ExitStack, contextmanager
import csv
import io
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


repo_root = Path(__file__).resolve().parents[1]
benchmark_binary = repo_root / "build/join-research/benchmark/join_benchmark"
gpu_index = 0
gpu_clock_mhz = 2325
memory_clock_mhz = 12481


def command(args, timeout=600, **kwargs):
    result = subprocess.run(args, text=True, capture_output=True, timeout=timeout, **kwargs)
    if result.returncode:
        raise RuntimeError(f"Command failed: {args}\n{result.stdout}{result.stderr}")
    return result.stdout


@contextmanager
def locked_clocks(output_dir, uuid):
    persistence = command(["nvidia-smi", "-i", uuid, "--query-gpu=persistence_mode",
                           "--format=csv,noheader"]).strip()
    if persistence not in ("Enabled", "Disabled"):
        raise RuntimeError(f"Cannot read persistence mode: {persistence}")
    prefix = [] if os.geteuid() == 0 else ["sudo", "-n"]
    actions = []

    def configure(*options):
        result = subprocess.run(prefix + ["nvidia-smi", "-i", uuid, *options],
                                text=True, capture_output=True, timeout=30)
        actions.append(dict(options=options, returncode=result.returncode,
                            stdout=result.stdout, stderr=result.stderr))
        (output_dir / "clock-actions.json").write_text(json.dumps(actions, indent=2) + "\n")
        if result.returncode:
            raise RuntimeError(f"Clock configuration failed: {options}\n"
                               f"{result.stdout}{result.stderr}\n"
                               "Clock changes require root or working sudo -n; no unlocked fallback.")

    # Register cleanup before each change, including failures while saving the command log.
    # ExitStack attempts every restoration even if an earlier cleanup fails.
    with ExitStack() as cleanup:
        if persistence == "Disabled":
            cleanup.callback(configure, "-pm", "0")
            configure("-pm", "1")
        cleanup.callback(configure, "-rgc")
        configure("-lgc", f"{gpu_clock_mhz},{gpu_clock_mhz}")
        cleanup.callback(configure, "-rmc")
        configure("-lmc", f"{memory_clock_mhz},{memory_clock_mhz}")
        print(f"Clock targets: SM {gpu_clock_mhz} MHz, memory {memory_clock_mhz} MHz", flush=True)
        yield


@contextmanager
def mps_session(env, output_dir):
    # Only control our private daemon, and always stop it, including on benchmark failure.
    with tempfile.TemporaryDirectory(prefix="join-mps-") as directory:
        env = dict(env, CUDA_MPS_PIPE_DIRECTORY=directory + "/pipe",
                   CUDA_MPS_LOG_DIRECTORY=directory + "/log")
        Path(env["CUDA_MPS_PIPE_DIRECTORY"]).mkdir()
        Path(env["CUDA_MPS_LOG_DIRECTORY"]).mkdir()
        try:
            command(["nvidia-cuda-mps-control", "-d", "-S"], env=env, timeout=30)
            command(["nvidia-cuda-mps-control"], input="get_server_list\n", env=env, timeout=30)
            yield env
        finally:
            try:
                command(["nvidia-cuda-mps-control"], input="quit\n", env=env, timeout=30)
            finally:
                shutil.copytree(env["CUDA_MPS_LOG_DIRECTORY"], output_dir / "mps-logs")


@contextmanager
def sm_partition(env, uuid, chunks):
    partition = command(["nvidia-cuda-mps-control"],
                        input=f"sm_partition add {uuid} {chunks}\n", env=env, timeout=30).strip()
    # Some releases wrap the ID in "Partition <ID> created" instead of returning just the ID.
    partition = partition.removeprefix("Partition ").removesuffix(" created")
    # MPS can report a command error on stdout even when the process exits successfully.
    partition_gpu, _, partition_token = partition.partition("/")
    if partition_gpu != uuid or not partition_token or len(partition.split()) != 1:
        raise RuntimeError(f"Could not create static SM partition: {partition}")
    try:
        yield dict(env, CUDA_MPS_SM_PARTITION=partition)
    finally:
        reply = command(["nvidia-cuda-mps-control"],
                        input=f"sm_partition rm {partition}\n", env=env, timeout=30).strip()
        if reply not in (f"Partition {partition} removed",
                         f"Partition {partition_token} removed"):
            raise RuntimeError(f"Could not remove static SM partition: {reply}")


def measure(args, env, chunks=0, max_sms=None):
    mode = "static_mps" if chunks else "no_mps"
    output = command([str(benchmark_binary), str(args.build_rows), str(args.probe_rows),
                      str(args.matching_rate), str(args.runs)], env=env)
    samples = list(csv.DictReader(io.StringIO(output)))
    if len(samples) != args.runs:
        raise RuntimeError("Unexpected number of benchmark samples")
    sms = int(samples[0]["visible_sms"])
    if chunks and not chunks * 8 <= sms <= (max_sms or chunks * 8):
        raise RuntimeError(f"Static partition has {sms} SMs; expected {chunks * 8}"
                           f" to {max_sms or chunks * 8}")
    for row in samples:
        if int(row["visible_sms"]) != sms or row["output_rows"] != row["expected_rows"]:
            raise RuntimeError("Inconsistent SM count or incorrect join output")
        row.update(mode=mode, chunks=chunks, partition_id=env.get("CUDA_MPS_SM_PARTITION", ""))
    with (args.output_dir / "samples.csv").open("a", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(samples[0]))
        if mode == "no_mps":
            writer.writeheader()
        writer.writerows(samples)
    print(f"{mode}, {chunks} chunks: {sms} SMs", flush=True)
    summary = dict(mode=mode, chunks=chunks, visible_sms=sms)
    for phase in ("build", "probe"):
        # rows / milliseconds / 1000 = million rows per second.
        rates = [int(row[f"{phase}_rows"]) / float(row[f"{phase}_ms"]) / 1000 for row in samples]
        summary[f"{phase}_median"] = statistics.median(rates)
    return summary


def run_sweep(args):
    if not benchmark_binary.is_file() or not shutil.which("nvidia-cuda-mps-control"):
        raise RuntimeError("Build join_benchmark and install MPS before running")
    if "--static-partitioning" not in command(["nvidia-cuda-mps-control", "--help"]):
        raise RuntimeError("Installed MPS lacks static SM partitioning (-S). Upgrade the NVIDIA "
                           "driver/MPS together before running; no dynamic-MPS fallback is used.")
    if "nvidia-cuda-mps" in command(["ps", "-eo", "comm="]):
        raise RuntimeError("An MPS service already exists; it will not be changed")
    if command(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip():
        raise RuntimeError("Run the sweep on an idle GPU")
    gpu = command(["nvidia-smi", "-i", str(gpu_index),
                   "--query-gpu=uuid,name,compute_cap", "--format=csv,noheader"])
    uuid, name, capability = next(csv.reader([gpu.strip()], skipinitialspace=True))
    if int(capability.split(".")[0]) < 9 or "Tegra" in name or "Orin" in name:
        raise RuntimeError("This sweep uses 8-SM chunks for Hopper-or-newer discrete GPUs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "samples.csv").exists():
        raise RuntimeError("Choose a new output directory; samples.csv already exists")
    env = {key: value for key, value in os.environ.items() if not key.startswith("CUDA_MPS_")}
    env["CUDA_VISIBLE_DEVICES"] = uuid
    with locked_clocks(args.output_dir, uuid):
        summaries = [measure(args, env)]
        baseline_sms = summaries[0]["visible_sms"]
        with mps_session(env, args.output_dir) as mps_env:
            # Hardware grouping can leave more than seven SMs outside complete chunks. Ask MPS.
            layout = command(["nvidia-cuda-mps-control"], input="lspart\n", env=mps_env, timeout=30)
            (args.output_dir / "partition-layout.txt").write_text(layout)
            devices = [line.split() for line in layout.splitlines() if line.startswith("GPU-")]
            if len(devices) != 1 or len(devices[0]) != 5:
                raise RuntimeError(f"Expected one unpartitioned GPU in lspart output: {layout}")
            max_chunks = int(devices[0][1])
            if int(devices[0][2]) != 0 or int(devices[0][3]) != baseline_sms:
                raise RuntimeError("MPS partition capacity does not match the idle baseline GPU")
            if max_chunks == 0:
                raise RuntimeError("GPU has no complete 8-SM chunks available")
            for chunks in range(1, max_chunks + 1):
                # At full allocation MPS may also assign leftover SMs. Plot the actual CUDA count.
                max_sms = baseline_sms if chunks == max_chunks else chunks * 8
                with sm_partition(mps_env, uuid, chunks) as client_env:
                    summaries.append(measure(args, client_env, chunks, max_sms))
    return name, summaries


def plot_results(args, gpu_name, summaries):
    output_dir = args.output_dir
    with (output_dir / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    baseline = next(row for row in summaries if row["mode"] == "no_mps")
    points = sorted((row for row in summaries if row["mode"] == "static_mps"),
                    key=lambda row: row["visible_sms"])
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    sms = [row["visible_sms"] for row in points]
    for phase, color in (("build", "tab:blue"), ("probe", "tab:orange")):
        ax.plot(sms, [row[f"{phase}_median"] for row in points], "o-", color=color, label=phase)
        ax.axhline(baseline[f"{phase}_median"], color=color, linestyle="--", label=f"{phase} (no MPS)")
    ax.set(title=f"{gpu_name}\nBuild {args.build_rows:,} / Probe {args.probe_rows:,} rows"
                 f"; match probability {args.matching_rate:.1%}",
           xlabel="SMs in static MPS partition (CUDA-reported)", ylabel="Throughput (Mrows/s)", ylim=(0, None))
    fig.supxlabel(f"Clock targets: SM {gpu_clock_mhz} MHz, memory {memory_clock_mhz} MHz.\n"
                  "MPS static SM partitioning. Median throughput.\n"
                  "Timed: build.finalize / probe.execute + synchronization; includes matched row-index output.\n"
                  "Excludes JIT and input generation; result column values are not gathered.",
                  fontsize=9)
    ax.grid(alpha=0.2)
    ax.legend()
    for extension in ("png", "svg"):
        fig.savefig(output_dir / f"join_sm_throughput.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--build-rows", type=int, default=400_000_000)
    parser.add_argument("--probe-rows", type=int, default=400_000_000)
    parser.add_argument("--matching-rate", type=float, default=0.01)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if min(args.build_rows, args.probe_rows, args.runs) < 1 or not 0 <= args.matching_rate <= 1:
        parser.error("Row counts and runs must be positive; matching-rate must be in [0, 1]")
    gpu_name, summaries = run_sweep(args)
    plot_results(args, gpu_name, summaries)
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
