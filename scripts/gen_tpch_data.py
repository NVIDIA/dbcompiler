#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate TPC-H Parquet tables with independent, resumable part processes."""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from tpch_dataset import generation_manifest, tpch_tables


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def stop_generators(processes: list[subprocess.Popen]) -> None:
    """Stop all active generator groups and reap them before releasing the dataset lock."""
    def send_signal(process: subprocess.Popen, signum: int) -> None:
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass

    for process in processes:
        send_signal(process, signal.SIGTERM)
    deadline = time.monotonic() + 5
    for process in processes:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for process in processes:
        if process.poll() is None:
            send_signal(process, signal.SIGKILL)
    for process in processes:
        process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--scale-factor", type=float, required=True)
    parser.add_argument("--parts", type=positive_int, default=1,
                        help="Parts per table, except nation and region (default: 1)")
    parser.add_argument("--table-parts", default="",
                        help="Override counts, e.g. lineitem=128,orders=32,partsupp=16")
    parser.add_argument("--jobs", type=positive_int, default=4)
    parser.add_argument("--threads", type=positive_int, default=8, help="Threads per process")
    parser.add_argument("--row-group-bytes", type=positive_int, default=1_000_000_000)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse valid completed parts from an identical generation configuration")
    args = parser.parse_args()
    if not math.isfinite(args.scale_factor) or args.scale_factor <= 0:
        parser.error("--scale-factor must be finite and positive")
    tables = {table: 1 if table in ("nation", "region") else args.parts for table in tpch_tables}
    try:
        for override in filter(None, args.table_parts.split(",")):
            table, count = override.split("=")
            if table not in tables:
                raise ValueError(f"Unknown table: {table}")
            tables[table] = positive_int(count)
    except (ValueError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))

    import pyarrow.parquet as pq

    version = subprocess.check_output(["tpchgen-cli", "--version"], text=True).strip()
    config = {"scale_factor": args.scale_factor, "tables": tables,
              "row_group_bytes": args.row_group_bytes, "generator": version}
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / generation_manifest
    # Exclusive creation prevents two generators from writing the same part concurrently.
    lock_path = root / ".generation.lock"
    try:
        lock = lock_path.open("x")
    except FileExistsError:
        parser.error(f"Generation lock exists: {lock_path}; remove it only after its job has ended")
    with lock:
        lock.write("Remove only after confirming no generator is running.\n")
    try:
        # Validate under the lock so another generator cannot change the checked state.
        if args.resume:
            if not manifest_path.is_file():
                parser.error(f"Cannot resume without {manifest_path}")
            previous = json.loads(manifest_path.read_text())
            if any(previous.get(key) != value for key, value in config.items()):
                parser.error("Resume configuration differs from the recorded generation configuration")
        elif any(path != lock_path for path in root.iterdir()):
            parser.error(f"Output directory is not empty: {root}; use --resume for this script's datasets")

        def write_manifest(complete: bool) -> None:
            temporary = manifest_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps({**config, "complete": complete}, indent=2) + "\n")
            temporary.replace(manifest_path)

        write_manifest(False)

        def prepare_part(task: tuple[str, int]) -> tuple[list[str], Path] | None:
            table, part = task
            parts = tables[table]
            path = root / (f"{table}.parquet" if parts == 1 else f"{table}/{table}.{part}.parquet")
            if path.exists():
                pq.ParquetFile(path).metadata
                print(f"Reusing {path.relative_to(root)}", flush=True)
                return
            temporary = path.with_suffix(".parquet.inprogress")
            if temporary.exists():
                # The matching manifest and exclusive lock establish ownership of this stale part.
                temporary.unlink()
            command = ["tpchgen-cli", "parquet", "-s", str(args.scale_factor), "-T", table,
                       "-n", str(args.threads), "--output-dir", str(root),
                       "--row-group-bytes", str(args.row_group_bytes), "--no-progress"]
            if parts > 1:
                command += ["--parts", str(parts), "--part", str(part)]
            return command, path

        tasks = [(table, part) for table in sorted(tables, key=lambda name: name != "lineitem")
                 for part in range(1, tables[table] + 1)]
        pending = iter(tasks)
        exhausted = False
        running: dict[subprocess.Popen, Path] = {}
        interruption: int | None = None

        def interrupted(signum: int, frame: object) -> None:
            # Do not raise between Popen returning and recording the process for cleanup.
            nonlocal interruption
            interruption = signum

        previous_interrupt_handler = signal.signal(signal.SIGINT, interrupted)
        previous_termination_handler = signal.signal(signal.SIGTERM, interrupted)
        try:
            while not exhausted or running:
                if interruption is not None:
                    raise SystemExit(128 + interruption)
                # Check failures before starting any more parts.
                for process, path in list(running.items()):
                    returncode = process.poll()
                    if returncode is None:
                        continue
                    if returncode != 0:
                        raise subprocess.CalledProcessError(returncode, process.args)
                    metadata = pq.ParquetFile(path).metadata
                    print(f"Completed {path.relative_to(root)}: {metadata.num_rows} rows", flush=True)
                    del running[process]
                while not exhausted and len(running) < args.jobs:
                    if interruption is not None:
                        raise SystemExit(128 + interruption)
                    task = next(pending, None)
                    if task is None:
                        exhausted = True
                        break
                    prepared = prepare_part(task)
                    if prepared is not None:
                        if interruption is not None:
                            raise SystemExit(128 + interruption)
                        command, path = prepared
                        process = subprocess.Popen(command, start_new_session=True)
                        running[process] = path
                if running:
                    time.sleep(0.1)
        finally:
            # Repeated signals must not interrupt cleanup and leave writers behind without a lock.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            try:
                stop_generators(list(running))
            finally:
                signal.signal(signal.SIGINT, previous_interrupt_handler)
                signal.signal(signal.SIGTERM, previous_termination_handler)
        if interruption is not None:
            raise SystemExit(128 + interruption)
        expected_paths = set()
        for table, parts in tables.items():
            paths = ([root / f"{table}.parquet"] if parts == 1 else
                     [root / table / f"{table}.{part}.parquet" for part in range(1, parts + 1)])
            expected_paths.update(paths)
            schema = pq.ParquetFile(paths[0]).schema_arrow
            if any(not pq.ParquetFile(path).schema_arrow.equals(schema) for path in paths):
                raise ValueError(f"Inconsistent schemas for {table}")
        if set(root.rglob("*.parquet")) != expected_paths or any(root.rglob("*.inprogress")):
            raise ValueError("Dataset contains unexpected files or unfinished parts")
        write_manifest(True)
        print(f"Dataset complete: {root}", flush=True)
    finally:
        lock_path.unlink()


if __name__ == "__main__":
    main()
