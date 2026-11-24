#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the supported dbcompiler TPC-H queries, verify them, and write a Markdown report.

Discovers every built query executable in ``<build-dir>/queries`` (``tpch_q<N>`` with an
optional variant suffix such as ``_compressed`` or ``_for_bitpack``), runs each one against a
dataset directory, and compares the parquet it produces against the matching reference in
the reference directory (the parquet files produced by ``gen_tpch_reference.py``).

The comparison is order-sensitive and tolerant: the two tables must have the same
shape and, row for row, every cell must match -- numeric cells within a tolerance
(``abs(got - exp) <= atol + rtol * abs(exp)``) and everything else exactly.

A ``report.md`` (configurable) records, for each query, its execution time and
whether the result is correct. The process exits non-zero if any query did not
produce a correct result.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import polars as pl


# Matches any query binary that starts with ``tpch_q<N>``, with an optional variant suffix
# (e.g. ``tpch_q6`` or ``tpch_q6_compressed``).
# Captures the TPC-H query number so the reference file ``q<NN>.parquet`` can be found; all
# variants of a query share the same reference.
query_binary_re = re.compile(r"^tpch_q(\d+)(_\w+)?$")

status_correct = "CORRECT"
status_incorrect = "INCORRECT"
status_error = "ERROR"
status_no_reference = "NO_REFERENCE"

status_marker = {
    status_correct: "✅ correct",
    status_incorrect: "❌ incorrect",
    status_error: "⚠️ error",
    status_no_reference: "⏭️ no reference",
}

# Only this many mismatching cells are listed per query in the report; the rest are
# summarized as a count so a wholly-wrong result does not produce an enormous file.
max_listed_mismatches = 20


@dataclasses.dataclass
class Mismatch:
    row_idx: int
    column: str
    got: object
    expected: object


@dataclasses.dataclass
class QueryReport:
    name: str
    reference_name: str
    status: str
    detail: str = ""
    jit_ms: float | None = None
    exec_ms_min: float | None = None
    exec_samples: list[float] = dataclasses.field(default_factory=list)
    rows_got: int | None = None
    rows_expected: int | None = None
    column_note: str = ""
    mismatches: list[Mismatch] = dataclasses.field(default_factory=list)
    total_mismatches: int = 0
    stderr_tail: str = ""

    @property
    def is_correct(self) -> bool:
        return self.status == status_correct


def discover_query_binaries(build_dir: Path) -> list[tuple[Path, int, str]]:
    """Return ``(path, query_number, variant)`` for each runnable query binary, sorted.

    ``variant`` is ``""`` for the default codegen path and the trailing suffix otherwise,
    e.g. ``"_llvm"`` for the LLVM path or ``"_for_bitpack"`` for the bit-packed variant.
    """
    queries_dir = build_dir / "queries"
    found: list[tuple[Path, int, str]] = []
    if not queries_dir.is_dir():
        return found
    for entry in sorted(queries_dir.iterdir()):
        if not entry.is_file() or not os.access(entry, os.X_OK):
            continue
        match = query_binary_re.match(entry.name)
        if match is None:
            continue
        found.append((entry, int(match.group(1)), match.group(2) or ""))
    # Group by query number, with the default variant before suffixed variants.
    found.sort(key=lambda item: (item[1], item[2]))
    return found


def build_run_env(conda_prefix: Path | None) -> dict[str, str]:
    """Copy the current environment, prepending the conda env's lib dirs to LD_LIBRARY_PATH.

    The query binaries link against libcudf / libnvvm from the dbcompiler conda env; when
    that env is not already on the loader path the binaries fail to start. Prepending the
    env's ``lib`` and ``nvvm/lib64`` makes the harness runnable from any shell.
    """
    run_env = dict(os.environ)
    if conda_prefix is None:
        return run_env
    extra = [str(conda_prefix / "lib"), str(conda_prefix / "nvvm" / "lib64")]
    existing = run_env.get("LD_LIBRARY_PATH", "")
    run_env["LD_LIBRARY_PATH"] = os.pathsep.join([p for p in [*extra, existing] if p])
    return run_env


def parse_timings(stdout: str) -> tuple[float | None, list[float], float | None]:
    """Extract ``jit_ms``, the ``exec_ms`` samples, and ``exec_ms_min`` from query stdout.

    Every query reports timing via ``report_run_timings`` as three lines:
    ``jit_ms=<v>`` / ``exec_ms=<v0>,<v1>,...`` / ``exec_ms_min=<v>``.
    """
    jit_ms: float | None = None
    samples: list[float] = []
    exec_min: float | None = None
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("jit_ms="):
            jit_ms = _parse_float(line[len("jit_ms=") :])
        elif line.startswith("exec_ms_min="):
            exec_min = _parse_float(line[len("exec_ms_min=") :])
        elif line.startswith("exec_ms="):
            parsed = (_parse_float(p) for p in line[len("exec_ms=") :].split(","))
            samples = [v for v in parsed if v is not None]
    if exec_min is None and samples:
        exec_min = min(samples)
    return jit_ms, samples, exec_min


def _parse_float(text: str) -> float | None:
    try:
        return float(text.strip())
    except ValueError:
        return None


def _to_decimal(value: object) -> Decimal | None:
    """Return ``value`` as a Decimal for numeric comparison, or None if it is not numeric.

    Booleans, strings, dates, and NaN/inf floats are treated as non-numeric so they fall
    back to exact equality. Floats go through ``str`` to avoid binary-rounding artifacts,
    and ints/Decimals stay exact, so large decimal sums are never coerced through float.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return Decimal(str(value))
    return None


def cells_match(got: object, expected: object, rtol: Decimal, atol: Decimal) -> bool:
    if got is None or expected is None:
        return got is None and expected is None
    if isinstance(got, float) and isinstance(expected, float):
        if math.isnan(got) and math.isnan(expected):
            return True
    got_num = _to_decimal(got)
    expected_num = _to_decimal(expected)
    if got_num is not None and expected_num is not None:
        return abs(got_num - expected_num) <= (atol + rtol * abs(expected_num))
    return got == expected


def compare_tables(
    got: pl.DataFrame, expected: pl.DataFrame, rtol: Decimal, atol: Decimal
) -> tuple[bool, str, str, list[Mismatch], int]:
    """Compare two tables order-sensitively with a numeric tolerance.

    Returns ``(is_correct, detail, column_note, mismatches, total_mismatch_count)``.
    """
    column_note = ""
    if list(got.columns) != list(expected.columns):
        column_note = (
            f"column names differ (got {got.columns}, expected {expected.columns}); "
            "compared positionally"
        )

    if got.width != expected.width:
        detail = f"column count mismatch: got {got.width}, expected {expected.width}"
        return False, detail, column_note, [], 0

    mismatches: list[Mismatch] = []
    total = 0
    got_rows = got.rows()
    expected_rows = expected.rows()
    column_names = expected.columns
    for row_idx in range(min(len(got_rows), len(expected_rows))):
        got_row = got_rows[row_idx]
        expected_row = expected_rows[row_idx]
        for col_idx, column in enumerate(column_names):
            if not cells_match(got_row[col_idx], expected_row[col_idx], rtol, atol):
                total += 1
                if len(mismatches) < max_listed_mismatches:
                    mismatches.append(
                        Mismatch(row_idx, column, got_row[col_idx], expected_row[col_idx])
                    )

    detail_parts: list[str] = []
    if len(got_rows) != len(expected_rows):
        detail_parts.append(
            f"row count mismatch: got {len(got_rows)}, expected {len(expected_rows)}"
        )
    if total:
        detail_parts.append(f"{total} cell(s) differ beyond tolerance")
    is_correct = len(got_rows) == len(expected_rows) and total == 0
    detail = "; ".join(detail_parts) if detail_parts else "matches within tolerance"
    return is_correct, detail, column_note, mismatches, total


def run_one_query(
    binary: Path,
    query_number: int,
    dataset_dir: Path,
    reference_dir: Path,
    out_dir: Path,
    run_env: dict[str, str],
    timeout_s: float,
    rtol: Decimal,
    atol: Decimal,
    input_location: str,
) -> QueryReport:
    reference_name = f"q{query_number:02d}.parquet"
    report = QueryReport(name=binary.name, reference_name=reference_name, status=status_error)

    reference_path = reference_dir / reference_name
    if not reference_path.is_file():
        report.status = status_no_reference
        report.detail = f"no reference file at {reference_path}"
        return report

    # The binary writes "<name>.parquet" into its working directory, so run it in out_dir
    # and pass an absolute dataset path (its cwd is not the repo root). Forward the input-location
    # flag only for the non-default (host) case so device runs invoke the binary exactly as before.
    command = [str(binary), str(dataset_dir)]
    if input_location != "device":
        command += ["--input-location", input_location]
    try:
        completed = subprocess.run(
            command,
            cwd=str(out_dir),
            env=run_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        report.detail = f"timed out after {timeout_s:g}s"
        return report

    report.jit_ms, report.exec_samples, report.exec_ms_min = parse_timings(completed.stdout)
    report.stderr_tail = "\n".join(completed.stderr.strip().splitlines()[-20:])

    if completed.returncode != 0:
        if completed.returncode < 0:
            report.detail = f"query killed by signal {-completed.returncode}"
        else:
            report.detail = f"query exited with code {completed.returncode}"
        return report

    output_path = out_dir / f"{binary.name}.parquet"
    if not output_path.is_file():
        report.detail = f"query produced no output parquet at {output_path.name}"
        return report

    try:
        got = pl.read_parquet(output_path)
        expected = pl.read_parquet(reference_path)
    except Exception as exc:  # noqa: BLE001 - surface any load failure in the report
        report.detail = f"failed to load parquet for comparison: {exc}"
        return report

    report.rows_got = got.height
    report.rows_expected = expected.height
    is_correct, detail, column_note, mismatches, total = compare_tables(got, expected, rtol, atol)
    report.detail = detail
    report.column_note = column_note
    report.mismatches = mismatches
    report.total_mismatches = total
    report.status = status_correct if is_correct else status_incorrect
    return report


def _format_cell(value: object) -> str:
    if value is None:
        return "NULL"
    return str(value)


def collect_gpu_info() -> list[str]:
    """Return GPU info bullets from ``nvidia-smi``, or a fallback line if it is unavailable.

    Clock values are a snapshot taken when the report is written; ``max`` is the device's
    rated clock. Every line is always emitted; a field the device does not report (common on
    integrated parts such as GB10, e.g. memory total and memory clock) is shown as ``N/A``.
    """
    fields = [
        "name",
        "driver_version",
        "compute_cap",
        "memory.total",
        "clocks.max.sm",
        "clocks.sm",
        "clocks.max.mem",
        "clocks.mem",
    ]
    try:
        completed = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return ["GPU: nvidia-smi not available"]
    output_lines = completed.stdout.strip().splitlines()
    if completed.returncode != 0 or not output_lines:
        return ["GPU: nvidia-smi not available"]

    values = [v.strip() for v in output_lines[0].split(",")]
    info = dict(zip(fields, values))

    def value_of(key: str) -> str | None:
        raw = info.get(key, "")
        return raw if raw and "N/A" not in raw else None

    def with_unit(key: str, unit: str) -> str:
        value = value_of(key)
        return f"{value} {unit}" if value is not None else "N/A"

    name = value_of("name") or "N/A"
    driver = value_of("driver_version") or "N/A"
    compute_cap = value_of("compute_cap") or "N/A"
    return [
        f"GPU: {name} (driver {driver}, compute capability {compute_cap})",
        f"GPU memory: {with_unit('memory.total', 'MiB')}",
        f"GPU clock (SM): max {with_unit('clocks.max.sm', 'MHz')}, "
        f"current {with_unit('clocks.sm', 'MHz')}",
        f"GPU clock (memory): max {with_unit('clocks.max.mem', 'MHz')}, "
        f"current {with_unit('clocks.mem', 'MHz')}",
    ]


def render_report(
    reports: list[QueryReport], meta: dict[str, str], gpu_info: list[str]
) -> str:
    correct = sum(r.status == status_correct for r in reports)
    incorrect = sum(r.status == status_incorrect for r in reports)
    errored = sum(r.status == status_error for r in reports)
    no_ref = sum(r.status == status_no_reference for r in reports)

    lines: list[str] = []
    lines.append("# dbcompiler query verification report")
    lines.append("")
    lines.append(f"- Generated: {meta['generated']}")
    lines.append(f"- Dataset: `{meta['dataset_dir']}`")
    lines.append(f"- References: `{meta['reference_dir']}` (parquet)")
    lines.append(f"- Build dir: `{meta['build_dir']}`")
    lines.append(f"- Input location: {meta['input_location']}")
    for gpu_line in gpu_info:
        lines.append(f"- {gpu_line}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(
        f"{correct}/{len(reports)} correct"
        + (f", {incorrect} incorrect" if incorrect else "")
        + (f", {errored} errored" if errored else "")
        + (f", {no_ref} without a reference" if no_ref else "")
        + "."
    )
    lines.append("")
    lines.append("| Query | Status | Min exec (ms) | JIT (ms) |")
    lines.append("|---|---|---|---|")
    for r in reports:
        exec_ms = f"{r.exec_ms_min:.3f}" if r.exec_ms_min is not None else "—"
        jit_ms = f"{r.jit_ms:.2f}" if r.jit_ms is not None else "—"
        marker = status_marker[r.status]
        lines.append(f"| `{r.name}` | {marker} | {exec_ms} | {jit_ms} |")
    lines.append("")

    detailed = [r for r in reports if r.status != status_correct or r.column_note]
    if detailed:
        lines.append("## Details")
        lines.append("")
        for r in detailed:
            lines.append(f"### `{r.name}` — {status_marker[r.status]}")
            lines.append("")
            lines.append(f"- Reference: `{r.reference_name}`")
            if r.exec_samples:
                samples = ", ".join(f"{s:.3f}" for s in r.exec_samples)
                lines.append(f"- Exec samples (ms): {samples}")
            if r.column_note:
                lines.append(f"- Note: {r.column_note}")
            if r.detail:
                lines.append(f"- Result: {r.detail}")
            if r.mismatches:
                lines.append("")
                shown = len(r.mismatches)
                header = f"First {shown} mismatching cell(s)"
                if r.total_mismatches > shown:
                    header += f" of {r.total_mismatches}"
                lines.append(f"{header}:")
                lines.append("")
                lines.append("| Row | Column | Got | Expected |")
                lines.append("|---|---|---|---|")
                for m in r.mismatches:
                    lines.append(
                        f"| {m.row_idx} | `{m.column}` | {_format_cell(m.got)} | "
                        f"{_format_cell(m.expected)} |"
                    )
            if r.stderr_tail and r.status == status_error:
                lines.append("")
                lines.append("stderr (last lines):")
                lines.append("")
                lines.append("```")
                lines.append(r.stderr_tail)
                lines.append("```")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset_dir", type=Path, help="Directory of TPC-H table parquet files")
    parser.add_argument(
        "reference_dir",
        type=Path,
        help="Directory of reference results, e.g. dataset/references (q<NN>.parquet)",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=Path("build"),
        help="Build directory; query binaries are read from <build-dir>/queries (default: build)",
    )
    parser.add_argument(
        "-o",
        "--report",
        type=Path,
        default=Path("report.md"),
        help="Path to write the Markdown report (default: report.md)",
    )
    parser.add_argument(
        "-q",
        "--queries",
        type=str,
        default=None,
        help="Restrict to these TPC-H query numbers, e.g. '1,6' or '1-4'. Default: all discovered.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-2,
        help="Relative tolerance for numeric cell comparison (default: 1e-2)",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-2,
        help="Absolute tolerance for numeric cell comparison (default: 1e-2)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=1800.0,
        help="Per-query timeout in seconds (default: 1800)",
    )
    parser.add_argument(
        "--conda-prefix",
        type=Path,
        default=os.environ.get("CONDA_PREFIX"),
        help="Conda env prefix whose lib dirs are added to LD_LIBRARY_PATH "
        "(default: $CONDA_PREFIX)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for the parquet each query writes (default: a temp dir, removed on exit)",
    )
    parser.add_argument(
        "--keep-outputs",
        action="store_true",
        help="Keep the query output parquets instead of deleting the temp dir",
    )
    parser.add_argument(
        "--input-location",
        choices=("device", "host"),
        default="device",
        help="Where each query stages its loaded input table; forwarded to every query binary as "
        "--input-location (default: device, which sends no flag for backward compatibility)",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    reference_dir = args.reference_dir.resolve()
    build_dir = args.build_dir.resolve()

    if not dataset_dir.is_dir():
        print(f"error: dataset directory does not exist: {dataset_dir}", file=sys.stderr)
        return 2
    if not reference_dir.is_dir():
        print(f"error: reference directory does not exist: {reference_dir}", file=sys.stderr)
        return 2

    binaries = discover_query_binaries(build_dir)
    if not binaries:
        print(
            f"error: no query binaries found in {build_dir / 'queries'} "
            "(build the tpch_q* targets first)",
            file=sys.stderr,
        )
        return 2

    if args.queries is not None:
        wanted = parse_query_numbers(args.queries)
        binaries = [b for b in binaries if b[1] in wanted]
        if not binaries:
            print(f"error: no discovered binaries match --queries {args.queries}", file=sys.stderr)
            return 2

    run_env = build_run_env(args.conda_prefix.resolve() if args.conda_prefix else None)
    rtol = Decimal(str(args.rtol))
    atol = Decimal(str(args.atol))

    if args.out_dir is not None:
        out_dir = args.out_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        cleanup_out_dir = False
    else:
        out_dir = Path(tempfile.mkdtemp(prefix="dbcompiler_verify_"))
        cleanup_out_dir = not args.keep_outputs

    reports: list[QueryReport] = []
    try:
        for binary, query_number, variant in binaries:
            print(f"Running {binary.name} ...", file=sys.stderr, flush=True)
            report = run_one_query(
                binary,
                query_number,
                dataset_dir,
                reference_dir,
                out_dir,
                run_env,
                args.timeout,
                rtol,
                atol,
                args.input_location,
            )
            reports.append(report)
            summary = status_marker[report.status]
            if report.exec_ms_min is not None:
                summary += f" ({report.exec_ms_min:.3f} ms)"
            print(f"  {binary.name}: {summary} — {report.detail}", file=sys.stderr, flush=True)
    finally:
        if cleanup_out_dir:
            shutil.rmtree(out_dir, ignore_errors=True)
        elif args.keep_outputs or args.out_dir is not None:
            print(f"Query outputs kept in {out_dir}", file=sys.stderr)

    meta = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_dir": str(dataset_dir),
        "reference_dir": str(reference_dir),
        "build_dir": str(build_dir),
        "input_location": args.input_location,
    }
    report_text = render_report(reports, meta, collect_gpu_info())
    args.report.write_text(report_text, encoding="utf-8")

    correct = sum(r.is_correct for r in reports)
    print(
        f"\nWrote {args.report} — {correct}/{len(reports)} queries correct.",
        file=sys.stderr,
    )
    return 0 if all(r.is_correct for r in reports) else 1


def parse_query_numbers(spec: str) -> set[int]:
    """Parse a query selector like ``'1,6'`` or ``'1-4,21'`` into a set of query numbers."""
    numbers: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_str, hi_str = part.split("-", 1)
            numbers.update(range(int(lo_str), int(hi_str) + 1))
        else:
            numbers.add(int(part))
    return numbers


if __name__ == "__main__":
    sys.exit(main())
