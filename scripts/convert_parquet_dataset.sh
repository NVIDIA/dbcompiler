#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
  echo "Usage: $0 <input_dataset_dir> <output_dataset_dir> [parquet_writer options...]" >&2
  echo "  Writes custom Parquet unless --format=vanilla is given." >&2
}

if [[ $# -lt 2 ]]; then
  usage
  exit 1
fi

input_dir=$1
output_dir=$2
shift 2
writer_options=("$@")
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "${script_dir}/.." && pwd)
parquet_writer="${project_root}/build/parquet_writer"

if [[ ! -d "${input_dir}" ]]; then
  echo "Error: input dataset directory does not exist: ${input_dir}" >&2
  exit 1
fi

input_dir=$(realpath -- "${input_dir}")
output_dir=$(realpath -m -- "${output_dir}")
if [[ "${input_dir}" == "${output_dir}" || "${output_dir}" == "${input_dir}/"* ]]; then
  echo "Error: output dataset must be outside the input directory." >&2
  exit 1
fi

# Leftover files from an earlier conversion, such as extra table parts, would be loaded by the query
# runner alongside the new ones.
if [[ -e "${output_dir}" ]] && [[ ! -d "${output_dir}" || -n "$(ls -A -- "${output_dir}")" ]]; then
  echo "Error: output dataset directory must be empty or not exist: ${output_dir}" >&2
  exit 1
fi

if [[ ! -x "${parquet_writer}" ]]; then
  echo "Error: parquet writer is not built: ${parquet_writer}" >&2
  echo "Build the writer with cmake --build build --target parquet_writer." >&2
  exit 1
fi

# Validate every table before converting any files, using the same discovery as the query runner.
# Files are listed by their names in the dataset, not by symlink targets, so that a linked file is
# written under the name the query runner looks for.
input_list=$(mktemp)
trap 'rm -f -- "${input_list}"' EXIT
python - "${script_dir}" "${input_dir}" > "${input_list}" <<'PY'
import os
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from tpch_dataset import table_parquet_files, tpch_tables

dataset_dir = Path(sys.argv[2])
try:
    paths = [path for table in tpch_tables for path in table_parquet_files(dataset_dir, table)]
except (ValueError, OSError) as error:
    sys.exit(f"Error: {error}")
for path in paths:
    sys.stdout.buffer.write(os.fsencode(path.relative_to(dataset_dir)) + b"\0")
PY

while IFS= read -r -d '' relative_path; do
  input_path="${input_dir}/${relative_path}"
  output_path="${output_dir}/${relative_path}"
  mkdir -p -- "$(dirname -- "${output_path}")"
  echo "Converting ${input_path} to ${output_path}"
  "${parquet_writer}" "${writer_options[@]}" "${input_path}" "${output_path}"
done < "${input_list}"
