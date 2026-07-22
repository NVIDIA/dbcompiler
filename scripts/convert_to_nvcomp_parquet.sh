#!/usr/bin/env bash

set -euo pipefail

usage() {
  echo "Usage: $0 <input_dataset_dir> <output_dataset_dir>" >&2
}

if [[ $# -ne 2 ]]; then
  usage
  exit 1
fi

input_dir=$1
output_dir=$2
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "${script_dir}/.." && pwd)
parquet_writer="${project_root}/build/parquet_writer"

if [[ ! -d "${input_dir}" ]]; then
  echo "Error: input dataset directory does not exist: ${input_dir}" >&2
  exit 1
fi

input_dir=$(realpath -- "${input_dir}")
output_dir=$(realpath -m -- "${output_dir}")
if [[ "${input_dir}" == "${output_dir}" ]]; then
  echo "Error: input and output dataset directories must be different." >&2
  exit 1
fi

if [[ ! -x "${parquet_writer}" ]]; then
  echo "Error: parquet writer is not built: ${parquet_writer}" >&2
  echo "Build the project with DBCOMPILER_ENABLE_PARQUET=ON first." >&2
  exit 1
fi

shopt -s nullglob
input_paths=("${input_dir}"/*.parquet)
if [[ ${#input_paths[@]} -eq 0 ]]; then
  echo "Error: no Parquet files found in ${input_dir}" >&2
  exit 1
fi

mkdir -p "${output_dir}"

for input_path in "${input_paths[@]}"; do
  output_path="${output_dir}/${input_path##*/}"
  echo "Converting ${input_path} to ${output_path}"
  "${parquet_writer}" "${input_path}" "${output_path}"
done
