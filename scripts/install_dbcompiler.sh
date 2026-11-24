#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

readonly default_scale_factor=100
readonly environment_name="dbcompiler"
readonly parquet_row_group_bytes=1000000000

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "${script_dir}/.." && pwd)

fail() {
  echo "Error: $*" >&2
  exit 1
}

expand_path() {
  local path=$1

  case "${path}" in
    "~") path=${HOME} ;;
    "~/"*) path="${HOME}/${path#\~/}" ;;
  esac

  realpath -m -- "${path}"
}

prompt_for_path() {
  local prompt=$1
  local default_path=$2
  local response

  printf '%s [%s]: ' "${prompt}" "${default_path}" >&2
  if ! IFS= read -r response; then
    fail "could not read a response from standard input"
  fi

  if [[ -z "${response}" ]]; then
    response=${default_path}
  fi
  expand_path "${response}"
}

prompt_for_scale_factor() {
  local default_value=$1
  local response

  while true; do
    printf 'TPC-H scale factor [%s]: ' "${default_value}" >&2
    if ! IFS= read -r response; then
      fail "could not read a response from standard input"
    fi

    if [[ -z "${response}" ]]; then
      response=${default_value}
    fi
    if [[ "${response}" =~ ^[0-9]+([.][0-9]+)?$ ]] &&
      awk -v value="${response}" 'BEGIN { exit !(value > 0) }'; then
      printf '%s\n' "${response}"
      return 0
    fi

    echo "Scale factor must be a positive number, such as 1, 10, or 100." >&2
  done
}

download_file() {
  local url=$1
  local output_path=$2

  if command -v curl >/dev/null 2>&1; then
    curl --fail --location --retry 3 --output "${output_path}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget --tries=3 --output-document="${output_path}" "${url}"
  else
    fail "curl or wget is required to download Miniforge"
  fi
}

resolve_latest_release_url() {
  local latest_url=$1
  local headers_path=$2

  if command -v curl >/dev/null 2>&1; then
    curl --fail --silent --show-error --head --dump-header "${headers_path}" \
      --output /dev/null "${latest_url}"
  elif command -v wget >/dev/null 2>&1; then
    wget --server-response --spider "${latest_url}" 2>"${headers_path}"
  else
    fail "curl or wget is required to resolve the latest Miniforge release"
  fi

  awk '
    tolower($1) == "location:" &&
      $2 ~ /^https:\/\/github[.]com\/conda-forge\/miniforge\/releases\/download\// {
      sub(/\r$/, "", $2)
      print $2
      exit
    }
  ' "${headers_path}"
}

dataset_is_complete() {
  local dataset_dir=$1

  "${mamba_executable}" run --name "${environment_name}" \
    python -c '
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from tpch_dataset import table_parquet_paths, tpch_tables

try:
    for table in tpch_tables:
        table_parquet_paths(Path(sys.argv[2]), table)
except (ValueError, OSError) as error:
    sys.exit(f"Error: {error}")
' "${script_dir}" "${dataset_dir}"
}

reference_is_complete() {
  local reference_dir=$1
  local query_id
  local query_name

  for query_id in {1..22}; do
    printf -v query_name 'q%02d' "${query_id}"
    if [[ ! -f "${reference_dir}/${query_name}.csv" ||
      ! -f "${reference_dir}/${query_name}.parquet" ]]; then
      return 1
    fi
  done
  return 0
}

if [[ $(uname -s) != "Linux" ]]; then
  fail "this project currently provides Conda environment files only for Linux"
fi

case $(uname -m) in
  x86_64)
    miniforge_arch="x86_64"
    environment_file="${project_root}/conda/env-x86_64.yml"
    ;;
  aarch64 | arm64)
    miniforge_arch="aarch64"
    environment_file="${project_root}/conda/env-aarch64.yml"
    ;;
  *) fail "unsupported architecture: $(uname -m)" ;;
esac

echo "DBCompiler setup"
echo "This installs Miniforge, creates the dbcompiler environment, and generates a TPC-H"
echo "Parquet dataset and its reference query results. Disk usage grows with the selected"
echo "scale factor."
echo

install_root=$(prompt_for_path "Installation and dataset root directory" "${HOME}/dbcompiler")
scale_factor=$(prompt_for_scale_factor "${default_scale_factor}")
printf 'Parquet parts per large table [1]: '
IFS= read -r parquet_parts || fail "could not read the part count"
parquet_parts=${parquet_parts:-1}
[[ "${parquet_parts}" =~ ^[1-9][0-9]*$ ]] || fail "part count must be a positive integer"

miniforge_dir="${install_root}/miniforge3"
environment_prefix="${miniforge_dir}/envs/${environment_name}"
dataset_dir="${install_root}/datasets/sf${scale_factor}_chunk1g"
reference_dir="${install_root}/datasets/sf${scale_factor}_reference"

if [[ -e "${install_root}" && ! -d "${install_root}" ]]; then
  fail "${install_root} already exists but is not a directory"
fi
if [[ -e "${miniforge_dir}" && ! -x "${miniforge_dir}/bin/mamba" ]]; then
  fail "${miniforge_dir} already exists but does not contain bin/mamba"
fi
if [[ -e "${environment_prefix}" && ! -d "${environment_prefix}/conda-meta" ]]; then
  fail "${environment_prefix} already exists but is not a Conda environment"
fi
if [[ -d "${reference_dir}" ]] && ! reference_is_complete "${reference_dir}" &&
  [[ -n $(find "${reference_dir}" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
  fail "${reference_dir} is not empty and does not contain complete reference results"
fi

echo
echo "Root:       ${install_root}"
echo "Miniforge:  ${miniforge_dir}"
echo "Environment: ${environment_name} (${environment_prefix})"
echo "Dataset:     ${dataset_dir}"
echo "Reference:   ${reference_dir}"
echo "Scale factor: ${scale_factor}"
echo

mamba_executable="${miniforge_dir}/bin/mamba"
if [[ -x "${mamba_executable}" ]]; then
  echo "Using the existing Miniforge installation at ${miniforge_dir}."
else
  command -v sha256sum >/dev/null 2>&1 || fail "sha256sum is required to verify Miniforge"

  temporary_dir=$(mktemp -d "${TMPDIR:-/tmp}/dbcompiler-setup.XXXXXX")
  trap 'rm -rf -- "${temporary_dir}"' EXIT

  echo "Resolving the latest Miniforge release..."
  release_download_prefix="https://github.com/conda-forge/miniforge/releases/download/"
  latest_download_prefix="https://github.com/conda-forge/miniforge/releases/latest/download"
  latest_installer_url="${latest_download_prefix}/Miniforge3-Linux-${miniforge_arch}.sh"
  headers_path="${temporary_dir}/latest-release.headers"
  resolved_release_url=$(resolve_latest_release_url "${latest_installer_url}" "${headers_path}")
  if [[ "${resolved_release_url}" != "${release_download_prefix}"* ]]; then
    fail "could not resolve the latest Miniforge release URL"
  fi

  release_path=${resolved_release_url#"${release_download_prefix}"}
  release_tag=${release_path%%/*}
  if [[ ! "${release_tag}" =~ ^[[:alnum:]_.-]+$ ]]; then
    fail "the resolved Miniforge release tag is invalid: ${release_tag}"
  fi

  installer_name="Miniforge3-${release_tag}-Linux-${miniforge_arch}.sh"
  installer_url="${release_download_prefix}${release_tag}/${installer_name}"
  checksum_url="${installer_url}.sha256"
  installer_path="${temporary_dir}/${installer_name}"
  checksum_path="${installer_path}.sha256"

  echo "Downloading Miniforge..."
  download_file "${installer_url}" "${installer_path}"
  download_file "${checksum_url}" "${checksum_path}"

  expected_checksum=$(awk 'NR == 1 { print $1 }' "${checksum_path}")
  if [[ ! "${expected_checksum}" =~ ^[[:xdigit:]]{64}$ ]]; then
    fail "the downloaded Miniforge checksum is invalid"
  fi
  printf '%s  %s\n' "${expected_checksum}" "${installer_path}" | sha256sum --check --status ||
    fail "Miniforge installer checksum verification failed"

  echo "Installing Miniforge at ${miniforge_dir}..."
  bash "${installer_path}" -b -p "${miniforge_dir}"
fi

if [[ -d "${environment_prefix}/conda-meta" ]]; then
  echo "Updating the existing ${environment_name} environment..."
  "${mamba_executable}" env update --yes --name "${environment_name}" \
    --file "${environment_file}" --prune
else
  echo "Creating the ${environment_name} environment..."
  "${mamba_executable}" env create --yes --name "${environment_name}" \
    --file "${environment_file}"
fi

echo "Installing the TPC-H dataset generator..."
"${mamba_executable}" run --name "${environment_name}" \
  python -m pip install --upgrade tpchgen-cli

if [[ -d "${dataset_dir}" ]] &&
  [[ -n $(find "${dataset_dir}" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
  dataset_is_complete "${dataset_dir}" ||
    fail "${dataset_dir} is not empty and does not contain a complete TPC-H dataset"
  echo "A complete TPC-H dataset already exists at ${dataset_dir}; skipping generation."
else
  mkdir -p "${dataset_dir}"
  echo "Generating the SF${scale_factor} TPC-H dataset at ${dataset_dir}..."
  "${mamba_executable}" run --name "${environment_name}" \
    python "${script_dir}/gen_tpch_data.py" "${dataset_dir}" \
    --scale-factor "${scale_factor}" --parts "${parquet_parts}" \
    --row-group-bytes "${parquet_row_group_bytes}"

  dataset_is_complete "${dataset_dir}" ||
    fail "dataset generation finished without producing all eight TPC-H tables"
fi

if reference_is_complete "${reference_dir}"; then
  echo "Complete TPC-H reference results already exist at ${reference_dir}; skipping generation."
else
  echo "Generating TPC-H reference results at ${reference_dir}..."
  "${mamba_executable}" run --name "${environment_name}" \
    python "${script_dir}/gen_tpch_reference.py" "${dataset_dir}" \
    --output-dir "${reference_dir}" \
    --scale-factor "${scale_factor}"

  reference_is_complete "${reference_dir}" ||
    fail "reference generation finished without producing all 22 query results"
fi

echo
echo "Setup complete. Activate the environment with:"
printf '  source %q && conda activate %q\n' \
  "${miniforge_dir}/etc/profile.d/conda.sh" "${environment_name}"
echo "TPC-H dataset: ${dataset_dir}"
echo "TPC-H reference results: ${reference_dir}"
