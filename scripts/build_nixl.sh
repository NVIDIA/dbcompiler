#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# Builds NIXL from source against the active conda environment and installs it into
# $CONDA_PREFIX/nixl, where CMake's DBCOMPILER_NIXL_ROOT looks by default.
#
# The UCX plugin always builds, against the environment's UCX. The LIBFABRIC plugin builds only
# with --libfabric, which names the libfabric installation to link, for example /opt/amazon/efa on
# an EFA node. conda-forge's libfabric lacks CUDA memory support, so it is never used here.

set -euo pipefail

readonly nixl_version="v1.5.0"
readonly nixl_repository="https://github.com/ai-dynamo/nixl.git"
# Marks an installation directory this script created, which a later run may replace.
readonly prefix_marker=".dbcompiler-nixl-prefix"

fail() {
  echo "Error: $*" >&2
  exit 1
}

usage() {
  cat >&2 <<EOF
Usage: $(basename -- "$0") [options]

Options:
  --prefix DIR       Installation directory, replaced on every run (default: \$CONDA_PREFIX/nixl).
                     It must be missing, empty, or an earlier installation by this script.
  --libfabric DIR    Also build the LIBFABRIC plugin against the libfabric installed in DIR.
  --cuda-arch LIST   Comma-separated SM targets for NIXL's device code, such as 120 (default: auto).
  --work-dir DIR     Directory for the source checkout and build tree
                     (default: \${TMPDIR:-/tmp}/nixl-build-\$USER).
  -h, --help         Show this help.
EOF
}

[[ -n "${CONDA_PREFIX:-}" ]] || fail "activate the dbcompiler conda environment first"

prefix="${CONDA_PREFIX}/nixl"
libfabric_dir=""
cuda_arch="auto"
work_dir="${TMPDIR:-/tmp}/nixl-build-${USER:-$(id -un)}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) prefix=$2; shift 2 ;;
    --libfabric) libfabric_dir=$2; shift 2 ;;
    --cuda-arch) cuda_arch=$2; shift 2 ;;
    --work-dir) work_dir=$2; shift 2 ;;
    -h | --help) usage; exit 0 ;;
    *) usage; fail "unknown option: $1" ;;
  esac
done

prefix=$(realpath -m -- "${prefix}")
# Every run deletes the previous installation before installing, because `ninja install` only adds
# and overwrites files. It never removes files from an earlier run. For example, after a run with
# --libfabric, a later run without it would leave the old LIBFABRIC plugin in place, and NIXL would
# still find and load it, even if it was built against an older NIXL or a libfabric that is gone.
# Because of this deletion, the script installs only into a directory it owns: one that is missing,
# empty, or marked by an earlier run. A shared directory such as $CONDA_PREFIX itself is refused.
if [[ -e "${prefix}" && ! -f "${prefix}/${prefix_marker}" ]]; then
  [[ -d "${prefix}" && -z "$(ls -A -- "${prefix}")" ]] ||
    fail "${prefix} is not empty and was not created by this script; choose a dedicated directory"
fi

for tool in git meson ninja pkg-config pybind11-config nvcc; do
  command -v "${tool}" > /dev/null || fail "${tool} not found; update the environment from conda/"
done
[[ -f "${CONDA_PREFIX}/include/ucp/api/ucp.h" ]] ||
  fail "UCX headers not found in ${CONDA_PREFIX}; update the environment from conda/"

case "$(uname -m)" in
  x86_64) cuda_targets_dir="${CONDA_PREFIX}/targets/x86_64-linux" ;;
  aarch64) cuda_targets_dir="${CONDA_PREFIX}/targets/sbsa-linux" ;;
  *) fail "unsupported architecture $(uname -m)" ;;
esac
[[ -f "${cuda_targets_dir}/include/cuda.h" ]] || fail "CUDA headers not found in ${cuda_targets_dir}"

plugins="UCX"
libfabric_options=()
if [[ -n "${libfabric_dir}" ]]; then
  [[ -f "${libfabric_dir}/include/rdma/fabric.h" ]] ||
    fail "libfabric headers not found in ${libfabric_dir}/include"
  plugins="UCX,LIBFABRIC"
  libfabric_options=("-Dlibfabric_path=${libfabric_dir}")
fi

source_dir="${work_dir}/nixl-${nixl_version}"
build_dir="${work_dir}/build"
mkdir -p "${work_dir}"
if [[ ! -d "${source_dir}" ]]; then
  git clone --quiet --depth 1 --branch "${nixl_version}" "${nixl_repository}" "${source_dir}"
fi

# NIXL finds the environment's abseil through pkg-config, so the process loads a single abseil.
export PKG_CONFIG_PATH="${CONDA_PREFIX}/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"

# Three settings work around NIXL build problems without patching its sources:
#  - Our abseil is newer than NIXL's and deprecates Mutex::Lock, which NIXL's -Werror rejects.
#  - The LIBFABRIC plugin does not link pthreads, which conda's glibc 2.28 sysroot keeps separate.
#  - NIXL always builds its Python bindings, which is why the environment carries pybind11.
rm -rf "${build_dir}"
meson setup "${build_dir}" "${source_dir}" \
  --prefix="${prefix}" \
  --libdir=lib \
  --buildtype=release \
  -Ducx_path="${CONDA_PREFIX}" \
  -Denable_plugins="${plugins}" \
  "${libfabric_options[@]}" \
  -Dbuild_tests=false \
  -Dbuild_examples=false \
  -Dwith_trace=false \
  -Dnixl_cuda_arch_list="${cuda_arch}" \
  -Dcudapath_inc="${cuda_targets_dir}/include" \
  -Dcudapath_lib="${cuda_targets_dir}/lib" \
  -Dcpp_args=-Wno-error=deprecated-declarations \
  -Dcpp_link_args=-pthread
ninja -C "${build_dir}"

if [[ -f "${prefix}/${prefix_marker}" ]]; then
  rm -rf -- "${prefix}"
fi
ninja -C "${build_dir}" install > /dev/null
touch "${prefix}/${prefix_marker}"

echo "Installed NIXL ${nixl_version} with plugins ${plugins} into ${prefix}"
echo "Configure with -DDBCOMPILER_ENABLE_NIXL=ON to build the NIXL transport."
