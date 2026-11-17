#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary

set -euo pipefail

# Slurm's reserved SLURM_INTERACTIVE_STEP ID, independent of the job or node.
readonly slurm_interactive_step_id=4294967290

usage() {
  cat <<'EOF'
Usage: bash scripts/launch_slurm.sh [options] [-- command [args...]]

Run once inside an sbatch or salloc allocation, not inside srun.
Starts one rank per allocated node. With no command, runs build/cluster_check.
Activate the dbcompiler conda environment first; every rank inherits it.

Options:
  --master-addr ADDRESS  Reachable address of the first allocated node.
                        Defaults to that node's Slurm hostname.
  --port PORT            Rank 0's TCP control port (default: 29600).
  --workdir DIR         Directory shared by all ranks (default: current directory).
  -h, --help            Show this help.

GPU visibility is managed by Slurm and is preserved. Request GPUs when allocating
the job; the query command selects from each rank's visible devices with --gpus.
UCX and NIXL settings can be exported before calling this script. cluster_check
itself uses only TCP and does not test NIXL, EFA, or GPU transfers.
EOF
}

fail() {
  echo "launch_slurm: $*" >&2
  exit 2
}

master_address=""
master_port=29600
work_directory="$PWD"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --master-addr|--port|--workdir)
      [[ $# -ge 2 && -n "$2" ]] || fail "$1 requires a value"
      case "$1" in
        --master-addr) master_address="$2" ;;
        --port) master_port="$2" ;;
        --workdir) work_directory="$2" ;;
      esac
      shift 2
      ;;
    -h|--help) usage; exit 0 ;;
    --) shift; break ;;
    *) fail "unknown option $1; put the command after --" ;;
  esac
done

[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_JOB_NODELIST:-}" ]] ||
  fail "run inside an sbatch or salloc allocation"
# salloc may open an interactive step on a compute node. Slurm can expose its
# reserved step ID as either "interactive" or its numeric value.
case "${SLURM_STEP_ID:-}" in
  ""|batch|extern|interactive|"$slurm_interactive_step_id") ;;
  *) fail "run once outside an srun job step" ;;
esac
[[ "$master_port" =~ ^[0-9]{1,5}$ ]] || fail "--port must be between 1 and 65535"
master_port=$((10#$master_port))
((master_port >= 1 && master_port <= 65535)) || fail "--port must be between 1 and 65535"

cluster_hosts=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ -n "$cluster_hosts" ]] || fail "the allocation has no hosts"
node_count=0
while IFS= read -r host_name; do
  if [[ "$node_count" == 0 && -z "$master_address" ]]; then
    master_address="$host_name"
  fi
  node_count=$((node_count + 1))
done <<< "$cluster_hosts"

export MASTER_ADDR="$master_address"
export MASTER_PORT="$master_port"
# Generate once per launch, so successive steps do not reuse a cluster identity.
DBCOMPILER_JOB_TOKEN=$(python -c 'import secrets; print(secrets.token_hex(16))')
export DBCOMPILER_JOB_TOKEN
export PYTHONUNBUFFERED=1
if [[ $# == 0 ]]; then
  set -- build/cluster_check
fi

echo "launch_slurm: starting $node_count ranks; master=$MASTER_ADDR:$MASTER_PORT" >&2
# Explicit placement overrides an allocation configured with several tasks per node.
# Block distribution puts rank 0 on the first host returned by scontrol.
exec srun --mpi=none --nodes="$node_count" --ntasks="$node_count" \
  --ntasks-per-node=1 --distribution=block --nodelist="$SLURM_JOB_NODELIST" \
  --kill-on-bad-exit=1 --label --export=ALL --chdir="$work_directory" \
  bash -c '
    set -euo pipefail
    export RANK="$SLURM_PROCID"
    export WORLD_SIZE="$SLURM_NTASKS"
    export LOCAL_RANK="$SLURM_LOCALID"
    exec "$@"
  ' bash "$@"
