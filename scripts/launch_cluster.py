#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
"""Start one process per host for a multi-node dbcompiler run.

Rank i runs on the i-th host of the list, and rank 0 coordinates the cluster. Every process
receives the six variables that the engine reads to form a cluster: ``RANK``, ``WORLD_SIZE``,
``LOCAL_RANK``, ``MASTER_ADDR``, ``MASTER_PORT``, and ``DBCOMPILER_JOB_TOKEN``. The token is a
fresh random value, so ranks of two jobs cannot join each other by accident. ``LOCAL_RANK``
counts earlier entries of the list with the same host name, so it is zero unless a host is listed
more than once.

The hosts ``localhost``, ``127.0.0.1``, and ``::1`` run their process directly. Every other host
is reached with ssh, which must work without a password prompt. The remote command runs in the
same working directory as the launcher unless ``--workdir`` says otherwise, and ``--setup`` runs
first, for example to activate the conda environment. ssh starts each remote command under a
pseudo-terminal and a small shell that stops the command when its ssh connection ends: first with
SIGTERM and after ``--kill-timeout`` seconds with SIGKILL, even if the command ignores the hangup.

Each output line is prefixed with its rank. When a rank exits with a failure, the launcher stops the
others, first politely and after ``--kill-timeout`` seconds by force, and exits with the failing
rank's status.

Two processes on this machine:

    scripts/launch_cluster.py --hosts localhost,localhost -- build/cluster_check

Two hosts, activating the conda environment on each:

    scripts/launch_cluster.py --hosts node-a,node-b \\
        --setup 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate dbcompiler' \\
        -- build/cluster_check
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import secrets
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

loopback_hosts = {"localhost", "127.0.0.1", "::1"}
default_port = 29600

# Runs on a remote host around the command. ssh hangs up only the remote shell, and a command that
# ignores the hangup would outlive the launcher, so the shell stops the command itself. The command
# runs in a session of its own, which makes it the leader of a process group that holds it and its
# children. When the connection ends or the shell is asked to stop, the shell sends that group
# SIGTERM and then SIGKILL after the kill timeout. It stops the group the same way after the command
# exits by itself, which ends the children that the command left running. Bash reaps the command as
# soon as it exits, so the wait for the group ends as soon as the group's last process has exited.
remote_supervisor = """
setsid {command} &
command_pid=$!
stop_command() {{
    trap '' HUP TERM INT
    kill -TERM -- "-$command_pid" 2>/dev/null
    deadline=$((SECONDS + {kill_timeout_seconds}))
    while kill -0 -- "-$command_pid" 2>/dev/null && [ "$SECONDS" -lt "$deadline" ]; do
        sleep 0.1
    done
    kill -KILL -- "-$command_pid" 2>/dev/null
}}
trap 'stop_command; exit 143' HUP TERM INT
wait "$command_pid"
command_status=$?
stop_command
exit "$command_status"
"""


@dataclasses.dataclass
class RankProcess:
    rank: int
    host: str
    local: bool
    process: subprocess.Popen
    output_forwarder: threading.Thread


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="Everything after -- is the command that every rank runs.",
    )
    hosts = parser.add_mutually_exclusive_group(required=True)
    hosts.add_argument("--hosts", help="comma-separated hosts, one rank each, rank 0 first")
    hosts.add_argument(
        "--hostfile", type=Path, help="file with one host per line; # starts a comment"
    )
    parser.add_argument(
        "--master-addr",
        help="address at which the other ranks reach rank 0 "
        "(default: the first host, without a user@ prefix)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=default_port,
        help=f"rank 0's control port (default {default_port})",
    )
    parser.add_argument(
        "--workdir",
        default=os.getcwd(),
        help="working directory of every rank (default: the current one)",
    )
    parser.add_argument(
        "--setup",
        help="shell commands that run before the command on every rank, "
        "with the rank's variables already set",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="NAME[=VALUE]",
        help="extra environment variable for every rank; "
        "without a value, the launcher's own value is passed",
    )
    parser.add_argument(
        "--ssh", default="ssh", help="ssh command and options for remote hosts (default: ssh)"
    )
    parser.add_argument(
        "--kill-timeout",
        type=float,
        default=10.0,
        help="seconds to wait after asking the remaining ranks to stop before killing them "
        "(default 10)",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- followed by the command")
    arguments = parser.parse_args()
    if arguments.command[:1] == ["--"]:
        arguments.command = arguments.command[1:]
    if not arguments.command:
        parser.error("give the command after --")
    if not 1 <= arguments.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    return arguments


def read_hosts(arguments: argparse.Namespace) -> list[str]:
    if arguments.hostfile is not None:
        lines = arguments.hostfile.read_text().splitlines()
        hosts = [line.split("#", 1)[0].strip() for line in lines]
    else:
        hosts = [host.strip() for host in arguments.hosts.split(",")]
    hosts = [host for host in hosts if host]
    if not hosts:
        sys.exit("launch_cluster: the host list is empty")
    return hosts


def host_address(host: str) -> str:
    """The network address part of an ssh destination such as ``user@node``."""
    return host.rsplit("@", 1)[-1]


def master_address(arguments: argparse.Namespace, hosts: list[str]) -> str:
    if arguments.master_addr:
        return arguments.master_addr
    first = host_address(hosts[0])
    remote_hosts = [host for host in hosts if host_address(host) not in loopback_hosts]
    if first in loopback_hosts and remote_hosts:
        sys.exit(
            f"launch_cluster: rank 0 runs on {first}, which other hosts cannot reach. "
            "Pass --master-addr with an address of this machine that they can reach."
        )
    return first


def extra_environment(entries: list[str]) -> dict[str, str]:
    environment = {}
    for entry in entries:
        name, separator, value = entry.partition("=")
        if not separator:
            if name not in os.environ:
                sys.exit(f"launch_cluster: --env {name} names a variable that is not set here")
            value = os.environ[name]
        environment[name] = value
    return environment


def start_rank(
    arguments: argparse.Namespace,
    rank: int,
    host: str,
    environment: dict[str, str],
    output_lock: threading.Lock,
) -> RankProcess:
    local = host_address(host) in loopback_hosts
    if local:
        command = arguments.command
        if arguments.setup:
            command = ["bash", "-c", f'{arguments.setup} && exec "$@"', "bash", *command]
        process = subprocess.Popen(
            command,
            cwd=arguments.workdir,
            env={**os.environ, **environment},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    else:
        assignments = " ".join(
            f"{name}={shlex.quote(value)}" for name, value in environment.items()
        )
        # The variables are exported before the setup runs, so that the setup sees them as it does
        # on a local rank.
        steps = [f"cd {shlex.quote(arguments.workdir)}", f"export {assignments}"]
        if arguments.setup:
            steps.append(arguments.setup)
        script = " && ".join(steps) + " || exit\n" + remote_supervisor.format(
            command=shlex.join(arguments.command),
            kill_timeout_seconds=math.ceil(arguments.kill_timeout),
        )
        # -tt gives the remote shell a terminal, so that it is hung up when the connection ends.
        # LogLevel=ERROR keeps ssh from printing "Connection closed" for every rank.
        command = [
            *shlex.split(arguments.ssh),
            "-tt",
            "-o",
            "BatchMode=yes",
            "-o",
            "LogLevel=ERROR",
            host,
            f"bash -c {shlex.quote(script)}",
        ]
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    forwarder = threading.Thread(
        target=forward_output, args=(rank, process.stdout, output_lock), daemon=True
    )
    forwarder.start()
    return RankProcess(rank, host, local, process, forwarder)


def forward_output(rank: int, stream, output_lock: threading.Lock) -> None:
    for raw_line in iter(stream.readline, b""):
        line = raw_line.decode(errors="replace").rstrip("\r\n")
        with output_lock:
            sys.stdout.write(f"[rank {rank}] {line}\n")
            sys.stdout.flush()


def signal_rank(rank_process: RankProcess, signal_number: int) -> None:
    try:
        if rank_process.local:
            os.killpg(rank_process.process.pid, signal_number)
        else:
            # Ending ssh closes the connection, which hangs up the remote shell. The shell then
            # stops the command, escalating to SIGKILL after the kill timeout on its own.
            rank_process.process.send_signal(signal_number)
    except ProcessLookupError:
        pass


def rank_running(rank_process: RankProcess) -> bool:
    """Whether the rank's process or, for a local rank, any other process of its group still runs.

    A child of a local rank can outlive the rank's process, for example when the child ignores the
    SIGTERM that its parent obeys. The shell around a remote rank stops such children itself.
    """
    if rank_process.process.poll() is None:
        return True
    if not rank_process.local:
        return False
    # A group keeps its ID while any of its processes runs, so the ID cannot name another group
    # even though the rank's own process has been reaped.
    try:
        os.killpg(rank_process.process.pid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_ranks(ranks: list[RankProcess], kill_timeout: float) -> None:
    running = [rank for rank in ranks if rank_running(rank)]
    for rank in running:
        signal_rank(rank, signal.SIGTERM)
    deadline = time.monotonic() + kill_timeout
    while any(rank_running(rank) for rank in running) and time.monotonic() < deadline:
        time.sleep(0.05)
    for rank in running:
        if rank_running(rank):
            signal_rank(rank, signal.SIGKILL)
    for rank in running:
        rank.process.wait()


def exit_status(returncode: int) -> int:
    """A shell-style status: a process that a signal ended reports 128 plus the signal number."""
    return 128 - returncode if returncode < 0 else returncode


def wait_for_ranks(ranks: list[RankProcess], kill_timeout: float) -> int:
    """Waits until every rank has exited and returns the first failing rank's status, or zero."""
    running = list(ranks)
    while running:
        for rank in list(running):
            returncode = rank.process.poll()
            if returncode is None:
                continue
            running.remove(rank)
            if returncode == 0:
                # Stops what the rank's process left running, which is usually nothing.
                stop_ranks([rank], kill_timeout)
                continue
            status = exit_status(returncode)
            print(
                f"launch_cluster: rank {rank.rank} on {rank.host} exited with status {status}"
                + ("; stopping the other ranks" if running else ""),
                file=sys.stderr,
                flush=True,
            )
            stop_ranks([rank, *running], kill_timeout)
            return status
        time.sleep(0.05)
    return 0


def main() -> int:
    arguments = parse_arguments()
    hosts = read_hosts(arguments)
    master = master_address(arguments, hosts)
    token = secrets.token_hex(16)
    extra = extra_environment(arguments.env)
    print(
        f"launch_cluster: starting {len(hosts)} ranks "
        f"with rank 0 listening at {master}:{arguments.port}",
        file=sys.stderr,
        flush=True,
    )

    # The launcher stops every rank when it is interrupted or terminated.
    def interrupt(signal_number, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    output_lock = threading.Lock()
    ranks: list[RankProcess] = []
    try:
        for rank, host in enumerate(hosts):
            local_rank = hosts[:rank].count(host)
            environment = {
                **extra,
                "RANK": str(rank),
                "WORLD_SIZE": str(len(hosts)),
                "LOCAL_RANK": str(local_rank),
                "MASTER_ADDR": master,
                "MASTER_PORT": str(arguments.port),
                "DBCOMPILER_JOB_TOKEN": token,
                # Python ranks write each line as it happens rather than when their buffer fills.
                "PYTHONUNBUFFERED": "1",
            }
            try:
                ranks.append(start_rank(arguments, rank, host, environment, output_lock))
            except OSError as error:
                print(
                    f"launch_cluster: cannot start rank {rank} on {host}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
                stop_ranks(ranks, arguments.kill_timeout)
                return 1
        status = wait_for_ranks(ranks, arguments.kill_timeout)
    except KeyboardInterrupt:
        print("launch_cluster: interrupted; stopping every rank", file=sys.stderr, flush=True)
        stop_ranks(ranks, arguments.kill_timeout)
        status = 130
    except BaseException:
        stop_ranks(ranks, arguments.kill_timeout)
        raise
    for rank in ranks:
        rank.output_forwarder.join(timeout=5)
    return status


if __name__ == "__main__":
    sys.exit(main())
