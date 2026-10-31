# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary

"""Checks of scripts/launch_cluster.py with every rank on this machine. They need no GPU."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

launcher = Path(__file__).resolve().parents[2] / "scripts" / "launch_cluster.py"

contract_variables = (
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "DBCOMPILER_JOB_TOKEN",
)
checked_variables = contract_variables + ("EXTRA", "PASSED_THROUGH")

# A stand-in for ssh that runs the remote command on this machine the way sshd would: the arguments
# after the destination are joined and given to a shell in a session of its own, and ending the
# stand-in hangs that session up, as closing a connection hangs up its terminal.
fake_ssh_source = """
import os, signal, subprocess, sys
arguments = sys.argv[1:]
index = 0
while arguments[index].startswith('-'):
    index += 2 if arguments[index] == '-o' else 1
print('fake ssh to', arguments[index], flush=True)
remote = subprocess.Popen(['sh', '-c', ' '.join(arguments[index + 1:])], start_new_session=True)
def hang_up(signal_number, frame):
    os.killpg(remote.pid, signal.SIGHUP)
    sys.exit(255)
signal.signal(signal.SIGTERM, hang_up)
sys.exit(remote.wait())
"""


def launch(*arguments: str, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(launcher), *arguments], capture_output=True, text=True, timeout=timeout
    )


def write_fake_ssh(directory: str) -> str:
    """Writes the ssh stand-in and returns the value for --ssh."""
    fake_ssh = Path(directory) / "fake_ssh.py"
    fake_ssh.write_text(fake_ssh_source)
    return f"{sys.executable} {fake_ssh}"


def process_is_running(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state != "Z"


def processes_with_marker(marker: str) -> list[int]:
    """Processes, other than zombies, whose command line contains `marker`."""
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command_line = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if marker.encode() in command_line and process_is_running(int(entry.name)):
            pids.append(int(entry.name))
    return pids


def wait_until(condition, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


class LaunchClusterTest(unittest.TestCase):
    def test_sets_the_launcher_variables_and_prefixes_output_with_the_rank(self):
        script = f"import os; print('|'.join(os.environ[name] for name in {checked_variables!r}))"
        # PASSED_THROUGH reaches the ranks from the launcher's own environment.
        result = subprocess.run(
            [
                sys.executable,
                str(launcher),
                "--hosts",
                "localhost,127.0.0.1,localhost",
                "--port",
                "29651",
                "--env",
                "EXTRA=extra value",
                "--env",
                "PASSED_THROUGH",
                "--",
                sys.executable,
                "-c",
                script,
            ],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "PASSED_THROUGH": "from the launcher"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        values_by_rank = {}
        for line in result.stdout.splitlines():
            prefix, _, values = line.partition("] ")
            values_by_rank[prefix + "]"] = values.split("|")
        self.assertEqual(sorted(values_by_rank), ["[rank 0]", "[rank 1]", "[rank 2]"])
        tokens = set()
        for rank in range(3):
            values = values_by_rank[f"[rank {rank}]"]
            rank_value, world_size, local_rank, address, port, token, extra, passed_through = values
            self.assertEqual(int(rank_value), rank)
            self.assertEqual(world_size, "3")
            # Local ranks count earlier entries with the same host name.
            self.assertEqual(local_rank, ["0", "0", "1"][rank])
            self.assertEqual((address, port), ("localhost", "29651"))
            self.assertEqual((extra, passed_through), ("extra value", "from the launcher"))
            tokens.add(token)
        self.assertEqual(len(tokens), 1)
        self.assertGreaterEqual(len(tokens.pop()), 32)

    def test_a_failing_rank_stops_the_others_and_sets_the_exit_status(self):
        script = (
            "import os, sys, time\n"
            "if os.environ['RANK'] == '1':\n"
            "    print('rank 1 fails', flush=True)\n"
            "    sys.exit(3)\n"
            "time.sleep(60)\n"
        )
        start = time.monotonic()
        result = launch(
            "--hosts",
            "localhost,localhost,localhost",
            "--port",
            "29652",
            "--",
            sys.executable,
            "-c",
            script,
        )
        self.assertLess(time.monotonic() - start, 30)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("[rank 1] rank 1 fails", result.stdout)
        self.assertIn("rank 1 on localhost exited with status 3", result.stderr)

    def test_a_rank_that_ignores_the_stop_request_is_killed(self):
        script = (
            "import os, signal, sys, time\n"
            "if os.environ['RANK'] == '0':\n"
            "    sys.exit(4)\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "time.sleep(60)\n"
        )
        start = time.monotonic()
        result = launch(
            "--hosts",
            "localhost,localhost",
            "--port",
            "29653",
            "--kill-timeout",
            "1",
            "--",
            sys.executable,
            "-c",
            script,
        )
        self.assertLess(time.monotonic() - start, 30)
        self.assertEqual(result.returncode, 4, result.stderr)

    def test_setup_runs_before_the_command(self):
        result = launch(
            "--hosts",
            "localhost",
            "--setup",
            "export FROM_SETUP=yes",
            "--",
            sys.executable,
            "-c",
            "import os; print(os.environ['FROM_SETUP'])",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "[rank 0] yes")

    def test_remote_hosts_run_the_command_through_ssh(self):
        script = (
            "import os; print(os.getcwd(), *(os.environ[name] for name in "
            "('RANK', 'MASTER_ADDR', 'EXTRA', 'FROM_SETUP')), sep='|')"
        )
        with tempfile.TemporaryDirectory() as directory:
            fake_ssh = write_fake_ssh(directory)
            workdir = Path(directory) / "work dir"
            workdir.mkdir()
            result = launch(
                "--hosts",
                "localhost,user@node-b",
                "--master-addr",
                "127.0.0.1",
                "--port",
                "29654",
                "--workdir",
                str(workdir),
                "--setup",
                "export FROM_SETUP='set up'",
                "--env",
                "EXTRA=it's quoted",
                "--ssh",
                fake_ssh,
                "--",
                sys.executable,
                "-c",
                script,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("[rank 1] fake ssh to user@node-b", result.stdout)
        for rank in range(2):
            expected = f"[rank {rank}] {workdir}|{rank}|127.0.0.1|it's quoted|set up"
            self.assertIn(expected, result.stdout)

    def test_a_remote_command_that_ignores_the_hangup_is_killed(self):
        with tempfile.TemporaryDirectory() as directory:
            pid_file = Path(directory) / "remote.pid"
            # Rank 1 runs remotely and ignores every polite request to stop. Rank 0 fails once rank
            # 1 is running, which makes the launcher stop rank 1.
            script = (
                "import os, pathlib, signal, sys, time\n"
                f"pid_file = pathlib.Path({str(pid_file)!r})\n"
                "if os.environ['RANK'] == '0':\n"
                "    while not pid_file.exists():\n"
                "        time.sleep(0.05)\n"
                "    sys.exit(4)\n"
                "for ignored in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):\n"
                "    signal.signal(ignored, signal.SIG_IGN)\n"
                "pid_file.write_text(str(os.getpid()))\n"
                "time.sleep(60)\n"
            )
            result = launch(
                "--hosts",
                "localhost,node-b",
                "--master-addr",
                "127.0.0.1",
                "--port",
                "29655",
                "--kill-timeout",
                "1",
                "--ssh",
                write_fake_ssh(directory),
                "--",
                sys.executable,
                "-c",
                script,
            )
            self.assertEqual(result.returncode, 4, result.stdout + result.stderr)
            remote_pid = int(pid_file.read_text())
        # The remote shell kills the command one kill timeout after the hangup.
        self.assertTrue(
            wait_until(lambda: not process_is_running(remote_pid), timeout=15),
            f"remote command {remote_pid} survived",
        )

    def test_a_rank_that_cannot_start_stops_the_ranks_already_running(self):
        marker = f"launch-cluster-test-{time.time_ns()}"
        result = launch(
            "--hosts",
            "localhost,node-b",
            "--master-addr",
            "127.0.0.1",
            "--port",
            "29656",
            "--ssh",
            "/nonexistent/ssh",
            "--",
            sys.executable,
            "-c",
            f"import time; time.sleep(60)  # {marker}",
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("cannot start rank 1 on node-b", result.stderr)
        self.assertTrue(
            wait_until(lambda: not processes_with_marker(marker), timeout=15),
            "rank 0 kept running",
        )

    def test_requires_a_reachable_master_address_for_remote_hosts(self):
        result = launch("--hosts", "localhost,node-b", "--", "true")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--master-addr", result.stderr)


if __name__ == "__main__":
    unittest.main()
