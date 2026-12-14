"""Running Slurm's commands, and asking Slurm whether a job is gone."""

from __future__ import annotations

import os
import subprocess

# The states of a job whose processes Slurm saw end. Not NODE_FAIL or
# BOOT_FAIL: a node that stopped answering can still be running them.
_GONE = frozenset(
    {
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "REVOKED",
        "TIMEOUT",
    }
)
# States a later restart can only be in once the previous restart finished
# completing (not COMPLETING, REQUEUED, STAGE_OUT, etc.).
_MOVED_ON = _GONE | {"CONFIGURING", "PENDING", "RUNNING", "STOPPED", "SUSPENDED"}

# The cluster the controller named, once it has: asked at most once a process.
_cluster: str | None = None


def run(*argv: str, input: str | None = None) -> str:
    """Run a Slurm command, with ``input`` on its stdin, and return its output.

    Raises CalledProcessError if it fails, TimeoutExpired if it hangs and
    FileNotFoundError on a machine without Slurm. The variables that change
    what squeue and sacct print, or which cluster a command asks, are not
    passed on: the output is read by code.
    """
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("SQUEUE_", "SACCT_")) and name != "SLURM_CLUSTERS"
    }
    return subprocess.run(
        argv,
        check=True,
        capture_output=True,
        text=True,
        timeout=60.0,
        env=environment,
        input=input,
    ).stdout


def cluster() -> str | None:
    """The Slurm cluster this machine belongs to, or None without Slurm.

    A job has it in its environment; any other machine asks the controller.
    """
    global _cluster
    if name := os.environ.get("SLURM_CLUSTER_NAME"):
        return name
    if _cluster is None:
        try:
            config = run("scontrol", "show", "config")
        except FileNotFoundError:
            return None
        for line in config.splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "ClusterName" and value.strip():
                _cluster = value.strip()
                break
        else:
            raise ValueError("scontrol show config did not report ClusterName")
    return _cluster


def gone(cluster_name: str, job: str, restart: int) -> bool:
    """Whether Slurm says run ``restart`` of ``job`` ended with no process left.

    True only when the queue is past that run (or no longer runs the job) and
    accounting has a clean end for it. Raises if a Slurm command fails, times
    out, or prints unexpected output.
    """
    if cluster_name != cluster():
        return False
    # Asked by id, the queue also lists a job that ended, for as long as the
    # controller remembers it. -O JobID is the unique raw id per array task
    # (Slurm 25.11.5 refuses -O JobIDRaw).
    try:
        queued = run(
            *("squeue", "--all", "--array", "--noheader"),
            *("-O", "JobID: ,State: ,RestartCnt", "-j", job),
        )
    except subprocess.CalledProcessError as exc:
        # How the queue answers for a job it no longer remembers.
        if (exc.stdout or "").strip() or "Invalid job id" not in (exc.stderr or ""):
            raise
        queued = ""
    moved_on, queue_done = False, True
    for line in queued.splitlines():
        match line.split():
            case [job_id, state, restart_cnt] if restart_cnt.isdigit():
                # The other tasks of its array are listed with it.
                if job_id != job:
                    continue
                current = int(restart_cnt)
                if current < restart or state not in (
                    _MOVED_ON if current > restart else _GONE
                ):
                    return False
                moved_on |= current > restart
                queue_done &= state in _GONE
            case _:
                raise ValueError(f"unexpected squeue output: {line!r}")
    # -D: a requeued job has a row for each time it ran.
    accounted = run(
        *("sacct", "-D", "-X", "--noheader", "--parsable2"),
        *("-o", "JobIDRaw,Restarts,State,Reason", "-j", job),
    )
    rows: list[tuple[int, str]] = []
    for line in accounted.splitlines():
        match line.split("|", 3):
            case [raw_id, row_restarts, state, reason] if row_restarts.isdigit():
                if raw_id != job:
                    continue
                # Accounting ended the job while a process could not be killed.
                if "kill task failed" in reason.lower():
                    state = ""
                rows.append((int(row_restarts), state.partition(" ")[0]))
            case _:
                raise ValueError(f"unexpected sacct output: {line!r}")
    clean = _GONE | {"REQUEUED"}
    has_later = any(n > restart for n, _ in rows)
    if matched := {s for n, s in rows if n == restart}:
        # A REQUEUED row alone is only an end once Slurm shows a later restart.
        return matched <= clean and (bool(matched & _GONE) or moved_on or has_later)
    # Slurm occasionally stamps a requeued run's row with the incremented
    # Restarts count (greatest(restart_cnt, ...)), leaving no row at ``restart``.
    states = {s for _, s in rows}
    return queue_done and has_later and states <= clean and bool(states & _GONE)
