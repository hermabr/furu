"""The Slurm workers of a furu manager: every pool's, kept by one thread."""

from __future__ import annotations

import math
import shlex
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from furu import slurm
from furu.logging import get_logger
from furu.utils import format_duration
from furu.worker.messages import ErrorMessage, SlurmPool, WarningMessage

if TYPE_CHECKING:
    from furu.execution.manager import Manager

logger = get_logger("slurm")

_POLL_INTERVAL_S = 10.0
# A failing pool replaces at most one worker per minute; it is broken once
# more than 10 workers failed over at least 30 minutes with no job completing.
_REPLACE_INTERVAL_S = 60.0
_BROKEN_AFTER_FAILURES = 10
_BROKEN_AFTER_S = 30 * 60.0

# A worker the controller no longer lists: it ended so long ago that the
# controller purged its record, so why it ended is unknown.
_FORGOTTEN = "FORGOTTEN"
# States a job never leaves. Anything else, including one this code has never
# seen, keeps the worker owned until Slurm reports one of these. Preempted jobs
# are requeued, so PREEMPTED is not one of them.
_FINISHED_STATES = frozenset(
    {
        _FORGOTTEN,
        "BOOT_FAIL",
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "REVOKED",
        "TIMEOUT",
    }
)

# Starts the workers that share an allocation, each with its own CPUs and GPUs.
# They are not ranks of one program, which is what libraries take the variables
# removed here to mean.
_SRUN = (
    'srun --label --cpus-per-task="$SLURM_CPUS_PER_TASK" --mem=0 --export=ALL '
    "--mpi=none --kill-on-bad-exit=0 --wait=0 "
    "/usr/bin/env -u SLURM_NTASKS -u SLURM_NPROCS -u SLURM_PROCID -u SLURM_LOCALID "
)


@dataclass(eq=False, slots=True)
class _Pool:
    """One sbatch recipe's workers."""

    key: str
    workers_per_allocation: int
    use_job_arrays: bool
    # What starts a worker: sbatch's arguments, and the script it reads.
    sbatch_args: tuple[str, ...]
    script: str
    # The Slurm job of each worker: workers that share one repeat its id.
    job_ids: list[str] = field(default_factory=list)
    # Workers that connected since the last tick, which takes them into job_ids.
    connected: list[str] = field(default_factory=list)
    # "<job id> <state>" of each worker that failed since a job last completed.
    streak: list[str] = field(default_factory=list)
    streak_started: float = 0.0
    last_submit: float = -_REPLACE_INTERVAL_S


class SlurmWorkers:
    """Every Slurm pool's workers, sized to the manager's queue every 10 s.

    One thread keeps all of them, so a tick asks Slurm once whatever the
    number of pools. Each worker is named after its Slurm job, and its output
    is ``<directory>/<job id>.log``. Workers that share a job share both.
    """

    def __init__(self, manager: Manager, directory: Path) -> None:
        self._manager = manager
        self._directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self._pools: dict[str, _Pool] = {}
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="furu-slurm-workers")
        self._thread.start()

    def add(self, key: str, definition: SlurmPool) -> None:
        """Keep the workers of pool ``key`` from now on."""
        # A worker is named after its job, so `squeue -j <worker>` works.
        job_id, output = (
            ("${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}", "%A_%a")
            if definition.use_job_arrays
            else ("${SLURM_JOB_ID}", "%j")
        )
        address = self._directory.parent / "address.json"
        self._pools[key] = _Pool(
            key=key,
            workers_per_allocation=definition.workers_per_allocation,
            use_job_arrays=definition.use_job_arrays,
            sbatch_args=(
                # A pool's workers serve every script that shares it.
                f"--job-name=f-{key.removeprefix('slurm:')}",
                f"--chdir={self._directory}",
                # stdout and stderr, merged as Slurm does by default.
                f"--output={self.log(output)}",
                *definition.sbatch_args,
            ),
            # Piped to sbatch, which keeps its own copy.
            script="#!/bin/bash\n"
            "set -euo pipefail\n"
            + "".join(f"{command}\n" for command in definition.pre_worker_commands)
            # Do not leak the manager's environment into the job's snapshot.
            + "unset VIRTUAL_ENV\n"
            # Workers run the manager's own furu, wherever it came from. All
            # they are told: where to find the manager, this one or a later
            # one, their pool, and their job's id for a name.
            f"exec {_SRUN if definition.workers_per_allocation > 1 else ''}"
            f"{shlex.quote(sys.executable)} -m furu.worker._cli "
            f'{shlex.quote(str(address))} {shlex.quote(key)}/"{job_id}"\n',
        )

    def log(self, worker: str) -> Path:
        """The output file of the worker named ``worker``."""
        return self._directory / f"{worker}.log"

    def connected(self, key: str, worker: str) -> None:
        """Count a connected worker, which an earlier manager may have started."""
        self._pools[key].connected.append(worker)

    def job_completed(self, key: str) -> None:
        """A job completed on a worker of ``key``: the pool is not failing."""
        if (pool := self._pools.get(key)) is not None:
            pool.streak.clear()

    def stop(self) -> None:
        """Stop scaling and cancel queued workers; running ones finish."""
        self._stop_event.set()
        self._thread.join()
        job_ids = [job_id for pool in self._pools.values() for job_id in pool.job_ids]
        try:
            states = _states(job_ids)
            if pending := [j for j in set(job_ids) if states.get(j) == "PENDING"]:
                slurm.run("scancel", *pending)
        except subprocess.SubprocessError as exc:
            logger.warning("could not cancel queued workers: %s", exc)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self._tick()
            self._stop_event.wait(timeout=_POLL_INTERVAL_S)

    def _tick(self) -> None:
        pools = list(self._pools.values())
        for pool in pools:
            while pool.connected:
                worker = pool.connected.pop()
                if pool.job_ids.count(worker) < pool.workers_per_allocation:
                    pool.job_ids.append(worker)
        with self._retried(pools):
            states = _states([job_id for pool in pools for job_id in pool.job_ids])
            for pool in pools:
                # Slurm refusing one pool's workers does not hold up the rest.
                with self._retried([pool]):
                    self._scale(pool, states)

    @contextmanager
    def _retried(self, pools: list[_Pool]) -> Generator[None]:
        """Leave what fails for ``pools`` to the next tick.

        Slurm not answering only delays them. Any other failure fails the
        scripts using them now, but they keep their workers and retry, so
        they still serve the scripts that come later.
        """
        try:
            yield
        except subprocess.CalledProcessError as exc:
            logger.warning("%s; retrying on the next tick: %s", exc, exc.stderr)
        except subprocess.TimeoutExpired as exc:
            logger.warning("%s; retrying on the next tick", exc)
        except Exception as exc:
            logger.exception("scale tick failed; retrying on the next tick")
            reason = (
                "slurm worker pool scale tick failed: "
                + traceback.format_exception_only(type(exc), exc)[-1].strip()
            )
            for pool in pools:
                self._manager.notify(pool.key, ErrorMessage(reason=reason))

    def _scale(self, pool: _Pool, states: dict[str, str]) -> None:
        finished = {
            job_id: state
            for job_id in pool.job_ids
            if (state := states.get(job_id, _FORGOTTEN)) in _FINISHED_STATES
        }
        failed = {
            j: s for j, s in finished.items() if s not in ("COMPLETED", _FORGOTTEN)
        }
        if finished:
            logger.info(
                "forgetting finished slurm workers: %s",
                ", ".join(f"{j} {s}" for j, s in sorted(finished.items())),
            )
            pool.job_ids[:] = [j for j in pool.job_ids if j not in finished]
        now = time.monotonic()
        if failed:
            if not pool.streak:
                pool.streak_started = now
            for job_id, state in sorted(failed.items()):
                pool.streak.append(f"{job_id} {state}")
                self._manager.notify(
                    pool.key,
                    WarningMessage(
                        reason=f"slurm worker {job_id} {state} → {self.log(job_id)}"
                    ),
                )
            if (
                len(pool.streak) > _BROKEN_AFTER_FAILURES
                and now - pool.streak_started >= _BROKEN_AFTER_S
            ):
                self._manager.notify(
                    pool.key,
                    ErrorMessage(
                        reason=f"slurm pool is broken: {len(pool.streak)} workers "
                        f"failed over {format_duration(now - pool.streak_started)} "
                        f"without a job completing: {', '.join(pool.streak)}"
                    ),
                )
                pool.streak.clear()

        # Nothing when no script that shares the pool is left.
        per_job = pool.workers_per_allocation
        missing = self._manager.demand(pool.key) - len(pool.job_ids)
        to_spawn = math.ceil(missing / per_job)
        if to_spawn < 0:
            # The newest of the jobs that have not started.
            newest = dict.fromkeys(reversed(pool.job_ids))
            queued = [j for j in newest if states.get(j) == "PENDING"]
            if to_cancel := queued[:-to_spawn]:
                slurm.run("scancel", *to_cancel)
                pool.job_ids[:] = [j for j in pool.job_ids if j not in to_cancel]
            return
        if to_spawn == 0:
            return
        if pool.streak:
            if now - pool.last_submit < _REPLACE_INTERVAL_S:
                return
            to_spawn = 1
            pool.last_submit = now

        for _ in range(1 if pool.use_job_arrays else to_spawn):
            if self._stop_event.is_set():
                return
            # One that times out may be queued anyway; such a worker still
            # serves this pool, but goes uncounted until it connects.
            submitted = slurm.run(
                "sbatch",
                "--parsable",
                *((f"--array=0-{to_spawn - 1}",) if pool.use_job_arrays else ()),
                *pool.sbatch_args,
                input=pool.script,
            )
            job_id = submitted.strip().split(";", maxsplit=1)[0]
            if pool.use_job_arrays:
                jobs = [f"{job_id}_{arr_i}" for arr_i in range(to_spawn)]
            else:
                jobs = [job_id]
            pool.job_ids += jobs * per_job


def _states(job_ids: list[str]) -> dict[str, str]:
    """What the controller says of each worker it still remembers.

    One squeue answers for all of them, array tasks and plain jobs alike. The
    controller keeps an ended job, with the state it ended in, for MinJobAge
    (300 s by default), far longer than a tick. Accounting is not asked: its
    database can be down while the controller is not. Asking only for states
    is the controller's cheapest query, and it lists forgotten jobs as nothing
    rather than as an error.
    """
    if not job_ids:
        return {}
    output = slurm.run(
        *("squeue", "--only-job-state", "--states=all", "--noheader"),
        # Each task of an array on its own line; a plain job is its own id.
        *("--array", "--format=%i %T"),
        *("--jobs", ",".join(sorted({j.partition("_")[0] for j in job_ids}))),
    )
    return dict(line.split() for line in output.splitlines())
