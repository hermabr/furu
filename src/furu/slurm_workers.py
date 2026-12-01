"""The Slurm workers of a shared manager: every pool, sized by one thread."""

from __future__ import annotations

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
from furu.worker.loop import MANAGER_URL_ENV_VAR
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

# States a job never leaves. Anything else, including no state at all or one
# this code has never seen, keeps the worker owned until Slurm reports one of
# these. Preempted jobs are requeued, so PREEMPTED is not one of them.
_FINISHED_STATES = frozenset(
    {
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


@dataclass(eq=False, slots=True)
class _Pool:
    """One sbatch recipe and the workers it started."""

    script: str
    sbatch_args: tuple[str, ...]
    use_job_arrays: bool
    # "<job id>", or "<job id>_<task>" for an array's task.
    jobs: list[str] = field(default_factory=list)
    # "<job> <state>" of each worker that failed since a job last completed.
    streak: list[str] = field(default_factory=list)
    streak_started: float = 0.0
    last_submit: float = -_REPLACE_INTERVAL_S


class SlurmWorkers:
    """Every Slurm pool's workers, sized to the manager's queue every 10 s.

    Each worker writes ``<directory>/<job>.log`` and connects to
    ``/workers/<pool>/<job>``. A tick asks squeue once about every worker, and
    sacct only about those that left the queue.
    """

    def __init__(self, manager: Manager, directory: Path) -> None:
        self._manager = manager
        self._directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.pools: dict[str, _Pool] = {}
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="furu-slurm-workers")
        self._thread.start()

    def add(self, key: str, definition: SlurmPool) -> None:
        arrays = definition.use_job_arrays
        job = (
            "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
            if arrays
            else "${SLURM_JOB_ID}"
        )
        url = f"{self._manager.url}/workers/{key}/"
        # Piped to sbatch, which keeps its own copy: no file to share.
        script = (
            "#!/bin/bash\n"
            "set -euo pipefail\n"
            + "".join(f"{command}\n" for command in definition.pre_worker_commands)
            # Do not leak the manager's environment into the job's snapshot.
            + "unset VIRTUAL_ENV\n"
            # The token travels in the environment, not on the command line.
            f'export {MANAGER_URL_ENV_VAR}={shlex.quote(url)}"{job}"\n'
            # Workers run the manager's own furu, wherever it came from.
            f"exec {shlex.quote(sys.executable)} -m furu.worker\n"
        )
        sbatch_args = (
            f"--job-name=f-{key.removeprefix('slurm:')}",
            f"--chdir={self._directory}",
            # stdout and stderr, merged as Slurm does by default.
            f"--output={self.log('%A_%a' if arrays else '%j')}",
            *definition.sbatch_args,
        )
        self.pools[key] = _Pool(script, sbatch_args, arrays)

    def log(self, job: str) -> Path:
        """The output file of the worker that runs as Slurm job ``job``."""
        return self._directory / f"{job}.log"

    def job_completed(self, key: str) -> None:
        if (pool := self.pools.get(key)) is not None:
            pool.streak.clear()

    def stop(self) -> None:
        """Stop scaling and cancel queued workers; running ones finish."""
        self._stop_event.set()
        self._thread.join()
        try:
            if jobs := self._jobs():
                states = self._queued(jobs)
                if pending := [j for j in jobs if states.get(j) == "PENDING"]:
                    slurm.run("scancel", *pending)
        except subprocess.SubprocessError as exc:
            logger.warning("could not cancel queued workers: %s", exc)

    def _jobs(self) -> list[str]:
        return [job for pool in list(self.pools.values()) for job in pool.jobs]

    def _states(self) -> dict[str, str]:
        """What Slurm says of each worker: squeue decides liveness, and
        accounting only explains why a job left the queue."""
        if not (jobs := self._jobs()):
            return {}
        states = self._queued(jobs)
        if left := [job for job in jobs if job not in states]:
            states |= self._accounted(left)
        return states

    def _queued(self, jobs: list[str]) -> dict[str, str]:
        """What squeue says of each of ``jobs`` still queued or running."""
        output = slurm.run(
            "squeue",
            "--noheader",
            "--jobs",
            _allocations(jobs),
            # %i is "<job id>_<task>" for an array task and "<job id>" otherwise.
            "--array",
            "--format=%i %T",
        )
        return dict(line.split() for line in output.splitlines())

    def _accounted(self, jobs: list[str]) -> dict[str, str]:
        """What accounting says of each of ``jobs``, such as why it ended.

        Rows of anything else, such as the grouped row of an array's
        still-queued tasks, are skipped.
        """
        output = slurm.run(
            *("sacct", "-X", "--noheader", "-o", "JobID,State", "--parsable2"),
            *("-j", _allocations(jobs)),
        )
        wanted = set(jobs)
        rows = (line.split("|") for line in output.splitlines())
        # "CANCELLED by <uid>" is CANCELLED.
        return {job: state.partition(" ")[0] for job, state in rows if job in wanted}

    def _scale(self, key: str, pool: _Pool, states: dict[str, str]) -> None:
        finished = {
            job: state
            for job in pool.jobs
            if (state := states.get(job)) in _FINISHED_STATES
        }
        failed = {job: state for job, state in finished.items() if state != "COMPLETED"}
        if finished:
            logger.info(
                "forgetting finished slurm workers: %s",
                ", ".join(f"{j} {s}" for j, s in sorted(finished.items())),
            )
            pool.jobs[:] = [job for job in pool.jobs if job not in finished]
        now = time.monotonic()
        if failed:
            if not pool.streak:
                pool.streak_started = now
            for job, state in sorted(failed.items()):
                pool.streak.append(f"{job} {state}")
                self._manager.notify(
                    key,
                    WarningMessage(
                        reason=f"slurm worker {job} {state} → {self.log(job)}"
                    ),
                )
            if (
                len(pool.streak) > _BROKEN_AFTER_FAILURES
                and now - pool.streak_started >= _BROKEN_AFTER_S
            ):
                self._manager.notify(
                    key,
                    ErrorMessage(
                        reason=f"slurm pool is broken: {len(pool.streak)} workers "
                        f"failed over {format_duration(now - pool.streak_started)} "
                        f"without a job completing: {', '.join(pool.streak)}"
                    ),
                )
                pool.streak.clear()

        to_spawn = self._manager.demand(key) - len(pool.jobs)
        if to_spawn < 0:
            # The newest queued workers go first; running ones finish.
            cancel = [j for j in reversed(pool.jobs) if states.get(j) == "PENDING"]
            if cancel := cancel[:-to_spawn]:
                slurm.run("scancel", *cancel)
                pool.jobs[:] = [job for job in pool.jobs if job not in cancel]
            return
        if to_spawn == 0:
            return
        if pool.streak:
            if now - pool.last_submit < _REPLACE_INTERVAL_S:
                return
            to_spawn = 1
            pool.last_submit = now

        arrays = pool.use_job_arrays
        for _ in range(1 if arrays else to_spawn):
            if self._stop_event.is_set():
                return
            # One that times out may be queued anyway; such a worker still
            # serves its pool, but goes uncounted until its idle timeout.
            submitted = slurm.run(
                "sbatch",
                "--parsable",
                *((f"--array=0-{to_spawn - 1}",) if arrays else ()),
                *pool.sbatch_args,
                input=pool.script,
            )
            job = submitted.strip().split(";", maxsplit=1)[0]
            pool.jobs += [f"{job}_{i}" for i in range(to_spawn)] if arrays else [job]

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self._tick()
            self._stop_event.wait(timeout=_POLL_INTERVAL_S)

    def _tick(self) -> None:
        # Slurm not answering only delays the pools. Any other failed tick fails
        # the scripts using a pool now, but the pool keeps its workers and
        # retries, so it still serves the scripts that come later.
        with self._retried(list(self.pools)):
            states = self._states()
            for key, pool in list(self.pools.items()):
                with self._retried([key]):
                    self._scale(key, pool, states)

    @contextmanager
    def _retried(self, keys: list[str]) -> Generator[None]:
        """Log a failed tick and tell the scripts of ``keys``; the next tick retries."""
        try:
            yield
        except subprocess.CalledProcessError as exc:
            logger.warning("%s; retrying on the next tick: %s", exc, exc.stderr)
        except subprocess.TimeoutExpired as exc:
            logger.warning("%s; retrying on the next tick", exc)
        except Exception as exc:
            logger.exception("scale tick failed; retrying on the next tick")
            reason = "slurm worker pool scale tick failed: " + (
                traceback.format_exception_only(type(exc), exc)[-1].strip()
            )
            for key in keys:
                self._manager.notify(key, ErrorMessage(reason=reason))


def _allocations(jobs: list[str]) -> str:
    return ",".join(sorted({job.partition("_")[0] for job in jobs}))
