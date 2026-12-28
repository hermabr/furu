from __future__ import annotations

import os
import secrets
import signal
import subprocess
import threading
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from furu.code_trace import _REPO_ROOT_ENV_VAR
from furu.config import _Config
from furu.logging import get_logger
from furu.resources import Worker
from furu.snapshot import CodeLocation
from furu.storage import attempt_lock
from furu.storage._layout import log_path_in
from furu.worker.messages import Job, JobFailedResult, JobResult, job_result_adapter

_LOG_TAIL_BYTES = 32 * 1024
_RETIRE_TIMEOUT_SECONDS = 5.0


@dataclass(slots=True)
class _Child:
    process: subprocess.Popen[str]
    # Asked to stop, srun has Slurm kill the whole step, and then exits. Killed
    # itself, it would leave the step running.
    stop: signal.Signals
    environment: dict[str, str]
    code: CodeLocation
    config: _Config
    spec_name: str


class ChildSlot:
    """At most one warm child process, tagged with what it last ran.

    Each child runs in the job's code (its snapshot, or the live worktree for
    local threads) with the job's settings, so one worker can serve any repo.
    """

    _child: _Child | None

    def __init__(self, *, worker: str) -> None:
        self._logger = get_logger(worker)
        self._child = None

    def run(self, job: Job, *, cancelled: threading.Event) -> JobResult:
        result = self._run(job, cancelled=cancelled)
        if isinstance(result, JobFailedResult) and result.stale_code:
            # The warm child imported code that has since changed on disk.
            self.close()
            result = self._run(job, cancelled=cancelled)
        return result

    def _run(self, job: Job, *, cancelled: threading.Event) -> JobResult:
        settings = job.process
        environment = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        # Progress bars redraw up to 10 times a second, and every redraw lands
        # in the run's log; tqdm >= 4.66 reads this unless you set your own.
        environment.setdefault("TQDM_MININTERVAL", "30")
        for name, value in settings.environment.items():
            if value is None:
                environment.pop(name, None)
            else:
                environment[name] = value

        if missing := [
            name
            for name in settings.required_environment_variables
            if name not in environment
        ]:
            raise RuntimeError(
                f"required environment variables not set: {', '.join(missing)}"
            )

        spec_name = job.specs[0].partition(":")[0]
        child = self._child
        if child is not None:
            same_process_context = (
                job.share is None
                and child.process.poll() is None
                and child.environment == environment
                and child.code == job.code
                and child.config == job.config
            )
            match settings.reuse:
                case "never":
                    can_reuse = False
                case "same_environment":
                    can_reuse = same_process_context
                case "same_environment_same_spec":
                    can_reuse = same_process_context and child.spec_name == spec_name
                case unreachable:
                    assert_never(unreachable)
            if not can_reuse:
                self.close()
                child = None
        if child is None:
            child = self._child = self._spawn(environment, job=job)
        child.spec_name = spec_name

        if cancelled.is_set():
            self.kill()
        result = self._request(child, job)
        if (
            settings.reuse == "never"
            or job.share is not None  # idle, it would keep its share from others
            or child.process.poll() is not None
            or (isinstance(result, JobFailedResult) and result.stale_code)
        ):
            self.close()
        return result

    def kill(self) -> None:
        if (child := self._child) is not None:
            _kill(child)

    def close(self) -> None:
        child, self._child = self._child, None
        if child is None:
            return
        if child.process.stdin is not None:
            try:
                child.process.stdin.close()
            except OSError:
                pass
        try:
            child.process.wait(timeout=_RETIRE_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            _kill(child)
            child.process.wait()
        self._logger.debug("retired child %d", child.process.pid)

    def _spawn(self, environment: dict[str, str], *, job: Job) -> _Child:
        # The child's stderr is ours: a create() points it at its run's log,
        # and anything written outside one lands in this worker's own output.
        # Its own process group lets a kill reach what the job started.
        process = subprocess.Popen(
            [*_step(job.share), str(job.code.python), "-m", "furu.worker._child"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=job.code.cwd,
            env=environment | {_REPO_ROOT_ENV_VAR: str(job.code.repo_root)},
            text=True,
            process_group=0,
        )
        assert process.stdin is not None
        process.stdin.write(job.config.model_dump_json() + "\n")
        process.stdin.flush()
        self._logger.debug("spawned child %d", process.pid)
        return _Child(
            process=process,
            stop=signal.SIGKILL if job.share is None else signal.SIGTERM,
            environment=environment,
            code=job.code,
            config=job.config,
            spec_name="",
        )

    def _request(self, child: _Child, job: Job) -> JobResult:
        assert child.process.stdin is not None
        assert child.process.stdout is not None
        # The child ends the name of the working folder it takes with this,
        # so the folder is found again if the child dies holding it.
        token = secrets.token_hex(8)
        try:
            child.process.stdin.write(f"{token} {job.model_dump_json()}\n")
            child.process.stdin.flush()
            line = child.process.stdout.readline()
        except OSError:
            line = ""
        if line:
            return job_result_adapter.validate_json(line)

        # No answer: the child died or was killed. Nothing of it may be left
        # writing to the folder when the folder is given up, and only this
        # process knows that the child is dead.
        _kill(child)
        returncode = child.process.wait()
        attempt_lock.release_child(job.folder, token)
        if returncode < 0:
            try:
                name = signal.Signals(-returncode).name
                reason = f"killed by signal {-returncode} ({name})"
            except ValueError:
                reason = f"killed by signal {-returncode}"
        else:
            reason = f"exited with code {returncode}"
        self._logger.warning(
            "child %d %s while running %s", child.process.pid, reason, job.label
        )
        # The log's tail is the child's last words, and the reason goes last
        # so it reads as the error's summary.
        return JobFailedResult(error=f"{_tail(job.folder)}subprocess died: {reason}")


def _step(share: Worker | None) -> list[str]:
    """The command that runs another on ``share`` of this Slurm job.

    Slurm picks the cores and GPUs, holds the step to them and to the memory,
    and starts it once they are free.
    """
    if share is None:
        return []
    return [
        *("srun", "--exact", "--nodes=1", "--ntasks=1", "--export=ALL"),
        f"--cpus-per-task={share.cpus}",
        f"--gpus={share.gpus}",
        f"--mem={share.memory_gib}G",
    ]


def _kill(child: _Child) -> None:
    """Kill the child's process group, e.g. its DataLoader workers.

    Helpers that outlive the child would keep its GPU memory and its end of the
    protocol pipe, so the worker would hang waiting for the child's reply.
    Processes in their own session escape, e.g. the ranks torchrun starts,
    unless they are in a Slurm step.
    """
    with suppress(ProcessLookupError):
        os.killpg(child.process.pid, child.stop)


def _tail(folder: Path) -> str:
    """The end of the log in the working folder that ``folder`` holds now."""
    if (attempt := attempt_lock.current(folder)) is None:
        return ""
    try:
        with log_path_in(attempt).open("rb") as file:
            file.seek(max(0, file.seek(0, os.SEEK_END) - _LOG_TAIL_BYTES))
            tail = file.read().decode(errors="replace")
    except OSError:
        return ""
    return tail if not tail or tail.endswith("\n") else tail + "\n"
