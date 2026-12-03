"""``furu.run_ranks``: one function on ``n`` processes of this machine, e.g. for DDP.

A create() stays one process; the ranks are fresh interpreters it starts and
waits for, all ``n`` of them, so nothing a rank loads (a GPU, NCCL) stays in a
warm worker child. Each rank runs inside the create(): ``self.directory``,
``load_existing()`` and its log work as they do there. Rank 0's result is
returned, and what rank 0 loads or runs counts toward the run's provenance and
code version. A rank cannot build a missing spec: create it before.

The ranks read their job from a temporary folder and answer there: rank 0
with its result, a failed rank with its error. When one fails the others are
killed.
"""

from __future__ import annotations

import importlib
import io
import os
import pickle
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from contextlib import nullcontext, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from furu import code_trace, provenance
from furu import logging as furu_logging
from furu.config import _Config, _set_config, get_config
from furu.dependencies import Creation, creating, creation, record_loaded
from furu.storage._layout import log_path_in, trace_log_path_in
from furu.utils import _running_main_module_name

# Whether this process is a rank, which may not build a missing spec.
_in_rank = False
_RANK = "import furu.ranks; furu.ranks._main()"


@dataclass(frozen=True, slots=True)
class _Job:
    """What a rank needs before it can unpickle the function it runs."""

    sys_path: list[str]
    main: str | None
    config: _Config
    submitted_repo_root: Path | None
    creation: Creation
    traced: bool
    child_stderr: int | None


def run_ranks[T](n: int, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Run ``fn(*args, **kwargs)`` on ranks ``0..n-1`` and return rank 0's result.

    Each rank is a new Python process with ``RANK``, ``LOCAL_RANK``,
    ``WORLD_SIZE``, ``LOCAL_WORLD_SIZE``, ``MASTER_ADDR`` and ``MASTER_PORT``
    set, so ``torch.distributed.init_process_group()`` needs no arguments.
    ``fn`` and its arguments are pickled, so a bound method of the spec works.
    If any rank fails, the others are killed and this raises RuntimeError.
    """
    if type(n) is not int or n < 1:
        raise ValueError(f"run_ranks needs a number of ranks >= 1, got {n!r}")
    child_stderr = furu_logging._child_stderr
    job = _Job(
        sys_path=sys.path,
        main=_running_main_module_name(),
        config=get_config().anchored(),
        submitted_repo_root=provenance._submitted_repo_root,
        # Loads reach the parent with rank 0's answer.
        creation=replace(creation(), on_load=Creation.on_load),
        traced=code_trace.tracing(),
        child_stderr=child_stderr,
    )
    # Raises here on a function that does not pickle, before anything starts.
    pickled = pickle.dumps(job) + pickle.dumps((fn, args, kwargs))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="furu-ranks-") as name:
        folder = Path(name)
        (folder / "job").write_bytes(pickled)
        processes: list[subprocess.Popen[bytes]] = []
        try:
            for rank in range(n):
                processes.append(
                    subprocess.Popen(
                        [sys.executable, "-c", _RANK, name],
                        env=os.environ
                        | {
                            "RANK": str(rank),
                            "LOCAL_RANK": str(rank),
                            "WORLD_SIZE": str(n),
                            "LOCAL_WORLD_SIZE": str(n),
                            "MASTER_ADDR": "127.0.0.1",
                            "MASTER_PORT": str(port),
                        },
                        pass_fds=() if child_stderr is None else (child_stderr,),
                        # A worker kills its child's process group, which the
                        # ranks join. In-process they get one of their own, so
                        # all of them and what they fork die together.
                        process_group=None
                        if child_stderr is not None
                        else (processes[0].pid if processes else 0),
                    )
                )
            _wait(processes, folder)
        finally:
            if processes and child_stderr is None:
                with suppress(ProcessLookupError):
                    os.killpg(processes[0].pid, signal.SIGKILL)
            for process in processes:
                process.kill()
                process.wait()
        try:
            result, loaded, ran = pickle.loads((folder / "0").read_bytes())
        except FileNotFoundError:
            raise RuntimeError(
                "rank 0 of run_ranks exited without returning a result"
            ) from None
    for run, specs in loaded:
        record_loaded(run, specs)
    if ran is not None:
        code_trace.add_ran(ran)
    return cast(T, result)


def _wait(processes: list[subprocess.Popen[bytes]], folder: Path) -> None:
    """Wait for every rank to exit; raise as soon as one fails."""
    while True:
        codes = [process.poll() for process in processes]
        for rank, code in enumerate(codes):
            if code:
                raise RuntimeError(_failure(rank, len(processes), code, folder))
        if None not in codes:
            return
        time.sleep(0.02)


def _failure(rank: int, n: int, code: int, folder: Path) -> str:
    if code > 0:
        how = f"exited with code {code}"
    else:
        how = f"was killed by signal {-code}"
        with suppress(ValueError):
            how += f" ({signal.Signals(-code).name})"
    error = ""
    with suppress(FileNotFoundError):
        error = (folder / str(rank)).read_text(errors="replace").strip()
    return f"rank {rank} of {n} {how}" + (f": {error}" if error else "")


def _main() -> None:
    """A rank: run the job in the folder it is given, and answer there."""
    global _in_rank
    _in_rank = True
    folder = Path(sys.argv[1])
    rank = int(os.environ["RANK"])
    with (folder / "job").open("rb") as file:
        job: _Job = pickle.load(file)
        sys.path[:] = job.sys_path
        _set_config(job.config)
        if job.submitted_repo_root is not None:
            provenance._set_submitted_repo_root(job.submitted_repo_root)
        if job.child_stderr is not None:
            # Fds 1 and 2 are the run's log already, as in the worker child.
            furu_logging._configure_child_logging(job.child_stderr)
            for stream in (sys.stdout, sys.stderr):
                assert isinstance(stream, io.TextIOWrapper)
                stream.reconfigure(line_buffering=True, write_through=False)
        if job.main is not None:
            # What the parent's __main__ defined is found there.
            sys.modules["__main__"] = importlib.import_module(job.main)
        attempt_dir = job.creation.attempt_dir
        with (
            # In-process; a worker child's fds 1 and 2 are the log already.
            furu_logging._log_scope(log_path_in(attempt_dir))
            if job.child_stderr is None and attempt_dir is not None
            else nullcontext()
        ):
            try:
                answer = _run(job, file, rank)
            except Exception as exc:  # noqa: BLE001 -- the parent raises it as this rank's failure
                furu_logging.get_logger().exception("rank %d failed", rank)
                error = "".join(traceback.format_exception_only(exc))
                (folder / str(rank)).write_text(error)
                sys.exit(1)
    if answer is not None:
        (folder / str(rank)).write_bytes(answer)


def _run(job: _Job, file: io.BufferedReader, rank: int) -> bytes | None:
    """Call the function inside the parent's create(); rank 0's answer."""
    loaded: list[tuple[Path, list[object]]] = []
    c = job.creation
    with creating(
        specs=c.specs,
        attempt_dir=c.attempt_dir,
        plan=c.plan,
        asked=c.asked,
        on_load=lambda run, specs: loaded.append((run, list(specs))),
    ):
        # Imported before tracing starts, as a worker child imports a job's specs.
        fn, args, kwargs = pickle.load(file)
        traced = job.traced and rank == 0
        log = c.attempt_dir and trace_log_path_in(c.attempt_dir)
        resumed = (
            (code_trace.LogState.read(log) if log is not None else None)
            or code_trace.LogState()
            if traced
            else code_trace.LogState()
        )
        with (
            # The parent notes the code versions of what this loads.
            code_trace.recording(log, storage_root=Path(), resumed=resumed)
            if traced
            else nullcontext()
        ) as run:
            result = fn(*args, **kwargs)
    if rank != 0:
        return None
    ran = None if run is None else code_trace.ran_in(run)
    return pickle.dumps((result, loaded, ran))
