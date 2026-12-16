from __future__ import annotations

import json
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import assert_never

from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidURI
from websockets.frames import CloseCode
from websockets.sync.client import ClientConnection, connect

from furu.logging import get_logger
from furu.utils import format_duration
from furu.worker import messages
from furu.worker.execute import ChildSlot

# How long a Slurm worker without a manager looks for one, and how often.
_FIND_MANAGER_S = 60.0
_RETRY_INTERVAL_S = 3.0

type _Event = messages.ServerMessage | messages.JobResult | BaseException | None


def _read_messages(connection: ClientConnection, events: queue.Queue[_Event]) -> None:
    try:
        while True:
            events.put(messages.server_message_adapter.validate_json(connection.recv()))
    except ConnectionClosed:
        events.put(None)
    except Exception as exc:  # noqa: BLE001 -- re-raised on the main thread
        events.put(exc)


def _start_job_thread(
    job: messages.Job,
    child_slot: ChildSlot,
    cancelled: threading.Event,
    events: queue.Queue[_Event],
) -> None:
    def run() -> None:
        try:
            events.put(child_slot.run(job, cancelled=cancelled))
        except Exception as exc:  # noqa: BLE001 -- fault barrier: any crash fails the job
            error = "".join(traceback.format_exception(exc))
            events.put(messages.JobFailedResult(error=error))
        except BaseException as exc:  # noqa: BLE001 -- re-raised on the main thread
            events.put(exc)

    threading.Thread(target=run, name="furu-worker-job", daemon=True).start()


def run_slurm_worker(address: Path, path: str) -> None:
    """Run jobs at ``path`` (``/workers/<pool>/<worker>``), surviving manager restarts.

    ``address`` is where the running manager publishes its URL. A worker whose
    manager goes away finishes its current job and serves the next manager.
    """
    logger = get_logger(path.rpartition("/")[2])
    connected = False
    avoid: str | None = None
    while True:
        try:
            url, connection = _find_manager(address, path, avoid=avoid)
        except TimeoutError:
            if connected:
                logger.info(
                    "no new manager after %s; exiting",
                    format_duration(_FIND_MANAGER_S),
                )
                return
            raise
        connected = True
        code = worker_loop(connection)
        if code not in (CloseCode.GOING_AWAY, CloseCode.ABNORMAL_CLOSURE):
            return
        avoid = url if code == CloseCode.GOING_AWAY else None
        logger.info("lost the manager; looking for a new one", extra={"path": address})


def _find_manager(
    address: Path, path: str, *, avoid: str | None = None
) -> tuple[str, ClientConnection]:
    deadline = time.monotonic() + _FIND_MANAGER_S
    while True:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            if url == avoid:
                raise ValueError("stale manager address")
            return url, connect(f"{url}{path}", max_size=None)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            InvalidHandshake,
            InvalidURI,
        ) as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"no furu manager answered at {address} for {_FIND_MANAGER_S:.0f}s"
                ) from exc
        time.sleep(_RETRY_INTERVAL_S)


def worker_loop(target: str | ClientConnection) -> int | None:
    """Run jobs from a manager until the connection closes; return its close code.

    ``target`` is either a URL ending in ``/workers/<pool>/<worker>`` or an
    already-open connection to one. When the connection drops, any running job
    finishes first. Only a Slurm worker has output of its own, its job's output
    file, and notes there what it ran.
    """
    connection = connect(target, max_size=None) if isinstance(target, str) else target
    assert connection.request is not None
    pool, worker = connection.request.path.split("/")[-2:]
    own_output = pool.startswith("slurm:")
    logger = get_logger(worker)
    note = logger.info if own_output else logger.debug
    child_slot = ChildSlot(worker=worker)
    events: queue.Queue[_Event] = queue.Queue()
    job: messages.Job | None = None
    started = 0.0
    cancelled = threading.Event()  # replaced with each new job
    execution_log: Path | None = None
    connected = True
    try:
        with connection:
            threading.Thread(
                target=_read_messages,
                args=(connection, events),
                name="furu-worker-reader",
                daemon=True,
            ).start()
            while connected or job is not None:
                event = events.get()
                match event:
                    case None:
                        connected = False
                        if job is not None:
                            note("lost the manager; finishing %s", job.label)
                    case BaseException():
                        raise event
                    case messages.Job():
                        assert job is None
                        job = event
                        started = time.monotonic()
                        if own_output:
                            if job.execution_log != execution_log:
                                execution_log = job.execution_log
                                logger.info(
                                    "serving exec %s",
                                    execution_log.parent.name[:5],
                                    extra={"path": execution_log},
                                )
                            logger.info(
                                "running %s",
                                job.label,
                                extra={"path": job.folder},
                            )
                        cancelled = threading.Event()
                        _start_job_thread(job, child_slot, cancelled, events)
                    case messages.CancelMessage():
                        if job is not None:
                            note("cancelled %s; killing child", job.label)
                            cancelled.set()
                            child_slot.kill()
                    case (
                        messages.JobCompletedResult()
                        | messages.JobFailedResult()
                        | messages.JobBlockedResult()
                    ):
                        assert job is not None
                        if own_output:
                            logger.info(
                                "%s %s · %s",
                                event.status,
                                job.label,
                                format_duration(time.monotonic() - started),
                            )
                        job = None
                        if connected:
                            try:
                                connection.send(
                                    messages.job_result_adapter.dump_json(
                                        event
                                    ).decode()
                                )
                            except ConnectionClosed:
                                connected = False
                    case _:
                        assert_never(event)
        # A manager that stops says it is going away; one that dies says nothing.
        if connection.close_code not in (
            CloseCode.GOING_AWAY,
            CloseCode.ABNORMAL_CLOSURE,
        ):
            note("manager closed the connection; exiting")
        return connection.close_code
    finally:
        child_slot.close()
