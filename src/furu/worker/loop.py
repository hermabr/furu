from __future__ import annotations

import json
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import assert_never

from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.frames import CloseCode
from websockets.sync.client import ClientConnection, connect

from furu.logging import get_logger
from furu.utils import format_duration
from furu.worker import messages
from furu.worker.execute import ChildSlot

_MANAGER_CONNECT_TIMEOUT_S = 60.0
_MANAGER_RETRY_INTERVAL_S = 3.0

type _Event = messages.ServerMessage | messages.JobResult | BaseException


def _normal_close(exc: ConnectionClosed) -> bool:
    return exc.rcvd is not None and exc.rcvd.code == CloseCode.NORMAL_CLOSURE


def _read_messages(connection: ClientConnection, events: queue.Queue[_Event]) -> None:
    try:
        while True:
            events.put(messages.server_message_adapter.validate_json(connection.recv()))
    except Exception as exc:  # noqa: BLE001 -- handled on the main thread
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


def _connect(address: Path, path: str) -> ClientConnection | None:
    """Connect to the manager in ``address``, retrying until the connect timeout."""
    deadline = time.monotonic() + _MANAGER_CONNECT_TIMEOUT_S
    while True:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            return connect(f"{url}{path}", max_size=None)
        except (OSError, ValueError, KeyError, InvalidHandshake):
            if time.monotonic() >= deadline:
                return None
            time.sleep(_MANAGER_RETRY_INTERVAL_S)


def worker_loop(manager: str | Path, *, pool: str, worker: str) -> None:
    """Run jobs from ``manager``, then exit.

    When ``manager`` is a URL (a local worker thread), connect once and exit
    when the connection drops. When it is an ``address.json`` path (a Slurm
    worker), finish any running job and find a new manager unless the manager
    closed the connection cleanly (idle timeout). Only a Slurm worker has
    output of its own, its job's output file, and notes there what it ran.
    """
    path = f"/workers/{pool}/{worker}"
    own_output = pool.startswith("slurm:")
    logger = get_logger(worker)
    note = logger.info if own_output else logger.debug
    child_slot = ChildSlot(worker=worker)
    execution_log: Path | None = None
    try:
        while True:
            if isinstance(manager, Path):
                connection = _connect(manager, path)
                if connection is None:
                    note(
                        "no manager after %s; exiting",
                        format_duration(_MANAGER_CONNECT_TIMEOUT_S),
                    )
                    return
            else:
                connection = connect(f"{manager}{path}", max_size=None)

            events: queue.Queue[_Event] = queue.Queue()
            job: messages.Job | None = None
            started = 0.0
            cancelled = threading.Event()  # replaced with each new job
            connected = True
            dismissed = False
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
                        case ConnectionClosed():
                            connected = False
                            dismissed = _normal_close(event)
                            if job is not None:
                                note(
                                    "lost the manager; finishing %s"
                                    if isinstance(manager, Path)
                                    else "lost the manager; finishing %s, then exiting",
                                    job.label,
                                )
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
                                except ConnectionClosed as exc:
                                    connected = False
                                    dismissed = _normal_close(exc)
                        case _:
                            assert_never(event)
            if not isinstance(manager, Path) or dismissed:
                note("manager closed the connection; exiting")
                return
            note("lost the manager; looking for a new one")
            time.sleep(_MANAGER_RETRY_INTERVAL_S)
    finally:
        child_slot.close()
