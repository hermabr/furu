from __future__ import annotations

import json
import logging
import queue
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.frames import CloseCode
from websockets.sync.client import ClientConnection, connect

from furu.logging import get_logger
from furu.utils import format_duration
from furu.worker import messages
from furu.worker.execute import ChildSlot

# How long a Slurm worker looks for a manager (at startup or after losing one)
# before giving up and exiting, and how often it checks address.json.
_MANAGER_CONNECT_TIMEOUT_S = 60.0
_MANAGER_RETRY_INTERVAL_S = 3.0


@dataclass(frozen=True, slots=True)
class _Disconnected:
    # Normal closure (1000) means the manager dismissed this worker (e.g. idle
    # timeout); anything else means the manager went away or the link dropped.
    dismissed: bool


type _Event = (
    messages.ServerMessage | messages.JobResult | BaseException | _Disconnected
)


def _is_normal_closure(exc: ConnectionClosed) -> bool:
    return exc.rcvd is not None and exc.rcvd.code == CloseCode.NORMAL_CLOSURE


def _read_messages(connection: ClientConnection, events: queue.Queue[_Event]) -> None:
    try:
        while True:
            events.put(messages.server_message_adapter.validate_json(connection.recv()))
    except ConnectionClosed as exc:
        events.put(_Disconnected(dismissed=_is_normal_closure(exc)))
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


def _connect_from_address(
    address: Path,
    *,
    pool: str,
    worker: str,
    last_url: str | None,
    deadline: float,
    logger: logging.Logger,
) -> tuple[ClientConnection, str] | None:
    """Connect to the manager published in ``address``, retrying until ``deadline``."""
    waiting = False
    skipped_same = False
    while True:
        try:
            published = json.loads(address.read_text(encoding="utf-8"))
            base_url = published["url"]
            if not isinstance(base_url, str):
                raise TypeError("manager url must be a string")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            if base_url == last_url and not skipped_same:
                # We just lost this manager; wait one retry interval before
                # trying the same URL again, in case a new one is starting.
                skipped_same = True
                time.sleep(min(_MANAGER_RETRY_INTERVAL_S, remaining))
                continue
            connection = connect(
                f"{base_url}/workers/{pool}/{worker}",
                max_size=None,
                open_timeout=min(10.0, remaining),
            )
            return connection, base_url
        except (OSError, ValueError, KeyError, TypeError, InvalidHandshake) as exc:
            if not waiting:
                waiting = True
                logger.warning(
                    "waiting for a furu manager · %s",
                    type(exc).__name__,
                    extra={"path": address},
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            time.sleep(min(_MANAGER_RETRY_INTERVAL_S, remaining))


def worker_loop(manager: str | Path, *, pool: str, worker: str) -> None:
    """Run jobs from ``manager``, then exit.

    When ``manager`` is a URL (a local worker thread), connect once and exit
    when the connection drops. When it is an ``address.json`` path (a Slurm
    worker), finish any running job and find a new manager unless the manager
    closed the connection cleanly (idle timeout). Only a Slurm worker has
    output of its own, its job's output file, and notes there what it ran.
    """
    own_output = pool.startswith("slurm:")
    logger = get_logger(worker)
    note = logger.info if own_output else logger.debug
    child_slot = ChildSlot(worker=worker)
    execution_log: Path | None = None
    last_url: str | None = None
    retry_deadline: float | None = None
    try:
        while True:
            if isinstance(manager, Path):
                deadline = (
                    retry_deadline
                    if retry_deadline is not None
                    else time.monotonic() + _MANAGER_CONNECT_TIMEOUT_S
                )
                found = _connect_from_address(
                    manager,
                    pool=pool,
                    worker=worker,
                    last_url=last_url,
                    deadline=deadline,
                    logger=logger,
                )
                if found is None:
                    note(
                        "no manager after %s; exiting",
                        format_duration(_MANAGER_CONNECT_TIMEOUT_S),
                    )
                    return
                connection, base_url = found
                if last_url is not None:
                    note("connected to manager · %s", base_url.rpartition("@")[2])
                last_url = base_url
                session_started = time.monotonic()
            else:
                connection = connect(
                    f"{manager}/workers/{pool}/{worker}", max_size=None
                )
                session_started = 0.0

            ran_job = False
            dismissed = False
            events: queue.Queue[_Event] = queue.Queue()
            job: messages.Job | None = None
            started = 0.0
            cancelled = threading.Event()  # replaced with each new job
            connected = True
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
                        case _Disconnected(dismissed=was_dismissed):
                            connected = False
                            dismissed = was_dismissed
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
                            ran_job = True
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
                                    dismissed = _is_normal_closure(exc)
                        case _:
                            assert_never(event)
            if not isinstance(manager, Path) or dismissed:
                note("manager closed the connection; exiting")
                return
            # A connection that stayed open or ran a job gets a fresh timeout;
            # an immediate disconnect keeps the current deadline so a stuck
            # shutting-down manager cannot loop forever.
            if (
                ran_job
                or time.monotonic() - session_started >= _MANAGER_RETRY_INTERVAL_S
            ):
                retry_deadline = None
            elif retry_deadline is None:
                retry_deadline = time.monotonic() + _MANAGER_CONNECT_TIMEOUT_S
            note("lost the manager; looking for a new one")
    finally:
        child_slot.close()
