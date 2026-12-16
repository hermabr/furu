from __future__ import annotations

import json
import logging
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import assert_never
from urllib.parse import urlsplit

from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.sync.client import ClientConnection, connect

from furu.logging import get_logger
from furu.utils import format_duration
from furu.worker import messages
from furu.worker.execute import ChildSlot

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


def worker_loop(url: str, *, address: Path | None = None) -> None:
    """Run jobs from the manager at ``url``, then exit.

    The URL ends in ``/workers/<pool>/<worker>``, which is all that says who
    this worker is. When the connection drops it finishes its current job.
    Then, or when the connection never opens, it serves the manager that the
    manager's ``address`` file names under the same name, if that is another
    one, started since; otherwise it exits. Only a Slurm worker has output of
    its own, its job's output file, and notes there what it ran.
    """
    pool, worker = url.split("/")[-2:]
    own_output = pool.startswith("slurm:")
    logger = get_logger(worker)
    note = logger.info if own_output else logger.debug
    child_slot = ChildSlot(worker=worker)
    serving: str | None = url
    try:
        while serving is not None:
            try:
                connection = connect(serving, max_size=None)
            except (OSError, InvalidHandshake):
                if (serving := _moved(serving, address)) is None:
                    raise
                continue
            with connection:
                _serve(connection, child_slot, logger, own_output=own_output)
            if (serving := _moved(serving, address)) is not None:
                note("serving the manager that started since")
        note("manager closed the connection; exiting")
    finally:
        child_slot.close()


def _moved(url: str, address: Path | None) -> str | None:
    """``url`` at the manager that ``address`` names, if that is another one."""
    if address is None:
        return None
    try:
        manager = json.loads(address.read_text(encoding="utf-8"))["url"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    moved = f"{manager}{urlsplit(url).path}"
    return None if moved == url else moved


def _serve(
    connection: ClientConnection,
    child_slot: ChildSlot,
    logger: logging.Logger,
    *,
    own_output: bool,
) -> None:
    """Run the jobs ``connection`` sends until it drops and no job is left."""
    note = logger.info if own_output else logger.debug
    events: queue.Queue[_Event] = queue.Queue()
    job: messages.Job | None = None
    started = 0.0
    cancelled = threading.Event()  # replaced with each new job
    execution_log: Path | None = None
    connected = True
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
                    logger.info("running %s", job.label, extra={"path": job.folder})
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
                            messages.job_result_adapter.dump_json(event).decode()
                        )
                    except ConnectionClosed:
                        connected = False
            case _:
                assert_never(event)
