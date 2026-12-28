from __future__ import annotations

import queue
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import assert_never

from websockets.exceptions import ConnectionClosed
from websockets.frames import CloseCode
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


def worker_loop(url: str, *, ask: Callable[[], None] | None = None) -> bool:
    """Run jobs from the manager at ``url`` until the connection closes.

    Returns whether the manager went away, rather than having no more work for
    this worker. Either way the current job is finished first.

    A job that shares this worker is the last on its connection: ``ask`` opens
    another, which asks for the jobs that run beside it.

    The URL ends in ``/workers/<pool>/<worker>``, which is all that says who
    this worker is. Only a Slurm worker has output of its own, its job's
    output file, and notes there what it ran.
    """
    pool, worker = url.split("/")[-2:]
    own_output = pool.startswith("slurm:")
    logger = get_logger(worker)
    note = logger.info if own_output else logger.debug
    child_slot = ChildSlot(worker=worker)
    events: queue.Queue[_Event] = queue.Queue()
    job: messages.Job | None = None
    started = 0.0
    cancelled = threading.Event()  # replaced with each new job
    cancels: set[str | None] = set()  # a job's can come before the job
    execution_log: Path | None = None
    connected = True
    try:
        with connect(url, max_size=None) as connection:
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
                        if job.share is not None:
                            assert ask is not None
                            # An earlier job's child may still use the GPUs.
                            child_slot.close()
                            ask()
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
                        if job.id in cancels:
                            cancelled.set()
                        _start_job_thread(job, child_slot, cancelled, events)
                    case messages.CancelMessage(job=cancel):
                        cancels.add(cancel)
                        if job is not None and job.id == cancel:
                            note("cancelled %s; killing child", job.label)
                            cancelled.set()
                            child_slot.kill()
                    case (
                        messages.JobCompletedResult()
                        | messages.JobFailedResult()
                        | messages.JobBlockedResult()
                    ):
                        assert job is not None
                        if cancelled.is_set():
                            # Killed, it could still look alive to the next job.
                            child_slot.close()
                        if own_output:
                            logger.info(
                                "%s %s · %s",
                                event.status,
                                job.label,
                                format_duration(time.monotonic() - started),
                            )
                        if connected:
                            try:
                                connection.send(
                                    messages.job_result_adapter.dump_json(
                                        event
                                    ).decode()
                                )
                            except ConnectionClosed:
                                connected = False
                        if job.share is not None:
                            return False
                        job = None
                    case _:
                        assert_never(event)
        # Only a manager with no more work for this worker closes normally; a
        # shutdown says GOING_AWAY, a crash says ABNORMAL_CLOSURE, and a
        # keepalive ping timeout (e.g. node reboot) says INTERNAL_ERROR.
        lost = connection.close_code != CloseCode.NORMAL_CLOSURE
        note("lost the manager" if lost else "manager closed the connection; exiting")
        return lost
    finally:
        child_slot.close()
