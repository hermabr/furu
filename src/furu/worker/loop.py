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


def run_slurm_worker(address: Path, name: str) -> None:
    """Run jobs as ``name``, ``<pool>/<worker>``, until a manager has none left.

    ``address`` is the file the running manager publishes its URL in. A worker
    whose manager goes away finishes its job, then works for the next one.
    """
    while worker_loop(_find_manager(address, name)):
        get_logger(name.rpartition("/")[2]).info(
            "lost the manager; looking for the next one", extra={"path": address}
        )


def _find_manager(address: Path, name: str) -> ClientConnection:
    """Connect as ``name`` to the manager ``address`` names, waiting for one."""
    deadline = time.monotonic() + _FIND_MANAGER_S
    while True:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            return connect(f"{url}/workers/{name}", max_size=None)
        except (OSError, ValueError, InvalidHandshake) as exc:  # not up yet
            # Failing, not exiting cleanly: the manager sees a pool whose
            # workers cannot reach it as broken.
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"no furu manager answered at {address} "
                    f"for {format_duration(_FIND_MANAGER_S)}"
                ) from exc
        time.sleep(_RETRY_INTERVAL_S)


def worker_loop(connection: ClientConnection) -> bool:
    """Run jobs from the manager at the other end until it closes the connection.

    Returns whether the manager went away, rather than having no more work for
    this worker. Either way the current job is finished first.

    The path connected to ends in ``/workers/<pool>/<worker>``, which is all
    that says who this worker is. Only a Slurm worker has output of its own,
    its job's output file, and notes there what it ran.
    """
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
        # Only a manager with no more work for this worker closes normally: one
        # that stops says it is going away, and one that dies says nothing.
        if connection.close_code != CloseCode.NORMAL_CLOSURE:
            return True
        note("manager closed the connection; exiting")
        return False
    finally:
        child_slot.close()
