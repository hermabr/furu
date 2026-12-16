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


def run_slurm_worker(address: Path, name: str) -> None:
    """Run jobs as ``name``, ``<pool>/<worker>``, until a manager has no more.

    ``address`` is where the running manager publishes its URL. A worker whose
    manager goes away keeps its Slurm job and warm child and works for the next
    one.
    """
    worker = name.rpartition("/")[2]
    logger = get_logger(worker)
    child_slot = ChildSlot(worker=worker)
    skip_url: str | None = None
    try:
        while True:
            try:
                url, connection = _find_manager(address, name, skip_url=skip_url)
            except TimeoutError:
                if skip_url is not None:
                    logger.info(
                        "no new manager after %s; exiting",
                        format_duration(_FIND_MANAGER_S),
                    )
                    return
                raise
            with connection:
                _serve(connection, child_slot)
            if connection.close_code == CloseCode.GOING_AWAY:
                skip_url = url
            elif connection.close_code == CloseCode.ABNORMAL_CLOSURE:
                skip_url = None
            else:
                logger.info("manager closed the connection; exiting")
                return
            logger.info(
                "lost the manager; looking for the next one",
                extra={"path": address},
            )
    finally:
        child_slot.close()


def _find_manager(
    address: Path, name: str, *, skip_url: str | None = None
) -> tuple[str, ClientConnection]:
    deadline = time.monotonic() + _FIND_MANAGER_S
    last_exc: Exception | None = None
    while True:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            if url != skip_url:
                return url, connect(f"{url}/workers/{name}", max_size=None)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            InvalidHandshake,
            InvalidURI,
        ) as exc:
            last_exc = exc
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"no furu manager answered at {address} for {_FIND_MANAGER_S:.0f}s"
            ) from last_exc
        time.sleep(_RETRY_INTERVAL_S)


def worker_loop(url: str) -> None:
    """Run jobs from the manager at ``url``, then exit.

    The URL ends in ``/workers/<pool>/<worker>``, which is all that says who
    this worker is. It never reconnects: when the connection drops it finishes
    its current job and exits.
    """
    pool, worker = url.split("/")[-2:]
    logger = get_logger(worker)
    note = logger.info if pool.startswith("slurm:") else logger.debug
    child_slot = ChildSlot(worker=worker)
    try:
        with connect(url, max_size=None) as connection:
            _serve(connection, child_slot)
        note("manager closed the connection; exiting")
    finally:
        child_slot.close()


def _serve(connection: ClientConnection, child_slot: ChildSlot) -> None:
    """Run jobs from ``connection`` until it closes and any running job finishes.

    Only a Slurm worker has output of its own, its job's output file, and notes
    there what it ran.
    """
    assert connection.request is not None
    pool, worker = connection.request.path.split("/")[-2:]
    own_output = pool.startswith("slurm:")
    logger = get_logger(worker)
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
                            messages.job_result_adapter.dump_json(event).decode()
                        )
                    except ConnectionClosed:
                        connected = False
            case _:
                assert_never(event)
