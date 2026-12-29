"""The furu manager: one queue and one set of worker pools for every launch.

It holds only memory. A script sends its plan's lines and its pool
definitions on every connection, so a restarted manager needs no state file:
scripts plan again from disk and resend, and the working folders in
``attempts/`` say which batches were started and who holds each. Run it with
``uvx furu@<version> manager``.

It forms a batch when a worker asks, of specs nobody has started. A stopped
batch is one that was handed out and did not finish. Its working folder is named
for its specs in order, so it goes out alone, and is cut only if it is too large
for the worker.

The highest priority goes first, stopped or not: the launch's, then the spec's
own. Asking again for a spec with a higher launch priority lifts it, and all it
waits for, and changes nothing else about it.

Running jobs of a lower launch priority are stopped to make room for a job that
fits on no worker. They are then stopped batches, and it costs them no retry.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import time
import traceback
from collections import Counter, OrderedDict
from collections.abc import Generator, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from heapq import heappop, heappush, merge
from itertools import chain, islice
from pathlib import Path
from secrets import token_urlsafe
from typing import assert_never

from websockets.exceptions import ConnectionClosed
from websockets.frames import CloseCode
from websockets.protocol import State
from websockets.sync.server import ServerConnection, basic_auth, serve

from furu import plan
from furu.dag import Dag
from furu.logging import _group_label, get_logger
from furu.resources import Worker
from furu.slurm_workers import SlurmWorkers
from furu.spec_metadata import Throttle
from furu.storage import attempt_lock
from furu.storage._layout import (
    attempt_parent_in,
    attempts_dir_in,
    list_names,
)
from furu.storage.events import read_events
from furu.worker.loop import worker_loop
from furu.worker.messages import (
    Batch,
    CancelMessage,
    ErrorMessage,
    GaveUpMessage,
    Job,
    JobCompletedResult,
    JobFailedResult,
    JobResult,
    Launch,
    LocalPool,
    Pool,
    ProcessSettings,
    RerunMessage,
    ResultMessage,
    ScriptMessage,
    SlurmPool,
    SubmitMessage,
    WarningMessage,
    job_result_adapter,
    script_message_adapter,
)

logger = get_logger("manager")

# How often an idle worker's handler checks that the worker is still there.
_IDLE_CHECK_INTERVAL_S = 5.0
# How long a worker waits for a script to ask for its pool: after a restart,
# workers can be back before the scripts are.
_POOL_WAIT_S = 60.0
# How often the working folder of a stopped batch is looked at again.
_HELD_CHECK_INTERVAL_S = 30.0

# A throttle's slot that opens this soon is worth a worker now: about as long as
# an idle one waits. Later, the worker would leave before it had a job.
_SLOT_WAIT_S = 60.0

type _ToScript = ResultMessage | GaveUpMessage | WarningMessage | ErrorMessage
# The launch's priority and the spec's own, negated: the least goes first.
type _Rank = tuple[float, int]
# A queue of unstarted specs of one rank, after its rank and when it opened.
type _Entry = tuple[_Rank, int, OrderedDict[str, None]]


@dataclass(eq=False, slots=True)
class _Plan:
    """The lines of one plan file as they were sent, and what its jobs have in common."""

    launch: Launch
    # Each line under what other lines call it by: a spec's id, a value's
    # fingerprint.
    lines: dict[str, str] = field(default_factory=dict)


@dataclass(eq=False)
class _Script:
    connection: ServerConnection
    pools: dict[str, Pool] = field(default_factory=dict)
    # The plans it sent lines of, by file: its launch's, and one for each
    # process whose create() asked for specs.
    plans: dict[Path, _Plan] = field(default_factory=dict)
    # How each spec that another script asked for first runs once this one
    # answers for it.
    placed: dict[str, _Placed] = field(default_factory=dict)


@dataclass(eq=False, slots=True)
class _Placed:
    """How the specs of one group run, each with its own priority."""

    plan: _Plan
    specs: dict[str, int]
    class_dir: Path
    process: ProcessSettings
    pools: dict[str, Batch]
    throttle: Throttle | None
    preemptible: bool


@dataclass(eq=False, slots=True)
class _Stopped:
    """A batch that was handed out and did not finish."""

    # In the order the opened line of its working folder lists them.
    specs: list[str]
    # The folder that holds it.
    folder: Path
    # Whether the script that answers for it has yet to say that it runs again.
    held: bool
    # When its working folder is next checked, and what the last check found:
    # None if free to take, "" until first checked, else the held reason warned.
    look_at: float = 0.0
    why: str | None = ""


@dataclass(eq=False, slots=True)
class _Lease:
    connection: ServerConnection
    specs: list[str]
    job: Job
    pool: str
    worker: str
    throttle: Throttle | None
    preemptible: bool
    started: float
    # Whether it was told to stop: for a more urgent job, or as nobody wants it.
    gives_way: bool = False


@dataclass(eq=False)
class Manager:
    url: str
    manager_dir: Path | None  # None for a script's in-process manager
    lock: threading.Condition = field(default_factory=threading.Condition)
    scripts: list[_Script] = field(default_factory=list)
    # The workers of its pools: the threads of the local ones, and what keeps
    # the Slurm ones once a script asks for one.
    local_workers: list[threading.Thread] = field(default_factory=list)
    slurm: SlurmWorkers | None = None
    stopping: bool = False
    # What every spec that is not finished waits for.
    dag: Dag = field(default_factory=Dag)
    # The specs that a connected script asked for and that are not finished,
    # and the scripts that asked. The first of them answers for the spec, which
    # runs as that script placed it.
    placed: dict[str, _Placed] = field(default_factory=dict)
    asked_by: dict[str, list[_Script]] = field(default_factory=dict)
    # The specs nobody has started that wait for nothing, by pool, launch
    # priority, batch name, then plan and spec priority. Ordered dicts, because
    # a dict emptied from the front takes ever longer to give its first key.
    unstarted: dict[
        str, dict[int, dict[str, dict[tuple[_Plan, int], OrderedDict[str, None]]]]
    ] = field(default_factory=dict)
    # The same queues as heaps, one per throttle and share of a worker, so that
    # what a full throttle or worker has no room for is skipped at once. One that
    # was emptied stays until it comes up or the pool is sized.
    leads: dict[str, dict[tuple[Throttle | None, Worker | None], list[_Entry]]] = field(
        default_factory=dict
    )
    tickets: int = 0
    # The stopped batches, oldest first, and the one each of their specs is in.
    stopped: list[_Stopped] = field(default_factory=list)
    stopped_in: dict[str, _Stopped] = field(default_factory=dict)
    # The specs a script gave up on. They stay unfinished, so what waits for
    # them does not run, until a script asks for them again.
    gave_up: set[str] = field(default_factory=set)
    leases: dict[ServerConnection, _Lease] = field(default_factory=dict)
    # The throttles, by name, of jobs that ended before their min_seconds, and
    # until when each still counts as running.
    cooling: list[tuple[str, float]] = field(default_factory=list)
    # The pool and name of each connected worker.
    workers: dict[ServerConnection, tuple[str, str]] = field(default_factory=dict)
    # The workers that have no job, longest first: their pool and since when.
    # And what the script that last asked for each pool asked of its workers:
    # a pool is started when it is first asked for.
    idle: dict[ServerConnection, tuple[str, float]] = field(default_factory=dict)
    last_asked: dict[str, Pool] = field(default_factory=dict)
    # Each class folder and pair of plans a smaller batch was warned about.
    warned: set[tuple[Path, frozenset[Path]]] = field(default_factory=set)
    # What to send once the lock is released: a send can wait on its reader.
    outbox: list[tuple[_Script | _Lease, _ToScript | CancelMessage]] = field(
        default_factory=list
    )

    @classmethod
    @contextmanager
    def serve(
        cls, *, listen_host: str, connect_host: str, manager_dir: Path | None
    ) -> Generator[Manager]:
        token = token_urlsafe(32)
        server = serve(
            lambda connection: manager._serve(connection),
            listen_host,
            0,
            process_request=basic_auth(credentials=("furu", token)),
            max_size=None,
        )
        port = server.socket.getsockname()[1]
        manager = cls(
            url=f"ws://furu:{token}@{connect_host}:{port}", manager_dir=manager_dir
        )
        thread = threading.Thread(target=server.serve_forever, name="furu-manager")
        thread.start()
        making_room = threading.Thread(
            target=manager._keep_making_room, name="furu-make-room", daemon=True
        )
        making_room.start()
        try:
            if manager_dir is not None:
                manager_dir.mkdir(parents=True, exist_ok=True)
                # Scripts and workers find the manager here. In place, not by
                # rename: on NFS a file replaced by rename stays invisible to
                # nodes that had it open.
                address = manager_dir / "address.json"
                fd = os.open(address, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as file:
                    json.dump({"url": manager.url}, file)
            yield manager
        finally:
            with manager.lock:
                # A script that just left may still be forwarding its cancel.
                manager.lock.wait_for(
                    lambda: all(
                        s.connection.state is State.OPEN for s in manager.scripts
                    ),
                    timeout=5,
                )
                manager.stopping = True
                manager.lock.notify_all()
            server.shutdown()  # closes every connection and waits for handlers
            thread.join(timeout=10)
            making_room.join(timeout=10)
            for worker in manager.local_workers:
                worker.join(timeout=10)
            if manager.slurm is not None:
                manager.slurm.stop()

    def _serve(self, connection: ServerConnection) -> None:
        assert connection.request is not None
        try:
            # A worker says who it is in the path it connects to.
            match connection.request.path.split("/"):
                case ["", "workers", pool, worker]:
                    self._serve_worker(connection, pool=pool, worker=worker)
                case _:
                    submit = connection.recv(timeout=10)
                    self._serve_script(
                        connection, SubmitMessage.model_validate_json(submit)
                    )
        except (ConnectionClosed, TimeoutError):
            pass
        finally:
            with self.lock:
                self.idle.pop(connection, None)
                self.workers.pop(connection, None)
        if self.stopping:  # tells a worker to look for the next manager
            connection.close(CloseCode.GOING_AWAY)

    def _flush(self) -> None:
        with self.lock:
            outbox, self.outbox = self.outbox, []
        for to, message in outbox:
            with suppress(ConnectionClosed):
                to.connection.send(message.model_dump_json())

    # --- scripts ---------------------------------------------------------------

    def _serve_script(
        self, connection: ServerConnection, submit: SubmitMessage
    ) -> None:
        script = _Script(connection)
        with self.lock:
            self.scripts.append(script)
        logger.info("script connected · %s", _peer(connection))
        message: ScriptMessage = submit
        try:
            while True:
                match message:
                    case SubmitMessage():
                        self._submit(script, message)
                    case RerunMessage():
                        self._rerun(script, message)
                    case GaveUpMessage():
                        self._gave_up(script, message)
                    case CancelMessage():
                        self._cancel(script)
                    case _ as unreachable:
                        assert_never(unreachable)
                self._flush()
                message = script_message_adapter.validate_json(connection.recv())
        except ConnectionClosed:
            pass
        finally:
            with self.lock:
                self.scripts.remove(script)
                dropped = self._drop(script)
                running = sum(
                    self.placed.keys().isdisjoint(lease.specs)
                    for lease in self.leases.values()
                )
                self.lock.notify_all()
            logger.info(
                "script left · %s · dropped %d queued · %d still running",
                _peer(connection),
                dropped,
                running,
            )

    def _submit(self, script: _Script, message: SubmitMessage) -> None:
        with self.lock:
            script.pools = message.pools
            for key, definition in message.pools.items():
                if key not in self.last_asked:
                    self._start_pool(key, definition)
            self.last_asked |= message.pools
            queued = self._add(script, message)
            self.lock.notify_all()
        if queued:
            logger.info("queued %d specs from %s", queued, _peer(script.connection))

    def _add(self, script: _Script, message: SubmitMessage) -> int:
        """Hold a plan's lines and queue the specs of its groups that are new here."""
        launch = message.launch
        listed = script.plans.setdefault(launch.plan, _Plan(launch))
        values = set()
        for text in message.lines:
            line = json.loads(text)
            listed.lines[key := plan.key(line)] = text
            if "value" in line:
                values.add(key)
        holds = {key: plan.holds(listed.lines[key]) for key in values}
        new: dict[Path, list[str]] = {}
        for group in message.groups:
            placed = _Placed(listed, **dict(group))
            for spec in group.specs:
                holds[spec] = []
                if spec in self.gave_up:
                    self.gave_up.remove(spec)
                    self.placed[spec], self.asked_by[spec] = placed, [script]
                    self._queue(spec)
                elif spec in self.placed:
                    if script not in self.asked_by[spec]:
                        self.asked_by[spec].append(script)
                        script.placed[spec] = placed
                else:
                    self.placed[spec], self.asked_by[spec] = placed, [script]
                    # Otherwise it still runs for a script that left.
                    if spec not in self.dag.nodes:
                        holds[spec] = plan.holds(listed.lines[spec])
                        new.setdefault(group.class_dir, []).append(spec)
        self.dag.add(holds, values, launch.priority)
        self._lift(holds, launch.priority)
        for class_dir, specs in new.items():
            self._find_stopped(class_dir, specs)
        self._queue_ready()
        return sum(map(len, new.values()))

    def _find_stopped(self, class_dir: Path, specs: list[str]) -> None:
        """Take as stopped the working folders on disk that hold only ``specs``,
        none of which waits for another.

        They were left by workers this manager did not hand them to, or
        does not remember. One whose worker is still alive is that worker's
        by its name.
        """
        runs = [
            name for name in list_names(attempts_dir_in(class_dir)) if "." not in name
        ]
        by_hash = {spec.rpartition(":")[2]: spec for spec in specs}
        for run in runs:
            folder = attempt_parent_in(class_dir, run)
            attempt = attempt_lock.current(folder)
            hashes = [
                spec
                for opened in (read_events(attempt)[:1] if attempt else ())
                for spec in opened.get("specs", ())
            ]
            if hashes and all(
                spec in by_hash and by_hash[spec] not in self.stopped_in
                for spec in hashes
            ):
                batch = [by_hash[spec] for spec in hashes]
                # One that waits for another could never go out with it.
                if not any(
                    spec in batch
                    for one in batch
                    for spec in self.dag.waiting_for([one])
                ):
                    self._stop(batch, folder, held=False)

    def _stop(self, specs: list[str], folder: Path, *, held: bool) -> None:
        """Hold ``specs`` as one stopped batch for each script that answers for some."""
        batches: dict[_Script, _Stopped] = {}
        for spec in specs:
            script = self.asked_by[spec][0]
            if script not in batches:
                batches[script] = _Stopped([], folder, held)
            batches[script].specs.append(spec)
            self.stopped_in[spec] = batches[script]
        self.stopped += batches.values()

    def _queue(self, spec: str) -> None:
        placed = self.placed[spec]
        for pool, batch in placed.pools.items():
            levels = self.unstarted.setdefault(pool, {})
            batches = levels.setdefault(self.dag.nodes[spec].priority, {})
            plans = batches.setdefault(batch.batch, {})
            queue = plans.setdefault((placed.plan, placed.specs[spec]), OrderedDict())
            if not queue:
                heaps = self.leads.setdefault(pool, {})
                heap = heaps.setdefault((placed.throttle, batch.share), [])
                self.tickets += 1
                heappush(heap, (self._rank(spec), self.tickets, queue))
            queue[spec] = None

    def _queue_ready(self) -> None:
        """Queue the specs that have nothing left to wait for.

        A spec of a stopped batch goes out with that batch.
        """
        for spec in self.dag.ready:
            if spec not in self.stopped_in:
                self._queue(spec)
        self.dag.ready.clear()

    def _lift(self, specs: Iterable[str], priority: int) -> None:
        """Give ``specs``, and all they wait for, at least ``priority``."""
        for spec in self.dag.lift(specs, priority):
            if spec in self.placed and self._unqueue(spec):
                self._queue(spec)

    def _unqueue(self, spec: str) -> bool:
        """Take ``spec`` out of the queue; return whether it was there."""
        placed = self.placed[spec]
        queued = False
        key = placed.plan, placed.specs[spec]
        for pool, batch in placed.pools.items():
            for batches in self.unstarted.get(pool, {}).values():
                plans = batches.get(batch.batch, {})
                queue = plans.get(key, {})
                if spec in queue:
                    queued = True
                    del queue[spec]
                    if not queue:
                        del plans[key]
                    if not plans:
                        del batches[batch.batch]
        return queued

    def _unstop(self, spec: str) -> None:
        if (stopped := self.stopped_in.pop(spec, None)) is not None:
            stopped.specs.remove(spec)
            if not stopped.specs:
                self.stopped.remove(stopped)

    def _forget(self, spec: str) -> None:
        self._unqueue(spec)
        self._unstop(spec)
        self.gave_up.discard(spec)
        del self.placed[spec], self.asked_by[spec]

    def _unask(self, script: _Script, specs: list[str]) -> list[str]:
        """``script`` no longer wants ``specs``; return the ones that nobody does.

        The next script that asked answers for the others it answered for.
        """
        unwanted = []
        handed_over: dict[_Stopped, None] = {}
        for spec in specs:
            asked = self.asked_by[spec]
            answered = asked[0] is script
            asked.remove(script)
            if not asked:
                self._forget(spec)
                unwanted.append(spec)
            elif answered:
                queued = self._unqueue(spec)
                self.placed[spec] = asked[0].placed[spec]
                if queued:
                    self._queue(spec)
                elif spec in self.stopped_in:
                    handed_over[self.stopped_in[spec]] = None
        for stopped in handed_over:
            self.stopped.remove(stopped)
            self._stop(stopped.specs, stopped.folder, held=False)
        return unwanted

    def _start_pool(self, key: str, definition: Pool) -> None:
        logger.info("starting pool %s", key)
        match definition:
            case SlurmPool():
                if self.manager_dir is None:
                    raise RuntimeError("slurm pools need a shared furu manager")
                if self.slurm is None:
                    self.slurm = SlurmWorkers(self, self.manager_dir / "workers")
                self.slurm.add(key, definition)
            case LocalPool():
                # Threads that stay until the manager closes.
                for index in range(definition.max_workers):
                    thread = threading.Thread(
                        target=self._run_local_worker,
                        args=(key, f"w{index}"),
                        name=f"furu-local-worker-{index}",
                        daemon=True,
                    )
                    self.local_workers.append(thread)
                    thread.start()
            case _ as unreachable:
                assert_never(unreachable)

    def _run_local_worker(self, pool: str, worker: str) -> None:
        try:
            worker_loop(f"{self.url}/workers/{pool}/{worker}")
        except Exception as exc:  # noqa: BLE001 -- fault barrier: fail the runs instead
            get_logger(worker).exception("local worker thread crashed")
            self.notify(
                pool,
                ErrorMessage(
                    reason="local worker thread crashed: "
                    + traceback.format_exception_only(type(exc), exc)[-1].strip()
                ),
            )

    def _rerun(self, script: _Script, message: RerunMessage) -> None:
        with self.lock:
            theirs = [spec for spec in message.specs if self._answers(script, spec)]
            try:
                for spec in theirs:
                    self.dag.block(spec, message.after)
                    self._lift(message.after, self.dag.nodes[spec].priority)
            except RuntimeError as exc:  # a dependency cycle
                self.outbox.append((script, ErrorMessage(reason=str(exc))))
            for spec in theirs:
                self.stopped_in[spec].held = False
            self._queue_ready()
            self.lock.notify_all()

    def _gave_up(self, script: _Script, message: GaveUpMessage) -> None:
        with self.lock:
            theirs = [spec for spec in message.specs if self._answers(script, spec)]
            told: dict[_Script, list[str]] = {}
            for spec in theirs:
                self._unstop(spec)
                self.gave_up.add(spec)
                for asked in self.asked_by[spec]:
                    told.setdefault(asked, []).append(spec)
            waiting = self.dag.waiting_for(theirs)
            for asked, specs in told.items():
                blocked = [
                    spec for spec in waiting if asked in self.asked_by.get(spec, ())
                ]
                reply = message.model_copy(update={"specs": specs, "blocked": blocked})
                self.outbox.append((asked, reply))
                # It counts them as ended, so they no longer run for it.
                for spec in self._unask(asked, blocked):
                    self.dag.complete(spec)
            self._queue_ready()
            self.lock.notify_all()

    def _answers(self, script: _Script, spec: str) -> bool:
        """Whether ``spec`` waits for ``script`` to say what happens to it."""
        stopped = self.stopped_in.get(spec)
        return stopped is not None and stopped.held and self.asked_by[spec][0] is script

    def _cancel(self, script: _Script) -> None:
        with self.lock:
            running = [
                lease
                for lease in self.leases.values()
                if any(script in self.asked_by.get(spec, ()) for spec in lease.specs)
            ]
            dropped = self._drop(script)
            unwanted = [
                lease for lease in running if self.placed.keys().isdisjoint(lease.specs)
            ]
            for lease in unwanted:
                self._tell_to_stop(lease)
            self.lock.notify_all()
        logger.info(
            "cancelled %d queued and %d running jobs from %s",
            dropped,
            len(unwanted),
            _peer(script.connection),
        )

    def _drop(self, script: _Script) -> int:
        """Forget the specs only ``script`` asked for; return how many were not running.

        A running one finishes on its worker. What waited for a forgotten
        spec no longer does: whoever still wants that asks for the spec again
        when its create() finds it missing.
        """
        running = {spec for lease in self.leases.values() for spec in lease.specs}
        theirs = [spec for spec, asked in self.asked_by.items() if script in asked]
        dropped = [spec for spec in self._unask(script, theirs) if spec not in running]
        for spec in dropped:
            self.dag.complete(spec)
        self._queue_ready()
        return len(dropped)

    def notify(self, pool: str, message: WarningMessage | ErrorMessage) -> None:
        """Tell every script that uses ``pool``, e.g. that its workers fail."""
        (logger.warning if isinstance(message, WarningMessage) else logger.error)(
            "%s · %s", pool, message.reason
        )
        with self.lock:
            self.outbox += [(s, message) for s in self.scripts if pool in s.pools]
        self._flush()

    # --- workers ---------------------------------------------------------------

    def _serve_worker(
        self, connection: ServerConnection, *, pool: str, worker: str
    ) -> None:
        with self.lock:
            self.lock.wait_for(
                lambda: self.stopping or pool in self.last_asked, timeout=_POOL_WAIT_S
            )
            definition = self.last_asked.get(pool)
        if definition is None:
            logger.warning("worker %s belongs to no pool here; closing", worker)
            return
        # A Slurm worker is named after its job, and so is its output file.
        log = None
        if self.slurm is not None and isinstance(definition, SlurmPool):
            log = self.slurm.log(worker)
            self.slurm.connected(pool, worker)
        logger.debug("worker connected · %s", worker)
        while (lease := self._lease(connection, pool=pool, worker=worker)) is not None:
            job = lease.job
            logger.info(
                "leased %s to %s", job.label, worker, extra={"path": job.folder}
            )
            result: JobResult
            try:
                connection.send(job.model_dump_json())
                result = job_result_adapter.validate_json(connection.recv())
            except ConnectionClosed:  # the next _lease sees it and returns None
                if self.stopping:  # the worker finishes its job alone; it hasn't failed
                    return
                logger.warning("lost %s mid-job", worker, extra={"path": log})
                result = JobFailedResult(error=f"worker {worker} disconnected")
            with self.lock:
                del self.leases[connection]
                if isinstance(result, JobCompletedResult) and self.slurm is not None:
                    self.slurm.job_completed(pool)
                self._finish(lease, result)
                self.lock.notify_all()
            self._flush()
            if job.share is not None:
                return  # its worker asks on another connection

    def _finish(self, lease: _Lease, result: JobResult) -> None:
        """Apply how a job ended, and tell the scripts that asked for its specs.

        Specs that did not complete are a stopped batch for each script that
        answers for some, held until it says whether they run again. Those of a
        job that was told to stop do, and that is no failed attempt.
        """
        if (throttle := lease.throttle) is not None:
            until = lease.started + throttle.min_seconds
            self.cooling += [(throttle.name, until)] * len(lease.specs)
        theirs = []
        for spec in lease.specs:
            if spec in self.placed:
                theirs.append(spec)
            elif spec in self.dag.nodes:  # every script that asked for it left
                self.dag.complete(spec)
        told: dict[_Script, list[str]] = {}
        if isinstance(result, JobCompletedResult):
            for spec in theirs:
                for asked in self.asked_by[spec]:
                    told.setdefault(asked, []).append(spec)
                self._forget(spec)
                self.dag.complete(spec)
        elif theirs:
            gave_way = lease.gives_way and isinstance(result, JobFailedResult)
            for spec in theirs:
                self._unstop(spec)  # found on disk when its script came back
                if not gave_way:
                    told.setdefault(self.asked_by[spec][0], []).append(spec)
            self._stop(theirs, lease.job.folder, held=not gave_way)
        self._queue_ready()
        seconds = time.monotonic() - lease.started
        for script, specs in told.items():
            message = ResultMessage(object_ids=specs, result=result, seconds=seconds)
            self.outbox.append((script, message))

    def _lease(
        self, connection: ServerConnection, *, pool: str, worker: str
    ) -> _Lease | None:
        while True:
            if self.stopping or connection.state is not State.OPEN:
                return None
            # Looked at first: a job is filled from the stopped batches
            # whose working folders are free.
            if self._check_stopped(pool):
                self._flush()  # a check can leave a warning
            with self.lock:
                if self.stopping or connection.state is not State.OPEN:
                    return None
                self.workers[connection] = pool, worker
                busy = self._busy(pool)
                if worker not in busy:
                    self.idle.setdefault(connection, (pool, time.monotonic()))
                lease = self._hand_out(connection, pool, worker, busy)
                if lease is not None:
                    self.idle.pop(connection, None)
                elif (left := self._idle_left(connection, pool, len(busy))) <= 0:
                    return None  # closes the connection, so the worker exits
                else:
                    self._wait(left)
            self._flush()  # forming a batch can leave a warning
            if lease is not None:
                return lease

    def _wait(self, timeout: float = math.inf) -> None:
        """Wait, with the lock, until something changed or may have."""
        # Nobody notifies when a throttle's min_seconds are over.
        now = time.monotonic()
        opens = [until - now for _, until in self.cooling]
        self.cooling = [(name, until) for name, until in self.cooling if until > now]
        self.lock.wait(timeout=min(_IDLE_CHECK_INTERVAL_S, timeout, *opens))

    def _keep_making_room(self) -> None:
        while True:
            for pool in list(self.last_asked):
                self._check_stopped(pool)
            with self.lock:
                if self.stopping:
                    return
                self._make_room()
                if not self.outbox:
                    self._wait()
            self._flush()

    def _make_room(self) -> None:
        """Stop the jobs whose room the most urgent waiting one needs, if it fits nowhere.

        That one is what its pool hands out next, and no more is stopped than it
        needs, on one worker. One at a time: only once it has the room is it known
        what the next one needs.
        """
        if any(lease.gives_way for lease in self.leases.values()):
            return
        nexts = {
            pool: start
            for pool in self.last_asked
            for start in islice(self._starts(pool), 1)
        }
        ranks: dict[_Lease, _Rank] = {}
        for lease in self.leases.values():
            # Only a job that one script answers for runs again as it was.
            owners = {self.asked_by.get(spec, [None])[0] for spec in lease.specs}
            stays = not lease.preemptible or None in owners or len(owners) > 1
            ranks[lease] = (-math.inf, 0) if stays else self._batch_rank(lease)
        # Each worker's jobs, the least urgent last, and of those the newest.
        jobs: dict[tuple[str, str], list[_Lease]]
        jobs = {worker: [] for worker in self.workers.values()}
        for lease in sorted(ranks, key=lambda one: (ranks[one], one.started)):
            jobs.setdefault((lease.pool, lease.worker), []).append(lease)
        busy = {pool: self._busy(pool) for pool in nexts}

        for (urgent, _), first, *_ in sorted(nexts.values()):
            ways: list[list[_Lease]] = []
            for (pool, worker), its in jobs.items():
                if pool not in nexts or nexts[pool][1] != first:
                    continue
                if self._too_many(pool, worker, busy[pool]):
                    continue
                room = whole = self.last_asked[pool].worker
                share = self.placed[first].pools[pool].share or whole
                stop = []
                for lease in its:
                    left = room - (lease.job.share or whole)
                    # Only the launch's priority stops a job, never the spec's own.
                    if ranks[lease][0] > urgent and not left.fits(share):
                        stop.append(lease)
                    else:
                        room = left
                if room.fits(share):
                    if not stop:
                        return  # about to start there
                    ways.append(stop)
            if ways:
                # The least urgent jobs, then the fewest, then the newest.
                for lease in max(
                    ways, key=lambda s: (ranks[s[0]], -len(s), s[0].started)
                ):
                    self._tell_to_stop(lease)
                    reason = f"{lease.job.label} is stopped for a more urgent job"
                    logger.info("%s, %s", reason, first)
                    script = self.asked_by[lease.specs[0]][0]
                    self.outbox.append((script, WarningMessage(reason=reason)))
                return

    def _tell_to_stop(self, lease: _Lease) -> None:
        lease.gives_way = True
        self.outbox.append((lease, CancelMessage(job=lease.job.id)))

    def _check_stopped(self, pool: str) -> bool:
        """Check whether due stopped batches' working folders are free.

        Asked without the lock: asking about a Slurm job's folder runs Slurm
        commands. The script that answers for a batch whose folder is
        another's is told why, once for each reason.
        """
        with self.lock:
            now = time.monotonic()
            due = []
            for stopped in self._startable(pool):
                if now >= stopped.look_at:
                    stopped.look_at = now + _HELD_CHECK_INTERVAL_S
                    due.append(stopped)
        if not due:
            return False
        whys: list[str | None] = []
        for stopped in due:
            try:
                attempt_lock.free(stopped.folder)
            except (
                attempt_lock.HeldError,
                OSError,
                ValueError,
                subprocess.SubprocessError,
            ) as exc:
                whys.append(str(exc))
            else:
                whys.append(None)
        next_look = time.monotonic() + _HELD_CHECK_INTERVAL_S
        with self.lock:
            for stopped, why in zip(due, whys):
                stopped.look_at = next_look
                # Not if its specs finished or were given up on meanwhile.
                if why is not None and why != stopped.why and stopped in self.stopped:
                    label = _group_label(stopped.specs[0], len(stopped.specs))
                    reason = f"{label} waits: {why}"
                    logger.warning("%s", reason)
                    script = self.asked_by[stopped.specs[0]][0]
                    self.outbox.append((script, WarningMessage(reason=reason)))
                stopped.why = why
            self.lock.notify_all()
        return True

    def _busy(self, pool: str) -> dict[str, Worker]:
        """What is left of each worker of ``pool`` that has a job."""
        left: dict[str, Worker] = {}
        for lease in self.leases.values():
            if lease.pool == pool:
                whole = self.last_asked[pool].worker
                room = left.get(lease.worker, whole)
                left[lease.worker] = room - (lease.job.share or whole)
        return left

    def _too_many(self, pool: str, worker: str, busy: dict[str, Worker]) -> bool:
        """Whether no script asks ``pool`` for as many workers as ``worker`` makes.

        Those of an earlier manager can come on top of those this one started.
        """
        rank = [*busy, worker].index(worker)
        asked = self.asked(pool)
        return bool(asked) and all(
            isinstance(a, SlurmPool) and rank >= a.max_workers for a in asked
        )

    def _hand_out(
        self,
        connection: ServerConnection,
        pool: str,
        worker: str,
        busy: dict[str, Worker],
    ) -> _Lease | None:
        """Give ``worker``, one of ``pool``, its next job, if there is one for it.

        The highest priority goes first. Of equals, larger shares go first, then
        unstarted specs in the order they became ready, then stopped batches. One
        that does not fit beside the worker's other jobs is passed over, but the
        ``busy`` worker with the most room keeps the first one's share of it free.
        A worker whose jobs are told to stop gets none until they have ended.
        """
        if any(
            lease.gives_way and (lease.pool, lease.worker) == (pool, worker)
            for lease in self.leases.values()
        ):
            return None
        if self._too_many(pool, worker, busy):
            return None
        room = busy.get(worker, self.last_asked[pool].worker)
        keep = worker == max(
            busy, key=lambda w: (busy[w].gpus, busy[w].cpus), default=None
        )
        for _, lead, cap, _ in self._starts(pool, room=room, keep=keep):
            placed = self.placed[lead]
            job = self._fill(pool, lead, cap)
            lease = self.leases[connection] = _Lease(
                connection,
                job.specs,
                job,
                pool,
                worker,
                placed.throttle,
                placed.preemptible,
                time.monotonic(),
            )
            return lease
        return None

    def _idle_left(self, connection: ServerConnection, pool: str, busy: int) -> float:
        """How many seconds an idle worker of ``pool`` still waits for a job.

        Busy workers rank first, then idle ones, the longest idle last. The nth
        waits the longest that a script with that many workers asks: of 20 idle
        workers, where one script has 10 wait 100 s and another has 20 wait
        50 s, 10 leave after 50 s. With no script connected, the last to ask
        counts. A local pool's threads always stay, and so does a worker that
        has a job.
        """
        if connection not in self.idle:
            return math.inf
        idle = [worker for worker, (its, _) in self.idle.items() if its == pool]
        rank = busy + len(idle) - idle.index(connection)
        waits = [
            a.idle_timeout_seconds if isinstance(a, SlurmPool) else math.inf
            for a in self.asked(pool) or [self.last_asked[pool]]
            if a.max_workers >= rank
        ]
        return max(waits, default=0.0) + self.idle[connection][1] - time.monotonic()

    def _job(self, specs: list[str], pool: str) -> Job:
        """The job that runs ``specs``: their lines and the lines their fields reach."""
        placed = self.placed[specs[0]]
        lines = placed.plan.lines
        reached = dict.fromkeys(specs)
        pending = list(specs)
        while pending:
            for key in plan.holds(lines[pending.pop()], returned=False):
                # What a serializer wrote can look like a pointer and have no line.
                if key not in reached and key in lines:
                    reached[key] = None
                    pending.append(key)
        if "moved" in lines:
            reached["moved"] = None
        return Job(
            specs=specs,
            lines=[lines[key] for key in reached],
            class_dir=placed.class_dir,
            process=placed.process,
            share=placed.pools[pool].share,
            **dict(placed.plan.launch),
        )

    def _starts(
        self,
        pool: str,
        *,
        soon: bool = False,
        room: Worker | None = None,
        keep: bool = False,
    ) -> Iterator[tuple[_Rank, str, int, int]]:
        """What ``pool`` can start, in order: its rank, a first spec, the job's cap,
        how many specs.

        A stopped batch waits until its throttle has room for all of it, as one
        that is cut starts over, unless its throttle never has that much. What is
        less urgent than one that may be about to start waits for it. With
        ``soon``, also what a worker started now could be in time for: slots
        about to open, and stopped batches whose working folder is not free yet.
        With ``room``, only what fits in it, and with ``keep`` only what also
        leaves the first that does not its share.
        """
        whole = self.last_asked[pool].worker
        now = time.monotonic()
        ahead = _SLOT_WAIT_S if soon else 0.0
        running = Counter(name for name, until in self.cooling if until > now + ahead)
        for lease in self.leases.values():
            if lease.throttle is not None:
                running[lease.throttle.name] += len(lease.specs)
        heaps = self.leads.get(pool, {})
        if soon:
            # All may be needed, not only the first. Sorted, each is still a heap.
            for key, heap in list(heaps.items()):
                heap[:] = sorted(entry for entry in heap if entry[-1])
                if not heap:
                    del heaps[key]

        def queues(
            throttle: Throttle | None, share: Worker | None, heap: list[_Entry]
        ) -> Iterator[tuple[_Rank, tuple[int, int, int], int, OrderedDict[str, None]]]:
            while heap and not heap[0][-1]:
                heappop(heap)
            size = _size(share or whole)
            for rank, ticket, specs in heap:
                if throttle and running[throttle.name] >= throttle.max_running:
                    return
                yield rank, size, ticket, specs
                if room is not None and not room.fits(share or whole):
                    return

        startable = self._startable(pool, held=not soon)
        # Its script has yet to say that it runs again, or its folder to be looked
        # at. What is less urgent would only be stopped again.
        undecided = (batch for batch in startable if not soon and batch.why == "")
        coming = next((self._batch_rank(batch)[0] for batch in undecided), math.inf)
        # Of equals, larger shares go first, then unstarted before stopped.
        stopped = (
            (
                self._batch_rank(batch),
                _size(self._share(pool, batch.specs[0])),
                ticket,
                batch.specs,
            )
            for ticket, batch in enumerate(startable, self.tickets + 1)
            if soon or (batch.why is None and not batch.held)
        )
        unstarted = (queues(*key, heap) for key, heap in heaps.items())
        for rank, _, _, specs in merge(*unstarted, stopped):
            if rank[0] > coming:
                return
            first, count = next(iter(specs)), len(specs)
            least = count if first in self.stopped_in else 1
            placed = self.placed[first]
            cap, share = placed.pools[pool].cap, placed.pools[pool].share or whole
            if (throttle := placed.throttle) is not None:
                free = throttle.max_running - running[throttle.name]
                if free < min(least, throttle.max_running):
                    continue
                cap, count = min(cap, free), min(count, free)
                running[throttle.name] += count
            if room is None or room.fits(share):
                yield rank, first, cap, count
            elif keep:
                room, keep = room - share, False

    def _rank(self, spec: str) -> _Rank:
        return -self.dag.nodes[spec].priority, -self.placed[spec].specs[spec]

    def _batch_rank(self, batch: _Stopped | _Lease) -> _Rank:
        """That of its most urgent spec."""
        return min(map(self._rank, batch.specs))

    def _share(self, pool: str, spec: str) -> Worker:
        return self.placed[spec].pools[pool].share or self.last_asked[pool].worker

    def _startable(self, pool: str, *, held: bool = False) -> list[_Stopped]:
        """The stopped batches that only wait for a worker of ``pool``, or, with
        ``held``, for their script too.

        The highest priority first, then larger shares, then the oldest. One whose
        ``why`` is not None can not go out yet: its working folder was not looked
        at, or was not free to take.
        """
        startable = [
            stopped
            for stopped in self.stopped
            if (held or not stopped.held)
            and pool in self.placed[stopped.specs[0]].pools
            and not any(map(self.dag.waits, stopped.specs))
        ]
        return sorted(
            startable,
            key=lambda batch: (
                self._batch_rank(batch),
                _size(self._share(pool, batch.specs[0])),
            ),
        )

    def _fill(self, pool: str, lead: str, cap: int) -> Job:
        """Take up to ``cap`` specs that run as ``lead`` does, for a worker of ``pool``.

        A stopped batch goes out alone and in its order, so that it goes on in its
        working folder. If that is not possible, the rest of it are unstarted specs
        again, and its script is told where the folder is.
        """
        placed = self.placed[lead]
        listed, batch = placed.plan, placed.pools[pool]
        if (stopped := self.stopped_in.get(lead)) is not None:
            specs = [
                spec
                for spec in stopped.specs
                if self.placed[spec].plan is listed
                and self.placed[spec].pools.get(pool) == batch
            ]
            if len(specs) > cap:
                specs = sorted(specs, key=self._rank)[:cap]
            self.stopped.remove(stopped)
            taken = set(specs)
            for spec in stopped.specs:
                del self.stopped_in[spec]
                if spec not in taken:
                    self._queue(spec)
        else:
            key = listed, placed.specs[lead]
            # Lower launch priorities of its batch fill what room is left.
            levels = sorted(self.unstarted.get(pool, {}).items(), reverse=True)
            queues = (b.get(batch.batch, {}).get(key, ()) for _, b in levels)
            specs = list(islice(chain.from_iterable(queues), cap))
            for spec in specs:
                self._unqueue(spec)

        script = self.asked_by[specs[0]][0]
        job = self._job(specs, pool)
        if stopped is not None and stopped.folder != job.folder:
            reason = (
                f"{job.label} starts in a new working folder: it is only part of a batch "
                "that stopped, so what the batch had done is dropped. Its working "
                f"folder stays in attempts/: {stopped.folder}"
            )
            logger.warning("%s", reason)
            self.outbox.append((script, WarningMessage(reason=reason)))
        if stopped is None and len(specs) < cap:
            levels = self.unstarted.get(pool, {}).values()
            for other, _ in chain.from_iterable(b.get(batch.batch, {}) for b in levels):
                plans = frozenset({listed.launch.plan, other.launch.plan})
                if other is not listed and (placed.class_dir, plans) not in self.warned:
                    self.warned.add((placed.class_dir, plans))
                    reason = (
                        f"{job.label} is a smaller batch than its worker can take "
                        f"({cap}), while unstarted specs with the same batch "
                        "key wait: a batch holds specs from one plan, and those "
                        f"are listed in {other.launch.plan}, not "
                        f"{listed.launch.plan}"
                    )
                    logger.warning("%s", reason)
                    self.outbox.append((script, WarningMessage(reason=reason)))
        return job

    def asked(self, pool: str) -> list[Pool]:
        """What each connected script asks of ``pool``'s workers, newest last."""
        with self.lock:
            return [s.pools[pool] for s in self.scripts if pool in s.pools]

    def demand(self, pool: str) -> int:
        """Workers ``pool`` should have: busy ones, and those that the jobs it
        could start need on top, each put on the first worker it fits on."""
        with self.lock:
            max_workers = max((a.max_workers for a in self.asked(pool)), default=0)
            whole = self.last_asked[pool].worker
            rooms = list(self._busy(pool).values())
            for _, first, cap, count in self._starts(pool, soon=True):
                share = self.placed[first].pools[pool].share or whole
                jobs, index = -(-count // cap), 0
                while jobs:
                    if index == len(rooms):
                        if index >= max_workers:
                            return max_workers
                        rooms.append(whole)
                    if rooms[index].fits(share):
                        rooms[index] -= share
                        jobs -= 1
                    else:
                        index += 1
            return min(len(rooms), max_workers)


def _size(worker: Worker) -> tuple[int, int, int]:
    """Negated share size: larger shares go first among equal priorities."""
    return -worker.gpus, -worker.cpus, -worker.memory_gib


def _peer(connection: ServerConnection) -> str:
    with suppress(OSError, TypeError):
        host, port, *_ = connection.remote_address
        return f"{host}:{port}"
    return "?"
