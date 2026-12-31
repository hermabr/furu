"""Every message between scripts, the manager and workers.

A connection's path says who is calling: a worker connects to
``/workers/<pool>/<worker>`` and waits for jobs, a script connects to any
other path and sends ``submit``.
"""

from __future__ import annotations

from pathlib import Path
from secrets import token_hex
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from furu.config import _Config
from furu.logging import _group_label
from furu.resources import Worker
from furu.snapshot import CodeLocation
from furu.spec_metadata import Metadata, Reuse, Throttle
from furu.storage._layout import attempt_parent_in, run_name


class _Message(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ProcessSettings(_Message):
    environment: dict[str, str | None]
    required_environment_variables: tuple[str, ...]
    reuse: Reuse

    @classmethod
    def from_metadata(cls, metadata: Metadata) -> ProcessSettings:
        return cls(
            environment=dict(metadata.environment),
            required_environment_variables=metadata.required_environment_variables,
            reuse=metadata.reuse,
        )


class Launch(_Message):
    """What every job of a launch has in common, so it is sent once."""

    # The plan file that lists the specs: the launch's, or the one of the
    # process whose create() asked for them.
    plan: Path
    execution_log: Path
    # The submitting repo's settings (absolute data directories) and code, so
    # a worker serving many repos stores each result in the repo it came from.
    config: _Config
    code: CodeLocation
    # The stored names of the classes the launch asked about. A spec of
    # another class that a create() builds is checked where it is built.
    asked: frozenset[str] = frozenset()
    # Of the jobs that wait for a worker, the highest goes first.
    priority: int = 0


class Job(Launch):
    kind: Literal["job"] = "job"
    # New each time a job is handed out, so that a cancel stops only that one.
    id: str = Field(default_factory=lambda: token_hex(8))
    # One create() call: the ids of the specs of one batch in row order, or of
    # one spec.
    specs: list[str]
    # Their plan lines and the lines their fields reach, so the worker builds
    # them without reading a plan file or hashing anything.
    lines: list[str]
    # Their class folder, which the worker cannot compute without importing
    # the spec class.
    class_dir: Path
    process: ProcessSettings
    # The part of its worker it runs on, in a Slurm step, while others run on
    # the rest. None if it has the worker to itself.
    share: Worker | None = None

    @property
    def label(self) -> str:
        return _group_label(self.specs[0], len(self.specs))

    @property
    def folder(self) -> Path:
        """Where its create() works: the folder that holds its run's working folder.

        The working folder, with the log in it, is renamed each time a worker
        takes or gives up the run, so this is the name that stays.
        """
        run = run_name([spec.rpartition(":")[2] for spec in self.specs])
        return attempt_parent_in(self.class_dir, run)


class CancelMessage(_Message):
    kind: Literal["cancel"] = "cancel"
    # The id of the job a worker is to stop. None from a script: all it asked for.
    job: str | None = None


class JobCompletedResult(_Message):
    status: Literal["completed"] = "completed"


class JobFailedResult(_Message):
    status: Literal["failed"] = "failed"
    error: str
    # A traced file changed after the child imported it: retry in a fresh child.
    stale_code: bool = False


class JobBlockedResult(_Message):
    status: Literal["blocked"] = "blocked"
    # The ids of the specs its create() asked for that are not stored, the
    # lines that describe them, and the plan file the lines were saved in.
    dependencies: list[str]
    lines: list[str]
    plan: Path


type JobResult = Annotated[
    JobCompletedResult | JobFailedResult | JobBlockedResult,
    Field(discriminator="status"),
]

job_result_adapter: TypeAdapter[JobResult] = TypeAdapter(JobResult)


# --- worker <-> manager --------------------------------------------------------

type ServerMessage = Annotated[Job | CancelMessage, Field(discriminator="kind")]

server_message_adapter: TypeAdapter[ServerMessage] = TypeAdapter(ServerMessage)


# --- script <-> manager --------------------------------------------------------


class SlurmPool(_Message):
    """How the manager starts a worker; identical recipes share one pool."""

    kind: Literal["slurm"] = "slurm"
    max_workers: int
    worker: Worker
    sbatch_args: list[str]
    pre_worker_commands: list[str]
    use_job_arrays: bool
    idle_timeout_seconds: float


class LocalPool(_Message):
    """Threads in the script's own process, against its in-process manager."""

    kind: Literal["local"] = "local"
    max_workers: int
    worker: Worker


type Pool = Annotated[SlurmPool | LocalPool, Field(discriminator="kind")]


class Batch(_Message):
    # Specs of one plan with the same name may share a create() call.
    batch: str
    cap: int
    # As in Job.
    share: Worker | None = None


class Group(_Message):
    """Specs that run the same way, which is said once for all of them."""

    # Each with the priority in its Metadata.
    specs: dict[str, int]
    class_dir: Path
    process: ProcessSettings
    # The pools that can run them, and the batch each joins there. A spec
    # that runs alone is a batch of one.
    pools: dict[str, Batch]
    throttle: Throttle | None
    preemptible: bool


class SubmitMessage(_Message):
    """A plan's lines, each once, and how the specs that run are to be run.

    The manager queues the specs in ``groups``. Every other spec that has a
    line, or none, is finished.
    """

    kind: Literal["submit"] = "submit"
    pools: dict[str, Pool]
    launch: Launch
    lines: list[str]
    groups: list[Group]


class RerunMessage(_Message):
    """Hand out again the specs of an attempt that ended without a result.

    They go out once ``after`` are finished: the specs their create() asked
    for and did not find.
    """

    kind: Literal["rerun"] = "rerun"
    specs: list[str]
    after: list[str] = []


class GaveUpMessage(_Message):
    """A script will not run ``specs`` again.

    The manager passes it on to every script that asked for them, with the
    specs of that script that wait for them in ``blocked``: those no longer
    run for it either.
    """

    kind: Literal["gave_up"] = "gave_up"
    specs: list[str]
    error: str
    # The folder that holds the working folder of their last attempt, with
    # its log, and how many attempts each had.
    folder: Path
    attempts: dict[str, int]
    blocked: list[str] = []


type ScriptMessage = Annotated[
    SubmitMessage | RerunMessage | GaveUpMessage | CancelMessage,
    Field(discriminator="kind"),
]

script_message_adapter: TypeAdapter[ScriptMessage] = TypeAdapter(ScriptMessage)


class ResultMessage(_Message):
    """How one create() call ended, and how long it ran.

    One that did not complete goes to the script that answers for the specs,
    which says whether they run again.
    """

    kind: Literal["result"] = "result"
    object_ids: list[str]
    result: JobResult
    seconds: float


class WarningMessage(_Message):
    kind: Literal["warning"] = "warning"
    reason: str


class ErrorMessage(_Message):
    kind: Literal["error"] = "error"
    reason: str


type ManagerMessage = Annotated[
    ResultMessage | GaveUpMessage | WarningMessage | ErrorMessage,
    Field(discriminator="kind"),
]

manager_message_adapter: TypeAdapter[ManagerMessage] = TypeAdapter(ManagerMessage)
