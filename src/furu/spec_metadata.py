import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from furu.config import CodeVersion, get_config

type Reuse = Literal["never", "same_environment", "same_environment_same_spec"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Throttle:
    """At most ``max_running`` specs run at once, of all that name it.

    A spec counts as running for at least ``min_seconds``, however soon it ends,
    which also limits starts: 5 running for 15 s or more is at most 20 a minute.
    A batch takes no more specs than there is room for. Only specs on workers
    count, those of every script that shares the manager. If specs give one name
    different numbers, each starts by its own.
    """

    name: str
    max_running: int
    min_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.max_running < 1:
            raise ValueError(f"max_running must be positive, got {self.max_running}")
        if not 0 <= self.min_seconds < math.inf:
            raise ValueError(f"min_seconds must be finite, got {self.min_seconds}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Metadata:
    """Where a spec stores results and how the worker runs its create().

    For storage inside your repo, use furu.submitting_repo_root(), not
    __file__: workers run code from a snapshot.

    Workers run create() in a child Python process. A None value in
    environment removes the variable from the child, as opposed to setting it
    to the empty string. Variables named in required_environment_variables (e.g.
    HF_TOKEN) must be set in the child environment; the job fails before
    spawning otherwise. reuse controls when a warm child is kept between jobs.
    code_version "traced" ties the result to the repo code its create() ran;
    the default comes from [tool.furu] code_version (or FURU_CODE_VERSION).

    Of the jobs that wait for a worker, those of the launch with the highest
    priority go first, and of those the ones with the highest priority here.
    What a spec waits for does not get its priority.

    A running job of a launch with a lower priority can be killed to make room
    for a more urgent one, and runs again later in the same working folder.
    preemptible=False keeps a job until it ends, e.g. one without checkpoints.
    """

    storage: Path = field(
        default_factory=lambda: get_config().directories.anchored().objects
    )
    environment: Mapping[str, str | None] = field(default_factory=dict)
    required_environment_variables: tuple[str, ...] = ()
    reuse: Reuse = "same_environment"
    throttle: Throttle | None = None
    code_version: CodeVersion = field(default_factory=lambda: get_config().code_version)
    priority: int = 0
    preemptible: bool = True

    def __post_init__(self) -> None:
        if type(self.priority) is not int:
            raise TypeError(f"priority must be an int, got {self.priority!r}")
