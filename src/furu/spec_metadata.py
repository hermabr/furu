import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Literal

from furu.config import CodeVersion, get_config

type Reuse = Literal["never", "same_environment", "same_environment_same_spec"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Throttle:
    """A limit shared by every spec that names it, in manager memory only.

    ``limit`` is ``("max_running", n)`` or ``("max_starts_per_seconds", n, s)``.
    ``counts`` says whether a create() call counts as one job or its spec count.
    """

    name: str
    limit: (
        tuple[Literal["max_running"], int]
        | tuple[Literal["max_starts_per_seconds"], int, float]
    )
    counts: Literal["jobs", "specs"] = "jobs"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError(f"a throttle needs a name, got {self.name!r}")
        match self.limit:
            case ("max_running", n) if type(n) is int and n >= 1:
                pass
            case ("max_starts_per_seconds", n, s) if (
                type(n) is int
                and n >= 1
                and type(s) in (int, float)
                and 0 < s < math.inf
            ):
                object.__setattr__(
                    self, "limit", ("max_starts_per_seconds", n, float(s))
                )
            case _:
                raise ValueError(f"invalid throttle limit: {self.limit!r}")
        if self.counts not in ("jobs", "specs"):
            raise ValueError(f"counts must be 'jobs' or 'specs', got {self.counts!r}")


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
    throttles are the limits its jobs start under, in any order.
    """

    storage: Path = field(
        default_factory=lambda: get_config().directories.anchored().objects
    )
    environment: Mapping[str, str | None] = field(default_factory=dict)
    required_environment_variables: tuple[str, ...] = ()
    reuse: Reuse = "same_environment"
    code_version: CodeVersion = field(default_factory=lambda: get_config().code_version)
    throttles: tuple[Throttle, ...] = ()

    def __post_init__(self) -> None:
        throttles = tuple(
            sorted(
                dict.fromkeys(self.throttles),
                key=lambda rule: (rule.name, rule.counts, rule.limit),
            )
        )
        for one, other in pairwise(throttles):
            if one.name == other.name and one.counts != other.counts:
                raise ValueError(f"throttle {one.name!r} counts both jobs and specs")
        object.__setattr__(self, "throttles", throttles)
