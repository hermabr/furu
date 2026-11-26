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
    """A limit shared by every spec that names it, of any class and script.

    ``limit`` is either ``("max_running", n)`` to cap what runs at once, or
    ``("max_starts_per_seconds", n, seconds)`` to cap what starts within any
    window of ``seconds``. ``counts`` says what a create() call counts as: one
    job, or each of its specs. Rules with one name share one count, so a
    concurrency cap, a per-minute limit and a per-hour limit on the same API
    are separate rules.

    Enforced by the manager in memory only (ignored by in-process ``create()``,
    and reset if the manager restarts). A name's rate window sees starts only
    after a rate rule for that name is submitted, and there is no fairness
    guarantee between jobs sharing a name.
    """

    name: str
    limit: (
        tuple[Literal["max_running"], int]
        | tuple[Literal["max_starts_per_seconds"], int, float]
    )
    counts: Literal["jobs", "specs"] = "jobs"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"a throttle needs a name, got {self.name!r}")
        if not isinstance(self.limit, tuple):
            raise TypeError(f"throttle limit must be a tuple, got {self.limit!r}")
        match self.limit:
            case ("max_running", count):
                if type(count) is not int or count < 1:
                    raise ValueError(
                        f"max_running must be a positive int, got {count!r}"
                    )
            case ("max_starts_per_seconds", count, per):
                if type(count) is not int or count < 1:
                    raise ValueError(
                        f"max_starts_per_seconds count must be a positive int, got {count!r}"
                    )
                # Coerce int to float so 60 and 60.0 compare and serialize the same.
                try:
                    seconds = float(per) if type(per) in (int, float) else math.nan
                except OverflowError:
                    seconds = math.inf
                if not 0 < seconds < math.inf:
                    raise ValueError(f"per_seconds must be positive, got {per!r}")
                object.__setattr__(
                    self, "limit", ("max_starts_per_seconds", count, seconds)
                )
            case _:
                raise ValueError(
                    "throttle limit must be ('max_running', n) or "
                    f"('max_starts_per_seconds', n, seconds), got {self.limit!r}"
                )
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
        for rule in self.throttles:
            if not isinstance(rule, Throttle):
                raise TypeError(f"throttles must contain Throttle, got {rule!r}")
        throttles = sorted(
            dict.fromkeys(self.throttles),
            key=lambda rule: (rule.name, rule.counts, rule.limit),
        )
        # Sorted by name, then counts: two that clash are neighbours.
        for one, other in pairwise(throttles):
            if one.name == other.name and one.counts != other.counts:
                raise ValueError(f"throttle {one.name!r} counts both jobs and specs")
        object.__setattr__(self, "throttles", tuple(throttles))
