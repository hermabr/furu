from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from furu.core import Spec
    from furu.resources import Worker
    from furu.worker.messages import Pool


@dataclass(frozen=True, slots=True)
class Share:
    """A part of a worker that one job can have."""

    worker: Worker
    slots: int = 1
    # The command that starts a process on this share; empty for a whole worker.
    step: tuple[str, ...] = ()


class WorkerBackend(Protocol):
    """What a script passes to ``create(..., on=[...])``: a pool's recipe."""

    @property
    def worker(self) -> Worker:
        """What every worker in this pool offers."""
        ...

    def shares(self) -> Iterable[Share]:
        """The parts of a worker that a job can have, smallest first."""
        ...

    @property
    def accepts(self) -> Callable[[Spec], bool] | None:
        """Which specs this pool's workers take; None takes every spec."""
        ...

    @property
    def pool_key(self) -> str:
        """Equal for backends whose workers are interchangeable."""
        ...

    def pool(self) -> Pool:
        """The plain data the manager needs to start this pool's workers."""
        ...


def share_for(backend: WorkerBackend, spec: Spec) -> Share | None:
    """The smallest share of one of ``backend``'s workers that can run ``spec``."""
    if backend.accepts is not None and not backend.accepts(spec):
        return None
    return next((s for s in backend.shares() if spec.runs_on(s.worker)), None)
