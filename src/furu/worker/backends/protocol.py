from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from furu.core import Spec
    from furu.resources import Worker
    from furu.worker.messages import Pool


class WorkerBackend(Protocol):
    """What a script passes to ``create(..., on=[...])``: a pool's recipe."""

    @property
    def worker(self) -> Worker:
        """What every worker in this pool offers."""
        ...

    @property
    def job_sizes(self) -> tuple[Worker, ...]:
        """The parts of a worker a job can have; empty if one job has it whole."""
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


def share_for(backend: WorkerBackend, spec: Spec) -> Worker | None:
    """What ``spec`` gets of a worker: the first job size that its ``runs_on``
    takes, or else the whole worker, or None if it does not take that either."""
    if backend.accepts is not None and not backend.accepts(spec):
        return None
    whole = backend.worker
    sizes = (replace(size, labels=whole.labels) for size in backend.job_sizes)
    return next(filter(spec.runs_on, (*sizes, whole)), None)
