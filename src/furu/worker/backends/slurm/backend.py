from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, assert_never

from furu.resources import Worker
from furu.utils import _hash_dict_deterministically
from furu.worker.backends.slurm.resources import SlurmResources
from furu.worker.messages import SlurmPool

if TYPE_CHECKING:
    from furu.core import Spec

type SlurmExport = Literal["NIL", "ALL"] | tuple[str, ...] | None


@dataclass(frozen=True, slots=True)
class SlurmWorkerBackend:
    """Slurm workers started by the furu manager; same recipe, same pool.

    With ``job_sizes``, one worker runs as many jobs at once as fit in it. A job
    gets the first size that its ``runs_on`` takes, or else the whole worker,
    and runs in a Slurm step that holds it to that. With 8 GPUs and

        job_sizes=(
            Worker(cpus=2, memory_gib=8),
            Worker(cpus=6, gpus=1, memory_gib=50),
            Worker(cpus=24, gpus=4, memory_gib=200),
        )

    a worker runs eight 1-GPU jobs, then one 4-GPU job beside four of those, and
    CPU jobs on the CPUs they leave. Among jobs of equal priority, larger shares
    go first, e.g. an 8-GPU job before 4-GPU or 1-GPU ones. Slurm hands out whole
    cores, so where a core has 2 CPUs give each size an even number. A step's
    process ends with its job, so ``Metadata.reuse`` has no effect here.
    """

    max_workers: int
    resources: SlurmResources
    idle_timeout_seconds: float = 60.0
    pre_worker_commands: tuple[str, ...] = ()
    export: SlurmExport = None
    use_job_arrays: bool = True
    labels: tuple[str, ...] = ()
    accepts: Callable[[Spec], bool] | None = None
    job_sizes: tuple[Worker, ...] = ()

    def __post_init__(self) -> None:
        if self.job_sizes and (self.resources.nodes != 1 or not self.worker.memory_gib):
            raise ValueError(f"job_sizes need one node and memory=, got {self}")
        for size in self.job_sizes:
            if min(
                size.cpus, size.memory_gib, size.gpus + 1
            ) < 1 or not self.worker.fits(size):
                raise ValueError(
                    f"a job size needs a CPU and 1 GiB or more, and at most "
                    f"{self.worker}, got {size}"
                )

    @property
    def worker(self) -> Worker:
        return Worker(
            cpus=self.resources.cpus_per_worker,
            gpus=self.resources.gpus,
            memory_gib=self.resources.memory_gib,
            labels=self.labels,
        )

    @property
    def pool_key(self) -> str:
        recipe = self.pool().model_dump(exclude={"max_workers", "idle_timeout_seconds"})
        return "slurm:" + _hash_dict_deterministically(recipe)

    def pool(self) -> SlurmPool:
        match self.export:
            case None | ():
                export_args = []
            case "NIL" | "ALL":
                export_args = [f"--export={self.export}"]
            case (*names,):
                export_args = [f"--export={','.join(names)}"]
            case _:
                assert_never(self.export)
        return SlurmPool(
            max_workers=self.max_workers,
            worker=self.worker,
            sbatch_args=[*self.resources.to_sbatch_args(), *export_args],
            pre_worker_commands=list(self.pre_worker_commands),
            use_job_arrays=self.use_job_arrays,
            idle_timeout_seconds=self.idle_timeout_seconds,
        )
