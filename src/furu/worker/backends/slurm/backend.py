from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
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
            Worker(cpus=8, gpus=1, memory_gib=62),
            Worker(cpus=32, gpus=4, memory_gib=250),
        )

    a worker runs eight 1-GPU jobs, then one 4-GPU job beside four of those,
    then an 8-GPU job. On a GPU worker, every size must ask for at least 1 GPU,
    keep CPUs and memory within its GPUs' share of the worker, and be listed
    smallest first with each GPU count dividing the next up to the whole worker.
    Specs whose ``runs_on`` accepts GPUs can still take a GPU share; set
    ``accepts`` if CPU specs share the launch. Among jobs of equal priority,
    larger shares go first, e.g. an 8-GPU job before 4-GPU or 1-GPU ones. Slurm
    hands out whole cores, so where a core has 2 CPUs give each size an even
    number. A step's process ends with its job, so ``Metadata.reuse`` has no
    effect here.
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
        if not self.job_sizes:
            return
        whole = self.worker
        if self.resources.nodes != 1 or not whole.memory_gib:
            raise ValueError(f"job_sizes need one node and memory=, got {self}")
        for size in self.job_sizes:
            if (
                min(size.cpus, size.memory_gib) < 1
                or size.gpus < int(whole.gpus > 0)
                or not whole.fits(size)
            ):
                raise ValueError(
                    f"a job size needs a CPU, 1 GiB, and"
                    f"{' a GPU' if whole.gpus else ' no GPU'}, and at most "
                    f"{whole}, got {size}"
                )
            if whole.gpus and (
                size.cpus * whole.gpus > whole.cpus * size.gpus
                or size.memory_gib * whole.gpus > whole.memory_gib * size.gpus
            ):
                raise ValueError(
                    f"job size {size} takes more than its GPUs' share of {whole}"
                )
        if whole.gpus and any(
            larger.gpus < size.gpus or larger.gpus % size.gpus
            for size, larger in pairwise((*self.job_sizes, whole))
        ):
            raise ValueError(
                f"GPU job_sizes must be in ascending order with each dividing "
                f"the next up to {whole.gpus}, got {self.job_sizes}"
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
