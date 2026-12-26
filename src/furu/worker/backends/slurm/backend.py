from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, assert_never

from furu.resources import Worker
from furu.utils import _hash_dict_deterministically
from furu.worker.backends.protocol import Share
from furu.worker.backends.slurm.resources import SlurmResources
from furu.worker.messages import SlurmPool

if TYPE_CHECKING:
    from furu.core import Spec

type SlurmExport = Literal["NIL", "ALL"] | tuple[str, ...] | None


@dataclass(frozen=True, slots=True)
class SlurmWorkerBackend:
    """Slurm workers started by the furu manager; same recipe, same pool.

    ``slots`` lets one allocation run several jobs at once. A job gets the
    fewest slots whose share of the CPUs, GPUs and memory its ``runs_on``
    takes, and runs in a Slurm step that holds it to that share: 8 GPUs in 8
    slots run eight 1-GPU jobs, then a 4-GPU job beside four 1-GPU ones. Slurm
    hands out whole cores, so give each slot whole ones: 2 CPUs where a core has
    2 threads.
    """

    max_workers: int
    resources: SlurmResources
    idle_timeout_seconds: float = 60.0
    pre_worker_commands: tuple[str, ...] = ()
    export: SlurmExport = None
    use_job_arrays: bool = True
    labels: tuple[str, ...] = ()
    accepts: Callable[[Spec], bool] | None = None
    slots: int = 1

    def __post_init__(self) -> None:
        if self.slots < 1:
            raise ValueError(f"slots must be positive, got {self.slots}")
        if self.slots > 1 and (
            self.resources.nodes != 1
            or self.worker.cpus < self.slots
            or self.worker.memory_gib < self.slots
        ):
            raise ValueError(
                f"{self.slots} slots need one node, and memory= and cpus_per_worker= "
                f"of at least 1 GiB and 1 CPU each, got {self.resources}"
            )

    @property
    def worker(self) -> Worker:
        return Worker(
            cpus=self.resources.cpus_per_worker,
            gpus=self.resources.gpus,
            memory_gib=self.resources.memory_gib,
            labels=self.labels,
        )

    def shares(self) -> Iterator[Share]:
        if self.slots == 1:
            yield Share(self.worker)
            return
        for slots in range(1, self.slots + 1):
            worker = replace(
                self.worker,
                cpus=self.worker.cpus * slots // self.slots,
                gpus=self.worker.gpus * slots // self.slots,
                memory_gib=self.worker.memory_gib * slots // self.slots,
            )
            step = (
                *("srun", "--exact", "--nodes=1", "--ntasks=1", "--export=ALL"),
                f"--cpus-per-task={worker.cpus}",
                f"--gpus={worker.gpus}",
                f"--mem={worker.memory_gib}G",
            )
            yield Share(worker, slots, step)

    @property
    def pool_key(self) -> str:
        recipe = self.pool().model_dump(exclude={"max_workers", "idle_timeout_seconds"})
        return "slurm:" + _hash_dict_deterministically(
            {**recipe, "labels": list(self.labels)}
        )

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
            sbatch_args=[*self.resources.to_sbatch_args(), *export_args],
            pre_worker_commands=list(self.pre_worker_commands),
            use_job_arrays=self.use_job_arrays,
            idle_timeout_seconds=self.idle_timeout_seconds,
            slots=self.slots,
        )
