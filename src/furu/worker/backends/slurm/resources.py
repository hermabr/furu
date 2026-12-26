from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MemoryPerNode:
    gib: int

    def to_sbatch_arg(self) -> str:
        return f"--mem={self.gib}G"


@dataclass(frozen=True, slots=True)
class MemoryPerCpu:
    gib: int

    def to_sbatch_arg(self) -> str:
        return f"--mem-per-cpu={self.gib}G"


@dataclass(frozen=True, slots=True)
class MemoryPerGpu:
    gib: int

    def to_sbatch_arg(self) -> str:
        return f"--mem-per-gpu={self.gib}G"


@dataclass(frozen=True, slots=True)
class SlurmResources:
    cpus_per_worker: int
    nodes: int = 1
    account: str | None = None
    partition: str | None = None
    qos: str | None = None
    time_limit: str | None = None
    memory: MemoryPerNode | MemoryPerCpu | MemoryPerGpu | None = None
    gpus: int = 0
    # Each worker gets the CPUs and GPUs above and runs its own jobs; all of
    # them share the memory. ``max_workers`` counts workers, not allocations.
    workers_per_allocation: int = 1
    constraint: str | None = None
    extra_sbatch_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.workers_per_allocation > 1 and self.nodes > 1:
            raise ValueError("workers that share an allocation need nodes=1")

    @property
    def memory_gib(self) -> int:
        match self.memory:
            case None:
                return 0
            case MemoryPerNode(gib=gib):
                return gib // self.workers_per_allocation
            case MemoryPerCpu(gib=gib):
                return gib * self.cpus_per_worker
            case MemoryPerGpu(gib=gib):
                return gib * self.gpus

    def to_sbatch_args(self) -> list[str]:
        args: list[str] = []
        if self.account is not None:
            args.append(f"--account={self.account}")
        if self.partition is not None:
            args.append(f"--partition={self.partition}")
        if self.qos is not None:
            args.append(f"--qos={self.qos}")
        if self.time_limit is not None:
            args.append(f"--time={self.time_limit}")
        args.append(f"--nodes={self.nodes}")
        if self.workers_per_allocation > 1:
            args.append(f"--ntasks={self.workers_per_allocation}")
        args.append(f"--cpus-per-task={self.cpus_per_worker}")
        if self.memory is not None:
            args.append(self.memory.to_sbatch_arg())
        if self.gpus > 0:
            # A lone worker's GPUs can be on several nodes.
            option = "--gpus" if self.workers_per_allocation == 1 else "--gpus-per-task"
            args.append(f"{option}={self.gpus}")
        if self.constraint is not None:
            args.append(f"--constraint={self.constraint}")
        args.extend(self.extra_sbatch_args)
        return args
