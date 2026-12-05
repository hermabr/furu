"""Specs and functions that ranks of ``furu.run_ranks`` import by name."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import furu
from furu import Spec

_RANK_VARIABLES = (
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
)


def environment(scale: int, *, offset: int = 0) -> dict[str, object]:
    """What a rank sees, and an answer only right arguments give."""
    return {
        "answer": scale * 10 + offset,
        "pid": os.getpid(),
        **{name: os.environ.get(name) for name in _RANK_VARIABLES},
    }


def write_pid(folder: str, *, sleep: float = 0.0) -> None:
    Path(folder, f"rank{os.environ['RANK']}.tmp").write_text(str(os.getpid()))
    os.replace(
        Path(folder, f"rank{os.environ['RANK']}.tmp"),
        Path(folder, f"rank{os.environ['RANK']}"),
    )
    time.sleep(sleep)


def fail(folder: str, how: str, failing: int) -> None:
    """Rank ``failing`` fails ``how``; the others wait to be killed."""
    if int(os.environ["RANK"]) != failing:
        write_pid(folder, sleep=60)
        return
    others = set(range(int(os.environ["WORLD_SIZE"]))) - {failing}
    while not all(Path(folder, f"rank{rank}").exists() for rank in others):
        time.sleep(0.01)
    if how == "raise":
        raise ValueError("boom")
    if how == "fork":
        # A helper that outlives the rank, like a DataLoader worker.
        if (helper := os.fork()) == 0:
            time.sleep(60)
            os._exit(0)
        Path(folder, "helper").write_text(str(helper))
    os.kill(os.getpid(), signal.SIGKILL)


def load(dep: Leaf) -> int:
    return dep.load_existing()


def create(dep: Leaf) -> int:
    return dep.create()


class Leaf(Spec):
    value: int

    def create(self) -> int:
        return self.value


class Ranked(Spec):
    """Runs a bound method on ``n`` ranks, each writing into its run's folder."""

    n: int
    dep: Leaf

    def create(self) -> dict[str, object]:
        return furu.run_ranks(self.n, self._train, 3, offset=self.dep.create())

    def _train(self, scale: int, *, offset: int) -> dict[str, object]:
        rank = os.environ["RANK"]
        (self.directory.data / f"rank{rank}").write_text(str(os.getpid()))
        furu.get_logger().info("hello from rank %s", rank)
        print(f"print from rank {rank}")
        return {
            **environment(scale, offset=offset),
            "loaded": self.dep.load_existing(),
            "root": str(furu.submitting_repo_root()),
        }


class BuildsInRank(Spec):
    def create(self) -> int:
        return furu.run_ranks(1, create, Leaf(value=404))


class Sleeps(Spec):
    """Two ranks that write their pids and sleep until they are killed."""

    folder: str

    def create(self) -> None:
        furu.run_ranks(2, write_pid, self.folder, sleep=60)
