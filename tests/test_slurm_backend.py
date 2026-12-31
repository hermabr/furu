from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import textwrap
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from gitrepo import init_repo
from websockets.sync.client import connect

import furu
import furu.execution.run_on_workers as run_module
import furu.slurm_workers as workers_module
from furu.config import get_config
from furu.execution.manager import Manager
from furu.provenance import (
    EnvironmentIdentity,
    GitIdentity,
    SubmitContext,
    SubmitProvenance,
)
from furu.resources import Worker
from furu.slurm_workers import SlurmWorkers, _Pool
from furu.snapshot import CodeLocation
from furu.worker.backends.protocol import share_for
from furu.worker.backends.slurm.backend import SlurmExport, SlurmWorkerBackend
from furu.worker.backends.slurm.resources import (
    MemoryPerCpu,
    MemoryPerGpu,
    MemoryPerNode,
    SlurmResources,
)
from furu.worker.messages import ErrorMessage, WarningMessage


@dataclass
class _StubManager:
    """Stands in for the Manager that Slurm workers ask for demand and report to."""

    demand_of: Callable[[], int] | int = 0
    notes: list[WarningMessage | ErrorMessage] = field(default_factory=list)

    def demand(self, key: str) -> int:
        return self.demand_of if isinstance(self.demand_of, int) else self.demand_of()

    def notify(self, key: str, message: WarningMessage | ErrorMessage) -> None:
        self.notes.append(message)


def _slurm_backend(**overrides: Any) -> SlurmWorkerBackend:
    fields: dict[str, Any] = {
        "max_workers": 2,
        "resources": SlurmResources(partition="debug", cpus_per_worker=4),
    }
    return SlurmWorkerBackend(**{**fields, **overrides})


def _workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manager: _StubManager,
    **overrides: Any,
) -> SlurmWorkers:
    """One pool's workers, whose loop never runs on its own; tests call _tick."""

    class NoopThread:
        def __init__(self, *, target: object, name: str) -> None:
            pass

        def start(self) -> None:
            pass

        def join(self, timeout: float | None = None) -> None:
            pass

    monkeypatch.setattr(
        workers_module,
        "threading",
        SimpleNamespace(Thread=NoopThread, Event=threading.Event),
    )
    workers = SlurmWorkers(cast(Any, manager), tmp_path / "workers")
    _add(workers, **overrides)
    return workers


def _add(workers: SlurmWorkers, **overrides: Any) -> _Pool:
    backend = _slurm_backend(**overrides)
    workers.add(backend.pool_key, backend.pool())
    return workers._pools[backend.pool_key]


def _job_ids(workers: SlurmWorkers) -> list[str]:
    return [job_id for pool in workers._pools.values() for job_id in pool.job_ids]


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[float]]:
    """The workers' monotonic clock, set by assigning ``clock[0]``."""
    now = [0.0]
    monkeypatch.setattr(
        workers_module, "time", SimpleNamespace(monotonic=lambda: now[0])
    )
    yield now


def _sbatch_records(record_file: Path) -> list[dict[str, Any]]:
    return [r for r in _read_records(record_file) if r["executable"] == "sbatch"]


# --- backend -----------------------------------------------------------------------


def test_slurm_backend_describes_its_worker() -> None:
    backend = _slurm_backend(
        resources=SlurmResources(cpus_per_worker=4, memory=MemoryPerNode(8), gpus=1),
        labels=("hopper",),
    )
    assert backend.worker == Worker(cpus=4, gpus=1, memory_gib=8, labels=("hopper",))


@pytest.mark.parametrize(
    ("export", "expected_args"),
    [
        (None, []),
        ((), []),
        ("NIL", ["--export=NIL"]),
        ("ALL", ["--export=ALL"]),
        (("HF_TOKEN", "WANDB_API_KEY"), ["--export=HF_TOKEN,WANDB_API_KEY"]),
    ],
)
def test_slurm_backend_export_option_controls_sbatch_args(
    export: SlurmExport, expected_args: list[str]
) -> None:
    sbatch_args = _slurm_backend(export=export).pool().sbatch_args
    assert [arg for arg in sbatch_args if arg.startswith("--export")] == expected_args


def test_slurm_pool_key_ignores_size_and_idle_timeout() -> None:
    key = _slurm_backend().pool_key

    assert key.startswith("slurm:")
    assert _slurm_backend(max_workers=9).pool_key == key
    assert _slurm_backend(idle_timeout_seconds=5.0).pool_key == key


@pytest.mark.parametrize(
    "override",
    [
        {"resources": SlurmResources(partition="gpu", cpus_per_worker=4)},
        {"resources": SlurmResources(partition="debug", cpus_per_worker=8)},
        {
            "resources": SlurmResources(
                partition="debug", cpus_per_worker=4, memory=MemoryPerNode(8)
            )
        },
        {"labels": ("hopper",)},
        {"pre_worker_commands": ("module load cuda",)},
        {"export": "NIL"},
        {"export": ("HF_TOKEN",)},
        {"use_job_arrays": False},
    ],
    ids=lambda override: next(iter(override)),
)
def test_slurm_pool_key_changes_with_the_recipe(override: dict[str, Any]) -> None:
    assert _slurm_backend(**override).pool_key != _slurm_backend().pool_key


def test_slurm_pool_key_distinguishes_memory_kinds() -> None:
    per_node = _slurm_backend(
        resources=SlurmResources(cpus_per_worker=4, memory=MemoryPerNode(8))
    )
    per_cpu = _slurm_backend(
        resources=SlurmResources(cpus_per_worker=4, memory=MemoryPerCpu(8))
    )

    assert per_node.pool_key != per_cpu.pool_key


@pytest.mark.parametrize(
    ("memory", "expected_arg"),
    [
        (MemoryPerNode(8), "--mem=8G"),
        (MemoryPerCpu(2), "--mem-per-cpu=2G"),
        (MemoryPerGpu(16), "--mem-per-gpu=16G"),
    ],
)
def test_slurm_resources_emit_one_memory_option(
    memory: MemoryPerNode | MemoryPerCpu | MemoryPerGpu,
    expected_arg: str,
) -> None:
    assert SlurmResources(cpus_per_worker=1, memory=memory).to_sbatch_args() == [
        "--nodes=1",
        "--cpus-per-task=1",
        expected_arg,
    ]


@pytest.mark.parametrize(
    ("resources", "expected_memory_gib"),
    [
        (SlurmResources(cpus_per_worker=4), 0),
        (SlurmResources(cpus_per_worker=4, memory=MemoryPerNode(8)), 8),
        (SlurmResources(cpus_per_worker=4, memory=MemoryPerCpu(2)), 8),
        (SlurmResources(cpus_per_worker=4, gpus=2, memory=MemoryPerGpu(16)), 32),
    ],
)
def test_slurm_resources_derive_worker_memory_gib(
    resources: SlurmResources,
    expected_memory_gib: int,
) -> None:
    assert resources.memory_gib == expected_memory_gib


@pytest.mark.parametrize(("gpus", "expected_args"), [(0, []), (3, ["--gpus=3"])])
def test_slurm_resources_emit_gpu_option(gpus: int, expected_args: list[str]) -> None:
    assert SlurmResources(cpus_per_worker=1, gpus=gpus).to_sbatch_args() == [
        "--nodes=1",
        "--cpus-per-task=1",
        *expected_args,
    ]


def test_a_job_gets_the_first_job_size_its_runs_on_takes_or_the_whole_worker() -> None:
    one = Worker(cpus=8, gpus=1, memory_gib=62)
    four = Worker(cpus=32, gpus=4, memory_gib=250)
    backend = _slurm_backend(
        resources=SlurmResources(cpus_per_worker=64, gpus=8, memory=MemoryPerNode(500)),
        job_sizes=(one, four),
        labels=("hopper",),
    )

    assert [
        share_for(backend, SlurmMixLeaf(gpus=gpus, meet="", others=0))
        for gpus in (1, 2, 5, 9)
    ] == [
        replace(one, labels=("hopper",)),
        replace(four, labels=("hopper",)),
        backend.worker,
        None,
    ]


@pytest.mark.parametrize(
    ("overrides", "sizes"),
    [
        ({"memory": None}, (Worker(memory_gib=1),)),
        ({"nodes": 2}, (Worker(memory_gib=1),)),
        ({}, (Worker(cpus=1),)),
        ({}, (Worker(cpus=0, memory_gib=1),)),
        ({}, (Worker(gpus=1, memory_gib=1),)),
        (
            {"gpus": 8, "cpus_per_worker": 64, "memory": MemoryPerNode(500)},
            (Worker(cpus=2, memory_gib=8),),
        ),
        (
            {"gpus": 8, "cpus_per_worker": 64, "memory": MemoryPerNode(500)},
            (Worker(cpus=10, gpus=1, memory_gib=50),),
        ),
        (
            {"gpus": 8, "cpus_per_worker": 64, "memory": MemoryPerNode(500)},
            (Worker(cpus=8, gpus=1, memory_gib=63),),
        ),
        (
            {"gpus": 8, "cpus_per_worker": 64, "memory": MemoryPerNode(500)},
            (Worker(cpus=16, gpus=2, memory_gib=150),),
        ),
        (
            {"gpus": 7, "cpus_per_worker": 56, "memory": MemoryPerNode(400)},
            (Worker(cpus=16, gpus=2, memory_gib=100),),
        ),
        (
            {"gpus": 6, "cpus_per_worker": 48, "memory": MemoryPerNode(300)},
            (
                Worker(cpus=16, gpus=2, memory_gib=100),
                Worker(cpus=24, gpus=3, memory_gib=150),
            ),
        ),
        (
            {"gpus": 8, "cpus_per_worker": 64, "memory": MemoryPerNode(500)},
            (
                Worker(cpus=32, gpus=4, memory_gib=250),
                Worker(cpus=8, gpus=1, memory_gib=62),
            ),
        ),
    ],
)
def test_job_sizes_must_be_parts_of_one_node(
    overrides: dict[str, Any], sizes: tuple[Worker, ...]
) -> None:
    resources = SlurmResources(cpus_per_worker=4, memory=MemoryPerNode(8))
    with pytest.raises(ValueError, match="job.size"):
        _slurm_backend(resources=replace(resources, **overrides), job_sizes=sizes)


def test_cpu_only_workers_accept_cpu_job_sizes() -> None:
    backend = _slurm_backend(
        resources=SlurmResources(cpus_per_worker=8, memory=MemoryPerNode(16)),
        job_sizes=(Worker(cpus=2, memory_gib=4), Worker(cpus=4, memory_gib=8)),
    )
    assert len(backend.job_sizes) == 2


def test_slurm_resources_emit_node_count() -> None:
    assert SlurmResources(cpus_per_worker=1, nodes=3).to_sbatch_args() == [
        "--nodes=3",
        "--cpus-per-task=1",
    ]


def test_prepare_snapshot_builds_the_extracted_commits_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text('[project]\nname = "sut"\n')
    init_repo(repo)
    monkeypatch.chdir(repo)
    provenance = SubmitProvenance(
        git=GitIdentity.capture(repo),
        # Hand-built: the process-wide capture is cached from the furu repo,
        # but this submit pretends to come from ``repo``.
        environment=EnvironmentIdentity.capture().model_copy(
            update={"project_root": str(repo)}
        ),
        submitted=SubmitContext.capture(),
    )
    uv_commands: list[list[str]] = []
    monkeypatch.setattr(
        run_module,
        "subprocess",
        SimpleNamespace(run=lambda argv, **kwargs: uv_commands.append(argv)),
    )

    code = run_module._prepare_snapshot(provenance)

    code_dir = (
        get_config().directories.anchored().snapshots / provenance.git.commit
    ).resolve()
    assert code == CodeLocation(
        python=code_dir / ".venv" / "bin" / "python",
        project_root=code_dir,
        cwd=code_dir,
        repo_root=code_dir,
        checkout=repo,
    )
    assert (code_dir / "pyproject.toml").is_file()
    # The venv is built once at submit so workers never race to create it.
    assert uv_commands == [["uv", "sync", "--frozen", "--project", str(code_dir)]]


# --- workers -----------------------------------------------------------------------


def test_slurm_workers_are_submitted_from_stdin_and_run_the_managers_furu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_file, _active_file = _install_fake_slurm(tmp_path, monkeypatch)
    workers = _workers(
        tmp_path,
        monkeypatch,
        _StubManager(2),
        resources=SlurmResources(
            partition="debug",
            cpus_per_worker=4,
            memory=MemoryPerNode(8),
            gpus=1,
            extra_sbatch_args=("--exclusive",),
        ),
        pre_worker_commands=('echo "Hello" > /tmp/hey',),
    )
    (key,) = workers._pools
    workers._tick()

    assert _job_ids(workers) == ["100_0", "100_1"]
    worker_dir = tmp_path / "workers"
    (submitted,) = _sbatch_records(record_file)
    argv = submitted["argv"]
    assert argv[:2] == ["--parsable", "--array=0-1"]
    # Every argument is an option: the script is piped in, and no file holds it.
    assert all(arg.startswith("--") for arg in argv)
    assert list(worker_dir.iterdir()) == []
    assert f"--chdir={worker_dir}" in argv
    # One file per worker, named like the worker: stdout and stderr merged.
    assert f"--output={worker_dir / '%A_%a.log'}" in argv
    assert not any(arg.startswith(("--error", "--export", "--wrap")) for arg in argv)
    for arg in (
        # Named after the pool, which every script that shares it sees.
        f"--job-name=f-{key.removeprefix('slurm:')}",
        "--partition=debug",
        "--nodes=1",
        "--cpus-per-task=4",
        "--mem=8G",
        "--gpus=1",
        "--exclusive",
    ):
        assert arg in argv

    script = submitted["script"]
    # The worker is told where to find the manager, and who it is.
    worker = (
        f"exec {sys.executable} -m furu.worker._cli {tmp_path / 'address.json'} "
        f'{key}/"${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}"\n'
    )
    assert script.endswith(worker)
    assert script.index('echo "Hello" > /tmp/hey') < script.index(worker)
    assert script.index("unset VIRTUAL_ENV") < script.index(worker)


@pytest.mark.skipif(shutil.which("bash") is None, reason="requires bash")
@pytest.mark.parametrize(
    ("use_job_arrays", "environment", "expected"),
    [
        (False, {"SLURM_JOB_ID": "42"}, "42"),
        (
            True,
            {
                "SLURM_ARRAY_JOB_ID": "100",
                "SLURM_ARRAY_TASK_ID": "7",
                "SLURM_JOB_ID": "9",
            },
            "100_7",
        ),
    ],
)
def test_slurm_worker_is_named_after_its_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_job_arrays: bool,
    environment: dict[str, str],
    expected: str,
) -> None:
    workers = _workers(
        tmp_path, monkeypatch, _StubManager(), use_job_arrays=use_job_arrays
    )
    ((key, pool),) = workers._pools.items()
    name = pool.script.split()[-1]
    result = subprocess.run(
        ["bash", "-c", f"set -euo pipefail\nprintf %s {name}"],
        env={**os.environ, **environment},
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout == f"{key}/{expected}"
    assert workers.log(expected) == tmp_path / "workers" / f"{expected}.log"


def test_one_squeue_answers_for_the_array_and_plain_workers_of_every_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    record_file, active_file = _install_fake_slurm(tmp_path, monkeypatch)
    manager = _StubManager(2)
    workers = _workers(tmp_path, monkeypatch, manager)
    _add(workers, use_job_arrays=False, labels=("plain",))
    workers._tick()
    assert _job_ids(workers) == ["100_0", "100_1", "101", "102"]

    # A tick is one squeue, whatever the pools and the kinds of their jobs.
    record_file.unlink()
    workers._tick()
    assert _read_records(record_file) == [
        {
            "executable": "squeue",
            "argv": [
                "--only-job-state",
                "--states=all",
                "--noheader",
                "--array",
                "--format=%i %T",
                "--jobs",
                "100,101,102",
            ],
        }
    ]

    # And it says how the workers that ended did, for each pool to replace.
    active_file.write_text("100_0\n100_1 CANCELLED\n101 CANCELLED\n102\n")
    record_file.unlink()
    workers._tick()
    records = _read_records(record_file)
    assert [r["executable"] for r in records] == ["squeue", "sbatch", "sbatch"]
    assert [note.reason for note in manager.notes] == [
        f"slurm worker {job_id} CANCELLED → {tmp_path / 'workers' / f'{job_id}.log'}"
        for job_id in ("100_1", "101")
    ]
    assert _job_ids(workers) == ["100_0", "103_0", "102", "104"]


def test_slurm_workers_scale_from_the_controller_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The accounting database can be down while the controller is not.
    record_file, active_file = _install_fake_slurm(tmp_path, monkeypatch)
    _write_executable(
        tmp_path / "bin" / "sacct",
        'import sys; sys.exit("sacct: error: Problem talking to the database")',
    )
    manager = _StubManager(3)
    workers = _workers(
        tmp_path, monkeypatch, manager, max_workers=3, use_job_arrays=False
    )
    workers._tick()

    # 100 ended; 102 ended so long ago that the controller forgot it.
    active_file.write_text("100 COMPLETED\n101\n")
    workers._tick()
    assert _job_ids(workers) == ["101", "103", "104"]

    # The controller remembers none of them.
    active_file.write_text("")
    workers._tick()
    assert _job_ids(workers) == ["105", "106", "107"]

    assert manager.notes == []
    executables = {r["executable"] for r in _read_records(record_file)}
    assert executables == {"sbatch", "squeue"}


def test_slurm_workers_replace_finished_array_workers_as_one_array(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_file, active_file = _install_fake_slurm(tmp_path, monkeypatch)
    workers = _workers(tmp_path, monkeypatch, _StubManager(3), max_workers=3)
    workers._tick()
    assert _job_ids(workers) == ["100_0", "100_1", "100_2"]

    active_file.write_text("100_0\n100_1 COMPLETED\n100_2 COMPLETED\n")
    workers._tick()

    assert _job_ids(workers) == ["100_0", "101_0", "101_1"]
    assert [
        [arg for arg in record["argv"] if arg.startswith("--array")]
        for record in _sbatch_records(record_file)
    ] == [["--array=0-2"], ["--array=0-1"]]


def test_slurm_workers_keep_preempted_and_requeued_array_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_file, active_file = _install_fake_slurm(tmp_path, monkeypatch)
    manager = _StubManager(3)
    workers = _workers(tmp_path, monkeypatch, manager, max_workers=3)
    workers._tick()
    active_file.write_text("100_0\n100_1 PREEMPTED\n100_2 REQUEUED\n")
    workers._tick()

    assert _job_ids(workers) == ["100_0", "100_1", "100_2"]
    assert manager.notes == []
    assert len(_sbatch_records(record_file)) == 1


def test_slurm_workers_keep_every_worker_while_squeue_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_file, active_file = _install_fake_slurm(tmp_path, monkeypatch)
    manager = _StubManager(3)
    workers = _workers(tmp_path, monkeypatch, manager, max_workers=3)
    workers._tick()
    active_file.write_text("100_0\n100_1\n100_2 FAILED\n")

    def squeue(job_ids: list[str]) -> dict[str, str]:
        raise subprocess.TimeoutExpired("squeue", 60.0)

    monkeypatch.setattr(workers_module, "_states", squeue)
    workers._tick()

    assert _job_ids(workers) == ["100_0", "100_1", "100_2"]
    assert manager.notes == []
    assert len(_sbatch_records(record_file)) == 1


def test_a_pool_that_slurm_refuses_does_not_hold_up_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _record_file, _active_file = _install_fake_slurm(tmp_path, monkeypatch)
    manager = _StubManager(2)
    refused = SlurmResources(partition="refused", cpus_per_worker=4)
    workers = _workers(tmp_path, monkeypatch, manager, resources=refused)
    _add(workers)
    workers._tick()

    # Only a delay for the refused pool's scripts: the next tick tries again.
    assert [pool.job_ids for pool in workers._pools.values()] == [
        [],
        ["100_0", "100_1"],
    ]
    assert manager.notes == []


def test_slurm_workers_follow_demand_up_to_what_it_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_file, _active_file = _install_fake_slurm(tmp_path, monkeypatch)
    demands = iter([0, 2, 3, 3])
    workers = _workers(
        tmp_path,
        monkeypatch,
        _StubManager(lambda: next(demands)),
        max_workers=3,
        use_job_arrays=False,
    )

    workers._tick()
    assert _job_ids(workers) == []
    workers._tick()
    assert _job_ids(workers) == ["100", "101"]
    workers._tick()
    assert _job_ids(workers) == ["100", "101", "102"]
    workers._tick()
    assert _job_ids(workers) == ["100", "101", "102"]
    assert len(_sbatch_records(record_file)) == 3


def test_slurm_workers_replace_workers_that_exit_without_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_file, active_file = _install_fake_slurm(tmp_path, monkeypatch)
    manager = _StubManager(3)
    workers = _workers(
        tmp_path, monkeypatch, manager, max_workers=3, use_job_arrays=False
    )
    workers._tick()
    assert _job_ids(workers) == ["100", "101", "102"]

    active_file.write_text("100\n101\n102 COMPLETED\n")
    workers._tick()

    assert _job_ids(workers) == ["100", "101", "103"]
    assert len(_sbatch_records(record_file)) == 4
    assert manager.notes == []


@pytest.mark.parametrize("use_job_arrays", [False, True])
def test_slurm_workers_cancel_newest_queued_workers_when_demand_drops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_job_arrays: bool
) -> None:
    record_file, active_file = _install_fake_slurm(tmp_path, monkeypatch)
    demands = iter([2, 3, 1])
    workers = _workers(
        tmp_path,
        monkeypatch,
        _StubManager(lambda: next(demands)),
        max_workers=3,
        use_job_arrays=use_job_arrays,
    )
    workers._tick()
    workers._tick()
    if use_job_arrays:
        assert _job_ids(workers) == ["100_0", "100_1", "101_0"]
        # Slurm holds still-queued array tasks in aggregate bracket form;
        # squeue --array expands them per task.
        active_file.write_text("100_0\n100_[1] PENDING\n101_[0] PENDING\n")
    else:
        assert _job_ids(workers) == ["100", "101", "102"]
        active_file.write_text("100 RUNNING\n101 PENDING\n102 PENDING\n")

    workers._tick()

    first, second, third = (
        ["100_0", "100_1", "101_0"] if use_job_arrays else ["100", "101", "102"]
    )
    assert _job_ids(workers) == [first]
    assert _read_records(record_file)[-1] == {
        "executable": "scancel",
        "argv": [third, second],
    }


def test_worker_of_an_earlier_manager_replaces_a_queued_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_file, active_file = _install_fake_slurm(tmp_path, monkeypatch)
    workers = _workers(tmp_path, monkeypatch, _StubManager(1), use_job_arrays=False)
    (key,) = workers._pools
    workers._tick()
    assert _job_ids(workers) == ["100"]

    active_file.write_text("42 RUNNING\n100 PENDING\n")
    workers.connected(key, "42")
    workers.connected(key, "42")  # it can lose its connection and come back
    workers._tick()

    assert _job_ids(workers) == ["42"]
    assert _read_records(record_file)[-1] == {"executable": "scancel", "argv": ["100"]}


def test_slurm_workers_never_cancel_running_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_file, _active_file = _install_fake_slurm(tmp_path, monkeypatch)
    demands = iter([2, 0])
    workers = _workers(
        tmp_path,
        monkeypatch,
        _StubManager(lambda: next(demands)),
        use_job_arrays=False,
    )
    workers._tick()
    workers._tick()

    assert _job_ids(workers) == ["100", "101"]
    assert not any(r["executable"] == "scancel" for r in _read_records(record_file))


def test_slurm_workers_stop_cancels_only_queued_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_file, active_file = _install_fake_slurm(tmp_path, monkeypatch)
    workers = _workers(tmp_path, monkeypatch, _StubManager(2), use_job_arrays=False)
    workers._tick()
    active_file.write_text("100 RUNNING\n101 PENDING\n")

    workers.stop()

    assert _read_records(record_file)[-1] == {"executable": "scancel", "argv": ["101"]}
    assert active_file.read_text() == "100 RUNNING\n"


def test_failing_slurm_pool_warns_and_replaces_one_worker_per_minute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    record_file, active_file = _install_fake_slurm(tmp_path, monkeypatch)
    manager = _StubManager(2)
    workers = _workers(tmp_path, monkeypatch, manager, use_job_arrays=False)
    (key,) = workers._pools
    workers._tick()

    clock[0] = 10.0
    active_file.write_text("100 OUT_OF_MEMORY\n101 CANCELLED by 12345\n")
    workers._tick()

    # Each worker's output is in one flat folder, named after its job.
    log_dir = tmp_path / "workers"
    assert manager.notes == [
        WarningMessage(
            reason=f"slurm worker 100 OUT_OF_MEMORY → {log_dir / '100.log'}"
        ),
        WarningMessage(reason=f"slurm worker 101 CANCELLED → {log_dir / '101.log'}"),
    ]
    assert _job_ids(workers) == ["102"]  # the first replacement goes at once

    active_file.write_text("102\n")
    clock[0] = 20.0
    workers._tick()
    assert _job_ids(workers) == ["102"]  # the next waits a minute
    clock[0] = 70.0
    workers._tick()
    assert _job_ids(workers) == ["102", "103"]

    active_file.write_text("102\n103 FAILED\n")
    clock[0] = 80.0
    workers._tick()
    assert _job_ids(workers) == ["102"]
    # A completed job ends the streak; the pool fills up at once.
    workers.job_completed(key)
    workers._tick()
    assert _job_ids(workers) == ["102", "104"]
    assert len(_sbatch_records(record_file)) == 5


def test_slurm_pool_is_broken_after_many_failures_over_a_long_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    monkeypatch.setattr(workers_module, "_BROKEN_AFTER_FAILURES", 1)
    monkeypatch.setattr(workers_module, "_BROKEN_AFTER_S", 100.0)
    _record_file, active_file = _install_fake_slurm(tmp_path, monkeypatch)
    manager = _StubManager(1)
    workers = _workers(
        tmp_path, monkeypatch, manager, max_workers=1, use_job_arrays=False
    )
    workers._tick()

    for failed, now in (("100", 10.0), ("101", 80.0), ("102", 150.0)):
        clock[0] = now
        active_file.write_text(f"{failed} FAILED\n")
        workers._tick()  # each failure is replaced: a minute has passed

    # Two failures in 70 s are not enough; the third, 140 s in, is.
    assert [type(note) for note in manager.notes] == [
        WarningMessage,
        WarningMessage,
        WarningMessage,
        ErrorMessage,
    ]
    assert manager.notes[-1].reason == (
        "slurm pool is broken: 3 workers failed over 2m20s without a job "
        "completing: 100 FAILED, 101 FAILED, 102 FAILED"
    )
    (pool,) = workers._pools.values()
    assert pool.streak == []


def test_slurm_workers_retry_an_sbatch_timeout_without_failing_scripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _StubManager(1)
    workers = _workers(tmp_path, monkeypatch, manager)

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(argv, 60.0)

    monkeypatch.setattr(workers_module.subprocess, "run", run)
    workers._tick()

    assert manager.notes == []
    assert _job_ids(workers) == []


def test_slurm_workers_keep_scaling_after_a_scale_tick_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workers_module, "_POLL_INTERVAL_S", 0.0)
    manager = _StubManager()
    workers = _workers(tmp_path, monkeypatch, manager)
    ticks: list[int] = []

    def scale(pool: object, states: dict[str, str]) -> None:
        ticks.append(len(ticks))
        if len(ticks) == 1:
            raise RuntimeError("boom")
        workers._stop_event.set()

    monkeypatch.setattr(workers, "_scale", scale)
    workers._loop()

    assert ticks == [0, 1]
    assert manager.notes == [
        ErrorMessage(reason="slurm worker pool scale tick failed: RuntimeError: boom")
    ]


# --- end to end --------------------------------------------------------------------


class SlurmEndToEndLeaf(furu.Spec):
    value: int

    def create(self) -> str:
        return f"{self.value}:{os.environ['SLURM_JOB_ID']}"


def test_create_on_slurm_goes_through_the_manager_to_a_worker_that_outlives_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_file, _active_file = _install_fake_slurm(tmp_path, monkeypatch)
    monkeypatch.setenv("FURU_FAKE_SLURM_LAUNCH", "1")
    monkeypatch.setattr(run_module, "_prepare_snapshot", lambda _: CodeLocation.here())
    backend = _slurm_backend(
        max_workers=1,
        resources=SlurmResources(cpus_per_worker=1),
        idle_timeout_seconds=30.0,
    )
    leaf = SlurmEndToEndLeaf(value=7)
    worker_dir = tmp_path / "manager" / "workers"
    address = tmp_path / "manager" / "address.json"
    monkeypatch.setattr(
        run_module,
        "_connect_to_manager",
        lambda: connect(json.loads(address.read_text())["url"], max_size=None),
    )
    serve = partial(
        Manager.serve,
        listen_host="127.0.0.1",
        connect_host="127.0.0.1",
        manager_dir=tmp_path / "manager",
    )

    with serve():
        assert furu.create(leaf, on=[backend]) == "7:100"
    # Slurm is full now: what the next manager submits never starts.
    monkeypatch.delenv("FURU_FAKE_SLURM_LAUNCH")
    with serve():
        assert furu.create(SlurmEndToEndLeaf(value=9), on=[backend]) == "9:100"
        # A script that has its workers wait differently shares the pool: the
        # worker that waits takes its job.
        other = replace(backend, idle_timeout_seconds=0.2)
        assert furu.create(SlurmEndToEndLeaf(value=8), on=[other]) == "8:100"
        # The worker now waits as that script asked, then the manager ends it.
        log = worker_dir / "100_0.log"
        deadline = time.monotonic() + 30
        while "manager closed the connection; exiting" not in log.read_text():
            assert time.monotonic() < deadline
            time.sleep(0.05)

    argv = _sbatch_records(record_file)[0]["argv"]
    assert argv[:2] == ["--parsable", "--array=0-0"]
    assert f"--chdir={worker_dir}" in argv
    assert f"--job-name=f-{backend.pool_key.removeprefix('slurm:')}" in argv
    # The worker's output is all that the manager's folder holds of it.
    assert [path.name for path in worker_dir.iterdir()] == ["100_0.log"]


class SlurmMixLeaf(furu.Spec):
    """Ends once ``others`` more jobs of its mix run beside it."""

    gpus: int
    meet: str
    others: int
    value: int = 0

    def runs_on(self, worker: Worker) -> bool:
        return worker.gpus >= self.gpus

    def create(self) -> str:
        (Path(self.meet) / f"{self.gpus}_{self.value}").touch()
        deadline = time.monotonic() + 30
        while len(list(Path(self.meet).iterdir())) <= self.others:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        return os.environ["SLURM_JOB_ID"]


def test_one_allocation_runs_a_changing_mix_of_job_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_file, _active_file = _install_fake_slurm(tmp_path, monkeypatch)
    monkeypatch.setenv("FURU_FAKE_SLURM_LAUNCH", "1")
    monkeypatch.setattr(run_module, "_prepare_snapshot", lambda _: CodeLocation.here())
    address = tmp_path / "manager" / "address.json"
    monkeypatch.setattr(
        run_module,
        "_connect_to_manager",
        lambda: connect(json.loads(address.read_text())["url"], max_size=None),
    )
    backend = _slurm_backend(
        max_workers=1,
        resources=SlurmResources(cpus_per_worker=4, gpus=4, memory=MemoryPerNode(4)),
        job_sizes=tuple(Worker(cpus=n, gpus=n, memory_gib=n) for n in (1, 2)),
    )

    def mix(name: str, *gpus: int) -> list[SlurmMixLeaf]:
        (meet := tmp_path / name).mkdir()
        return [
            SlurmMixLeaf(gpus=n, meet=str(meet), others=len(gpus) - 1, value=value)
            for value, n in enumerate(gpus)
        ]

    with Manager.serve(
        listen_host="127.0.0.1",
        connect_host="127.0.0.1",
        manager_dir=tmp_path / "manager",
    ):
        # Every job of a mix waits for the rest of it, so they ran at once.
        for objs in (
            mix("even", 1, 1, 1, 1),
            mix("mixed", 2, 1, 1),
            mix("one", 4),
        ):
            assert furu.create(objs, on=[backend]) == ["100"] * len(objs)

    assert len(_sbatch_records(record_file)) == 1
    steps = [r["argv"] for r in _read_records(record_file) if r["executable"] == "srun"]
    asked = Counter(arg for argv in steps for arg in argv if arg.startswith("--gpus="))
    assert asked == {"--gpus=1": 6, "--gpus=2": 1, "--gpus=4": 1}


# --- fake Slurm ----------------------------------------------------------------------


def _install_fake_slurm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record_file = tmp_path / "slurm-records.jsonl"
    active_file = tmp_path / "active-jobs.txt"
    counter_file = tmp_path / "next-job-id.txt"
    active_file.write_text("")
    counter_file.write_text("100")

    monkeypatch.setenv("FURU_FAKE_SLURM_RECORD_FILE", str(record_file))
    monkeypatch.setenv("FURU_FAKE_SLURM_ACTIVE_FILE", str(active_file))
    monkeypatch.setenv("FURU_FAKE_SLURM_COUNTER_FILE", str(counter_file))
    monkeypatch.setenv(
        "PATH",
        f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
    )

    _write_executable(
        bin_dir / "sbatch",
        """
        import json
        import os
        import sys

        record_file = os.environ["FURU_FAKE_SLURM_RECORD_FILE"]
        active_file = os.environ["FURU_FAKE_SLURM_ACTIVE_FILE"]
        counter_file = os.environ["FURU_FAKE_SLURM_COUNTER_FILE"]

        # With no script named, sbatch reads it from stdin.
        script = sys.stdin.read()
        with open(record_file, "a", encoding="utf-8") as file:
            file.write(
                json.dumps(
                    {
                        "executable": "sbatch",
                        "argv": sys.argv[1:],
                        "script": script,
                    }
                )
                + "\\n"
            )
        if "--partition=refused" in sys.argv:
            sys.exit("sbatch: error: Batch job submission failed")

        with open(counter_file, encoding="utf-8") as file:
            job_id = int(file.read())
        with open(counter_file, "w", encoding="utf-8") as file:
            file.write(str(job_id + 1))

        array_args = [arg for arg in sys.argv[1:] if arg.startswith("--array=0-")]
        array_end = int(array_args[-1].removeprefix("--array=0-")) if array_args else None
        task_ids = range(array_end + 1) if array_end is not None else [None]
        with open(active_file, "a", encoding="utf-8") as file:
            for task_id in task_ids:
                file.write(
                    f"{job_id}_{task_id}\\n" if task_id is not None else f"{job_id}\\n"
                )

        if os.environ.get("FURU_FAKE_SLURM_LAUNCH"):
            # Start each worker for real, as Slurm would on a compute node.
            import subprocess

            (output,) = [
                arg.removeprefix("--output=")
                for arg in sys.argv[1:]
                if arg.startswith("--output=")
            ]
            for task_id in task_ids:
                env = dict(os.environ, SLURM_JOB_ID=str(job_id))
                name = str(job_id)
                if task_id is not None:
                    env.update(
                        SLURM_ARRAY_JOB_ID=str(job_id), SLURM_ARRAY_TASK_ID=str(task_id)
                    )
                    name = f"{job_id}_{task_id}"
                log = output.replace("%A_%a", name).replace("%j", name)
                subprocess.Popen(
                    ["bash", "-c", script],
                    env=env,
                    stdout=open(log, "a"),
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

        print(f"{job_id};cluster")
        """,
    )
    _write_executable(
        bin_dir / "squeue",
        """
        import json
        import os
        import sys

        record_file = os.environ["FURU_FAKE_SLURM_RECORD_FILE"]
        active_file = os.environ["FURU_FAKE_SLURM_ACTIVE_FILE"]

        with open(record_file, "a", encoding="utf-8") as file:
            file.write(json.dumps({"executable": "squeue", "argv": sys.argv[1:]}) + "\\n")

        requested_jobs = set()
        for index, arg in enumerate(sys.argv[1:]):
            if arg == "--jobs":
                requested_jobs.update(sys.argv[index + 2].split(","))
            elif arg.startswith("--jobs="):
                requested_jobs.update(arg.removeprefix("--jobs=").split(","))

        show_array_tasks = "--array" in sys.argv[1:]

        active_jobs = {}
        with open(active_file, encoding="utf-8") as file:
            for line in file:
                # The controller remembers ended jobs too; --states=all lists them.
                active_job, _, state = line.strip().partition(" ")
                if active_job:
                    active_jobs[active_job] = state.partition(" ")[0] or "RUNNING"

        for active_job, state in sorted(active_jobs.items()):
            job_id, separator, task_spec = active_job.partition("_")
            if job_id not in requested_jobs:
                continue
            if not (show_array_tasks and separator):
                print(f"{job_id} {state}")
            elif task_spec.startswith("["):
                # Real squeue --array expands still-queued tasks one per line.
                for part in task_spec.strip("[]").partition("%")[0].split(","):
                    start, dash, end = part.partition("-")
                    task_ids = range(int(start), int(end) + 1) if dash else [int(start)]
                    for task_id in task_ids:
                        print(f"{job_id}_{task_id} {state}")
            else:
                print(f"{job_id}_{task_spec} {state}")
        """,
    )
    _write_executable(
        bin_dir / "srun",
        """
        import json
        import os
        import sys

        with open(os.environ["FURU_FAKE_SLURM_RECORD_FILE"], "a") as file:
            file.write(json.dumps({"executable": "srun", "argv": sys.argv[1:]}) + "\\n")
        command = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
        start = sys.argv.index(command[0])
        os.execv(command[0], sys.argv[start:])
        """,
    )
    _write_executable(bin_dir / "scontrol", 'print("ClusterName             = fake")')
    _write_executable(
        bin_dir / "scancel",
        """
        import json
        import os
        import sys

        record_file = os.environ["FURU_FAKE_SLURM_RECORD_FILE"]
        active_file = os.environ["FURU_FAKE_SLURM_ACTIVE_FILE"]

        with open(record_file, "a", encoding="utf-8") as file:
            file.write(json.dumps({"executable": "scancel", "argv": sys.argv[1:]}) + "\\n")

        cancelled_jobs = set(sys.argv[1:])
        with open(active_file, encoding="utf-8") as file:
            active_jobs = [
                line
                for line in file.read().splitlines()
                if line.split(maxsplit=1)[0] not in cancelled_jobs
                and line.split(maxsplit=1)[0].partition("_")[0] not in cancelled_jobs
            ]
        with open(active_file, "w", encoding="utf-8") as file:
            file.write("".join(f"{line}\\n" for line in sorted(active_jobs)))
        """,
    )

    return record_file, active_file


def _write_executable(path: Path, source: str) -> None:
    path.write_text(f"#!{sys.executable}\n{textwrap.dedent(source).lstrip()}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _read_records(record_file: Path) -> list[dict[str, Any]]:
    if not record_file.exists():
        return []
    return [json.loads(line) for line in record_file.read_text().splitlines()]


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)
