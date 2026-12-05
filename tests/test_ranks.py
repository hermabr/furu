import json
import os
import re
import signal
import threading
import time
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path

import pytest
from rank_objects import (
    BuildsInRank,
    Leaf,
    Ranked,
    Sleeps,
    environment,
    fail,
    load,
    write_pid,
)
from runs import ends_of, log_of, run_of
from tracedrepo import Repo

import furu
from furu.config import get_config
from furu.dependencies import creating
from furu.storage._layout import data_dir_in, log_path_in, trace_path_in
from furu.testing import override_config
from furu.worker.backends.local import LocalThreadWorkerBackend
from furu.worker.execute import ChildSlot


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_for(paths: Iterable[Path]) -> list[int]:
    paths = list(paths)
    deadline = time.monotonic() + 30
    while not all(path.exists() for path in paths):
        assert time.monotonic() < deadline, "ranks did not start"
        time.sleep(0.01)
    return [int(path.read_text()) for path in paths]


def _all_dead(pids: Iterable[int]) -> bool:
    deadline = time.monotonic() + 5
    while any(map(_alive, pids)) and time.monotonic() < deadline:
        time.sleep(0.01)
    return not any(map(_alive, pids))


@pytest.mark.parametrize("n", [0, -1, True, 2.0, "2"])
def test_n_must_be_a_positive_int(n: object) -> None:
    with pytest.raises(ValueError, match="number of ranks >= 1"):
        furu.run_ranks(n, environment, 1)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("n", [1, 3])
def test_returns_rank_0s_result_with_the_rank_environment(n: int) -> None:
    result = furu.run_ranks(n, environment, 4, offset=2)

    assert result["answer"] == 42
    assert result["pid"] != os.getpid()
    assert result["RANK"] == result["LOCAL_RANK"] == "0"
    assert result["WORLD_SIZE"] == result["LOCAL_WORLD_SIZE"] == str(n)
    assert result["MASTER_ADDR"] == "127.0.0.1"
    assert 0 < int(str(result["MASTER_PORT"])) < 65536


def test_every_rank_runs(tmp_path: Path) -> None:
    furu.run_ranks(3, write_pid, str(tmp_path))

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "rank0",
        "rank1",
        "rank2",
    ]


@pytest.mark.parametrize("on_workers", [False, True])
@pytest.mark.parametrize("n", [1, 2])
def test_a_create_runs_its_bound_method_on_ranks(n: int, on_workers: bool) -> None:
    spec = Ranked(n=n, dep=Leaf(value=7 + 10 * n + on_workers))
    on = [LocalThreadWorkerBackend()] if on_workers else None

    result = furu.create(spec, on=on)

    assert result["answer"] == 30 + spec.dep.value
    assert result["loaded"] == spec.dep.value
    assert result["WORLD_SIZE"] == str(n)
    assert result["root"] == str(furu.submitting_repo_root())
    # Each rank wrote into the run's folder with self.directory.
    data = data_dir_in(run_of(spec))
    assert sorted(path.name for path in data.iterdir()) == [
        f"rank{rank}" for rank in range(n)
    ]
    log = log_of(spec)
    for rank in range(n):
        tag = f" rank{rank} " if n > 1 else " "
        assert re.search(rf"^\S+ I{tag}hello from rank {rank}", log, re.MULTILINE)
        # On a worker prints land in the log too; in-process on the terminal.
        assert (f"print from rank {rank}" in log) == on_workers


def test_loads_in_rank_0_are_the_callers(tmp_path: Path) -> None:
    dep = Leaf(value=5)
    dep.create()
    seen: list[tuple[Path, list[str]]] = []

    with creating(
        specs=frozenset({"some:spec"}),
        on_load=lambda run, specs: seen.append((run, [s.object_id for s in specs])),
    ):
        assert furu.run_ranks(2, load, dep) == 5

    assert seen == [(run_of(dep), [dep.object_id])]


@pytest.mark.parametrize("on_workers", [False, True])
def test_a_rank_cannot_build_a_missing_spec(on_workers: bool) -> None:
    on = [LocalThreadWorkerBackend()] if on_workers else None
    no_retries = get_config().model_copy(update={"max_retries_per_object": 0})
    with pytest.raises(RuntimeError) as caught, override_config(no_retries):
        furu.create(BuildsInRank(), on=on)

    assert "Call its create() before furu.run_ranks()" in str(caught.value)
    assert not Leaf(value=404).done
    (end,) = ends_of(BuildsInRank())
    assert end["outcome"] == "failed"
    assert end["error"].startswith("RuntimeError: rank 0 of 1 exited with code 1")


@pytest.mark.parametrize("how", ["raise", "kill", "fork"])
def test_one_failed_rank_kills_the_others_at_once(tmp_path: Path, how: str) -> None:
    started = time.monotonic()
    with pytest.raises(RuntimeError) as caught:
        furu.run_ranks(3, fail, str(tmp_path), how, 1)

    assert time.monotonic() - started < 30  # the others sleep 60 s
    message = str(caught.value)
    if how == "raise":
        assert message == "rank 1 of 3 exited with code 1: ValueError: boom"
    else:
        assert message == "rank 1 of 3 was killed by signal 9 (SIGKILL)"
    others = _wait_for([tmp_path / "rank0", tmp_path / "rank2"])
    helper = [tmp_path / "helper"] if how == "fork" else []
    pids = others + [int(path.read_text()) for path in helper]
    try:
        assert _all_dead(pids)
    finally:
        for pid in pids:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def test_a_failed_rank_logs_its_traceback_in_the_run_log(tmp_path: Path) -> None:
    folder = tmp_path / "pids"
    folder.mkdir()

    with (
        pytest.raises(RuntimeError, match="rank 1 of 2 exited with code 1"),
        creating(specs=frozenset({"some:spec"}), attempt_dir=tmp_path),
    ):
        furu.run_ranks(2, fail, str(folder), "raise", 1)

    log = log_path_in(tmp_path).read_text()
    assert re.search(
        r"^\S+ E rank1 rank 1 failed\n(    .*\n)*    ValueError: boom$",
        log,
        re.MULTILINE,
    )


def test_a_worker_kill_takes_down_every_rank(tmp_path: Path) -> None:
    from test_worker_subprocess import _run

    slot = ChildSlot(worker="w0")
    results = []
    job = threading.Thread(
        target=lambda: results.append(_run(slot, Sleeps(folder=str(tmp_path))))
    )
    job.start()
    try:
        pids = _wait_for([tmp_path / "rank0", tmp_path / "rank1"])
        slot.kill()
        job.join(timeout=10)
        assert results, "the worker waited on a rank"
        assert results[0].error.endswith(
            "subprocess died: killed by signal 9 (SIGKILL)"
        )
        assert _all_dead(pids)
    finally:
        for path in tmp_path.glob("rank?"):
            with suppress(ProcessLookupError):
                os.kill(int(path.read_text()), signal.SIGKILL)
        job.join()
        slot.close()


def test_ctrl_c_kills_every_rank(tmp_path: Path) -> None:
    paths = [tmp_path / "rank0", tmp_path / "rank1"]
    pids: list[int] = []

    def interrupt() -> None:
        pids.extend(_wait_for(paths))
        os.kill(os.getpid(), signal.SIGINT)

    interrupter = threading.Thread(target=interrupt)
    interrupter.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            furu.run_ranks(2, write_pid, str(tmp_path), sleep=60)
    finally:
        interrupter.join()
    assert _all_dead(pids)


TRACED = """\
import furu

from PKG.helper import work
from PKG.upstream import Upstream


class Ranked(furu.Spec):
    name: str

    def metadata(self) -> furu.Metadata:
        return furu.Metadata(code_version="traced")

    @furu.dependency
    def upstream(self) -> Upstream:
        return Upstream()

    def create(self) -> int:
        return furu.run_ranks(2, work, self.upstream)
"""

HELPER = """\
def work(upstream):
    return upstream.load_existing() * 2


def unused():
    return 0
"""

UPSTREAM = """\
import furu


class Upstream(furu.Spec):
    def metadata(self) -> furu.Metadata:
        return furu.Metadata(code_version="traced")

    def create(self) -> int:
        return 5
"""


def test_code_only_rank_0_runs_is_traced(repo: Repo) -> None:
    repo.write("helper.py", HELPER)
    repo.write("upstream.py", UPSTREAM)
    repo.write("ranked.py", TRACED)
    module = repo.load("ranked")
    spec = module.Ranked(name="a")

    assert spec.create() == 10

    version = run_of(spec).parent.parent
    trace = json.loads(trace_path_in(version).read_text())
    assert trace["code"][f"{repo.package}/helper.py"]["ran"] == ["work"]
    upstream = run_of(module.Upstream()).parent.parent
    assert trace["built_on"] == [str(upstream.relative_to(upstream.parents[2]))]

    # Code no rank ran keeps the result.
    repo.edit("helper.py", "return 0", "return 1")
    assert repo.load("ranked").Ranked(name="a").done

    repo.edit("helper.py", "* 2", "* 3")
    spec = repo.load("ranked").Ranked(name="a")
    assert not spec.done
    assert spec.create() == 15
    assert run_of(spec).parent.parent != version
