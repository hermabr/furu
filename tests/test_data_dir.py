"""A run's data folder lives in {class_dir}/data/ and never moves: paths into
it stay valid across retries, publishing, and moving the whole store."""

import contextvars
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from runs import run_of, working_folder

from furu import Metadata, Spec
from furu.core import attempt_parent
from furu.storage._layout import data_dir_in, data_target_in

# Whether the next Flaky.create() fails, and the data folder each one got.
_fail: list[bool] = []
_seen: list[Path] = []


class Flaky(Spec):
    name: str

    def create(self) -> dict[str, object]:
        data = self.directory.data
        _seen.append(data)
        if not (data / "weights").exists():
            (data / "weights").write_text("w", encoding="utf-8")
            (data / "latest").symlink_to(data / "weights")  # absolute
        if _fail and _fail.pop(0):
            raise RuntimeError("preempted")
        assert self.directory.data == data
        return {"path": data / "weights", "text": str(data / "latest")}


def test_data_keeps_its_path_across_retries_and_publish() -> None:
    obj = Flaky(name="retried")
    _fail[:], _seen[:] = [True], []
    with pytest.raises(RuntimeError, match="preempted"):
        obj.create()
    assert data_target_in(working_folder(obj)) == _seen[0]

    result = obj.create()

    data = _seen[0]
    assert _seen == [data, data]
    assert data.parent == obj._class_dir / "data"
    assert data.name.startswith(f"{obj._artifact_hash}__")
    assert (
        result
        == obj.load_existing()
        == {
            "path": data / "weights",
            "text": str(data / "latest"),
        }
    )
    assert Path(str(result["text"])).read_text(encoding="utf-8") == "w"
    assert data_target_in(run_of(obj)) == data
    assert (data_dir_in(run_of(obj)) / "weights").read_text(encoding="utf-8") == "w"
    assert not attempt_parent([obj]).exists()


def test_delete_removes_the_data_of_the_run_and_of_its_working_folder() -> None:
    done, failed = Flaky(name="done"), Flaky(name="failed")
    _fail[:] = [False, True]
    done.create()
    with pytest.raises(RuntimeError, match="preempted"):
        failed.create()
    assert len(os.listdir(done._class_dir / "data")) == 2

    assert done.delete(mode="force")
    assert failed.delete(mode="force")

    assert os.listdir(done._class_dir / "data") == []


_store: list[Path] = []


class Moved(Spec):
    def metadata(self) -> Metadata:
        return Metadata(storage=_store[0])

    def create(self) -> Path:
        path = self.directory.data / "out.txt"
        path.write_text("moved", encoding="utf-8")
        return path


def test_a_path_result_loads_from_a_store_that_was_moved(tmp_path: Path) -> None:
    _store[:] = [tmp_path / "before"]
    Moved().create()
    shutil.move(tmp_path / "before", tmp_path / "after")
    _store[:] = [tmp_path / "after"]

    path = Moved().load_existing()

    assert path.is_relative_to(tmp_path / "after")
    assert path.read_text(encoding="utf-8") == "moved"


class ThreadedData(Spec):
    def create(self) -> list[Path]:
        barrier = threading.Barrier(4)

        def fetch() -> Path:
            barrier.wait()
            return self.directory.data

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, fetch) for _ in range(4)
            ]
            return [f.result() for f in futures]


def test_concurrent_first_data_access_returns_one_folder() -> None:
    obj = ThreadedData()

    paths = obj.create()

    assert len(set(paths)) == 1
    assert os.listdir(obj._class_dir / "data") == [paths[0].name]
