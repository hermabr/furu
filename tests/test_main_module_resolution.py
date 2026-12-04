from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from gitrepo import init_repo

from furu.utils import (
    _install_main_module_alias,
    fully_qualified_name,
    resolve_fully_qualified_name,
)


def _write_uv_project(path: Path) -> None:
    """Make path a locked uv project; init_repo then commits it, since furu
    only runs committed, pushed code."""
    (path / "pyproject.toml").write_text(
        '[project]\nname = "scratch"\nversion = "0"\nrequires-python = ">=3.12"\n',
        encoding="utf-8",
    )
    (path / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    subprocess.run(["uv", "lock"], cwd=path, check=True, capture_output=True)


@contextmanager
def _simulated_python_m_main(
    monkeypatch: pytest.MonkeyPatch, *, spec_name: str
) -> Generator[ModuleType]:
    main = sys.modules["__main__"]
    parent_name = spec_name.rpartition(".")[0]
    parent = ModuleType(parent_name)

    monkeypatch.setattr(
        main,
        "__spec__",
        SimpleNamespace(name=spec_name),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, parent_name, parent)
    try:
        yield parent
    finally:
        if sys.modules.get(spec_name) is main:
            del sys.modules[spec_name]


def test_install_main_module_alias_registers_spec_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = sys.modules["__main__"]

    with _simulated_python_m_main(
        monkeypatch, spec_name="furu_alias_lib.data"
    ) as parent:
        _install_main_module_alias()

        assert sys.modules["furu_alias_lib.data"] is main
        assert parent.data is main
        assert importlib.import_module("furu_alias_lib.data") is main


def test_install_main_module_alias_keeps_existing_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing = ModuleType("furu_alias_existing.data")

    with _simulated_python_m_main(monkeypatch, spec_name="furu_alias_existing.data"):
        monkeypatch.setitem(sys.modules, "furu_alias_existing.data", existing)
        _install_main_module_alias()

        assert sys.modules["furu_alias_existing.data"] is existing


def test_fully_qualified_name_round_trips_to_identical_main_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = sys.modules["__main__"]
    main_type = type("MainThing", (), {"__module__": "__main__"})

    with _simulated_python_m_main(monkeypatch, spec_name="furu_alias_rt.data"):
        monkeypatch.setattr(main, "MainThing", main_type, raising=False)
        _install_main_module_alias()

        assert fully_qualified_name(main_type) == "furu_alias_rt.data.MainThing"
        assert resolve_fully_qualified_name("furu_alias_rt.data.MainThing") is main_type


def test_main_without_spec_name_is_not_serializable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = sys.modules["__main__"]
    main_type = type("ScriptThing", (), {"__module__": "__main__"})

    monkeypatch.setattr(main, "__spec__", None, raising=False)

    with pytest.raises(ValueError, match=r"__main__\.ScriptThing.*python -m"):
        fully_qualified_name(main_type)


def test_fully_qualified_name_rejects_local_classes() -> None:
    class LocalThing:
        pass

    with pytest.raises(ValueError, match="local classes"):
        fully_qualified_name(LocalThing)


def test_resolve_reads_a_name_the_way_python_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "furu_resolve_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("class Outer:\n    class Result: ...\n")
    # Shares the name of the class above; the class is what the name means.
    (package / "Outer.py").write_text("class Result: ...\n")
    (package / "deep.py").write_text("class Train:\n    class Result: ...\n")
    (package / "broken.py").write_text("import furu_resolve_missing_dependency\n")
    monkeypatch.syspath_prepend(tmp_path)
    for name in [m for m in sys.modules if m.startswith("furu_resolve_pkg")]:
        monkeypatch.delitem(sys.modules, name)

    deep = resolve_fully_qualified_name("furu_resolve_pkg.deep.Train.Result")
    assert deep.__qualname__ == "Train.Result"

    outer_result = importlib.import_module("furu_resolve_pkg").Outer.Result
    assert resolve_fully_qualified_name("furu_resolve_pkg.Outer.Result") is (
        outer_result
    )
    assert "furu_resolve_pkg.Outer" not in sys.modules

    with pytest.raises(ModuleNotFoundError, match="'furu_resolve_not_installed'"):
        resolve_fully_qualified_name("furu_resolve_not_installed.mod.Thing")
    with pytest.raises(ModuleNotFoundError, match="furu_resolve_missing_dependency"):
        resolve_fully_qualified_name("furu_resolve_pkg.broken.Thing")
    with pytest.raises(AttributeError, match="Gone"):
        resolve_fully_qualified_name("furu_resolve_pkg.deep.Train.Gone")


def test_python_m_main_objects_resolve_to_main_identity(tmp_path: Path) -> None:
    _write_uv_project(tmp_path)
    package_dir = tmp_path / "my_lib"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "data.py").write_text(
        """
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from collections.abc import Mapping

from furu import Metadata, Spec, plan
from furu.storage._layout import data_dir_in, scratch_dir_in
from furu.result.bundle import load_result_bundle, _save_result_bundle
from furu.result.codec import Codec


@dataclass(frozen=True)
class Payload:
    value: int


class MainCodec(Codec[bytes]):
    @classmethod
    def matches(cls, value: object) -> bool:
        return isinstance(value, bytes)

    @classmethod
    def save(cls, value: bytes, artifact_directory: Path) -> Mapping[str, object]:
        (artifact_directory / "data.bin").write_bytes(value)
        return {}

    @classmethod
    def load(
        cls, metadata: Mapping[str, object], artifact_directory: Path
    ) -> bytes:
        return (artifact_directory / "data.bin").read_bytes()


class Adder(Spec):
    a: int
    b: int

    def metadata(self) -> Metadata:
        return Metadata(storage=Path("store"))

    def create(self) -> Payload:
        return Payload(self.a + self.b)


if __name__ == "__main__":
    import importlib
    import sys

    reimported = importlib.import_module("my_lib.data")

    obj = Adder(a=1, b=2)
    lines = list(plan.lines([obj]))
    line_loaded = plan.Specs(lines)[obj.object_id]
    first = obj.create()
    second = obj.create()

    payload_bundle = Path("payload-bundle")
    _save_result_bundle(
        [Payload(9)],
        payload_bundle,
        spec_classes=[Adder],
        data_dir=data_dir_in(payload_bundle.parent),
        scratch_dir=scratch_dir_in(payload_bundle.parent),
        label="Payload",
    )
    (payload_loaded,) = load_result_bundle(
        payload_bundle,
        [0],
        data_dir=data_dir_in(payload_bundle.parent),
        spec_classes=[Adder],
    )

    codec_bundle = Path("codec-bundle")
    _save_result_bundle(
        [b"abc"],
        codec_bundle,
        spec_classes=[Adder],
        data_dir=data_dir_in(codec_bundle.parent),
        scratch_dir=scratch_dir_in(codec_bundle.parent),
        label="bytes",
    )
    (codec_loaded,) = load_result_bundle(
        codec_bundle,
        [0],
        data_dir=data_dir_in(codec_bundle.parent),
        spec_classes=[Adder],
    )

    print(
        json.dumps(
            {
                "line_loaded_same_class": type(line_loaded) is Adder,
                "line_spec": lines[0]["spec"].partition(":")[0],
                "codec_loaded": codec_loaded.decode(),
                "first_same_payload_class": type(first) is Payload,
                "fqn": obj._stored_name,
                "object_id_startswith_fqn": obj.object_id.startswith(
                    "my_lib.data.Adder:"
                ),
                "payload_loaded_same_class": type(payload_loaded) is Payload,
                "reimport_is_running_main": reimported is sys.modules["__main__"],
                "reimported_class_is_identical": reimported.Adder is Adder,
                "second_same_payload_class": type(second) is Payload,
            },
            sort_keys=True,
        )
    )
""".lstrip(),
        encoding="utf-8",
    )

    env = os.environ.copy()
    pythonpath = [
        str(Path(__file__).resolve().parents[1] / "src"),
        str(tmp_path),
    ]
    if existing := env.get("PYTHONPATH"):
        pythonpath.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    init_repo(tmp_path)

    result = subprocess.run(
        [sys.executable, "-m", "my_lib.data"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    output = json.loads(result.stdout.strip().splitlines()[-1])
    assert output == {
        "codec_loaded": "abc",
        "first_same_payload_class": True,
        "fqn": "my_lib.data.Adder",
        "line_loaded_same_class": True,
        "line_spec": "my_lib.data.Adder",
        "object_id_startswith_fqn": True,
        "payload_loaded_same_class": True,
        "reimport_is_running_main": True,
        "reimported_class_is_identical": True,
        "second_same_payload_class": True,
    }
