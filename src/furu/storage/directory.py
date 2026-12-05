import secrets
from contextlib import suppress
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from furu.storage._layout import data_dir_in, scratch_dir_in


@dataclass(frozen=True)
class SpecDirectory:
    """Where a create() keeps files.

    Neither the working folder's scratch nor its data link is made with the
    working folder as a parent. A process whose working folder was taken from
    it gets an error, where it would make the folder again under the old name.
    """

    _base_dir: Path

    @cached_property
    def data(self) -> Path:
        """The run's data folder in {class_dir}/data/, the same path across retries and publish."""
        name = f"{self._base_dir.parent.name}__{secrets.token_hex(8)}"
        with suppress(FileExistsError):
            (self._base_dir / "data").symlink_to(Path("..", "..", "..", "data", name))
        target = data_dir_in(self._base_dir)
        target.mkdir(parents=True, exist_ok=True)
        return target

    @property
    def scratch(self) -> Path:
        """Scratch space for ``create()``: kept across retries, deleted once
        codecs persist the result. Not cached, so accesses re-create it.
        """
        scratch_dir = scratch_dir_in(self._base_dir)
        scratch_dir.mkdir(exist_ok=True)
        return scratch_dir
