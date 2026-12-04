import secrets
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from furu.storage._layout import data_dir_in, data_target_in, scratch_dir_in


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
        """The run's data folder in {class_dir}/data/, the same path in every
        attempt and once published, so paths into it stay valid.

        Made on first use, with a link to it in the working folder.
        """
        if (target := data_target_in(self._base_dir)) is not None:
            return target
        class_dir = self._base_dir.parent.parent.parent
        name = f"{self._base_dir.parent.name}__{secrets.token_hex(8)}"
        target = class_dir / "data" / name
        target.mkdir(parents=True)
        try:
            data_dir_in(self._base_dir).symlink_to(Path("..", "..", "..", "data", name))
        except FileExistsError:
            target.rmdir()
            # Two threads in one create() may both ask for .data at once.
            if (existing := data_target_in(self._base_dir)) is not None:
                return existing
            raise
        except BaseException:
            target.rmdir()
            raise
        return target

    @property
    def scratch(self) -> Path:
        """Scratch space for ``create()``: kept across retries, deleted once
        codecs persist the result. Not cached, so accesses re-create it.
        """
        scratch_dir = scratch_dir_in(self._base_dir)
        scratch_dir.mkdir(exist_ok=True)
        return scratch_dir
