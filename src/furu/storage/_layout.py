import errno
import os
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path

from furu.utils import _hash_dict_deterministically

# A class folder {storage}/{class name}/{class part} holds schema.ndjson,
# attempts/, data/, one folder per code version, and remembered/ when the class
# has a @furu.dependency(remember=True) method. The class name is one path
# component, so the folders under it are exactly its class parts.
#
#   attempts/<run>/<owner>/   the working folder of a run in progress, named for
#                             who holds it (see attempt_lock); nothing else is
#                             in attempts/<run>/
#   attempts/.<kind>__<tok>/  a folder on its way in or out: never a run
#   <code version>/trace.json which code its runs ran; "fixed" has none
#   <code version>/runs/<run> a published run, which never changes again
#   data/<run>__<uid>/        a run's data folder, made when its create() first
#                             asks for it; it never moves
#   remembered/               what such methods returned, a file per launch
#
# A working folder is renamed into runs/ under its run's name, so both share
# the run layout below. A run holds one row per spec: the specs of one batch,
# or the one spec of a class without @furu.batched. Its data is a link to the
# run's folder in data/, relative and three folders up, which resolves from
# attempts/<run>/<owner>/ and from <code version>/runs/<run>/ alike: files
# there keep their paths across retries and publishing.

FIXED = "fixed"
REMEMBERED = "remembered"
# Starts the name of a run with more than one row; a spec hash is hex only.
BATCH = "batch-"


def run_name(spec_hashes: Sequence[str]) -> str:
    """A run is named by the hashes of its specs in row order.

    One spec's run has that spec's own hash, so it is found by name. A batch's
    name starts with BATCH, so a listing tells the two apart.
    """
    if len(spec_hashes) == 1:
        return spec_hashes[0]
    return BATCH + _hash_dict_deterministically(list(spec_hashes))


def attempts_dir_in(class_dir: Path) -> Path:
    return class_dir / "attempts"


def attempt_parent_in(class_dir: Path, run: str) -> Path:
    """The folder that holds the run's working folder, and nothing else."""
    return attempts_dir_in(class_dir) / run


def list_names(folder: Path) -> list[str]:
    """The names in a folder as the file server has them now; none if it is not there."""
    missing = (errno.ENOENT, errno.ESTALE)
    try:
        return os.listdir(folder)
    except OSError as exc:
        if exc.errno not in missing:
            raise
    # A machine remembers for up to a minute that a folder was not there.
    # Listing the folder above it makes it look again, so list from the
    # storage root down: another machine may just have made this one.
    for above in reversed(folder.parents[:4]):
        with suppress(OSError):
            os.listdir(above)
    try:
        return os.listdir(folder)
    except OSError as exc:
        if exc.errno not in missing:
            raise
        return []


def version_dirs_in(class_dir: Path) -> list[Path]:
    """The class's code-version folders: not attempts/, data/, remembered/ or the schema files."""
    return [
        class_dir / name
        for name in sorted(list_names(class_dir))
        if name not in ("attempts", "data", REMEMBERED) and "." not in name
    ]


def remembered_dir_in(class_dir: Path) -> Path:
    return class_dir / REMEMBERED


def trace_path_in(version_dir: Path) -> Path:
    return version_dir / "trace.json"


def runs_dir_in(version_dir: Path) -> Path:
    return version_dir / "runs"


def run_dir_in(version_dir: Path, run: str) -> Path:
    return runs_dir_in(version_dir) / run


def events_path_in(run_dir: Path) -> Path:
    return run_dir / "events.jsonl"


def log_path_in(run_dir: Path) -> Path:
    return run_dir / "log"


def data_dir_in(run_dir: Path) -> Path:
    """The run's link to its data folder; a folder of its own in older runs."""
    return run_dir / "data"


def data_target_in(run_dir: Path) -> Path | None:
    """The folder the run's data link points to, if it has one.

    Followed one hop by hand, not resolved: resolving would also rewrite the
    mount's own links, such as /afs to /sphinx.
    """
    link = data_dir_in(run_dir)
    if not link.is_symlink():
        return None
    return Path(os.path.normpath(run_dir / os.readlink(link)))


def scratch_dir_in(run_dir: Path) -> Path:
    return run_dir / "scratch"


def result_dir_in(run_dir: Path) -> Path:
    return run_dir / "result"


def trace_log_path_in(run_dir: Path) -> Path:
    return run_dir / "trace.log"


def schema_path_in(class_dir: Path) -> Path:
    return class_dir / "schema.ndjson"


def schema_lock_path_in(class_dir: Path) -> Path:
    return class_dir / "schema.lock"


def execution_log_path_in(executor_dir: Path) -> Path:
    return executor_dir / "execution.log"
