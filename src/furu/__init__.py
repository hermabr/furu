from importlib.metadata import version

from furu._batched import batched
from furu.core import Creates, Missing, Spec
from furu.dependencies import dependency
from furu.execution.load_or_create import build, create, load_existing
from furu.logging import get_logger
from furu.migration.steps import (
    Added,
    MigrationStep,
    MovedFrom,
    Renamed,
)
from furu.provenance import submitting_repo_root
from furu.ranks import run_ranks
from furu.resources import Worker
from furu.result.codec import Codec
from furu.serializer.registry import Serializer
from furu.spec_metadata import Metadata, Throttle
from furu.storage.directory import SpecDirectory
from furu.utils import _install_main_module_alias

_install_main_module_alias()

__version__ = version("furu")

__all__ = [
    "Added",
    "Codec",
    "Creates",
    "Metadata",
    "MigrationStep",
    "Missing",
    "MovedFrom",
    "Renamed",
    "Serializer",
    "Spec",
    "SpecDirectory",
    "Throttle",
    "Worker",
    "__version__",
    "batched",
    "build",
    "create",
    "dependency",
    "get_logger",
    "load_existing",
    "run_ranks",
    "submitting_repo_root",
]
