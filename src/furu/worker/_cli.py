"""A Slurm worker: ``python -m furu.worker._cli``, with nothing on its command line."""

import json
import os
import time
from pathlib import Path

from websockets.exceptions import InvalidHandshake
from websockets.sync.client import ClientConnection, connect

from furu.logging import get_logger
from furu.worker.loop import worker_loop

# The file the running manager publishes its URL and token in, read again
# whenever the worker looks for a manager, as it can outlive the one that
# queued it; and this worker's path there, "/workers/<pool>/<job id>".
MANAGER_ADDRESS_ENV_VAR = "_FURU_MANAGER_ADDRESS"
WORKER_PATH_ENV_VAR = "_FURU_WORKER_PATH"
# How long a worker without a manager looks for one, and how often.
_FIND_MANAGER_S = 60.0
_RETRY_INTERVAL_S = 3.0


def slurm_worker(address: Path, path: str) -> None:
    """Work for the running manager, and for the next one if it goes away."""
    logger = get_logger(path.rpartition("/")[2])
    while (connection := _find_manager(address, path)) is not None:
        if not worker_loop(connection):
            return
        logger.info("lost the manager; looking for the next one")
    logger.info("no manager answered for %.0f s; exiting", _FIND_MANAGER_S)


def _find_manager(address: Path, path: str) -> ClientConnection | None:
    deadline = time.monotonic() + _FIND_MANAGER_S
    while time.monotonic() < deadline:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            return connect(url + path, max_size=None)
        except (OSError, ValueError, InvalidHandshake):  # not up yet
            time.sleep(_RETRY_INTERVAL_S)
    return None


if __name__ == "__main__":
    slurm_worker(
        Path(os.environ[MANAGER_ADDRESS_ENV_VAR]), os.environ[WORKER_PATH_ENV_VAR]
    )
