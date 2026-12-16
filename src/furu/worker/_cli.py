"""A Slurm worker keeps its pool and job id across manager restarts."""

import json
import os
import time
from pathlib import Path

from websockets.exceptions import InvalidHandshake, InvalidURI
from websockets.sync.client import ClientConnection, connect

from furu.logging import get_logger
from furu.worker.loop import worker_loop

MANAGER_ADDRESS_ENV_VAR = "_FURU_MANAGER_ADDRESS"
WORKER_ENV_VAR = "_FURU_WORKER"
_FIND_MANAGER_S = 60.0
_RETRY_INTERVAL_S = 3.0


def _connect(address: Path, name: str) -> ClientConnection:
    deadline = time.monotonic() + _FIND_MANAGER_S
    while True:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            return connect(f"{url}/workers/{name}", max_size=None)
        except (OSError, ValueError, KeyError, InvalidHandshake, InvalidURI):
            # Address being rewritten, or still pointing at the old manager.
            if time.monotonic() >= deadline:
                raise TimeoutError(f"no manager answered at {address}") from None
            time.sleep(_RETRY_INTERVAL_S)


def run_slurm_worker(address: Path, name: str) -> None:
    while worker_loop(_connect(address, name)):
        get_logger(name.rpartition("/")[2]).info("lost the manager, reconnecting")


if __name__ == "__main__":
    run_slurm_worker(
        Path(os.environ[MANAGER_ADDRESS_ENV_VAR]), os.environ[WORKER_ENV_VAR]
    )
