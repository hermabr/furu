"""A Slurm worker: ``python -m furu.worker._cli``, with nothing on its command line."""

import json
import os
import time
from pathlib import Path

from websockets.exceptions import InvalidHandshake
from websockets.sync.client import ClientConnection, connect

from furu.logging import get_logger
from furu.worker.loop import worker_loop

# The file the running manager publishes its URL in, and this worker's
# "<pool>/<worker>".
MANAGER_ADDRESS_ENV_VAR = "_FURU_MANAGER_ADDRESS"
WORKER_ENV_VAR = "_FURU_WORKER"

# How long a Slurm worker keeps its allocation with nobody to work for: no
# manager, or one that no script has asked for its pool yet. A manager that is
# itself a Slurm job was seen to take over 5 minutes to come back.
ORPHAN_TIMEOUT_S = 600.0
_RETRY_INTERVAL_S = 3.0


def run_slurm_worker(address: Path, name: str) -> None:
    """Run jobs as ``name``, ``<pool>/<worker>``, until a manager has no more.

    ``address`` is where the running manager publishes its URL. A worker whose
    manager goes away keeps its Slurm job and works for the next one.
    """
    while worker_loop(_find_manager(address, name)):
        time.sleep(_RETRY_INTERVAL_S)


def _find_manager(address: Path, name: str) -> ClientConnection:
    logger = get_logger(name.rpartition("/")[2])
    deadline = time.monotonic() + ORPHAN_TIMEOUT_S
    waiting = False
    while True:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            connection = connect(f"{url}/workers/{name}", max_size=None)
            logger.info("connected to the manager at %s", url.rpartition("@")[2])
            return connection
        except (OSError, ValueError, InvalidHandshake) as exc:  # not up yet
            # Raised, so that Slurm reports the worker as failed: a pool whose
            # workers cannot reach the manager is broken, not out of work.
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"no furu manager answered at {address} for {ORPHAN_TIMEOUT_S:.0f}s"
                ) from exc
            if not waiting:
                waiting = True
                logger.info(
                    "waiting for a furu manager · %s",
                    type(exc).__name__,
                    extra={"path": address},
                )
        time.sleep(_RETRY_INTERVAL_S)


if __name__ == "__main__":
    run_slurm_worker(
        Path(os.environ[MANAGER_ADDRESS_ENV_VAR]), os.environ[WORKER_ENV_VAR]
    )
