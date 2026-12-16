"""A Slurm worker keeps its identity across manager restarts."""

import json
import os
import time
from pathlib import Path

from websockets.exceptions import InvalidHandshake, InvalidURI
from websockets.frames import CloseCode

from furu.logging import get_logger
from furu.worker.loop import worker_loop

ADDRESS_ENV_VAR = "_FURU_MANAGER_ADDRESS"
WORKER_PATH_ENV_VAR = "_FURU_WORKER_PATH"

_RETRY_INTERVAL_S = 3.0
# Don't keep an allocation indefinitely when its manager or pool never returns.
_RECONNECT_TIMEOUT_S = 60.0


def slurm_worker(address: Path, path: str) -> None:
    logger = get_logger(path.rpartition("/")[2])
    deadline = time.monotonic() + _RECONNECT_TIMEOUT_S
    while True:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            code = worker_loop(url + path)
        except (OSError, json.JSONDecodeError, KeyError, InvalidHandshake, InvalidURI):
            # Address being rewritten, or still pointing at the old manager.
            code = CloseCode.TRY_AGAIN_LATER
        if code == CloseCode.NORMAL_CLOSURE:
            return  # the manager retired this idle worker
        if code not in (CloseCode.TRY_AGAIN_LATER, CloseCode.INTERNAL_ERROR):
            # A job may have run for hours after the manager disappeared.
            logger.info("lost the manager, reconnecting")
            deadline = time.monotonic() + _RECONNECT_TIMEOUT_S
            continue
        if time.monotonic() >= deadline:
            logger.info("manager or pool still unavailable, exiting")
            return
        time.sleep(_RETRY_INTERVAL_S)


if __name__ == "__main__":
    slurm_worker(Path(os.environ[ADDRESS_ENV_VAR]), os.environ[WORKER_PATH_ENV_VAR])
