"""A Slurm worker: python -m furu.worker._cli <address.json> <pool> <job id>."""

import json
import sys
import time
from pathlib import Path

from websockets.exceptions import InvalidHandshake, InvalidURI
from websockets.frames import CloseCode
from websockets.sync.client import ClientConnection, connect

from furu.logging import get_logger
from furu.worker.loop import worker_loop

_FIND_MANAGER_S = 60.0
_RETRY_INTERVAL_S = 3.0


def _find_manager(address: Path, path: str) -> ClientConnection:
    """The address may be missing, mid-write or still name the old manager."""
    deadline = time.monotonic() + _FIND_MANAGER_S
    while (left := deadline - time.monotonic()) > 0:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            return connect(f"{url}{path}", max_size=None, open_timeout=min(10, left))
        except (OSError, ValueError, KeyError, TypeError, InvalidHandshake, InvalidURI):
            if (left := deadline - time.monotonic()) > 0:
                time.sleep(min(_RETRY_INTERVAL_S, left))
    raise TimeoutError(
        f"no furu manager answered at {address} for {_FIND_MANAGER_S:.0f}s"
    )


def run_slurm_worker(address: Path, pool: str, worker: str) -> None:
    """Keep the allocation until the manager retires this worker.

    Failing to start is a Slurm failure. Once serving, a manager that never
    comes back is an ordinary shutdown.
    """
    logger = get_logger(worker)
    path = f"/workers/{pool}/{worker}"
    connection = _find_manager(address, path)
    while True:
        worker_loop(connection)
        if connection.close_code == CloseCode.NORMAL_CLOSURE:
            logger.info("manager closed the connection; exiting")
            return
        if connection.close_code not in (
            CloseCode.GOING_AWAY,
            CloseCode.ABNORMAL_CLOSURE,
        ):
            raise RuntimeError(f"unexpected manager close code {connection.close_code}")
        # The previous job may have run for hours. Start the clock only now.
        logger.info(
            "lost the manager; looking for the next one", extra={"path": address}
        )
        try:
            connection = _find_manager(address, path)
        except TimeoutError as exc:
            logger.info("%s; exiting", exc)
            return


if __name__ == "__main__":
    _, address, pool, worker = sys.argv
    run_slurm_worker(Path(address), pool, worker)
