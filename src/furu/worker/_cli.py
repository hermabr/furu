"""A Slurm worker: ``python -m furu.worker._cli <address.json> <pool>/<worker>``.

It ends once no thread is left: one asks for jobs, and each job that shares the
worker keeps the thread that got it.
"""

import json
import sys
import threading
import time
from pathlib import Path

from websockets.exceptions import InvalidHandshake

from furu.worker.loop import worker_loop

# How long a worker without a manager looks for one, and how often.
_FIND_MANAGER_S = 60.0
_RETRY_INTERVAL_S = 3.0


def main(address: Path, name: str) -> None:
    """Work for the manager that ``address`` names, and for the next if it goes away."""
    deadline = time.monotonic() + _FIND_MANAGER_S
    while True:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            ask = threading.Thread(target=main, args=(address, name)).start
            if not worker_loop(f"{url}/workers/{name}", ask=ask):
                return
            deadline = time.monotonic() + _FIND_MANAGER_S
        except (OSError, json.JSONDecodeError, InvalidHandshake):  # not up yet
            if time.monotonic() >= deadline:
                raise
            time.sleep(_RETRY_INTERVAL_S)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
