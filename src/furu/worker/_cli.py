"""A Slurm worker: ``python -m furu.worker._cli <address.json> <pool>/<worker> <slots>``.

It connects once for each slot, and each connection runs one job at a time. If
its manager goes away it finishes the jobs of every slot before it looks for the
next one, which would not know which slots are taken.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from websockets.exceptions import InvalidHandshake

from furu.worker.loop import worker_loop

# How long a worker without a manager looks for one, and how often.
_FIND_MANAGER_S = 60.0
_RETRY_INTERVAL_S = 3.0


def main(address: Path, name: str, slots: int) -> None:
    """Work for the manager that ``address`` names, and for the next if it goes away."""
    deadline = time.monotonic() + _FIND_MANAGER_S
    while True:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            with ThreadPoolExecutor(slots) as pool:
                lost = list(pool.map(worker_loop, [f"{url}/workers/{name}"] * slots))
            if not any(lost):
                return
            deadline = time.monotonic() + _FIND_MANAGER_S
        except (OSError, json.JSONDecodeError, InvalidHandshake):  # not up yet
            if time.monotonic() >= deadline:
                raise
            time.sleep(_RETRY_INTERVAL_S)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
