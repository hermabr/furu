"""A Slurm worker: ``python -m furu.worker._cli <address.json> <pool>/<worker> <slots>``.

It connects once for each slot, and each connection runs one job at a time.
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


def main(address: Path, name: str) -> None:
    """Work for the manager that ``address`` names, and for the next if it goes away."""
    deadline = time.monotonic() + _FIND_MANAGER_S
    while True:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            if not worker_loop(f"{url}/workers/{name}"):
                return
            deadline = time.monotonic() + _FIND_MANAGER_S
        except (OSError, json.JSONDecodeError, InvalidHandshake):  # not up yet
            if time.monotonic() >= deadline:
                raise
            time.sleep(_RETRY_INTERVAL_S)


if __name__ == "__main__":
    address, name, slots = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    with ThreadPoolExecutor(slots) as pool:
        list(pool.map(main, [address] * slots, [name] * slots))
