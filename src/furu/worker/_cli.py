"""A Slurm worker: ``python -m furu.worker._cli <address.json> <pool>/<worker>``.

One thread asks for jobs, and each job that shares the worker keeps the thread
that got it. If the manager goes away, those jobs are finished before the next
is looked for: it would not know what they use.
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


def main(address: Path, name: str, *others: threading.Thread) -> None:
    """Work for the manager that ``address`` names, and for the next if it goes away."""
    deadline = time.monotonic() + _FIND_MANAGER_S
    while True:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
            running = [t for t in (*others, threading.current_thread()) if t.is_alive()]
            ask = threading.Thread(target=main, args=(address, name, *running)).start
            if not worker_loop(f"{url}/workers/{name}", ask=ask):
                return
            deadline = time.monotonic() + _FIND_MANAGER_S
        except (OSError, json.JSONDecodeError, InvalidHandshake):  # not up yet
            if time.monotonic() >= deadline:
                raise
            time.sleep(_RETRY_INTERVAL_S)
        if others:
            for other in others:
                other.join()
            others, deadline = (), time.monotonic() + _FIND_MANAGER_S


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
