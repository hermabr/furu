"""A Slurm worker: ``python -m furu.worker._cli <address.json> <pool>/<worker>``.

One thread asks for jobs, and each job that shares the worker keeps the thread
that got it. If the manager goes away, those jobs are finished before the next
is looked for: it would not know what they use.
"""

import json
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from websockets.exceptions import InvalidHandshake

from furu.worker.loop import worker_loop

# How long a worker without a manager looks for one, and how often.
_FIND_MANAGER_S = 60.0
_RETRY_INTERVAL_S = 3.0


def main(
    address: Path, name: str, url: str = "", others: Sequence[threading.Thread] = ()
) -> None:
    """Work for the manager that ``address`` names, and for the next if it goes away.

    The thread of a job that shares the worker starts another of these at the
    ``url`` it has the job from, with the ``others`` that still run one.
    """
    deadline = time.monotonic() + _FIND_MANAGER_S
    while True:
        try:
            url = url or json.loads(address.read_text(encoding="utf-8"))["url"]
            running = [t for t in (*others, threading.current_thread()) if t.is_alive()]
            args = (address, name, url, running)
            ask = threading.Thread(target=main, args=args).start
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
        url = ""


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
