"""A Slurm worker: ``python -m furu.worker._cli <address.json> <pool> <worker>``."""

import sys
from pathlib import Path

from furu.worker.loop import worker_loop

if __name__ == "__main__":
    address, pool, worker = sys.argv[1:4]
    worker_loop(Path(address), pool=pool, worker=worker)
