"""A Slurm worker: ``python -m furu.worker._cli``, with nothing on its command line."""

import os
from pathlib import Path

from furu.worker.loop import run_slurm_worker

# The file the running manager publishes its URL in, and this worker's
# "<pool>/<worker>". A queued or running worker can outlive the manager that
# started it, so it looks the manager up rather than being told its URL.
MANAGER_ADDRESS_ENV_VAR = "_FURU_MANAGER_ADDRESS"
WORKER_ENV_VAR = "_FURU_WORKER"

if __name__ == "__main__":
    run_slurm_worker(
        Path(os.environ[MANAGER_ADDRESS_ENV_VAR]), os.environ[WORKER_ENV_VAR]
    )
