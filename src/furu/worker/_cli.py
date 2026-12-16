"""A Slurm worker: ``python -m furu.worker._cli``, with nothing on its command line."""

import os
from pathlib import Path

from furu.worker.loop import run_slurm_worker

# Where the running manager publishes its URL, and this worker's path there.
MANAGER_ADDRESS_ENV_VAR = "_FURU_MANAGER_ADDRESS"
WORKER_PATH_ENV_VAR = "_FURU_WORKER_PATH"

if __name__ == "__main__":
    run_slurm_worker(
        Path(os.environ[MANAGER_ADDRESS_ENV_VAR]), os.environ[WORKER_PATH_ENV_VAR]
    )
