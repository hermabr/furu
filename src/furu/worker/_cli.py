"""A Slurm worker: ``python -m furu.worker._cli``, with nothing on its command line."""

import os
from pathlib import Path

from furu.worker.loop import worker_loop

# The URL says which worker this is and carries the manager's token, so it
# travels in the environment (readable only by this user). The manager's
# address file names the manager that runs now, for a worker that outlives
# the one that started it.
MANAGER_URL_ENV_VAR = "_FURU_MANAGER_URL"
MANAGER_ADDRESS_ENV_VAR = "_FURU_MANAGER_ADDRESS"

if __name__ == "__main__":
    worker_loop(
        os.environ[MANAGER_URL_ENV_VAR],
        address=Path(os.environ[MANAGER_ADDRESS_ENV_VAR]),
    )
