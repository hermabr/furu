"""A Slurm worker: ``python -m furu.worker._cli``, with nothing on its command line."""

import os

from furu.worker.loop import worker_loop

# The URL says which worker this is and carries the manager's token, so it
# travels in the environment (readable only by this user).
MANAGER_URL_ENV_VAR = "_FURU_MANAGER_URL"

if __name__ == "__main__":
    worker_loop(os.environ[MANAGER_URL_ENV_VAR])
