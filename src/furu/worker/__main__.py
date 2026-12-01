"""A Slurm worker: ``python -m furu.worker``, with its manager's URL in the environment."""

import os

from furu.worker.loop import MANAGER_URL_ENV_VAR, worker_loop

worker_loop(os.environ[MANAGER_URL_ENV_VAR])
