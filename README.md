# furu

> **Note:** `v0.0.x` is alpha and may (will) include breaking changes.

## Installation

```bash
uv add furu # or pip install furu
```

## What runs first

```bash
FURU_PRIORITY=10 uv run python eval.py    # before everything else that waits
FURU_PRIORITY=-1 uv run python seeds.py   # after everything else
```

Of the jobs waiting in a worker pool, the highest priority goes first; the default
is 0. To move up something that is already queued, ask for just that in a second
script with a higher number. What it waits for moves up too. Running jobs are left
alone.
