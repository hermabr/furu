# furu

> **Note:** `v0.0.x` is alpha and may (will) include breaking changes.

## Installation

```bash
uv add furu # or pip install furu
```

## What runs first

```bash
FURU_PRIORITY=10 uv run python eval.py    # before everything else
FURU_PRIORITY=-1 uv run python seeds.py   # after everything else
```

The highest priority runs first; the default is 0. If every worker that could run
an urgent job is busy, a less urgent one makes room: the one with the lowest
priority, and of those the last to start. It is killed without warning and runs
again later, from its last checkpoint in `self.directory` if it saves any and from
the start if not. That uses up no retry. Jobs with the same priority never stop
each other.

To move up something that is already queued, or to keep it from being stopped, ask
for just that in a second script with a higher number. What it waits for moves up
too.
