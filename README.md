# furu

> **Note:** `v0.0.x` is alpha and may (will) include breaking changes.

## Installation

```bash
uv add furu # or pip install furu
```

## What runs first

```python
furu.create(evals, on=pool, priority=10)  # eval.py: before everything else that waits
furu.build(seeds, on=pool, priority=-1)  # seeds.py: after everything else
```

Of the jobs waiting in a Slurm worker pool, the highest priority goes first; the
default is 0. To move up something that is already queued, ask for just that in a
second script with a higher number. What it waits for moves up too. Running jobs are
left alone. Local workers serve a single launch, so there it changes nothing. Without
`on=` it is an error.
