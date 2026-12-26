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

Within a launch, and between launches of equal priority, a spec can go before others:

```python
class Eval(furu.Spec):
    def metadata(self) -> furu.Metadata:
        return furu.Metadata(priority=1)  # 0 by default
```

What it waits for does not move up with it. Specs with the same batch key need the
same one. Without `on=`, specs still run in the order they are listed.
