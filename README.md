# furu

> **Note:** `v0.0.x` is alpha and may (will) include breaking changes.

## Installation

```bash
uv add furu # or pip install furu
```

## What runs first

```python
furu.create(evals, on=pool, priority=10)  # eval.py: before everything else
furu.build(seeds, on=pool, priority=-1)  # seeds.py: after everything else
```

In a Slurm worker pool the launch with the highest priority goes first; the default is
0. An urgent job that fits on no running worker makes room at once: jobs of launches with
a lower priority are killed, the least urgent and newest first, and no more than it
needs. They run again later in the same working folder, so from their last checkpoint if
they saved one there, and it costs them no retry. A spec can opt out with
`furu.Metadata(preemptible=False)`.

To move up something that is already queued, or to protect it while it runs, ask for just
that in a second script with a higher number. What it waits for moves up too, and both
stay up when that script ends. Local workers serve a single launch, so there it changes
nothing. Without `on=` it is an error.

Within a launch, and between launches of equal priority, a spec can go before others:

```python
class Eval(furu.Spec):
    def metadata(self) -> furu.Metadata:
        return furu.Metadata(priority=1)  # 0 by default
```

This never stops a running job, and what the spec waits for does not move up with it.
Specs with the same batch key need the same one. Without `on=`, specs still run in the
order they are listed.
