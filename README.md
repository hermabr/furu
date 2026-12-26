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

In a Slurm worker pool the launch with the highest priority goes first; the default
is 0. If every worker that could run an urgent job is busy, a job of a launch with a
lower priority makes room: the least urgent, and of those the last to start. It is
killed without warning and runs again later, from its last checkpoint in
`self.directory` if it saves any and from the start if not. That uses up no retry.
Launches with the same priority never stop each other's jobs.

To move up something that is already queued, or to keep it from being stopped, ask
for just that in a second script with a higher number. What it waits for moves up
too. Local workers serve a single launch, so there it changes nothing. Without `on=`
it is an error.

Within a launch, and between launches of equal priority, a spec can go before others:

```python
class Eval(furu.Spec):
    def metadata(self) -> furu.Metadata:
        return furu.Metadata(priority=1)  # 0 by default
```

This never stops a running job. What the spec waits for does not move up with it.
Specs with the same batch key need the same one. Without `on=`, specs still run in
the order they are listed.
