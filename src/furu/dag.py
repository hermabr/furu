"""What is left to run and what each part waits for, by id.

The manager keeps one for everything it was sent, and a launch that runs in
its own process keeps one for itself.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from furu.utils import format_duration


@dataclass(eq=False, slots=True)
class _Node:
    key: str
    # A value that holds specs has nothing to run: it is finished when they are.
    runs: bool
    # The highest that it, or anything that waits for it, was asked for with.
    priority: int
    # The unfinished nodes it waits for.
    waits: dict[str, None] = field(default_factory=dict)


@dataclass(slots=True)
class Dag:
    """The specs still to run and the values that hold them, each under its id.

    Anything that is not a node is finished. The runner takes specs out of
    ``ready``, then hands each back through ``complete`` or ``block``.
    """

    nodes: dict[str, _Node] = field(default_factory=dict)
    # The nodes that wait for each node. One that was taken out since is no
    # longer the node under its key.
    dependents: dict[str, list[_Node]] = field(default_factory=dict)
    # The specs that wait for nothing and that the runner has not taken.
    ready: dict[str, None] = field(default_factory=dict)

    def add(
        self,
        holds: Mapping[str, Iterable[str]],
        values: Collection[str] = (),
        priority: int = 0,
    ) -> None:
        """Add each key of ``holds`` that is not a node yet.

        ``holds`` names what each holds, and a new node waits for what it
        holds among the other keys: only those are still to run. ``values``
        are the keys that have nothing to run themselves.
        """
        new = [
            self.nodes.setdefault(key, _Node(key, key not in values, priority))
            for key in holds
            if key not in self.nodes
        ]
        for node in new:
            for held in dict.fromkeys(holds[node.key]):
                if held in holds and held != node.key:
                    self._wait(node, held)
        for node in new:
            self._settle(node)

    def waits(self, key: str) -> bool:
        return bool(self.nodes[key].waits)

    def block(self, key: str, on: Iterable[str]) -> None:
        """The spec ``key`` ran and found ``on`` missing: ready once those finish."""
        node = self.nodes[key]
        for held in dict.fromkeys(on):
            if held not in self.nodes:
                continue
            if held == key or held in self.waiting_for([key]):
                raise RuntimeError(
                    f"dependency cycle: {key} asks for "
                    f"{held}, which already waits for it"
                )
            self._wait(node, held)
        self._settle(node)

    def complete(self, key: str) -> None:
        """``key`` is finished, or nobody wants it: let go of what waits for it."""
        del self.nodes[key]
        self.ready.pop(key, None)
        for node in self.dependents.pop(key, ()):
            node.waits.pop(key, None)
            self._settle(node)

    def waiting_for(self, keys: Iterable[str]) -> list[str]:
        """The specs that cannot run before ``keys`` finish, however far up."""
        seen = set(keys)
        found = []
        pending = list(seen)
        while pending:
            for node in self.dependents.get(pending.pop(), ()):
                if self.nodes.get(node.key) is node and node.key not in seen:
                    seen.add(node.key)
                    pending.append(node.key)
                    if node.runs:
                        found.append(node.key)
        return found

    def lift(self, keys: Iterable[str], priority: int) -> list[str]:
        """Give ``keys``, and all they wait for, at least ``priority``.

        Returns the ones that had less.
        """
        lifted = []
        pending = list(keys)
        for key in pending:  # grows on the way
            node = self.nodes.get(key)
            if node is not None and node.priority < priority:
                node.priority = priority
                lifted.append(key)
                pending += node.waits
        return lifted

    def _wait(self, node: _Node, held: str) -> None:
        node.waits[held] = None
        self.dependents.setdefault(held, []).append(node)

    def _settle(self, node: _Node) -> None:
        if self.nodes.get(node.key) is node and not node.waits:
            if node.runs:
                self.ready[node.key] = None
            else:
                self.complete(node.key)


def why_stuck(
    since: dict[str, float],
    dependencies: Sequence[str],
    unbuilt: bool,
    grace_s: float,
) -> str | None:
    """Why a spec whose create() found ``dependencies`` missing cannot run again, if so.

    With ``unbuilt``, its run does not see all of them built either, and it
    reruns once they are. Otherwise the machine it ran on may not show yet
    what another just published, so it reruns as it is. ``since`` holds when
    it first found each one missing since it last got anywhere. Past
    ``grace_s`` for one of them, this says so.
    """
    if not dependencies:
        return "reported itself blocked without naming a missing dependency"
    if unbuilt:
        since.clear()
        return None
    now = time.monotonic()
    for dependency in dependencies:
        waited = now - since.setdefault(dependency, now)
        if waited > grace_s:
            span = f"for {format_duration(waited)}" if grace_s else "after a rerun"
            return (
                f"still finds {dependency} missing {span}, "
                "though this run sees it built"
            )
    return None
