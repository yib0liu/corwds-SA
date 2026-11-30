"""Exogenous world event clock and perceptual range filtering.

Allows scenario designers to inject timed public announcements or anchor status
changes as perceptual observations without overriding agent autonomy.
"""

from __future__ import annotations

import numpy as np

from .schemas import WorldEvent


class WorldEventManager:
    """Tracks exogenous scenario events and delivers them to agents in range."""

    def __init__(self, events: list[WorldEvent] | None = None) -> None:
        self._events: list[WorldEvent] = sorted(events or [], key=lambda e: e.time)
        self._delivered: dict[str, set[int]] = {}

    def due_for_agents(
        self,
        elapsed: float,
        positions: np.ndarray,
        anchors: dict[str, list[float]],
    ) -> dict[int, list[WorldEvent]]:
        """Return newly observable world events per agent at `elapsed`."""
        n_agents = int(positions.shape[0])
        per_agent: dict[int, list[WorldEvent]] = {}
        for ev in self._events:
            if ev.time > elapsed + 1e-9:
                continue
            seen = self._delivered.setdefault(ev.event_id, set())
            if ev.radius <= 0.0:
                targets = range(n_agents)
            else:
                origin = (
                    np.asarray(anchors[ev.anchor], dtype=np.float64)
                    if ev.anchor and ev.anchor in anchors
                    else None
                )
                if origin is None:
                    targets = range(n_agents)
                else:
                    dists = np.linalg.norm(positions - origin[None, :], axis=-1)
                    targets = [int(i) for i in range(n_agents) if dists[i] <= ev.radius]
            for aid in targets:
                if aid not in seen:
                    seen.add(aid)
                    per_agent.setdefault(aid, []).append(ev)
        return per_agent

    def next_event_time(self, elapsed: float) -> float | None:
        """Earliest future world event time strictly after `elapsed`."""
        for ev in self._events:
            if ev.time > elapsed + 1e-9:
                return ev.time
        return None
