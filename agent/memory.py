"""Per-agent isolated memory store: Episodic, Social, Spatial-Social Beliefs, and Working.

Strict epistemic isolation: each agent owns its own AgentMemoryStore instance.
Deterministic priority-budgeted retrieval guarantees bounded prompt size and
prevents unbounded `diahist` growth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .schemas import AgentSystemConfig, SpatialBelief


@dataclass
class EpisodicEntry:
    event_id: str
    timestamp: float
    kind: str  # "observation" | "utterance" | "decision" | "realization" | "world_event" | "summary"
    summary: str
    participants: list[int] = field(default_factory=list)
    anchor: str = ""
    source: str = "self"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AgentMemoryStore:
    """Private memory store for a single agent."""

    def __init__(self, agent_id: int, config: AgentSystemConfig) -> None:
        self.agent_id = agent_id
        self.config = config
        self._seq = 0
        self.episodic: list[EpisodicEntry] = []
        self.partner_index: dict[int, list[EpisodicEntry]] = {}
        self.beliefs: dict[str, SpatialBelief] = {}  # subject -> latest/highest-priority belief
        self.belief_history: list[SpatialBelief] = []
        self.summaries: list[dict[str, Any]] = []

    def add_episode(
        self,
        *,
        timestamp: float,
        kind: str,
        summary: str,
        participants: list[int] | None = None,
        anchor: str = "",
        source: str = "self",
        event_id: str | None = None,
    ) -> EpisodicEntry:
        self._seq += 1
        eid = event_id or f"m{self.agent_id}_{self._seq:05d}"
        parts = [int(p) for p in (participants or []) if int(p) != self.agent_id]
        entry = EpisodicEntry(
            event_id=eid,
            timestamp=round(float(timestamp), 2),
            kind=kind,
            summary=summary.strip(),
            participants=parts,
            anchor=anchor,
            source=source,
        )
        self.episodic.append(entry)
        for p in parts:
            self.partner_index.setdefault(p, []).append(entry)
        return entry

    def upsert_belief(self, belief: SpatialBelief) -> bool:
        """Store or update a spatial-social belief with provenance rules.

        Direct observations supersede older hearsay (`told_by:*`) for the same subject.
        Returns True if the belief store was updated.
        """
        key = belief.subject.strip().lower()
        if not key:
            return False
        existing = self.beliefs.get(key)
        if existing is not None:
            # Do not let older hearsay overwrite a newer direct observation
            if (
                existing.provenance == "direct_observation"
                and belief.provenance.startswith("told_by:")
                and belief.observed_at <= existing.observed_at
            ):
                return False
        self.beliefs[key] = belief
        self.belief_history.append(belief)
        return True

    def add_summary(self, text: str, source_event_ids: list[str], timestamp: float) -> None:
        self.summaries.append(
            {
                "timestamp": round(timestamp, 2),
                "summary": text.strip(),
                "source_event_ids": list(source_event_ids),
            }
        )

    def needs_consolidation(self) -> bool:
        return len(self.episodic) >= self.config.consolidation_threshold

    def retrieve_for_prompt(
        self,
        *,
        partner_ids: list[int],
        relevant_anchors: list[str],
        exclude_utterances: set[str] | None = None,
    ) -> dict[str, Any]:
        """Deterministic, bounded retrieval prioritized by partner, anchor beliefs, and recency."""
        excl = exclude_utterances or set()

        def _is_active_dup(e: EpisodicEntry) -> bool:
            if not excl or e.kind != "utterance":
                return False
            # Summaries are formatted as "Agent <id> said: <text>"
            _, _, spoken = e.summary.partition(" said: ")
            return (spoken.strip() if spoken else e.summary.strip()) in excl

        partner_memories: dict[str, list[str]] = {}
        for pid in sorted(set(partner_ids)):
            if pid == self.agent_id:
                continue
            entries = [
                e for e in self.partner_index.get(pid, []) if not _is_active_dup(e)
            ][-self.config.max_partner_episodes :]
            if entries:
                partner_memories[str(pid)] = [
                    f"[t={e.timestamp:.1f}s {e.kind}] {e.summary}" for e in entries
                ]

        # Beliefs: prioritize relevant anchors first, then most recent
        anchor_keys = {a.strip().lower() for a in relevant_anchors if a}
        sorted_beliefs = sorted(
            self.beliefs.values(),
            key=lambda b: (
                0 if b.subject.strip().lower() in anchor_keys else 1,
                -b.observed_at,
            ),
        )[: self.config.max_beliefs_in_prompt]

        recent_episodes = [
            f"[t={e.timestamp:.1f}s {e.kind}] {e.summary}"
            for e in [e for e in self.episodic if not _is_active_dup(e)][-self.config.max_episodic_in_prompt :]
        ]

        return {
            "partner_memories": partner_memories,
            "spatial_beliefs": [b.to_dict() for b in sorted_beliefs],
            "recent_episodes": recent_episodes,
            "summaries": self.summaries[-3:],
        }
