"""Boundary-quantized event scheduler with pair hysteresis deduplication and fair ordering.

Eliminates fixed ID-0 first-mover bias via seeded per-boundary permutations and computes
event-driven `next_time_step` so long conversations never delay unrelated agents.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

import numpy as np

from .schemas import (
    AgentObservation,
    AgentPrivateState,
    AgentSystemConfig,
    DecisionType,
    ScheduledEvent,
)

if TYPE_CHECKING:
    from .protocol import CommitmentLedger
    from .world_events import WorldEventManager


# Priority order when an agent has multiple pending events in the same round
_DECISION_PRIORITY: list[tuple[str, DecisionType]] = [
    ("INVITATION", "invitation_reply"),
    ("MESSAGE", "talk_turn"),
    ("PROPOSAL_UPDATE", "proposal_reply"),
    ("REALIZATION_FAILURE", "realization_recovery"),
    ("RENDEZVOUS_DEPARTURE", "realization_recovery"),
    ("RENDEZVOUS_MISSED", "realization_recovery"),
    ("PARTNER_LEFT", "realization_recovery"),
    ("WORLD_EVENT", "realization_recovery"),
    ("ARRIVED", "arrival"),
    ("ENCOUNTER_PREDICTED", "encounter"),
    ("CONVERSATION_ENDED", "review"),
    ("REVIEW_DUE", "review"),
    ("LIVENESS", "review"),
]


class BoundaryScheduler:
    """Extracts boundary events, deduplicates encounters, and schedules lockstep batches."""

    def __init__(self, n_agents: int, config: AgentSystemConfig) -> None:
        self.n_agents = n_agents
        self.config = config
        self._event_seq = 0
        self._prev_reach: list[bool] = [False] * n_agents
        self._active_encounter_pairs: set[tuple[int, int]] = set()

    def _next_id(self, prefix: str = "ev") -> str:
        self._event_seq += 1
        return f"{prefix}_{self._event_seq:06d}"

    def extract_boundary_events(
        self,
        observations: list[AgentObservation],
        states: list[AgentPrivateState],
        ledger: "CommitmentLedger",
        elapsed: float,
    ) -> list[ScheduledEvent]:
        """Extract all objective events occurring at this re-plan boundary."""
        events: list[ScheduledEvent] = []
        r_rearm = self.config.encounter_radius + self.config.encounter_hysteresis

        # 1. Pairwise encounter detection with hysteresis deduplication
        current_pairs: set[tuple[int, int]] = set()
        for obs in observations:
            i = obs.agent_id
            for enc in obs.encounters:
                j = enc.other_id
                pair = (min(i, j), max(i, j))
                current_pairs.add(pair)

        # Re-arm pairs that have separated beyond r_enc + delta_hyst
        still_active: set[tuple[int, int]] = set()
        for a, b in self._active_encounter_pairs:
            pa = np.asarray(observations[a].position, dtype=np.float64)
            pb = np.asarray(observations[b].position, dtype=np.float64)
            if float(np.linalg.norm(pa - pb)) <= r_rearm or (a, b) in current_pairs:
                still_active.add((a, b))
        self._active_encounter_pairs = still_active

        new_pairs = sorted(current_pairs - self._active_encounter_pairs)
        for a, b in new_pairs:
            self._active_encounter_pairs.add((a, b))
            # Skip waking if already in an active conversation together
            if ledger.are_in_active_conversation(a, b, elapsed):
                continue
            for self_id, other_id in ((a, b), (b, a)):
                enc = next((e for e in observations[self_id].encounters if e.other_id == other_id), None)
                events.append(
                    ScheduledEvent(
                        event_id=self._next_id("enc"),
                        event_type="ENCOUNTER_PREDICTED",
                        agent_id=self_id,
                        elapsed=elapsed,
                        payload={
                            "other_id": other_id,
                            "t_cpa": enc.t_cpa if enc else 0.0,
                            "d_cpa": enc.d_cpa if enc else 0.0,
                        },
                    )
                )

        # 2. Arrival events (rising edge of reach[i])
        for obs in observations:
            i = obs.agent_id
            if obs.reached_goal and not self._prev_reach[i]:
                events.append(
                    ScheduledEvent(
                        event_id=self._next_id("arr"),
                        event_type="ARRIVED",
                        agent_id=i,
                        elapsed=elapsed,
                        payload={"anchor": obs.current_goal},
                    )
                )
            self._prev_reach[i] = obs.reached_goal

        # 3. Physical realization failures / recoveries
        for obs in observations:
            for ro in obs.realization_outcomes:
                if ro.status in ("missed_unreachable", "separated_en_route", "arrived_desynced"):
                    events.append(
                        ScheduledEvent(
                            event_id=self._next_id("fail"),
                            event_type="REALIZATION_FAILURE",
                            agent_id=obs.agent_id,
                            elapsed=elapsed,
                            payload=ro.to_dict(),
                        )
                    )
                elif ro.kind == "conversation" and ro.status in ("realized", "partial_proximity"):
                    events.append(
                        ScheduledEvent(
                            event_id=self._next_id("cend"),
                            event_type="CONVERSATION_ENDED",
                            agent_id=obs.agent_id,
                            elapsed=elapsed,
                            payload=ro.to_dict(),
                        )
                    )

        # 4. World events
        for obs in observations:
            for we in obs.world_events:
                events.append(
                    ScheduledEvent(
                        event_id=self._next_id("wev"),
                        event_type="WORLD_EVENT",
                        agent_id=obs.agent_id,
                        elapsed=elapsed,
                        payload=we.to_dict(),
                    )
                )

        # 5. Scheduled rendezvous departure triggers
        for comm in ledger.commitments.values():
            if comm.activity == "rendezvous" and comm.status == "committed" and comm.t_meet_global is not None:
                for aid in comm.active_members:
                    dist = next(
                        (c.distance_from_self for c in observations[aid].anchor_crowding if c.anchor == comm.anchor),
                        0.0,
                    )
                    t_travel = dist / max(self.config.v_meet, 1e-6)
                    t_depart = comm.t_meet_global - t_travel - self.config.rendezvous_depart_margin
                    if elapsed >= t_depart and states[aid].current_intent.anchor != comm.anchor:
                        events.append(
                            ScheduledEvent(
                                event_id=self._next_id("rdv"),
                                event_type="RENDEZVOUS_DEPARTURE",
                                agent_id=aid,
                                elapsed=elapsed,
                                payload={
                                    "commit_id": comm.commit_id,
                                    "anchor": comm.anchor,
                                    "t_meet_global": comm.t_meet_global,
                                },
                            )
                        )

        # 6. Review due & liveness
        for st in states:
            i = st.agent_id
            if elapsed >= st.next_review_time - 1e-6:
                events.append(
                    ScheduledEvent(
                        event_id=self._next_id("rev"),
                        event_type="REVIEW_DUE",
                        agent_id=i,
                        elapsed=elapsed,
                        payload={"intent": st.current_intent.to_dict()},
                    )
                )
            elif (
                st.last_decision_time > -1e8
                and (elapsed - st.last_decision_time) >= self.config.max_review_seconds
            ):
                events.append(
                    ScheduledEvent(
                        event_id=self._next_id("live"),
                        event_type="LIVENESS",
                        agent_id=i,
                        elapsed=elapsed,
                        payload={},
                    )
                )

        return events

    @staticmethod
    def _next_conversation_speaker(conv: Any) -> int | None:
        """Select a single next speaker for an open conversation (strict alternation for pairs, round-robin for groups)."""
        if conv.status != "active" or not conv.is_open_for_turns or len(conv.active_participants) < 2:
            return None
        parts: list[int] = list(conv.active_participants)
        not_passed = [aid for aid in parts if aid not in conv.passed_since_last_say]
        if not not_passed:
            return None
        last_speaker = conv.turns[-1]["speaker"] if conv.turns else None
        # Prefer someone other than the last speaker so agents alternate instead of talking over each other
        candidates = [aid for aid in not_passed if aid != last_speaker]
        if not candidates:
            # All other participants passed since last_speaker spoke; let last_speaker wrap up or PASS
            candidates = not_passed
        if last_speaker in parts:
            idx = parts.index(last_speaker)
            rotated = parts[idx + 1 :] + parts[: idx + 1]
            for aid in rotated:
                if aid in candidates:
                    return aid
        return candidates[0]

    def due_batch(
        self,
        events: list[ScheduledEvent],
        ledger: "CommitmentLedger",
    ) -> dict[int, tuple[DecisionType, list[ScheduledEvent]]]:
        """Group pending events per agent and pick each agent's decision type for this round.

        Uses alternating turn-taking for open conversations so only the next speaker in each
        conversation is woken per round (preventing simultaneous talking past each other).
        """
        by_agent: dict[int, list[ScheduledEvent]] = {}
        for ev in events:
            by_agent.setdefault(ev.agent_id, []).append(ev)

        # Alternating conversation turns: wake only the single next speaker per open conversation
        for conv in ledger.conversations.values():
            nxt = self._next_conversation_speaker(conv)
            if nxt is not None:
                existing = by_agent.get(nxt, [])
                if not any(e.event_type == "MESSAGE" and e.payload.get("conv_id") == conv.conv_id for e in existing):
                    by_agent.setdefault(nxt, []).append(
                        ScheduledEvent(
                            event_id=self._next_id("turn"),
                            event_type="MESSAGE",
                            agent_id=nxt,
                            elapsed=conv.created_at,
                            payload={"conv_id": conv.conv_id},
                        )
                    )

        batch: dict[int, tuple[DecisionType, list[ScheduledEvent]]] = {}
        for aid, evs in by_agent.items():
            ev_types = {e.event_type for e in evs}
            chosen: DecisionType = "review"
            for et, dtype in _DECISION_PRIORITY:
                if et in ev_types:
                    chosen = dtype
                    break
            batch[aid] = (chosen, evs)
        return batch

    @staticmethod
    def fair_commit_order(agent_ids: list[int], rng: random.Random) -> list[int]:
        """Deterministic seeded permutation eliminating fixed agent-ID-0 bias."""
        order = sorted(agent_ids)
        rng.shuffle(order)
        return order

    def next_time_step(
        self,
        elapsed: float,
        horizon: float,
        observations: list[AgentObservation],
        states: list[AgentPrivateState],
        ledger: "CommitmentLedger",
        world_events: "WorldEventManager",
    ) -> float:
        """Compute event-driven re-plan step clamped to [min_step, window] and quantized to sim_fps."""
        remaining_sim = max(0.0, self.config.sim_time - elapsed)
        upper = min(self.config.window, horizon, remaining_sim)
        if upper <= 1e-9:
            return 0.0

        candidates: list[float] = [upper]

        # Upcoming conversation endings
        for conv in ledger.conversations.values():
            if conv.status == "active" and conv.t1_global > elapsed + 1e-6:
                candidates.append(conv.t1_global - elapsed)

        # Upcoming rendezvous starts / ends
        for comm in ledger.commitments.values():
            if comm.activity == "rendezvous" and comm.status in ("committed", "active") and comm.t_meet_global is not None:
                if comm.t_meet_global > elapsed + 1e-6:
                    candidates.append(comm.t_meet_global - elapsed)
                t_end = comm.t_meet_global + comm.duration
                if t_end > elapsed + 1e-6:
                    candidates.append(t_end - elapsed)

        # Upcoming predicted encounters (CPA times > min_step)
        for obs in observations:
            for enc in obs.encounters:
                if enc.t_cpa > self.config.min_step:
                    candidates.append(enc.t_cpa)
            if not obs.reached_goal and obs.goal_eta > self.config.min_step:
                candidates.append(obs.goal_eta)

        # Scheduled reviews / dwell timeouts
        for st in states:
            if st.next_review_time > elapsed + 1e-6:
                candidates.append(st.next_review_time - elapsed)

        # Exogenous world events
        next_we = world_events.next_event_time(elapsed)
        if next_we is not None:
            candidates.append(next_we - elapsed)

        raw_step = min(candidates)
        clamped = max(min(self.config.min_step, upper), min(raw_step, upper))
        tsf = max(1, int(round(clamped * self.config.sim_fps)))
        return min(tsf / float(self.config.sim_fps), upper)
