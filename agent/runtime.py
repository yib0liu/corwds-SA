"""Top-level decentralized social-physical agent runtime.

Drop-in integration point for sim/run_world.py:
    req = agent_runtime.step(obs)
    ends, attract, time_step = req.ends, req.attraction, req.time_step
"""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import numpy as np

from .compiler import ConstraintCompiler
from .context import ContextBuilder
from .decision import fallback_noop_decision, validate_decision
from .llm_backend import LLMBackend, build_backend
from .logging_io import RunLogger
from .memory import AgentMemoryStore
from .perception import check_realization, extract_perception
from .population import build_population, load_scenario_bundle
from .prompts import build_static_world_prefix
from .protocol import CommitmentLedger
from .scheduler import BoundaryScheduler
from .schemas import (
    AgendaItem,
    AgentIdentity,
    AgentObservation,
    AgentPrivateState,
    AgentSystemConfig,
    CurrentIntent,
    DecisionOutput,
    OptimizerRequest,
    Relationship,
    SimStepObservation,
    SpatialBelief,
    WorldEvent,
)
from .world_events import WorldEventManager


class AgentRuntime:
    """Decentralized multi-agent runtime with bidirectional trajectory grounding."""

    def __init__(
        self,
        *,
        identities: list[AgentIdentity],
        states: list[AgentPrivateState],
        anchors: dict[str, list[float]],
        environment: str,
        config: AgentSystemConfig,
        backend: LLMBackend,
        anchor_meta: dict[str, dict[str, Any]] | None = None,
        world_events: list[WorldEvent] | None = None,
        log_dir: Path | None = None,
        scripted_attract: list[list[Any]] | None = None,
        scenario_dir: str = "",
    ) -> None:
        self.identities = identities
        self.states = states
        self.n_agents = len(identities)
        self.anchors = anchors
        self.anchor_meta = anchor_meta or {}
        self.valid_anchors = set(anchors.keys())
        self.config = config
        self.backend = backend
        self.scripted_attract = scripted_attract or []

        self.rng = random.Random(config.seed)
        self.ledger = CommitmentLedger(config)
        self.world_events = WorldEventManager(world_events)
        self.scheduler = BoundaryScheduler(self.n_agents, config)
        self.compiler = ConstraintCompiler(anchors, config)
        self.memories = [AgentMemoryStore(i, config) for i in range(self.n_agents)]

        static_prefix = build_static_world_prefix(environment, anchors, self.anchor_meta)
        self.context_builder = ContextBuilder(static_prefix, config)
        self.logger = RunLogger(log_dir)
        self.logger.write_manifest(config=config, identities=identities, scenario_dir=scenario_dir)

        self._prev_pos: np.ndarray | None = None
        self._prev_elapsed: float = 0.0
        self._last_ledger_log_idx: int = 0

        # Telemetry counters
        self.stats: dict[str, int] = {
            "total_decisions": 0,
            "repaired_decisions": 0,
            "fallback_noops": 0,
            "invitations_sent": 0,
            "invitations_accepted": 0,
            "invitations_rejected": 0,
            "proposals_sent": 0,
            "proposals_accepted": 0,
            "proposals_rejected": 0,
            "proposals_countered": 0,
        }

    @classmethod
    def from_scenario_dir(
        cls,
        scenario_dir: Path,
        config: AgentSystemConfig,
        *,
        repo_root: Path | None = None,
        log_dir: Path | None = None,
        backend: LLMBackend | None = None,
        scripted_attract: list[list[Any]] | None = None,
    ) -> "AgentRuntime":
        bundle = load_scenario_bundle(scenario_dir)
        identities, states = build_population(
            bundle["agents_raw"],
            bundle["anchors"],
            agent_overrides=bundle["agent_overrides"],
            prior_social_graph=bundle["prior_social_graph"],
            default_review_seconds=config.default_review_seconds,
        )
        be = backend if backend is not None else build_backend(config, repo_root=repo_root)
        return cls(
            identities=identities,
            states=states,
            anchors=bundle["anchors"],
            environment=bundle["environment"],
            config=config,
            backend=be,
            anchor_meta=bundle["anchor_meta"],
            world_events=bundle["world_events"],
            log_dir=log_dir,
            scripted_attract=scripted_attract,
            scenario_dir=str(scenario_dir),
        )

    def close(self) -> None:
        self.logger.close()

    # ------------------------------------------------------------------
    # Visibility set for authority validation
    # ------------------------------------------------------------------

    def _visible_agent_ids(self, aid: int, obs: AgentObservation) -> set[int]:
        vis = {e.other_id for e in obs.encounters}
        working = self.ledger.working_view_for_agent(aid, obs.elapsed)
        for inv in working["pending_invitations"]:
            vis.add(int(inv["proposer_id"]))
            vis.update(int(x) for x in inv["invitees"])
        for conv in working["active_conversations"]:
            vis.update(int(x) for x in conv["active_participants"])
        for prop in working["pending_proposals"]:
            vis.update(int(x) for x in prop["participants"])
        for comm in working["active_commitments"]:
            vis.update(int(x) for x in comm["active_members"])
        vis.update(self.states[aid].relationships.keys())
        vis.discard(aid)
        return vis

    # ------------------------------------------------------------------
    # Transactional commit of one validated decision
    # ------------------------------------------------------------------

    def _apply_decision(
        self,
        dec: DecisionOutput,
        obs: AgentObservation,
        positions: np.ndarray,
        round_idx: int,
    ) -> None:
        aid = dec.agent_id
        st = self.states[aid]
        mem = self.memories[aid]
        elapsed = obs.elapsed

        # Snapshot for transactional rollback on unexpected error
        st_backup = copy.deepcopy(st)
        try:
            self.stats["total_decisions"] += 1
            if dec.repaired:
                self.stats["repaired_decisions"] += 1
            if dec.is_fallback_noop:
                self.stats["fallback_noops"] += 1

            # 1. Apply subjective state patches
            patch = dec.state_patch
            if "subjective" in patch:
                subj = patch["subjective"]
                if "mood" in subj:
                    st.subjective.mood = subj["mood"]
                if "energy" in subj:
                    st.subjective.energy = float(subj["energy"])
                if "social_desire" in subj:
                    st.subjective.social_desire = float(subj["social_desire"])

            if "agenda_updates" in patch:
                by_anch = {a.anchor: a for a in st.agenda}
                for upd in patch["agenda_updates"]:
                    anch = upd["anchor"]
                    if anch in by_anch:
                        by_anch[anch].priority = float(upd["priority"])
                        by_anch[anch].status = upd["status"]
                    else:
                        item = AgendaItem(anchor=anch, priority=float(upd["priority"]), status=upd["status"])
                        st.agenda.append(item)
                        by_anch[anch] = item

            if "relationships" in patch:
                for k, v in patch["relationships"].items():
                    other = int(k)
                    rel = st.relationships.setdefault(other, Relationship())
                    if "affinity" in v:
                        rel.affinity = float(v["affinity"])
                    if "trust" in v:
                        rel.trust = float(v["trust"])
                    if "familiarity" in v:
                        rel.familiarity = float(v["familiarity"])
                    if "note" in v:
                        rel.note = str(v["note"])

            # 2. Apply belief updates (provenance-tracked)
            for bu in dec.belief_updates:
                belief = SpatialBelief(
                    subject=bu["subject"],
                    claim=bu["claim"],
                    provenance=bu["provenance"],
                    observed_at=elapsed,
                    confidence=float(bu["confidence"]),
                )
                if mem.upsert_belief(belief):
                    st.spatial_beliefs = list(mem.beliefs.values())
                    self.logger.write("beliefs", {"agent_id": aid, **belief.to_dict()})

            # 3. Apply self-owned motion actions
            for act in dec.actions:
                atype = act["type"]
                if atype == "GO":
                    st.current_intent = CurrentIntent(type="GO", anchor=act["anchor"])
                elif atype == "STAY":
                    st.current_intent = CurrentIntent(
                        type="STAY", anchor=obs.current_goal if obs.reached_goal else "", position=obs.position
                    )
                elif atype == "DWELL":
                    secs = float(act.get("seconds", 10.0))
                    st.current_intent = CurrentIntent(
                        type="DWELL",
                        anchor=obs.current_goal if obs.reached_goal else "",
                        position=obs.position,
                        until_time=elapsed + secs,
                    )
                    st.next_review_time = min(st.next_review_time, elapsed + secs)
                elif atype == "WAIT_FOR":
                    timeout = float(act.get("timeout", 15.0))
                    st.current_intent = CurrentIntent(
                        type="WAIT_FOR",
                        anchor=act.get("anchor", obs.current_goal),
                        position=obs.position,
                        until_time=elapsed + timeout,
                        waiting_for=list(act.get("ids", [])),
                    )
                    st.next_review_time = min(st.next_review_time, elapsed + timeout)

            # 4. Apply protocol operations on the CommitmentLedger
            opening_text = dec.messages[0]["text"] if dec.messages else ""
            for op in dec.protocol_ops:
                otype = op["type"]
                if otype == "INVITE_TALK":
                    rec = self.ledger.create_invitation(
                        proposer_id=aid,
                        participants=op["participants"],
                        elapsed=elapsed,
                        opening_message=opening_text,
                    )
                    if rec is not None:
                        self.stats["invitations_sent"] += 1
                        mem.add_episode(
                            timestamp=elapsed,
                            kind="decision",
                            summary=f"Invited {rec.invitees} to talk: {opening_text}",
                            participants=rec.invitees,
                        )
                elif otype in ("ACCEPT_INVITE", "REJECT_INVITE"):
                    choice = "accept" if otype == "ACCEPT_INVITE" else "reject"
                    if choice == "accept":
                        self.stats["invitations_accepted"] += 1
                    else:
                        self.stats["invitations_rejected"] += 1
                    conv = self.ledger.respond_invitation(
                        invite_id=op["invite_id"],
                        agent_id=aid,
                        decision=choice,
                        elapsed=elapsed,
                        positions=positions,
                        rng=self.rng,
                        reply_message=opening_text if choice == "accept" else "",
                    )
                    if conv is not None and conv.turns:
                        # Record initial utterances (opening + any acceptance replies) in episodic memory & message log
                        for turn in conv.turns:
                            spk = int(turn["speaker"])
                            txt_t = str(turn["text"])
                            for p in conv.participants:
                                self.memories[p].add_episode(
                                    timestamp=elapsed,
                                    kind="utterance",
                                    summary=f"Agent {spk} said: {txt_t}",
                                    participants=conv.participants,
                                    source=f"agent:{spk}",
                                )
                            self.logger.write(
                                "messages",
                                {
                                    "elapsed": round(elapsed, 3),
                                    "conv_id": conv.conv_id,
                                    "from": spk,
                                    "to": [p for p in conv.participants if p != spk],
                                    "text": txt_t,
                                },
                            )
                elif otype in ("SAY", "PASS", "LEAVE_TALK"):
                    txt = op.get("text", "")
                    ok = self.ledger.record_talk_action(
                        conv_id=op["conv_id"],
                        agent_id=aid,
                        op_type=otype,
                        elapsed=elapsed,
                        text=txt,
                        round_idx=round_idx,
                    )
                    if ok and otype == "SAY":
                        conv = self.ledger.conversations[op["conv_id"]]
                        for p in conv.active_participants:
                            self.memories[p].add_episode(
                                timestamp=elapsed,
                                kind="utterance",
                                summary=f"Agent {aid} said: {txt}",
                                participants=conv.active_participants,
                                source=f"agent:{aid}",
                            )
                        self.logger.write(
                            "messages",
                            {
                                "elapsed": round(elapsed, 3),
                                "conv_id": conv.conv_id,
                                "from": aid,
                                "to": [p for p in conv.active_participants if p != aid],
                                "text": txt,
                            },
                        )
                elif otype == "PROPOSE":
                    comm = self.ledger.create_proposal(
                        proposer_id=aid,
                        activity=op["activity"],
                        anchor=op["anchor"],
                        participants=op["participants"],
                        elapsed=elapsed,
                        t_meet_global=op.get("t_meet"),
                    )
                    if comm is not None:
                        self.stats["proposals_sent"] += 1
                        mem.add_episode(
                            timestamp=elapsed,
                            kind="decision",
                            summary=f"Proposed {comm.activity} to {comm.anchor} with {comm.participants}",
                            participants=comm.participants,
                            anchor=comm.anchor,
                        )
                elif otype in ("ACCEPT", "REJECT", "COUNTER"):
                    if otype == "ACCEPT":
                        self.stats["proposals_accepted"] += 1
                    elif otype == "REJECT":
                        self.stats["proposals_rejected"] += 1
                    else:
                        self.stats["proposals_countered"] += 1
                    self.ledger.respond_proposal(
                        commit_id=op["commit_id"],
                        agent_id=aid,
                        op_type=otype,
                        elapsed=elapsed,
                        revision_id=op.get("revision_id"),
                        new_anchor=op.get("anchor"),
                        new_t_meet=op.get("t_meet"),
                    )
                elif otype == "LEAVE":
                    self.ledger.leave_commitment(
                        commit_id=op["commit_id"],
                        agent_id=aid,
                        elapsed=elapsed,
                    )

            # 5. Update review schedule & version
            if dec.next_review_after_seconds is not None:
                st.next_review_after_seconds = float(dec.next_review_after_seconds)
            st.last_decision_time = elapsed
            st.next_review_time = elapsed + st.next_review_after_seconds
            st.version += 1

            if dec.decision_summary:
                mem.add_episode(
                    timestamp=elapsed,
                    kind="decision",
                    summary=dec.decision_summary,
                    anchor=st.current_intent.anchor,
                )
            self.logger.write("decisions", {"elapsed": round(elapsed, 3), **dec.to_dict()})
        except Exception:
            # Transactional rollback: leave zero partial state on failure
            self.states[aid] = st_backup
            raise

    # ------------------------------------------------------------------
    # Main Re-Plan Step
    # ------------------------------------------------------------------

    def step(self, obs: SimStepObservation) -> OptimizerRequest:
        elapsed = float(obs.elapsed)
        positions = np.asarray(obs.pos[0], dtype=np.float64)

        # 1. Post-solve physical realization diagnostics (closing the physical-to-social loop)
        realization_outcomes = check_realization(
            obs=obs,
            prev_pos=self._prev_pos,
            prev_elapsed=self._prev_elapsed,
            ledger=self.ledger,
            config=self.config,
        )
        for ro in realization_outcomes:
            self.logger.write("realization", ro.to_dict())
            for aid in ro.participants:
                self.memories[aid].add_episode(
                    timestamp=elapsed,
                    kind="realization",
                    summary=ro.detail,
                    participants=ro.participants,
                )

        # 2. Exogenous world events + Ego-centric trajectory perception
        we_by_agent = self.world_events.due_for_agents(elapsed, positions, self.anchors)
        for aid, evs in we_by_agent.items():
            for we in evs:
                self.memories[aid].add_episode(
                    timestamp=elapsed,
                    kind="world_event",
                    summary=we.description,
                    anchor=we.anchor,
                    source="world_event",
                )
                if we.anchor:
                    b = SpatialBelief(
                        subject=we.anchor,
                        claim=we.description,
                        provenance="world_event",
                        observed_at=elapsed,
                        confidence=0.95,
                    )
                    self.memories[aid].upsert_belief(b)
                    self.states[aid].spatial_beliefs = list(self.memories[aid].beliefs.values())

        observations = extract_perception(
            obs=obs,
            ledger=self.ledger,
            states=self.states,
            anchors=self.anchors,
            anchor_meta=self.anchor_meta,
            world_events_by_agent=we_by_agent,
            realization_outcomes=realization_outcomes,
            config=self.config,
        )

        # 3. Extract boundary events
        events = self.scheduler.extract_boundary_events(
            observations=observations,
            states=self.states,
            ledger=self.ledger,
            elapsed=elapsed,
        )
        for ev in events:
            self.logger.write("events", ev.to_dict())

        # 4. Zero-sim-time lockstep negotiation & conversation rounds
        for rnd in range(self.config.max_rounds_per_boundary):
            batch = self.scheduler.due_batch(events, self.ledger)
            if not batch:
                break

            ordered_ids = sorted(batch.keys())
            prompts = [
                self.context_builder.build_messages(
                    identity=self.identities[aid],
                    state=self.states[aid],
                    observation=observations[aid],
                    memory=self.memories[aid],
                    ledger=self.ledger,
                    decision_type=batch[aid][0],
                    events=batch[aid][1],
                )
                for aid in ordered_ids
            ]

            raw_outputs, _gen_stats = self.backend.generate_batch(prompts)

            # Validate + single-shot batched repair for any invalid outputs
            validated: dict[int, DecisionOutput] = {}
            repair_ids: list[int] = []
            repair_prompts: list[list[dict[str, str]]] = []
            repair_errors: dict[int, str] = {}

            prior_conv_texts = {
                cid: [str(t.get("text", "")) for t in conv.turns]
                for cid, conv in self.ledger.conversations.items()
                if conv.status == "active"
            }

            for aid, raw_txt, msgs in zip(ordered_ids, raw_outputs, prompts):
                dtype = batch[aid][0]
                vis = self._visible_agent_ids(aid, observations[aid])
                dec, err = validate_decision(
                    raw_txt,
                    agent_id=aid,
                    expected_version=self.states[aid].version,
                    decision_type=dtype,
                    observation=observations[aid],
                    visible_agent_ids=vis,
                    valid_anchors=self.valid_anchors,
                    config=self.config,
                    prior_conv_texts=prior_conv_texts,
                )
                if dec is not None:
                    validated[aid] = dec
                elif self.config.max_repair_attempts > 0:
                    repair_ids.append(aid)
                    repair_errors[aid] = err or "Unknown validation error"
                    repair_prompts.append(
                        msgs
                        + [
                            {"role": "assistant", "content": raw_txt},
                            {
                                "role": "user",
                                "content": (
                                    f"Your previous JSON failed validation: {err}. "
                                    "Return ONLY a corrected valid JSON object matching the schema."
                                ),
                            },
                        ]
                    )
                else:
                    validated[aid] = fallback_noop_decision(
                        aid, self.states[aid].version, dtype, err or "validation_error"
                    )

            if repair_ids:
                rep_outputs, _ = self.backend.generate_batch(repair_prompts)
                for aid, rep_txt in zip(repair_ids, rep_outputs):
                    dtype = batch[aid][0]
                    vis = self._visible_agent_ids(aid, observations[aid])
                    dec, err = validate_decision(
                        rep_txt,
                        agent_id=aid,
                        expected_version=self.states[aid].version,
                        decision_type=dtype,
                        observation=observations[aid],
                        visible_agent_ids=vis,
                        valid_anchors=self.valid_anchors,
                        config=self.config,
                        prior_conv_texts=prior_conv_texts,
                    )
                    if dec is not None:
                        dec.repaired = True
                        validated[aid] = dec
                    else:
                        validated[aid] = fallback_noop_decision(
                            aid,
                            self.states[aid].version,
                            dtype,
                            f"{repair_errors[aid]} -> repair failed: {err}",
                        )

            # Fair seeded commit ordering (eliminates fixed ID-0 bias)
            for aid in self.scheduler.fair_commit_order(ordered_ids, self.rng):
                self._apply_decision(validated[aid], observations[aid], positions, rnd)

            events = self.ledger.drain_new_events()
            for ev in events:
                self.logger.write("events", ev.to_dict())

        # Close turn-taking on any conversation that reached the boundary round budget
        self.ledger.close_open_conversations_for_boundary(elapsed)
        self.ledger.expire_stale_invitations(elapsed)

        # Flush new ledger entries to JSONL
        for rec in self.ledger.event_log[self._last_ledger_log_idx :]:
            self.logger.write("ledger", rec)
        self._last_ledger_log_idx = len(self.ledger.event_log)

        # 5. Compute event-driven next time_step and compile OptimizerRequest
        time_step = self.scheduler.next_time_step(
            elapsed=elapsed,
            horizon=obs.horizon,
            observations=observations,
            states=self.states,
            ledger=self.ledger,
            world_events=self.world_events,
        )
        req = self.compiler.compile(
            ledger=self.ledger,
            states=self.states,
            obs=obs,
            time_step=time_step,
            scripted_attract=self.scripted_attract,
        )

        # Log snapshots & compiled request
        self.logger.write(
            "compiled_requests",
            {
                "iteration": obs.iteration,
                "elapsed": round(elapsed, 3),
                "time_step": round(req.time_step, 4),
                "goals": req.goals,
                "attraction": req.attraction,
                "provenance": req.provenance,
                "constraint_load": req.constraint_load,
            },
        )
        self.logger.write(
            "state_snapshots",
            {
                "iteration": obs.iteration,
                "elapsed": round(elapsed, 3),
                "states": [s.to_dict() for s in self.states],
            },
        )

        self._prev_pos = np.asarray(obs.pos, dtype=np.float64).copy()
        self._prev_elapsed = elapsed
        return req
