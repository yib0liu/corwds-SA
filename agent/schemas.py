"""Core data schemas for the decentralized social-physical agent system.

Every record is JSON-serializable for append-only JSONL logging and deterministic replay.
The optimizer contract (OptimizerRequest) is strictly bounded to the fixed interface
accepted by math/optimizer5.py: ends, attraction_constraints, and time_step.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AgentSystemConfig:
    """Runtime parameters for the decentralized agent layer (optimizer untouched)."""

    # Fixed optimizer-boundary parameters (mirrored from SimConfig / math/config.yml)
    opt_ahead: float = 10.0
    window: float = 5.0
    min_step: float = 0.5
    sim_fps: int = 60
    sim_time: float = 50.0
    social_thres: float = 1.5
    coll_tau: float = 0.35
    attr_sigma: float = 1.2
    t_thres: float = 0.5
    per_word: float = 0.2
    v_meet: float = 1.8
    reach_tol: float = 0.5
    end_sep: float = 0.9  # default 2*coll_tau + 0.2; <= 0 for shared_goals

    # Perception & scheduling
    encounter_hysteresis: float = 0.6
    anchor_crowd_radius: float = 2.5
    max_group_size: int = 4
    max_rounds_per_boundary: int = 8
    max_talk_turns: int = 6
    max_review_seconds: float = 45.0
    default_review_seconds: float = 25.0
    rendezvous_depart_margin: float = 1.5
    rendezvous_default_duration: float = 4.0

    # Realization diagnostics tolerances
    realization_dist_tol: float = 0.6        # attr_sigma + tol
    realization_min_frac: float = 0.5        # fraction of active samples within tol
    group_cohesion_tol: float = 2.5          # max pair distance for go_together
    arrival_spread_tol: float = 4.0          # max arrival time spread (s)

    # Memory & prompt budgeting
    prompt_char_budget: int = 6000
    max_episodic_in_prompt: int = 8
    max_partner_episodes: int = 5
    max_beliefs_in_prompt: int = 8
    consolidation_threshold: int = 40

    # LLM inference
    model_path: str = "llm/Qwen3-4B"
    backend: str = "transformers"            # "transformers" | "vllm" | "mock"
    enable_thinking: bool = False
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.15
    max_new_tokens: int = 512
    max_repair_attempts: int = 1
    seed: int = 42
    prompt_version: str = "v1.0"

    @property
    def encounter_radius(self) -> float:
        return float(self.social_thres + 2.0 * self.coll_tau)


# ---------------------------------------------------------------------------
# Identity & Personality (frozen within a run)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BigFiveTraits:
    openness: float = 0.5
    conscientiousness: float = 0.5
    extraversion: float = 0.5
    agreeableness: float = 0.5
    negative_emotionality: float = 0.5

    def __post_init__(self) -> None:
        for name in (
            "openness",
            "conscientiousness",
            "extraversion",
            "agreeableness",
            "negative_emotionality",
        ):
            val = float(getattr(self, name))
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"Trait {name} must be in [0, 1], got {val}")

    def to_dict(self) -> dict[str, float]:
        return {
            "openness": self.openness,
            "conscientiousness": self.conscientiousness,
            "extraversion": self.extraversion,
            "agreeableness": self.agreeableness,
            "negative_emotionality": self.negative_emotionality,
        }


@dataclass(frozen=True)
class AgentIdentity:
    agent_id: int
    name: str
    role: str = "visitor"
    traits: BigFiveTraits = field(default_factory=BigFiveTraits)
    values: tuple[str, ...] = ()
    interests: dict[str, float] = field(default_factory=dict)
    background: str = ""
    communication_style: str = "Natural and concise"
    initial_goal: str = ""
    raw_personality: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "role": self.role,
            "traits": self.traits.to_dict(),
            "values": list(self.values),
            "interests": dict(self.interests),
            "background": self.background,
            "communication_style": self.communication_style,
            "initial_goal": self.initial_goal,
        }


# ---------------------------------------------------------------------------
# Private Dynamic State (LLM-updated via validated patches)
# ---------------------------------------------------------------------------

@dataclass
class SubjectiveState:
    mood: str = "neutral"
    energy: float = 0.75
    social_desire: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {"mood": self.mood, "energy": round(self.energy, 3),
                "social_desire": round(self.social_desire, 3)}


@dataclass
class AgendaItem:
    anchor: str
    priority: float = 0.5
    status: Literal["active", "maybe", "done", "dropped"] = "maybe"

    def to_dict(self) -> dict[str, Any]:
        return {"anchor": self.anchor, "priority": round(self.priority, 3), "status": self.status}


@dataclass
class CurrentIntent:
    type: Literal["GO", "STAY", "DWELL", "WAIT_FOR"] = "GO"
    anchor: str = ""
    position: tuple[float, float] | None = None
    until_time: float | None = None
    waiting_for: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": self.type, "anchor": self.anchor}
        if self.position is not None:
            d["position"] = [round(self.position[0], 3), round(self.position[1], 3)]
        if self.until_time is not None:
            d["until_time"] = round(self.until_time, 3)
        if self.waiting_for:
            d["waiting_for"] = list(self.waiting_for)
        return d


@dataclass
class Relationship:
    affinity: float = 0.5
    trust: float = 0.5
    familiarity: float = 0.0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "affinity": round(self.affinity, 3),
            "trust": round(self.trust, 3),
            "familiarity": round(self.familiarity, 3),
            "note": self.note,
        }


@dataclass
class SpatialBelief:
    subject: str
    claim: str
    provenance: str  # "direct_observation" | "told_by:<id>" | "world_event"
    observed_at: float
    confidence: float = 0.7

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "claim": self.claim,
            "provenance": self.provenance,
            "observed_at": round(self.observed_at, 2),
            "confidence": round(self.confidence, 3),
        }


@dataclass
class AgentPrivateState:
    agent_id: int
    version: int = 0
    subjective: SubjectiveState = field(default_factory=SubjectiveState)
    agenda: list[AgendaItem] = field(default_factory=list)
    current_intent: CurrentIntent = field(default_factory=CurrentIntent)
    relationships: dict[int, Relationship] = field(default_factory=dict)
    spatial_beliefs: list[SpatialBelief] = field(default_factory=list)
    next_review_after_seconds: float = 25.0
    last_decision_time: float = -1e9
    next_review_time: float = 25.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "version": self.version,
            "subjective": self.subjective.to_dict(),
            "agenda": [a.to_dict() for a in self.agenda],
            "current_intent": self.current_intent.to_dict(),
            "relationships": {str(k): v.to_dict() for k, v in self.relationships.items()},
            "spatial_beliefs": [b.to_dict() for b in self.spatial_beliefs],
            "next_review_after_seconds": round(self.next_review_after_seconds, 2),
        }


# ---------------------------------------------------------------------------
# Perception, Realization Diagnostics, and World Events
# ---------------------------------------------------------------------------

@dataclass
class CPAEncounter:
    other_id: int
    t_cpa: float
    d_cpa: float
    current_dist: float
    motion_role: Literal["approaching", "co-moving", "passing", "stationary_at"]
    heading_anchor: str
    visible_group: list[int] = field(default_factory=list)
    in_conversation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AnchorCrowding:
    anchor: str
    count: int
    trend: Literal["filling", "stable", "clearing"]
    distance_from_self: float
    eta_from_self: float
    capacity: int | None = None
    status: str = "open"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldEvent:
    event_id: str
    time: float
    description: str
    anchor: str = ""
    radius: float = -1.0  # <= 0 means global PA announcement
    source: str = "world_event"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RealizationOutcome:
    record_id: str
    kind: Literal["conversation", "go_together", "rendezvous"]
    participants: list[int]
    status: Literal[
        "realized",
        "partial_proximity",
        "missed_unreachable",
        "separated_en_route",
        "arrived_desynced",
    ]
    min_dist: float
    max_dist: float
    in_tol_frac: float
    detail: str
    elapsed: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentObservation:
    agent_id: int
    elapsed: float
    remaining_time: float
    since_last_decision: float
    position: tuple[float, float]
    current_goal: str
    goal_dist: float
    goal_eta: float
    reached_goal: bool
    encounters: list[CPAEncounter] = field(default_factory=list)
    anchor_crowding: list[AnchorCrowding] = field(default_factory=list)
    world_events: list[WorldEvent] = field(default_factory=list)
    realization_outcomes: list[RealizationOutcome] = field(default_factory=list)
    detour_costs: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "elapsed": round(self.elapsed, 2),
            "remaining_time": round(self.remaining_time, 2),
            "since_last_decision": round(self.since_last_decision, 2),
            "position": [round(self.position[0], 2), round(self.position[1], 2)],
            "current_goal": self.current_goal,
            "goal_dist": round(self.goal_dist, 2),
            "goal_eta": round(self.goal_eta, 2),
            "reached_goal": self.reached_goal,
            "encounters": [e.to_dict() for e in self.encounters],
            "anchor_crowding": [c.to_dict() for c in self.anchor_crowding],
            "world_events": [w.to_dict() for w in self.world_events],
            "realization_outcomes": [r.to_dict() for r in self.realization_outcomes],
            "detour_costs": {k: round(v, 2) for k, v in self.detour_costs.items()},
        }


# ---------------------------------------------------------------------------
# Events & Decisions
# ---------------------------------------------------------------------------

EventType = Literal[
    "ENCOUNTER_PREDICTED",
    "ARRIVED",
    "MESSAGE",
    "INVITATION",
    "PROPOSAL_UPDATE",
    "CONVERSATION_ENDED",
    "PARTNER_LEFT",
    "RENDEZVOUS_DEPARTURE",
    "RENDEZVOUS_MISSED",
    "REALIZATION_FAILURE",
    "WORLD_EVENT",
    "REVIEW_DUE",
    "LIVENESS",
]

DecisionType = Literal[
    "encounter",
    "invitation_reply",
    "talk_turn",
    "proposal_reply",
    "arrival",
    "realization_recovery",
    "review",
]


@dataclass
class ScheduledEvent:
    event_id: str
    event_type: EventType
    agent_id: int
    elapsed: float
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "agent_id": self.agent_id,
            "elapsed": round(self.elapsed, 3),
            "payload": self.payload,
        }


@dataclass
class DecisionOutput:
    agent_id: int
    base_version: int
    decision_type: DecisionType
    state_patch: dict[str, Any] = field(default_factory=dict)
    belief_updates: list[dict[str, Any]] = field(default_factory=list)
    actions: list[dict[str, Any]] = field(default_factory=list)
    protocol_ops: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    next_review_after_seconds: float | None = None
    decision_summary: str = ""
    raw_text: str = ""
    repaired: bool = False
    is_fallback_noop: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "base_version": self.base_version,
            "decision_type": self.decision_type,
            "state_patch": self.state_patch,
            "belief_updates": self.belief_updates,
            "actions": self.actions,
            "protocol_ops": self.protocol_ops,
            "messages": self.messages,
            "next_review_after_seconds": self.next_review_after_seconds,
            "decision_summary": self.decision_summary,
            "repaired": self.repaired,
            "is_fallback_noop": self.is_fallback_noop,
        }


# ---------------------------------------------------------------------------
# Commitment Ledger Records
# ---------------------------------------------------------------------------

LedgerStatus = Literal[
    "pending",
    "committed",
    "active",
    "withdrawn",
    "expired",
    "failed_physical",
    "completed",
]


@dataclass
class InvitationRecord:
    invite_id: str
    proposer_id: int
    invitees: list[int]
    created_at: float
    responses: dict[int, str] = field(default_factory=dict)  # agent_id -> "accept"|"reject"|"ignore"
    reply_messages: dict[int, str] = field(default_factory=dict)  # agent_id -> optional acceptance utterance
    status: LedgerStatus = "pending"
    opening_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "invite_id": self.invite_id,
            "proposer_id": self.proposer_id,
            "invitees": list(self.invitees),
            "created_at": round(self.created_at, 3),
            "responses": {str(k): v for k, v in self.responses.items()},
            "reply_messages": {str(k): v for k, v in self.reply_messages.items()},
            "status": self.status,
            "opening_message": self.opening_message,
        }


@dataclass
class ConversationRecord:
    conv_id: str
    participants: list[int]
    active_participants: list[int]
    created_at: float
    t0_global: float
    t1_global: float
    turns: list[dict[str, Any]] = field(default_factory=list)  # {speaker, to, text, round}
    passed_since_last_say: set[int] = field(default_factory=set)
    consent_events: dict[int, str] = field(default_factory=dict)  # agent_id -> event_id
    status: LedgerStatus = "active"
    is_open_for_turns: bool = True
    interrupted_by_budget: bool = False
    realization_checked: bool = False

    def total_words(self) -> int:
        return sum(len(str(t.get("text", "")).split()) for t in self.turns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "conv_id": self.conv_id,
            "participants": list(self.participants),
            "active_participants": list(self.active_participants),
            "created_at": round(self.created_at, 3),
            "t0_global": round(self.t0_global, 3),
            "t1_global": round(self.t1_global, 3),
            "turns": list(self.turns),
            "consent_events": {str(k): v for k, v in self.consent_events.items()},
            "status": self.status,
            "is_open_for_turns": self.is_open_for_turns,
            "interrupted_by_budget": self.interrupted_by_budget,
        }


@dataclass
class CommitmentRecord:
    commit_id: str
    revision_id: int
    activity: Literal["go_together", "rendezvous"]
    proposer_id: int
    participants: list[int]
    anchor: str
    created_at: float
    t_meet_global: float | None = None        # for rendezvous
    duration: float = 4.0                     # for rendezvous
    start_after_conv_id: str | None = None    # for go_together after a conversation
    consents: dict[int, tuple[int, str]] = field(default_factory=dict)  # aid -> (revision_id, event_id)
    rejections: dict[int, str] = field(default_factory=dict)
    departed_members: set[int] = field(default_factory=set)
    status: LedgerStatus = "pending"
    arrival_times: dict[int, float] = field(default_factory=dict)
    realization_checked: bool = False

    @property
    def active_members(self) -> list[int]:
        return [p for p in self.participants if p not in self.departed_members]

    def has_unanimous_consent(self) -> bool:
        members = self.active_members
        if len(members) < 2:
            return False
        for m in members:
            rec = self.consents.get(m)
            if rec is None or rec[0] != self.revision_id:
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_id": self.commit_id,
            "revision_id": self.revision_id,
            "activity": self.activity,
            "proposer_id": self.proposer_id,
            "participants": list(self.participants),
            "active_members": self.active_members,
            "anchor": self.anchor,
            "created_at": round(self.created_at, 3),
            "t_meet_global": round(self.t_meet_global, 3) if self.t_meet_global is not None else None,
            "duration": round(self.duration, 3),
            "consents": {str(k): [v[0], v[1]] for k, v in self.consents.items()},
            "status": self.status,
            "arrival_times": {str(k): round(v, 3) for k, v in self.arrival_times.items()},
        }


# ---------------------------------------------------------------------------
# Optimizer Bridge (Fixed Boundary)
# ---------------------------------------------------------------------------

@dataclass
class SimStepObservation:
    """Snapshot passed from sim/run_world.py into AgentRuntime.step(obs)."""

    pos: np.ndarray                 # (T, N, 2) float64 planned positions on [0, horizon]
    reach: list[bool]               # length N
    info: dict[str, Any]            # optimizer5 info dict
    elapsed: float                  # global simulation time (s)
    iteration: int                  # re-plan iteration index
    horizon: float                  # active horizon length (<= opt_ahead)
    prev_time_step: float = 0.0     # time_step actually flown in the previous iteration


@dataclass
class OptimizerRequest:
    """Output of AgentRuntime.step(obs) consumed by sim/run_world.py."""

    ends: np.ndarray                             # (N, 2) float64 target endpoints
    goals: list[str]                             # length N anchor names (for logging/compat)
    attraction: list[list[Any]]                  # [[[ids], [t0, t1]], ...] in local horizon [0, horizon]
    time_step: float                             # quantized execution step in (0, horizon]
    dialog_exports: list[list[Any]] = field(default_factory=list)   # [[global_t, [[id, text], ...]]]
    attract_exports: list[list[Any]] = field(default_factory=list)  # [[ids, [global_t0, global_t1]]]
    provenance: list[dict[str, Any]] = field(default_factory=list)  # audit trail per attraction term
    constraint_load: dict[str, Any] = field(default_factory=dict)   # telemetry for evaluation
