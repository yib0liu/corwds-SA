"""Population loading, structured identity creation, and scenario authoring.

Supports:
- Standard world scenarios (agents.json + anchors.json + env.txt)
- Extended scenario_spec.json (trait vectors, roles, prior social graph, anchor metadata,
  and exogenous world events) for controlled experiments and directable crowd authoring.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .schemas import (
    AgendaItem,
    AgentIdentity,
    AgentPrivateState,
    BigFiveTraits,
    CurrentIntent,
    Relationship,
    SubjectiveState,
    WorldEvent,
)


def _extract_name(raw_personality: str, agent_id: int) -> str:
    m = re.search(r"Name\s+is\s+([A-Za-z][A-Za-z0-9_-]*)", raw_personality or "")
    if m:
        return m.group(1)
    return f"Agent_{agent_id}"


def load_scenario_bundle(scenario_dir: Path) -> dict[str, Any]:
    """Load agents.json, anchors.json, env.txt, and optional scenario_spec.json."""
    scenario_dir = Path(scenario_dir)
    agents_raw = json.loads((scenario_dir / "agents.json").read_text())
    anchors = json.loads((scenario_dir / "anchors.json").read_text())
    env_path = scenario_dir / "env.txt"
    env = env_path.read_text().strip() if env_path.is_file() else ""
    spec_path = scenario_dir / "scenario_spec.json"
    spec = json.loads(spec_path.read_text()) if spec_path.is_file() else {}
    return {
        "agents_raw": agents_raw,
        "anchors": {k: [float(v[0]), float(v[1])] for k, v in anchors.items()},
        "environment": env,
        "anchor_meta": spec.get("anchor_meta", {}),
        "world_events": [
            WorldEvent(
                event_id=str(ev.get("event_id", f"we_{idx}")),
                time=float(ev["time"]),
                description=str(ev["description"]),
                anchor=str(ev.get("anchor", "")),
                radius=float(ev.get("radius", -1.0)),
            )
            for idx, ev in enumerate(spec.get("world_events", []))
        ],
        "prior_social_graph": spec.get("prior_social_graph", []),
        "agent_overrides": spec.get("agent_overrides", {}),
    }


def build_population(
    agents_raw: list[dict[str, Any]],
    anchors: dict[str, list[float]],
    *,
    agent_overrides: dict[str, dict[str, Any]] | None = None,
    prior_social_graph: list[dict[str, Any]] | None = None,
    default_review_seconds: float = 25.0,
) -> tuple[list[AgentIdentity], list[AgentPrivateState]]:
    """Construct validated, frozen identities and initial private states.

    Note: Code never maps traits to actions; traits here are strictly structured
    profile data passed into each agent's private prompt context.
    """
    overrides = agent_overrides or {}
    identities: list[AgentIdentity] = []
    states: list[AgentPrivateState] = []

    for i, raw in enumerate(agents_raw):
        ov = overrides.get(str(i), {})
        raw_pers = str(raw.get("personality", ""))
        goal = str(ov.get("goal", raw.get("goal", "")))
        if goal and goal not in anchors:
            raise ValueError(f"Agent {i} initial goal {goal!r} not in anchors {list(anchors)}")

        traits_dict = ov.get("traits", raw.get("traits", {}))
        traits = BigFiveTraits(
            openness=float(traits_dict.get("openness", 0.5)),
            conscientiousness=float(traits_dict.get("conscientiousness", 0.5)),
            extraversion=float(traits_dict.get("extraversion", 0.5)),
            agreeableness=float(traits_dict.get("agreeableness", 0.5)),
            negative_emotionality=float(traits_dict.get("negative_emotionality", 0.5)),
        )

        interests = {
            str(k): float(v)
            for k, v in ov.get("interests", raw.get("interests", {})).items()
            if str(k) in anchors
        }
        if goal and goal not in interests:
            interests[goal] = 0.8

        name = str(ov.get("name", raw.get("name", _extract_name(raw_pers, i))))
        role = str(ov.get("role", raw.get("role", "visitor")))
        values = tuple(str(v) for v in ov.get("values", raw.get("values", ())))
        background = str(ov.get("background", raw.get("background", raw_pers)))
        comm_style = str(ov.get("communication_style", raw.get("communication_style", "Natural and concise")))

        ident = AgentIdentity(
            agent_id=i,
            name=name,
            role=role,
            traits=traits,
            values=values,
            interests=interests,
            background=background,
            communication_style=comm_style,
            initial_goal=goal,
            raw_personality=raw_pers,
        )
        identities.append(ident)

        # Build initial agenda from initial_goal + interests
        agenda: list[AgendaItem] = []
        if goal:
            agenda.append(AgendaItem(anchor=goal, priority=0.85, status="active"))
        for anch, score in sorted(interests.items(), key=lambda kv: -kv[1]):
            if anch != goal and score >= 0.4:
                agenda.append(AgendaItem(anchor=anch, priority=round(score, 2), status="maybe"))

        st = AgentPrivateState(
            agent_id=i,
            version=0,
            subjective=SubjectiveState(
                mood=str(ov.get("initial_mood", "neutral")),
                energy=float(ov.get("initial_energy", 0.75)),
                social_desire=float(ov.get("initial_social_desire", 0.5)),
            ),
            agenda=agenda,
            current_intent=CurrentIntent(type="GO", anchor=goal),
            relationships={},
            spatial_beliefs=[],
            next_review_after_seconds=default_review_seconds,
            last_decision_time=-1e9,
            next_review_time=default_review_seconds,
        )
        states.append(st)

    # Seed prior social graph (directed or undirected edges)
    for edge in prior_social_graph or []:
        u = int(edge["from"])
        v = int(edge["to"])
        rel = Relationship(
            affinity=float(edge.get("affinity", 0.6)),
            trust=float(edge.get("trust", 0.6)),
            familiarity=float(edge.get("familiarity", 0.6)),
            note=str(edge.get("note", "Acquaintance")),
        )
        if 0 <= u < len(states) and 0 <= v < len(states) and u != v:
            states[u].relationships[v] = rel
            if edge.get("bidirectional", True):
                states[v].relationships[u] = Relationship(
                    affinity=rel.affinity,
                    trust=rel.trust,
                    familiarity=rel.familiarity,
                    note=rel.note,
                )

    return identities, states
