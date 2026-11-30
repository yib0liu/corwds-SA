"""Prefix-cache-friendly, strictly isolated prompt builder.

Each agent's prompt is split into:
  1. System message: SYSTEM_PROMPT_CORE + static world/anchors prefix (identical across all agents
     at every boundary -> maximizes KV-cache / prefix-cache hit rate).
  2. User message: strictly private identity, dynamic state, ego-centric observation,
     working memory (open invitations/conversations/commitments), retrieved episodic/social/belief
     memory, and decision-type menu.

Incoming peer speech is wrapped in `<PEER_SPEECH>` delimiters and treated strictly as data.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from .memory import AgentMemoryStore
from .prompts import DECISION_MENUS, SYSTEM_PROMPT_CORE
from .schemas import (
    AgentIdentity,
    AgentObservation,
    AgentPrivateState,
    AgentSystemConfig,
    DecisionType,
    ScheduledEvent,
)

if TYPE_CHECKING:
    from .protocol import CommitmentLedger


def _format_peer_speech(speaker_id: int, text: str) -> str:
    safe_text = str(text).replace("<PEER_SPEECH>", "").replace("</PEER_SPEECH>", "").strip()
    return f"Agent {speaker_id}: <PEER_SPEECH>{safe_text}</PEER_SPEECH>"


def _format_conversation_turn(speaker_id: int, self_id: int, text: str) -> str:
    safe_text = str(text).replace("<PEER_SPEECH>", "").replace("</PEER_SPEECH>", "").strip()
    if speaker_id == self_id:
        return f"You (Agent {self_id}): {safe_text}"
    return f"Agent {speaker_id}: <PEER_SPEECH>{safe_text}</PEER_SPEECH>"


class ContextBuilder:
    """Assembles bounded, prefix-cache-friendly chat messages for one agent decision."""

    def __init__(self, static_world_prefix: str, config: AgentSystemConfig) -> None:
        self.system_message = f"{SYSTEM_PROMPT_CORE}\n\n{static_world_prefix}"
        self.config = config

    def build_messages(
        self,
        *,
        identity: AgentIdentity,
        state: AgentPrivateState,
        observation: AgentObservation,
        memory: AgentMemoryStore,
        ledger: "CommitmentLedger",
        decision_type: DecisionType,
        events: list[ScheduledEvent],
    ) -> list[dict[str, str]]:
        """Build [system, user] messages with strict per-agent epistemic isolation."""
        aid = identity.agent_id

        # Gather partner IDs relevant to this decision
        partner_ids: list[int] = [e.other_id for e in observation.encounters]
        working = ledger.working_view_for_agent(aid, observation.elapsed)
        for inv in working["pending_invitations"]:
            partner_ids.append(inv["proposer_id"])
            partner_ids.extend(inv["invitees"])
        for conv in working["active_conversations"]:
            partner_ids.extend(conv["active_participants"])
        for comm in working["active_commitments"]:
            partner_ids.extend(comm["active_members"])
        for prop in working["pending_proposals"]:
            partner_ids.extend(prop["participants"])

        active_conv_texts = {
            str(t.get("text", "")).strip()
            for conv in working["active_conversations"]
            for t in conv.get("turns", [])
            if str(t.get("text", "")).strip()
        }
        relevant_anchors = [state.current_intent.anchor] + [a.anchor for a in state.agenda]
        retrieved = memory.retrieve_for_prompt(
            partner_ids=partner_ids,
            relevant_anchors=relevant_anchors,
            exclude_utterances=active_conv_texts,
        )

        # Format open conversations: own lines as "You (Agent <id>)", others wrapped in <PEER_SPEECH>
        conv_blocks = []
        for conv in working["active_conversations"]:
            lines = [
                _format_conversation_turn(int(t["speaker"]), aid, t["text"])
                for t in conv.get("turns", [])[-8:]
            ]
            conv_blocks.append(
                {
                    "conv_id": conv["conv_id"],
                    "participants": conv["active_participants"],
                    "t0_global": conv["t0_global"],
                    "t1_global": conv["t1_global"],
                    "transcript": lines,
                }
            )

        inv_blocks = []
        for inv in working["pending_invitations"]:
            inv_blocks.append(
                {
                    "invite_id": inv["invite_id"],
                    "from_agent": inv["proposer_id"],
                    "invitees": inv["invitees"],
                    "opening": _format_peer_speech(inv["proposer_id"], inv.get("opening_message", "")),
                }
            )

        # Format encounters neutrally as objective trajectory observations
        enc_lines = []
        for enc in observation.encounters[:6]:
            grp = f", visibly walking with {enc.visible_group}" if enc.visible_group else ""
            talking = ", currently talking" if enc.in_conversation else ""
            enc_lines.append(
                f"Agent {enc.other_id} ({enc.motion_role} toward {enc.heading_anchor}{grp}{talking}): "
                f"now {enc.current_dist:.1f}m away, closest approach {enc.d_cpa:.1f}m in {enc.t_cpa:.1f}s."
            )

        payload: dict[str, Any] = {
            "identity": identity.to_dict(),
            "private_state": state.to_dict(),
            "clock": {
                "elapsed_s": round(observation.elapsed, 2),
                "remaining_s": round(observation.remaining_time, 2),
                "since_last_decision_s": round(observation.since_last_decision, 2),
            },
            "self_motion": {
                "position": [round(observation.position[0], 2), round(observation.position[1], 2)],
                "current_goal": observation.current_goal,
                "goal_dist_m": round(observation.goal_dist, 2),
                "goal_eta_s": round(observation.goal_eta, 2),
                "reached_goal": observation.reached_goal,
            },
            "predicted_encounters": enc_lines,
            "anchor_crowding": [c.to_dict() for c in observation.anchor_crowding],
            "detour_extra_seconds": {k: round(v, 1) for k, v in observation.detour_costs.items()},
            "world_events": [w.to_dict() for w in observation.world_events],
            "physical_realization_outcomes": [r.to_dict() for r in observation.realization_outcomes],
            "trigger_events": [e.to_dict() for e in events[:6]],
            "working_memory": {
                "pending_invitations": inv_blocks,
                "active_conversations": conv_blocks,
                "pending_proposals": working["pending_proposals"],
                "active_commitments": working["active_commitments"],
            },
            "retrieved_memory": retrieved,
        }

        menu = DECISION_MENUS[decision_type]
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

        # Enforce hard character budget by trimming retrieved_memory first (working memory preserved)
        if len(body) > self.config.prompt_char_budget:
            payload["retrieved_memory"]["recent_episodes"] = payload["retrieved_memory"]["recent_episodes"][-3:]
            payload["retrieved_memory"]["summaries"] = []
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if len(body) > self.config.prompt_char_budget:
            payload["retrieved_memory"]["partner_memories"] = {}
            payload["anchor_crowding"] = payload["anchor_crowding"][:6]
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

        user_message = f"{menu}\n\nYour Private Context:\n{body}"
        return [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": user_message},
        ]
