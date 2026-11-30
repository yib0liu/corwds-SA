"""Strict decision schema, authority, visibility, and bounds validator with single-shot repair.

If validation fails even after one bounded repair attempt, retains the previous valid state,
logs a technical no-op, and returns CONTINUE. Never fabricates a social decision.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .schemas import (
    AgentObservation,
    AgentPrivateState,
    AgentSystemConfig,
    DecisionOutput,
    DecisionType,
)


_VALID_ACTION_TYPES = {"CONTINUE", "GO", "STAY", "DWELL", "WAIT_FOR"}
_VALID_PROTOCOL_OPS = {
    "INVITE_TALK",
    "ACCEPT_INVITE",
    "REJECT_INVITE",
    "SAY",
    "PASS",
    "LEAVE_TALK",
    "PROPOSE",
    "ACCEPT",
    "REJECT",
    "COUNTER",
    "LEAVE",
}


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Strip optional <think> blocks / markdown fences and parse a single JSON object."""
    text = raw_text.strip()
    # Strip Qwen3 thinking blocks if enabled
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = text.replace("```json", "").replace("```", "").strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        # Try extracting first {...} block
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No JSON object found in model output")
        obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("Top-level JSON must be an object")
    return obj


def _clamp01(val: Any, name: str) -> float:
    f = float(val)
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {f}")
    return f


def _is_duplicate_utterance(text: str, prior_texts: list[str]) -> bool:
    """Return True if `text` verbatim-repeats or nearly echoes any prior line in the conversation."""
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if not toks:
        return False
    norm = " ".join(toks)
    tok_set = set(toks)
    for prev in prior_texts:
        ptoks = re.findall(r"[a-z0-9]+", str(prev).lower())
        if not ptoks:
            continue
        if norm == " ".join(ptoks):
            return True
        if len(tok_set) >= 4 and len(ptoks) >= 4:
            pset = set(ptoks)
            jaccard = len(tok_set & pset) / max(len(tok_set | pset), 1)
            if jaccard >= 0.78:
                return True
    return False


def validate_decision(
    raw_text: str,
    *,
    agent_id: int,
    expected_version: int,
    decision_type: DecisionType,
    observation: AgentObservation,
    visible_agent_ids: set[int],
    valid_anchors: set[str],
    config: AgentSystemConfig,
    prior_conv_texts: dict[str, list[str]] | None = None,
) -> tuple[DecisionOutput | None, str | None]:
    """Validate raw LLM JSON output against schema, visibility, bounds, and authority.

    Returns (DecisionOutput, None) on success, or (None, concise_error_message) on failure.
    """
    try:
        data = extract_json_object(raw_text)
    except Exception as ex:
        return None, f"Invalid JSON: {ex}"

    # Authority check: agent_id must match self
    out_aid = data.get("agent_id", agent_id)
    try:
        if int(out_aid) != agent_id:
            return None, f"Authority violation: agent_id={out_aid} != self ({agent_id})"
    except (TypeError, ValueError):
        return None, f"Invalid agent_id: {out_aid!r}"

    # Optimistic version check
    out_ver = data.get("base_version", expected_version)
    try:
        if int(out_ver) != expected_version:
            return None, f"Version mismatch: base_version={out_ver} != expected {expected_version}"
    except (TypeError, ValueError):
        return None, f"Invalid base_version: {out_ver!r}"

    # Validate state_patch
    state_patch = data.get("state_patch") or {}
    if not isinstance(state_patch, dict):
        return None, "state_patch must be an object"
    clean_patch: dict[str, Any] = {}
    if "subjective" in state_patch and state_patch["subjective"] is not None:
        subj = state_patch["subjective"]
        if not isinstance(subj, dict):
            return None, "state_patch.subjective must be an object"
        clean_subj: dict[str, Any] = {}
        if "mood" in subj and subj["mood"] is not None:
            clean_subj["mood"] = str(subj["mood"])[:60]
        if "energy" in subj and subj["energy"] is not None:
            try:
                clean_subj["energy"] = _clamp01(subj["energy"], "energy")
            except ValueError as ex:
                return None, str(ex)
        if "social_desire" in subj and subj["social_desire"] is not None:
            try:
                clean_subj["social_desire"] = _clamp01(subj["social_desire"], "social_desire")
            except ValueError as ex:
                return None, str(ex)
        if clean_subj:
            clean_patch["subjective"] = clean_subj

    if "agenda_updates" in state_patch and state_patch["agenda_updates"] is not None:
        ag_list = state_patch["agenda_updates"]
        if not isinstance(ag_list, list):
            return None, "agenda_updates must be a list"
        clean_ag = []
        for item in ag_list:
            if not isinstance(item, dict):
                return None, "agenda_updates entry must be an object"
            anch = str(item.get("anchor", ""))
            if anch not in valid_anchors:
                return None, f"Unknown anchor in agenda_updates: {anch!r}"
            status = str(item.get("status", "maybe"))
            if status not in ("active", "maybe", "done", "dropped"):
                return None, f"Invalid agenda status: {status!r}"
            try:
                prio = _clamp01(item.get("priority", 0.5), "priority")
            except ValueError as ex:
                return None, str(ex)
            clean_ag.append({"anchor": anch, "priority": prio, "status": status})
        if clean_ag:
            clean_patch["agenda_updates"] = clean_ag

    if "relationships" in state_patch and state_patch["relationships"] is not None:
        rels = state_patch["relationships"]
        if not isinstance(rels, dict):
            return None, "relationships must be an object"
        clean_rels: dict[str, Any] = {}
        for k, v in rels.items():
            try:
                other = int(k)
            except ValueError:
                return None, f"Invalid relationship agent key: {k!r}"
            if other == agent_id:
                return None, "Cannot set relationship with self"
            if other not in visible_agent_ids:
                return None, f"Cannot update relationship for unseen agent {other}"
            if not isinstance(v, dict):
                return None, f"Relationship for {other} must be an object"
            rel_out: dict[str, Any] = {}
            for fld in ("affinity", "trust", "familiarity"):
                if fld in v and v[fld] is not None:
                    try:
                        rel_out[fld] = _clamp01(v[fld], fld)
                    except ValueError as ex:
                        return None, str(ex)
            if "note" in v and v["note"] is not None:
                rel_out["note"] = str(v["note"])[:120]
            clean_rels[str(other)] = rel_out
        if clean_rels:
            clean_patch["relationships"] = clean_rels

    # Validate belief_updates
    raw_beliefs = data.get("belief_updates") or []
    if not isinstance(raw_beliefs, list):
        return None, "belief_updates must be a list"
    clean_beliefs: list[dict[str, Any]] = []
    for b in raw_beliefs[:5]:
        if not isinstance(b, dict):
            return None, "belief_updates item must be an object"
        subj_b = str(b.get("subject", "")).strip()
        claim = str(b.get("claim", "")).strip()
        if not subj_b or not claim:
            continue
        prov = str(b.get("provenance", "direct_observation")).strip()
        if not (prov in ("direct_observation", "world_event") or prov.startswith("told_by:")):
            return None, f"Invalid belief provenance: {prov!r}"
        try:
            conf = _clamp01(b.get("confidence", 0.7), "confidence")
        except ValueError as ex:
            return None, str(ex)
        clean_beliefs.append(
            {"subject": subj_b[:60], "claim": claim[:140], "provenance": prov, "confidence": conf}
        )

    # Validate actions
    raw_actions = data.get("actions") or [{"type": "CONTINUE"}]
    if not isinstance(raw_actions, list):
        return None, "actions must be a list"
    clean_actions: list[dict[str, Any]] = []
    for act in raw_actions:
        if not isinstance(act, dict):
            return None, "action must be an object"
        atype = str(act.get("type", "CONTINUE")).upper()
        if atype not in _VALID_ACTION_TYPES:
            return None, f"Unsupported action type: {atype!r}"
        if atype == "GO":
            anch = str(act.get("anchor", ""))
            if anch not in valid_anchors:
                return None, f"GO anchor {anch!r} not in valid anchors"
            clean_actions.append({"type": "GO", "anchor": anch})
        elif atype == "DWELL":
            secs = float(act.get("seconds", 10.0))
            secs = max(2.0, min(config.max_review_seconds, secs))
            clean_actions.append({"type": "DWELL", "seconds": secs})
        elif atype == "WAIT_FOR":
            anch = str(act.get("anchor", observation.current_goal))
            if anch and anch not in valid_anchors:
                return None, f"WAIT_FOR anchor {anch!r} not in valid anchors"
            ids = [int(x) for x in act.get("ids", []) if int(x) != agent_id]
            timeout = max(3.0, min(config.max_review_seconds, float(act.get("timeout", 15.0))))
            clean_actions.append({"type": "WAIT_FOR", "anchor": anch, "ids": ids, "timeout": timeout})
        else:
            clean_actions.append({"type": atype})

    # Validate protocol_ops
    raw_ops = data.get("protocol_ops") or []
    if not isinstance(raw_ops, list):
        return None, "protocol_ops must be a list"
    clean_ops: list[dict[str, Any]] = []
    accepted_invites = 0
    for op in raw_ops:
        if not isinstance(op, dict):
            return None, "protocol_op must be an object"
        otype = str(op.get("type", "")).upper()
        if otype not in _VALID_PROTOCOL_OPS:
            return None, f"Unsupported protocol_op: {otype!r}"
        if otype == "INVITE_TALK":
            parts = [int(x) for x in op.get("participants", [])]
            if agent_id not in parts:
                parts.append(agent_id)
            others = [p for p in set(parts) if p != agent_id]
            if not others:
                return None, "INVITE_TALK requires at least one other participant"
            if len(others) + 1 > config.max_group_size:
                return None, f"INVITE_TALK exceeds max group size {config.max_group_size}"
            bad = [p for p in others if p not in visible_agent_ids]
            if bad:
                return None, f"INVITE_TALK targets not in encounter view: {bad}"
            clean_ops.append({"type": "INVITE_TALK", "participants": sorted([agent_id, *others])})
        elif otype in ("ACCEPT_INVITE", "REJECT_INVITE"):
            iid = str(op.get("invite_id", ""))
            if not iid:
                return None, f"{otype} requires invite_id"
            if otype == "ACCEPT_INVITE":
                accepted_invites += 1
                if accepted_invites > 1:
                    return None, "Cannot accept more than one invitation simultaneously"
            clean_ops.append({"type": otype, "invite_id": iid})
        elif otype == "SAY":
            cid = str(op.get("conv_id", ""))
            txt = str(op.get("text", "")).strip()
            if not cid or not txt:
                return None, "SAY requires conv_id and non-empty text"
            if prior_conv_texts and cid in prior_conv_texts and _is_duplicate_utterance(txt, prior_conv_texts[cid]):
                return (
                    None,
                    "SAY repeats a line already in the conversation transcript; "
                    "reply with something new to advance the conversation or emit PASS instead",
                )
            clean_ops.append({"type": "SAY", "conv_id": cid, "text": txt[:160]})
        elif otype in ("PASS", "LEAVE_TALK"):
            cid = str(op.get("conv_id", ""))
            if not cid:
                return None, f"{otype} requires conv_id"
            clean_ops.append({"type": otype, "conv_id": cid})
        elif otype == "PROPOSE":
            act_kind = str(op.get("activity", "go_together"))
            if act_kind not in ("go_together", "rendezvous"):
                return None, f"Invalid PROPOSE activity: {act_kind!r}"
            anch = str(op.get("anchor", ""))
            if anch not in valid_anchors:
                return None, f"PROPOSE anchor {anch!r} not in valid anchors"
            parts = [int(x) for x in op.get("participants", [])]
            if agent_id not in parts:
                parts.append(agent_id)
            others = [p for p in set(parts) if p != agent_id]
            bad = [p for p in others if p not in visible_agent_ids]
            if bad or not others:
                return None, f"PROPOSE participants invalid/unseen: {parts}"
            if len(others) + 1 > config.max_group_size:
                return None, f"PROPOSE exceeds max group size {config.max_group_size}"
            entry: dict[str, Any] = {
                "type": "PROPOSE",
                "activity": act_kind,
                "anchor": anch,
                "participants": sorted([agent_id, *others]),
            }
            if act_kind == "rendezvous":
                if "t_meet" not in op or op["t_meet"] is None:
                    return None, "PROPOSE rendezvous requires t_meet (global seconds)"
                entry["t_meet"] = float(op["t_meet"])
            clean_ops.append(entry)
        elif otype in ("ACCEPT", "REJECT", "COUNTER", "LEAVE"):
            cid = str(op.get("commit_id", ""))
            if not cid:
                return None, f"{otype} requires commit_id"
            entry = {"type": otype, "commit_id": cid}
            if "revision_id" in op and op["revision_id"] is not None:
                entry["revision_id"] = int(op["revision_id"])
            if otype == "COUNTER":
                anch = str(op.get("anchor", ""))
                if anch and anch not in valid_anchors:
                    return None, f"COUNTER anchor {anch!r} not in valid anchors"
                if anch:
                    entry["anchor"] = anch
                if "t_meet" in op and op["t_meet"] is not None:
                    entry["t_meet"] = float(op["t_meet"])
            clean_ops.append(entry)

    # Validate messages
    raw_msgs = data.get("messages") or []
    if not isinstance(raw_msgs, list):
        return None, "messages must be a list"
    clean_msgs: list[dict[str, Any]] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        to_ids = [int(x) for x in m.get("to", []) if int(x) in visible_agent_ids and int(x) != agent_id]
        txt = str(m.get("text", "")).strip()
        if to_ids and txt:
            clean_msgs.append({"to": sorted(set(to_ids)), "text": txt[:160]})

    # Next review time
    next_rev = data.get("next_review_after_seconds")
    if next_rev is not None:
        try:
            next_rev = max(5.0, min(config.max_review_seconds, float(next_rev)))
        except (TypeError, ValueError):
            next_rev = config.default_review_seconds

    return (
        DecisionOutput(
            agent_id=agent_id,
            base_version=expected_version,
            decision_type=decision_type,
            state_patch=clean_patch,
            belief_updates=clean_beliefs,
            actions=clean_actions,
            protocol_ops=clean_ops,
            messages=clean_msgs,
            next_review_after_seconds=next_rev,
            decision_summary=str(data.get("decision_summary", ""))[:200],
            raw_text=raw_text,
        ),
        None,
    )


def fallback_noop_decision(
    agent_id: int,
    expected_version: int,
    decision_type: DecisionType,
    reason: str,
) -> DecisionOutput:
    """Technical no-op fallback when LLM output fails validation even after repair."""
    return DecisionOutput(
        agent_id=agent_id,
        base_version=expected_version,
        decision_type=decision_type,
        actions=[{"type": "CONTINUE"}],
        decision_summary=f"Technical fallback no-op: {reason}",
        is_fallback_noop=True,
    )
