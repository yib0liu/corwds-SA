"""Formal consent-gated Commitment Ledger and multi-agent coordination protocol.

Enforces:
- Unanimous revision-exact consent for all shared physical commitments (conversations,
  go_together, scheduled rendezvous).
- Group size cap (<= max_group_size, default 4).
- Temporal exclusivity (an agent may participate in at most one active conversation at a time).
- Clean fission on LEAVE (notifying remaining members via PARTNER_LEFT).
- Deterministic event-log replay (`CommitmentLedger.replay`).
"""

from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np

from .schemas import (
    AgentSystemConfig,
    CommitmentRecord,
    ConversationRecord,
    InvitationRecord,
    ScheduledEvent,
)


class CommitmentLedger:
    """Single source of truth for consented multi-agent social commitments."""

    def __init__(self, config: AgentSystemConfig) -> None:
        self.config = config
        self._seq = 0
        self.invitations: dict[str, InvitationRecord] = {}
        self.conversations: dict[str, ConversationRecord] = {}
        self.commitments: dict[str, CommitmentRecord] = {}
        self._pending_events: list[ScheduledEvent] = []
        self.event_log: list[dict[str, Any]] = []
        self._exported_conv_dialogs: set[str] = set()

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq:05d}"

    def _log(self, op: str, elapsed: float, data: dict[str, Any]) -> str:
        eid = self._next_id("led")
        self.event_log.append(
            {"ledger_event_id": eid, "op": op, "elapsed": round(elapsed, 4), "data": copy.deepcopy(data)}
        )
        return eid

    def _emit_event(self, event_type: str, agent_id: int, elapsed: float, payload: dict[str, Any]) -> None:
        self._pending_events.append(
            ScheduledEvent(
                event_id=self._next_id("pev"),
                event_type=event_type,  # type: ignore[arg-type]
                agent_id=agent_id,
                elapsed=elapsed,
                payload=payload,
            )
        )

    def drain_new_events(self) -> list[ScheduledEvent]:
        out = self._pending_events
        self._pending_events = []
        return out

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def active_conversation_for(self, agent_id: int, elapsed: float) -> ConversationRecord | None:
        for conv in self.conversations.values():
            if (
                conv.status == "active"
                and agent_id in conv.active_participants
                and conv.t1_global > elapsed - 1e-6
            ):
                return conv
        return None

    def are_in_active_conversation(self, a: int, b: int, elapsed: float) -> bool:
        conv = self.active_conversation_for(a, elapsed)
        return conv is not None and b in conv.active_participants

    def active_commitments_for(self, agent_id: int) -> list[CommitmentRecord]:
        return [
            c
            for c in self.commitments.values()
            if c.status in ("committed", "active") and agent_id in c.active_members
        ]

    def working_view_for_agent(self, agent_id: int, elapsed: float) -> dict[str, Any]:
        """Strictly private view of ledger items involving `agent_id`."""
        pending_inv = [
            inv.to_dict()
            for inv in self.invitations.values()
            if inv.status == "pending" and agent_id in inv.invitees and agent_id not in inv.responses
        ]
        active_convs = [
            conv.to_dict()
            for conv in self.conversations.values()
            if conv.status == "active" and agent_id in conv.active_participants and conv.t1_global > elapsed - 1e-6
        ]
        pending_props = [
            c.to_dict()
            for c in self.commitments.values()
            if c.status == "pending"
            and agent_id in c.active_members
            and (agent_id not in c.consents or c.consents[agent_id][0] != c.revision_id)
        ]
        active_comms = [
            c.to_dict()
            for c in self.commitments.values()
            if c.status in ("committed", "active") and agent_id in c.active_members
        ]
        return {
            "pending_invitations": pending_inv,
            "active_conversations": active_convs,
            "pending_proposals": pending_props,
            "active_commitments": active_comms,
        }

    # ------------------------------------------------------------------
    # Invitations & Conversations
    # ------------------------------------------------------------------

    def create_invitation(
        self,
        *,
        proposer_id: int,
        participants: list[int],
        elapsed: float,
        opening_message: str = "",
        invite_id: str | None = None,
    ) -> InvitationRecord | None:
        """Create a pending talk invitation; does NOT open a conversation until accepted."""
        if self.active_conversation_for(proposer_id, elapsed) is not None:
            return None
        uniq = sorted({int(p) for p in participants if int(p) != proposer_id})
        if not uniq or len(uniq) + 1 > self.config.max_group_size:
            return None
        # Filter out invitees already busy in an active conversation
        free_invitees = [p for p in uniq if self.active_conversation_for(p, elapsed) is None]
        if not free_invitees:
            return None

        iid = invite_id or self._next_id("inv")
        rec = InvitationRecord(
            invite_id=iid,
            proposer_id=proposer_id,
            invitees=free_invitees,
            created_at=elapsed,
            opening_message=opening_message.strip(),
        )
        self.invitations[iid] = rec
        self._log(
            "create_invitation",
            elapsed,
            {
                "invite_id": iid,
                "proposer_id": proposer_id,
                "invitees": free_invitees,
                "opening_message": rec.opening_message,
            },
        )
        for target in free_invitees:
            self._emit_event(
                "INVITATION",
                target,
                elapsed,
                {"invite_id": iid, "proposer_id": proposer_id, "opening_message": rec.opening_message},
            )
        return rec

    def respond_invitation(
        self,
        *,
        invite_id: str,
        agent_id: int,
        decision: str,  # "accept" | "reject" | "ignore"
        elapsed: float,
        positions: np.ndarray | None = None,
        rng: random.Random | None = None,
        reply_message: str = "",
    ) -> ConversationRecord | None:
        """Record an invitee's independent response; opens conversation once all have answered."""
        inv = self.invitations.get(invite_id)
        if inv is None or inv.status != "pending" or agent_id not in inv.invitees:
            return None
        if decision == "accept" and self.active_conversation_for(agent_id, elapsed) is not None:
            decision = "reject"
        inv.responses[agent_id] = decision
        clean_reply = reply_message.strip() if decision == "accept" else ""
        if clean_reply:
            inv.reply_messages[agent_id] = clean_reply
        self._log(
            "respond_invitation",
            elapsed,
            {
                "invite_id": invite_id,
                "agent_id": agent_id,
                "decision": decision,
                **({"reply_message": clean_reply} if clean_reply else {}),
            },
        )

        # Wait until every invitee has responded (or finalize immediately when all responded)
        if len(inv.responses) < len(inv.invitees):
            return None
        return self.finalize_invitation(invite_id, elapsed, positions=positions, rng=rng)

    def finalize_invitation(
        self,
        invite_id: str,
        elapsed: float,
        *,
        positions: np.ndarray | None = None,
        rng: random.Random | None = None,
        conv_id: str | None = None,
    ) -> ConversationRecord | None:
        """Open conversation with proposer + acceptors if >= 2 and kinematically feasible."""
        inv = self.invitations.get(invite_id)
        if inv is None or inv.status != "pending":
            return None

        accepted = [
            a
            for a in inv.invitees
            if inv.responses.get(a) == "accept" and self.active_conversation_for(a, elapsed) is None
        ]
        if self.active_conversation_for(inv.proposer_id, elapsed) is not None or not accepted:
            inv.status = "expired"
            self._log("invitation_closed", elapsed, {"invite_id": invite_id, "status": "expired"})
            return None

        members = sorted([inv.proposer_id, *accepted])[: self.config.max_group_size]
        # Kinematic meeting-time estimate
        t_meet = 0.0
        if positions is not None and len(members) >= 2:
            xy = positions[members]
            dmat = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
            max_d = float(dmat.max())
            t_meet = max_d / max(self.config.v_meet, 1e-6)
            if t_meet >= self.config.opt_ahead - 0.5:
                # Kinematically infeasible within the horizon -> notify for renegotiation
                inv.status = "failed_physical"
                self._log(
                    "invitation_infeasible",
                    elapsed,
                    {"invite_id": invite_id, "members": members, "t_meet": t_meet},
                )
                for m in members:
                    self._emit_event(
                        "REALIZATION_FAILURE",
                        m,
                        elapsed,
                        {
                            "record_id": invite_id,
                            "kind": "conversation",
                            "status": "missed_unreachable",
                            "detail": (
                                f"Too far apart ({max_d:.1f}m) to start talking now; "
                                f"minimum meet time is {t_meet:.1f}s. Consider proposing a rendezvous."
                            ),
                        },
                    )
                return None

        jitter = rng.uniform(0.0, 0.25) if rng is not None else 0.0
        t0 = elapsed + min(t_meet + jitter, max(0.0, self.config.window - 0.5))

        init_turns: list[dict[str, Any]] = []
        if inv.opening_message:
            init_turns.append(
                {"speaker": inv.proposer_id, "to": list(accepted), "text": inv.opening_message, "round": 0}
            )
        reply_msgs: dict[str, str] = {}
        for a in accepted:
            rmsg = inv.reply_messages.get(a, "").strip()
            if rmsg:
                reply_msgs[str(a)] = rmsg
                init_turns.append(
                    {"speaker": a, "to": [m for m in members if m != a], "text": rmsg, "round": 0}
                )

        init_words = sum(len(str(t["text"]).split()) for t in init_turns)
        min_dur = max(1.0, init_words * self.config.per_word)

        cid = conv_id or self._next_id("conv")
        consent_map = {inv.proposer_id: f"propose:{invite_id}"}
        for a in accepted:
            consent_map[a] = f"accept:{invite_id}:{a}"

        conv = ConversationRecord(
            conv_id=cid,
            participants=members,
            active_participants=list(members),
            created_at=elapsed,
            t0_global=t0,
            t1_global=t0 + min_dur,
            turns=init_turns,
            consent_events=consent_map,
            status="active",
            is_open_for_turns=True,
        )
        inv.status = "committed"
        self.conversations[cid] = conv
        self._log(
            "open_conversation",
            elapsed,
            {
                "conv_id": cid,
                "invite_id": invite_id,
                "participants": members,
                "t0_global": t0,
                "t1_global": conv.t1_global,
                "consent_events": consent_map,
                "opening_message": inv.opening_message,
                **({"reply_messages": reply_msgs} if reply_msgs else {}),
            },
        )
        last_speaker = init_turns[-1]["speaker"] if init_turns else None
        next_targets = [m for m in members if m != last_speaker] or list(members)
        self._emit_event("MESSAGE", next_targets[0], elapsed, {"conv_id": cid, "from": last_speaker if last_speaker is not None else inv.proposer_id})
        return conv

    def record_talk_action(
        self,
        *,
        conv_id: str,
        agent_id: int,
        op_type: str,  # "SAY" | "PASS" | "LEAVE_TALK"
        elapsed: float,
        text: str = "",
        round_idx: int = 0,
    ) -> bool:
        conv = self.conversations.get(conv_id)
        if conv is None or conv.status != "active" or agent_id not in conv.active_participants:
            return False
        if op_type in ("SAY", "PASS") and not conv.is_open_for_turns:
            return False

        if op_type == "SAY":
            clean = text.strip()
            if not clean:
                op_type = "PASS"
            else:
                others = [p for p in conv.active_participants if p != agent_id]
                conv.turns.append({"speaker": agent_id, "to": others, "text": clean, "round": round_idx})
                conv.passed_since_last_say.clear()
                dur = max(1.0, conv.total_words() * self.config.per_word)
                conv.t1_global = conv.t0_global + dur
                self._log(
                    "talk_say",
                    elapsed,
                    {"conv_id": conv_id, "agent_id": agent_id, "text": clean, "t1_global": conv.t1_global},
                )
                if len(conv.turns) >= self.config.max_talk_turns:
                    conv.is_open_for_turns = False
                    conv.interrupted_by_budget = True
                    self._log("talk_budget_close", elapsed, {"conv_id": conv_id})
                return True

        if op_type == "PASS":
            conv.passed_since_last_say.add(agent_id)
            self._log("talk_pass", elapsed, {"conv_id": conv_id, "agent_id": agent_id})
            if conv.passed_since_last_say.issuperset(conv.active_participants):
                conv.is_open_for_turns = False
                self._log("talk_natural_close", elapsed, {"conv_id": conv_id})
            return True

        if op_type == "LEAVE_TALK":
            conv.active_participants = [p for p in conv.active_participants if p != agent_id]
            conv.passed_since_last_say.discard(agent_id)
            self._log("talk_leave", elapsed, {"conv_id": conv_id, "agent_id": agent_id})
            for rem in conv.active_participants:
                self._emit_event("PARTNER_LEFT", rem, elapsed, {"conv_id": conv_id, "left_id": agent_id})
            if len(conv.active_participants) < 2:
                conv.is_open_for_turns = False
                if not conv.turns:
                    conv.status = "withdrawn"
            return True

        return False

    def close_open_conversations_for_boundary(self, elapsed: float) -> None:
        """Close any still-open turn-taking at the end of a boundary's round budget."""
        for conv in self.conversations.values():
            if conv.status == "active" and conv.is_open_for_turns:
                conv.is_open_for_turns = False
                conv.interrupted_by_budget = True
                self._log("talk_boundary_close", elapsed, {"conv_id": conv.conv_id})

    # ------------------------------------------------------------------
    # Shared Commitments: go_together & rendezvous
    # ------------------------------------------------------------------

    def create_proposal(
        self,
        *,
        proposer_id: int,
        activity: str,  # "go_together" | "rendezvous"
        anchor: str,
        participants: list[int],
        elapsed: float,
        t_meet_global: float | None = None,
        duration: float | None = None,
        commit_id: str | None = None,
    ) -> CommitmentRecord | None:
        if activity not in ("go_together", "rendezvous"):
            return None
        members = sorted({int(proposer_id), *(int(p) for p in participants)})
        if len(members) < 2 or len(members) > self.config.max_group_size:
            return None
        if activity == "rendezvous":
            if t_meet_global is None or t_meet_global <= elapsed + 1.0:
                return None

        cid = commit_id or self._next_id("comm")
        ev_id = self._log(
            "create_proposal",
            elapsed,
            {
                "commit_id": cid,
                "revision_id": 1,
                "activity": activity,
                "proposer_id": proposer_id,
                "participants": members,
                "anchor": anchor,
                "t_meet_global": t_meet_global,
                "duration": duration or self.config.rendezvous_default_duration,
            },
        )
        conv = self.active_conversation_for(proposer_id, elapsed)
        rec = CommitmentRecord(
            commit_id=cid,
            revision_id=1,
            activity=activity,  # type: ignore[arg-type]
            proposer_id=proposer_id,
            participants=members,
            anchor=anchor,
            created_at=elapsed,
            t_meet_global=t_meet_global,
            duration=float(duration or self.config.rendezvous_default_duration),
            start_after_conv_id=conv.conv_id if conv is not None and activity == "go_together" else None,
            consents={proposer_id: (1, ev_id)},
            status="pending",
        )
        self.commitments[cid] = rec
        for m in members:
            if m != proposer_id:
                self._emit_event(
                    "PROPOSAL_UPDATE",
                    m,
                    elapsed,
                    {
                        "commit_id": cid,
                        "revision_id": 1,
                        "activity": activity,
                        "anchor": anchor,
                        "proposer_id": proposer_id,
                        "t_meet_global": t_meet_global,
                    },
                )
        return rec

    def respond_proposal(
        self,
        *,
        commit_id: str,
        agent_id: int,
        op_type: str,  # "ACCEPT" | "REJECT" | "COUNTER"
        elapsed: float,
        revision_id: int | None = None,
        new_anchor: str | None = None,
        new_t_meet: float | None = None,
    ) -> CommitmentRecord | None:
        comm = self.commitments.get(commit_id)
        if comm is None or comm.status != "pending" or agent_id not in comm.active_members:
            return None

        if op_type == "ACCEPT":
            # Must match exact revision_id (if supplied)
            if revision_id is not None and int(revision_id) != comm.revision_id:
                return None
            ev_id = self._log(
                "accept_proposal",
                elapsed,
                {"commit_id": commit_id, "agent_id": agent_id, "revision_id": comm.revision_id},
            )
            comm.consents[agent_id] = (comm.revision_id, ev_id)
            if comm.has_unanimous_consent():
                comm.status = "committed"
                self._log(
                    "commit_activated",
                    elapsed,
                    {"commit_id": commit_id, "revision_id": comm.revision_id, "members": comm.active_members},
                )
            return comm

        if op_type == "REJECT":
            comm.rejections[agent_id] = "rejected"
            comm.status = "withdrawn"
            self._log("reject_proposal", elapsed, {"commit_id": commit_id, "agent_id": agent_id})
            for m in comm.active_members:
                if m != agent_id:
                    self._emit_event(
                        "PROPOSAL_UPDATE",
                        m,
                        elapsed,
                        {"commit_id": commit_id, "status": "withdrawn", "by": agent_id},
                    )
            return comm

        if op_type == "COUNTER":
            comm.revision_id += 1
            if new_anchor:
                comm.anchor = new_anchor
            if new_t_meet is not None and comm.activity == "rendezvous":
                comm.t_meet_global = float(new_t_meet)
            ev_id = self._log(
                "counter_proposal",
                elapsed,
                {
                    "commit_id": commit_id,
                    "agent_id": agent_id,
                    "revision_id": comm.revision_id,
                    "anchor": comm.anchor,
                    "t_meet_global": comm.t_meet_global,
                },
            )
            # Counter-proposal resets consents: only the counter-proposer has accepted the new revision
            comm.consents = {agent_id: (comm.revision_id, ev_id)}
            for m in comm.active_members:
                if m != agent_id:
                    self._emit_event(
                        "PROPOSAL_UPDATE",
                        m,
                        elapsed,
                        {
                            "commit_id": commit_id,
                            "revision_id": comm.revision_id,
                            "activity": comm.activity,
                            "anchor": comm.anchor,
                            "t_meet_global": comm.t_meet_global,
                            "counter_by": agent_id,
                        },
                    )
            return comm

        return None

    def leave_commitment(self, *, commit_id: str, agent_id: int, elapsed: float) -> bool:
        """Clean fission: agent leaves commitment; remaining members notified."""
        comm = self.commitments.get(commit_id)
        if comm is None or agent_id not in comm.active_members:
            return False
        if comm.status not in ("pending", "committed", "active"):
            return False
        comm.departed_members.add(agent_id)
        self._log("leave_commitment", elapsed, {"commit_id": commit_id, "agent_id": agent_id})
        rem = comm.active_members
        for m in rem:
            self._emit_event("PARTNER_LEFT", m, elapsed, {"commit_id": commit_id, "left_id": agent_id})
        if len(rem) < 2:
            comm.status = "withdrawn"
        return True

    def expire_stale_invitations(self, elapsed: float) -> None:
        for inv in self.invitations.values():
            if inv.status == "pending":
                inv.status = "expired"
                self._log("invitation_expired", elapsed, {"invite_id": inv.invite_id})

    # ------------------------------------------------------------------
    # Deterministic Replay
    # ------------------------------------------------------------------

    @classmethod
    def replay(cls, event_log: list[dict[str, Any]], config: AgentSystemConfig) -> "CommitmentLedger":
        """Reconstruct ledger state purely from its append-only event log."""
        led = cls(config)
        for rec in event_log:
            op = rec["op"]
            t = float(rec["elapsed"])
            d = rec["data"]
            if op == "create_invitation":
                led.invitations[d["invite_id"]] = InvitationRecord(
                    invite_id=d["invite_id"],
                    proposer_id=int(d["proposer_id"]),
                    invitees=[int(x) for x in d["invitees"]],
                    created_at=t,
                    opening_message=d.get("opening_message", ""),
                )
            elif op == "respond_invitation":
                inv = led.invitations[d["invite_id"]]
                aid = int(d["agent_id"])
                inv.responses[aid] = str(d["decision"])
                if d.get("reply_message"):
                    inv.reply_messages[aid] = str(d["reply_message"])
            elif op == "invitation_closed":
                led.invitations[d["invite_id"]].status = d["status"]
            elif op == "invitation_expired":
                led.invitations[d["invite_id"]].status = "expired"
            elif op == "invitation_infeasible":
                led.invitations[d["invite_id"]].status = "failed_physical"
            elif op == "open_conversation":
                inv = led.invitations[d["invite_id"]]
                inv.status = "committed"
                parts = [int(x) for x in d["participants"]]
                msg = d.get("opening_message", "")
                init_turns = []
                if msg:
                    init_turns.append(
                        {"speaker": inv.proposer_id, "to": [p for p in parts if p != inv.proposer_id], "text": msg, "round": 0}
                    )
                for k_aid, rmsg in (d.get("reply_messages") or {}).items():
                    aid_r = int(k_aid)
                    init_turns.append(
                        {"speaker": aid_r, "to": [p for p in parts if p != aid_r], "text": str(rmsg), "round": 0}
                    )
                led.conversations[d["conv_id"]] = ConversationRecord(
                    conv_id=d["conv_id"],
                    participants=parts,
                    active_participants=list(parts),
                    created_at=t,
                    t0_global=float(d["t0_global"]),
                    t1_global=float(d["t1_global"]),
                    turns=init_turns,
                    consent_events={int(k): str(v) for k, v in d["consent_events"].items()},
                    status="active",
                    is_open_for_turns=True,
                )
            elif op == "talk_say":
                conv = led.conversations[d["conv_id"]]
                aid = int(d["agent_id"])
                others = [p for p in conv.active_participants if p != aid]
                conv.turns.append({"speaker": aid, "to": others, "text": d["text"], "round": len(conv.turns)})
                conv.passed_since_last_say.clear()
                conv.t1_global = float(d["t1_global"])
            elif op == "talk_pass":
                led.conversations[d["conv_id"]].passed_since_last_say.add(int(d["agent_id"]))
            elif op in ("talk_natural_close", "talk_budget_close", "talk_boundary_close"):
                conv = led.conversations[d["conv_id"]]
                conv.is_open_for_turns = False
                if op != "talk_natural_close":
                    conv.interrupted_by_budget = True
            elif op == "talk_leave":
                conv = led.conversations[d["conv_id"]]
                aid = int(d["agent_id"])
                conv.active_participants = [p for p in conv.active_participants if p != aid]
                if len(conv.active_participants) < 2:
                    conv.is_open_for_turns = False
                    if not conv.turns:
                        conv.status = "withdrawn"
            elif op == "create_proposal":
                led.commitments[d["commit_id"]] = CommitmentRecord(
                    commit_id=d["commit_id"],
                    revision_id=int(d["revision_id"]),
                    activity=d["activity"],
                    proposer_id=int(d["proposer_id"]),
                    participants=[int(x) for x in d["participants"]],
                    anchor=d["anchor"],
                    created_at=t,
                    t_meet_global=d.get("t_meet_global"),
                    duration=float(d.get("duration", config.rendezvous_default_duration)),
                    consents={int(d["proposer_id"]): (int(d["revision_id"]), rec["ledger_event_id"])},
                    status="pending",
                )
            elif op == "accept_proposal":
                c = led.commitments[d["commit_id"]]
                c.consents[int(d["agent_id"])] = (int(d["revision_id"]), rec["ledger_event_id"])
            elif op == "commit_activated":
                led.commitments[d["commit_id"]].status = "committed"
            elif op == "reject_proposal":
                c = led.commitments[d["commit_id"]]
                c.rejections[int(d["agent_id"])] = "rejected"
                c.status = "withdrawn"
            elif op == "counter_proposal":
                c = led.commitments[d["commit_id"]]
                c.revision_id = int(d["revision_id"])
                c.anchor = d["anchor"]
                c.t_meet_global = d.get("t_meet_global")
                c.consents = {int(d["agent_id"]): (c.revision_id, rec["ledger_event_id"])}
            elif op == "leave_commitment":
                c = led.commitments[d["commit_id"]]
                c.departed_members.add(int(d["agent_id"]))
                if len(c.active_members) < 2:
                    c.status = "withdrawn"
        return led
