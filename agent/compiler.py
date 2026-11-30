"""Conflict-free constraint compiler and kinematic feasibility guard.

Compiles the validated CommitmentLedger and AgentPrivateStates strictly into the fixed
optimizer5 interface:
  - ends[i] (N, 2) via ring-offset anchor resolution (matching sim/run_world.py bit-for-bit)
  - attraction_constraints: [[[ids], [t0, t1]], ...] in local horizon [0, horizon]
  - time_step: quantized execution step in (0, horizon]

Enforces:
  1. 100% consent provenance: every attraction term traces to unanimous consent.
  2. Temporal exclusivity: zero overlapping attraction windows for any agent.
  3. Valid bounds: 0 <= t0 < t1 <= horizon, 2 <= len(ids) <= max_group_size, finite ends.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .protocol import CommitmentLedger
from .schemas import (
    AgentPrivateState,
    AgentSystemConfig,
    OptimizerRequest,
    SimStepObservation,
)


def resolve_ends(
    goals: list[str],
    anchors: dict[str, list[float]],
    fallback_ends: np.ndarray,
    *,
    sep: float,
) -> np.ndarray:
    """Anchor name -> xy; agents sharing an anchor get ring-offset ends.

    Matches sim/run_world.py::resolve_ends bit-for-bit for exact regression compatibility.
    """
    out = np.asarray(fallback_ends, dtype=np.float64).copy()
    by_anchor: dict[str, list[int]] = {}
    for i, g in enumerate(goals):
        if g and g in anchors:
            out[i] = np.asarray(anchors[g], dtype=np.float64)
            by_anchor.setdefault(g, []).append(i)
    if sep <= 0.0:
        return out
    for g, ids in by_anchor.items():
        if len(ids) < 2:
            continue
        c = np.asarray(anchors[g], dtype=np.float64)
        for j, i in enumerate(ids):
            ang = 2.0 * np.pi * j / len(ids)
            out[i] = c + sep * np.array([np.cos(ang), np.sin(ang)])
    return out


def _windows_overlap(a0: float, a1: float, b0: float, b1: float, eps: float = 1e-6) -> bool:
    return (a0 < b1 - eps) and (b0 < a1 - eps)


class ConstraintCompiler:
    """Compiles ledger commitments + private intents into a validated OptimizerRequest."""

    def __init__(
        self,
        anchors: dict[str, list[float]],
        config: AgentSystemConfig,
    ) -> None:
        self.anchors = anchors
        self.config = config

    def compile(
        self,
        *,
        ledger: CommitmentLedger,
        states: list[AgentPrivateState],
        obs: SimStepObservation,
        time_step: float,
        scripted_attract: list[list[Any]] | None = None,
    ) -> OptimizerRequest:
        n_agents = len(states)
        cur_pos = np.asarray(obs.pos[0], dtype=np.float64)  # (N, 2)
        elapsed = float(obs.elapsed)
        horizon = float(min(obs.horizon, self.config.opt_ahead))

        # 1. Derive per-agent goals / endpoints from private intent, overridden by active commitments
        goals: list[str] = [""] * n_agents
        fallback_ends = cur_pos.copy()

        for i, st in enumerate(states):
            intent = st.current_intent
            if intent.type in ("STAY", "DWELL"):
                if intent.anchor and intent.anchor in self.anchors:
                    goals[i] = intent.anchor
                elif intent.position is not None:
                    fallback_ends[i] = np.asarray(intent.position, dtype=np.float64)
                else:
                    fallback_ends[i] = cur_pos[i]
            elif intent.type == "WAIT_FOR":
                if intent.anchor and intent.anchor in self.anchors:
                    goals[i] = intent.anchor
                else:
                    fallback_ends[i] = cur_pos[i]
            else:
                if intent.anchor and intent.anchor in self.anchors:
                    goals[i] = intent.anchor
                else:
                    fallback_ends[i] = cur_pos[i]

        # Active go_together commitments set every member's goal to the shared anchor
        for comm in ledger.commitments.values():
            if comm.status in ("committed", "active") and comm.has_unanimous_consent():
                if comm.activity == "go_together" and comm.anchor in self.anchors:
                    for m in comm.active_members:
                        goals[m] = comm.anchor
                elif comm.activity == "rendezvous" and comm.t_meet_global is not None:
                    # Only pull members toward rendezvous anchor once within departure window
                    for m in comm.active_members:
                        dist = float(np.linalg.norm(np.asarray(self.anchors[comm.anchor]) - cur_pos[m]))
                        t_travel = dist / max(self.config.v_meet, 1e-6)
                        if elapsed >= comm.t_meet_global - t_travel - self.config.rendezvous_depart_margin:
                            goals[m] = comm.anchor

        ends = resolve_ends(goals, self.anchors, fallback_ends, sep=self.config.end_sep)

        # 2. Compile attraction constraints with strict consent provenance & non-overlap
        attraction: list[list[Any]] = []
        attract_exports: list[list[Any]] = []
        dialog_exports: list[list[Any]] = []
        provenance: list[dict[str, Any]] = []
        agent_windows: dict[int, list[tuple[float, float]]] = {i: [] for i in range(n_agents)}

        def _try_add(
            ids: list[int],
            t0: float,
            t1: float,
            prov: dict[str, Any],
            *,
            export_t1: float | None = None,
        ) -> bool:
            uniq = sorted(set(int(x) for x in ids if 0 <= int(x) < n_agents))
            if len(uniq) < 2 or len(uniq) > self.config.max_group_size:
                return False
            c0 = max(0.0, float(t0))
            c1 = min(horizon, float(t1))
            if c1 - c0 <= 1e-4:
                return False
            # Enforce temporal exclusivity per agent
            for aid in uniq:
                for w0, w1 in agent_windows[aid]:
                    if _windows_overlap(c0, c1, w0, w1):
                        return False
            for aid in uniq:
                agent_windows[aid].append((c0, c1))
            attraction.append([uniq, [round(c0, 4), round(c1, 4)]])
            et1 = c1 if export_t1 is None else min(c1, float(export_t1))
            if et1 > c0 + 1e-4:
                attract_exports.append([uniq, [round(elapsed + c0, 4), round(elapsed + et1, 4)]])
            provenance.append(prov)
            return True

        # 2a. Scripted attractions (for --attract regression compatibility)
        for item in scripted_attract or []:
            ids_s, (st0, st1) = item[0], item[1]
            _try_add(
                ids_s,
                st0,
                st1,
                {"kind": "scripted", "record_id": "scripted", "consented": True},
            )

        # 2b. Consented active conversations (carried seamlessly across re-plan seams)
        conv_end_by_id: dict[str, float] = {}
        for conv in ledger.conversations.values():
            if conv.status != "active" or len(conv.active_participants) < 2:
                continue
            # Audit consent provenance
            if not all(p in conv.consent_events for p in conv.active_participants):
                continue
            loc_t0 = conv.t0_global - elapsed
            loc_t1 = conv.t1_global - elapsed
            if loc_t1 <= 1e-4 or loc_t0 >= horizon - 1e-4:
                continue
            added = _try_add(
                conv.active_participants,
                loc_t0,
                loc_t1,
                {
                    "kind": "conversation",
                    "record_id": conv.conv_id,
                    "consent_events": dict(conv.consent_events),
                    "global_window": [conv.t0_global, conv.t1_global],
                },
            )
            if added:
                conv_end_by_id[conv.conv_id] = min(horizon, loc_t1)
                if conv.conv_id not in ledger._exported_conv_dialogs and conv.turns:
                    ledger._exported_conv_dialogs.add(conv.conv_id)
                    dialog_exports.append(
                        [
                            round(conv.t0_global, 4),
                            [[int(t["speaker"]), str(t["text"])] for t in conv.turns],
                        ]
                    )

        # 2c. Consented shared commitments (go_together re-issued every re-plan; rendezvous clipped)
        for comm in ledger.commitments.values():
            if comm.status not in ("committed", "active"):
                continue
            if not comm.has_unanimous_consent():
                continue
            members = comm.active_members
            if comm.activity == "go_together":
                loc_t0 = 0.0
                if comm.start_after_conv_id and comm.start_after_conv_id in conv_end_by_id:
                    loc_t0 = conv_end_by_id[comm.start_after_conv_id]
                loc_t1 = min(horizon, max(0.0, self.config.sim_time - elapsed))
                if loc_t1 > loc_t0 + 1e-4:
                    added = _try_add(
                        members,
                        loc_t0,
                        loc_t1,
                        {
                            "kind": "go_together",
                            "record_id": comm.commit_id,
                            "revision_id": comm.revision_id,
                            "consents": {str(k): list(v) for k, v in comm.consents.items()},
                        },
                        export_t1=time_step,
                    )
                    if added:
                        comm.status = "active"
            elif comm.activity == "rendezvous" and comm.t_meet_global is not None:
                loc_t0 = comm.t_meet_global - elapsed
                loc_t1 = (comm.t_meet_global + comm.duration) - elapsed
                if loc_t1 > 1e-4 and loc_t0 < horizon - 1e-4:
                    added = _try_add(
                        members,
                        loc_t0,
                        loc_t1,
                        {
                            "kind": "rendezvous",
                            "record_id": comm.commit_id,
                            "revision_id": comm.revision_id,
                            "consents": {str(k): list(v) for k, v in comm.consents.items()},
                            "global_window": [comm.t_meet_global, comm.t_meet_global + comm.duration],
                        },
                    )
                    if added:
                        comm.status = "active"

        # 3. Validate compiled request invariants
        self.validate_request(ends, attraction, time_step, n_agents, horizon)

        # 4. Constraint-load telemetry
        anchor_counts: dict[str, int] = {}
        for g in goals:
            if g:
                anchor_counts[g] = anchor_counts.get(g, 0) + 1
        constraint_load = {
            "num_attraction_groups": len(attraction),
            "agents_in_attraction": sum(len(a[0]) for a in attraction),
            "max_agents_sharing_anchor": max(anchor_counts.values()) if anchor_counts else 0,
            "anchor_goal_counts": anchor_counts,
        }

        return OptimizerRequest(
            ends=ends,
            goals=goals,
            attraction=attraction,
            time_step=time_step,
            dialog_exports=dialog_exports,
            attract_exports=attract_exports,
            provenance=provenance,
            constraint_load=constraint_load,
        )

    def validate_request(
        self,
        ends: np.ndarray,
        attraction: list[list[Any]],
        time_step: float,
        n_agents: int,
        horizon: float,
    ) -> None:
        """Hard invariant assertions before touching optimizer5."""
        if ends.shape != (n_agents, 2) or not np.all(np.isfinite(ends)):
            raise ValueError(f"Invalid ends array: shape={ends.shape}, finite={np.all(np.isfinite(ends))}")
        if not (0.0 <= time_step <= horizon + 1e-6):
            raise ValueError(f"Invalid time_step={time_step} for horizon={horizon}")
        seen_windows: dict[int, list[tuple[float, float]]] = {i: [] for i in range(n_agents)}
        for group, (t0, t1) in attraction:
            if len(group) < 2 or len(group) > self.config.max_group_size or len(set(group)) != len(group):
                raise ValueError(f"Invalid attraction group: {group}")
            if not (0.0 <= t0 < t1 <= horizon + 1e-6):
                raise ValueError(f"Invalid attraction window [{t0}, {t1}] for horizon {horizon}")
            for aid in group:
                if not (0 <= aid < n_agents):
                    raise ValueError(f"Invalid agent ID {aid} in attraction group")
                for w0, w1 in seen_windows[aid]:
                    if _windows_overlap(t0, t1, w0, w1):
                        raise ValueError(
                            f"Overlapping attraction windows for agent {aid}: [{w0},{w1}] vs [{t0},{t1}]"
                        )
                seen_windows[aid].append((t0, t1))
