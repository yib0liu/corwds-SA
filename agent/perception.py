"""Ego-centric continuous trajectory perception and post-solve physical realization diagnostics.

All geometric observations are computed strictly from the optimizer's planned trajectory
array pos (T, N, 2), reach flags, anchors, and public/visible ledger state. No agent
ever observes another agent's private personality, agenda, memory, or unspoken intent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .schemas import (
    AgentObservation,
    AgentPrivateState,
    AgentSystemConfig,
    AnchorCrowding,
    CPAEncounter,
    RealizationOutcome,
    SimStepObservation,
    WorldEvent,
)

if TYPE_CHECKING:
    from .protocol import CommitmentLedger


def _nearest_anchor_name(xy: np.ndarray, anchors: dict[str, list[float]]) -> tuple[str, float]:
    best_name = ""
    best_d = float("inf")
    for name, axy in anchors.items():
        d = float(np.linalg.norm(xy - np.asarray(axy, dtype=np.float64)))
        if d < best_d:
            best_d = d
            best_name = name
    return best_name, best_d


def _heading_anchor(
    p0: np.ndarray,
    p1: np.ndarray,
    anchors: dict[str, list[float]],
) -> str:
    """Nearest anchor aligned with an agent's short-horizon velocity vector."""
    disp = p1 - p0
    speed = float(np.linalg.norm(disp))
    if speed < 0.15:
        name, _ = _nearest_anchor_name(p0, anchors)
        return name
    vhat = disp / speed
    best_name = ""
    best_score = -1e9
    for name, axy in anchors.items():
        to_a = np.asarray(axy, dtype=np.float64) - p0
        d = float(np.linalg.norm(to_a))
        if d < 1e-6:
            return name
        cos_sim = float(np.dot(vhat, to_a / d))
        score = cos_sim - 0.01 * d
        if score > best_score:
            best_score = score
            best_name = name
    return best_name


def check_realization(
    obs: SimStepObservation,
    prev_pos: np.ndarray | None,
    prev_elapsed: float,
    ledger: "CommitmentLedger",
    config: AgentSystemConfig,
) -> list[RealizationOutcome]:
    """Evaluate physical realization of active/completed conversations & commitments.

    Uses the previous horizon's realized trajectory slice `prev_pos` over
    `[prev_elapsed, obs.elapsed]` when available, plus current `obs.reach`.
    """
    outcomes: list[RealizationOutcome] = []
    if prev_pos is None or obs.prev_time_step <= 1e-9:
        return outcomes

    n_fr = int(prev_pos.shape[0])
    dt = 1.0 / float(config.sim_fps)
    step_fr = min(n_fr, max(1, int(round(obs.prev_time_step * config.sim_fps)) + 1))
    seg = prev_pos[:step_fr]  # (F, N, 2)
    tol_dist = config.attr_sigma + config.realization_dist_tol

    # 1. Conversations whose window overlapped [prev_elapsed, obs.elapsed]
    for conv in ledger.conversations.values():
        if conv.realization_checked or conv.status not in ("active", "completed"):
            continue
        if len(conv.active_participants) < 2:
            continue
        # Only check once the conversation has finished (or at least ended its window)
        if conv.t1_global > obs.elapsed + 1e-6:
            continue

        loc_t0 = max(0.0, conv.t0_global - prev_elapsed)
        loc_t1 = min(obs.prev_time_step, conv.t1_global - prev_elapsed)
        if loc_t1 <= loc_t0 + 1e-6:
            continue

        f0 = max(0, min(step_fr - 1, int(round(loc_t0 / dt))))
        f1 = max(f0 + 1, min(step_fr, int(round(loc_t1 / dt)) + 1))
        ids = conv.active_participants
        sub = seg[f0:f1, ids, :]  # (W, K, 2)
        diff = sub[:, :, None, :] - sub[:, None, :, :]
        dmat = np.linalg.norm(diff, axis=-1)  # (W, K, K)
        # Max pairwise distance at each frame
        frame_max = dmat.max(axis=(1, 2))
        min_d = float(frame_max.min())
        max_d = float(frame_max.max())
        in_tol_frac = float((frame_max <= tol_dist).mean())

        if in_tol_frac >= config.realization_min_frac:
            status = "realized"
            conv.status = "completed"
            detail = f"Conversation {conv.conv_id} physically realized (in-range {in_tol_frac:.0%})."
        elif min_d <= tol_dist:
            status = "partial_proximity"
            conv.status = "completed"
            detail = (
                f"Conversation {conv.conv_id} only partially realized "
                f"(in-range {in_tol_frac:.0%}, max_dist {max_d:.2f}m)."
            )
        else:
            status = "missed_unreachable"
            conv.status = "failed_physical"
            detail = (
                f"Could not get close enough for conversation {conv.conv_id} "
                f"(closest group span {min_d:.2f}m > {tol_dist:.2f}m)."
            )
        conv.realization_checked = True
        outcomes.append(
            RealizationOutcome(
                record_id=conv.conv_id,
                kind="conversation",
                participants=list(ids),
                status=status,
                min_dist=min_d,
                max_dist=max_d,
                in_tol_frac=in_tol_frac,
                detail=detail,
                elapsed=obs.elapsed,
            )
        )

    # 2. Go-together and rendezvous commitments
    for comm in ledger.commitments.values():
        if comm.status not in ("committed", "active"):
            continue
        members = comm.active_members
        if len(members) < 2:
            continue

        # Record arrival times at shared anchor
        for m in members:
            if obs.reach[m] and m not in comm.arrival_times:
                comm.arrival_times[m] = obs.elapsed

        if comm.activity == "go_together":
            # Check cohesion over flown segment
            sub = seg[:, members, :]
            diff = sub[:, :, None, :] - sub[:, None, :, :]
            frame_max = np.linalg.norm(diff, axis=-1).max(axis=(1, 2))
            min_d = float(frame_max.min())
            max_d = float(frame_max.max())
            in_tol_frac = float((frame_max <= config.group_cohesion_tol).mean())

            if all(m in comm.arrival_times for m in members):
                spread = max(comm.arrival_times.values()) - min(comm.arrival_times.values())
                status = "realized" if spread <= config.arrival_spread_tol else "arrived_desynced"
                comm.status = "completed"
                comm.realization_checked = True
                outcomes.append(
                    RealizationOutcome(
                        record_id=comm.commit_id,
                        kind="go_together",
                        participants=list(members),
                        status=status,
                        min_dist=min_d,
                        max_dist=max_d,
                        in_tol_frac=in_tol_frac,
                        detail=(
                            f"Group {comm.commit_id} arrived at {comm.anchor} "
                            f"(arrival spread {spread:.1f}s)."
                        ),
                        elapsed=obs.elapsed,
                    )
                )
            elif in_tol_frac < 0.25 and min_d > config.group_cohesion_tol:
                outcomes.append(
                    RealizationOutcome(
                        record_id=comm.commit_id,
                        kind="go_together",
                        participants=list(members),
                        status="separated_en_route",
                        min_dist=min_d,
                        max_dist=max_d,
                        in_tol_frac=in_tol_frac,
                        detail=(
                            f"Go-together group {comm.commit_id} separated en route to {comm.anchor} "
                            f"(min span {min_d:.2f}m)."
                        ),
                        elapsed=obs.elapsed,
                    )
                )

        elif comm.activity == "rendezvous" and comm.t_meet_global is not None:
            t_end = comm.t_meet_global + comm.duration
            if t_end <= obs.elapsed + 1e-6 and not comm.realization_checked:
                loc_t0 = max(0.0, comm.t_meet_global - prev_elapsed)
                loc_t1 = min(obs.prev_time_step, t_end - prev_elapsed)
                f0 = max(0, min(step_fr - 1, int(round(loc_t0 / dt))))
                f1 = max(f0 + 1, min(step_fr, int(round(loc_t1 / dt)) + 1))
                sub = seg[f0:f1, members, :]
                diff = sub[:, :, None, :] - sub[:, None, :, :]
                frame_max = np.linalg.norm(diff, axis=-1).max(axis=(1, 2))
                min_d = float(frame_max.min())
                max_d = float(frame_max.max())
                in_tol_frac = float((frame_max <= tol_dist).mean())
                if in_tol_frac >= config.realization_min_frac:
                    status = "realized"
                    comm.status = "completed"
                    detail = f"Rendezvous {comm.commit_id} at {comm.anchor} realized."
                else:
                    status = "missed_unreachable"
                    comm.status = "failed_physical"
                    detail = (
                        f"Rendezvous {comm.commit_id} at {comm.anchor} missed "
                        f"(closest span {min_d:.2f}m > {tol_dist:.2f}m)."
                    )
                comm.realization_checked = True
                outcomes.append(
                    RealizationOutcome(
                        record_id=comm.commit_id,
                        kind="rendezvous",
                        participants=list(members),
                        status=status,
                        min_dist=min_d,
                        max_dist=max_d,
                        in_tol_frac=in_tol_frac,
                        detail=detail,
                        elapsed=obs.elapsed,
                    )
                )

    return outcomes


def extract_perception(
    obs: SimStepObservation,
    ledger: "CommitmentLedger",
    states: list[AgentPrivateState],
    anchors: dict[str, list[float]],
    anchor_meta: dict[str, dict[str, Any]],
    world_events_by_agent: dict[int, list[WorldEvent]],
    realization_outcomes: list[RealizationOutcome],
    config: AgentSystemConfig,
) -> list[AgentObservation]:
    """Compute ego-centric continuous trajectory observations for every agent."""
    pos = np.asarray(obs.pos, dtype=np.float64)  # (T, N, 2)
    t_all, n_agents, _ = pos.shape
    w_fr = min(t_all, max(2, int(round(min(config.window, obs.horizon) * config.sim_fps)) + 1))
    win_pos = pos[:w_fr]  # (W, N, 2)
    dt = 1.0 / float(config.sim_fps)
    r_enc = config.encounter_radius
    min_run = max(1, int(np.ceil(config.t_thres * config.sim_fps - 1e-12)))

    # Pairwise distances across the window: (W, N, N)
    diff = win_pos[:, :, None, :] - win_pos[:, None, :, :]
    dists = np.linalg.norm(diff, axis=-1)

    # Identify visibly co-moving pairs (sustained proximity <= attr_sigma + 0.6 over >= 60% of window)
    comove_tol = config.attr_sigma + 0.6
    comove_adj: dict[int, set[int]] = {i: set() for i in range(n_agents)}
    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            if float((dists[:, i, j] <= comove_tol).mean()) >= 0.6:
                comove_adj[i].add(j)
                comove_adj[j].add(i)

    # Visible ongoing conversations from ledger
    in_conv: set[int] = set()
    for conv in ledger.conversations.values():
        if conv.status == "active" and conv.t0_global <= obs.elapsed + config.window and conv.t1_global > obs.elapsed:
            in_conv.update(conv.active_participants)

    # Precompute anchor coordinates & crowding counts + trends
    anchor_names = sorted(anchors.keys())
    anchor_xy = {k: np.asarray(anchors[k], dtype=np.float64) for k in anchor_names}
    crowding_now: dict[str, int] = {}
    crowding_end: dict[str, int] = {}
    for name, axy in anchor_xy.items():
        d0 = np.linalg.norm(win_pos[0] - axy[None, :], axis=-1)
        d1 = np.linalg.norm(win_pos[-1] - axy[None, :], axis=-1)
        crowding_now[name] = int((d0 <= config.anchor_crowd_radius).sum())
        crowding_end[name] = int((d1 <= config.anchor_crowd_radius).sum())

    # Precompute heading anchor & speed for each agent
    vel_frame = min(w_fr - 1, max(1, int(round(1.0 * config.sim_fps))))
    headings = [_heading_anchor(win_pos[0, i], win_pos[vel_frame, i], anchors) for i in range(n_agents)]
    speeds = [
        float(np.linalg.norm(win_pos[vel_frame, i] - win_pos[0, i])) / max(dt * vel_frame, 1e-6)
        for i in range(n_agents)
    ]

    # Index realization outcomes per participant
    outcomes_by_agent: dict[int, list[RealizationOutcome]] = {i: [] for i in range(n_agents)}
    for ro in realization_outcomes:
        for aid in ro.participants:
            if 0 <= aid < n_agents:
                outcomes_by_agent[aid].append(ro)

    observations: list[AgentObservation] = []
    remaining = max(0.0, config.sim_time - obs.elapsed)

    for i in range(n_agents):
        st = states[i]
        p_i = win_pos[0, i]
        cur_goal = st.current_intent.anchor
        if cur_goal and cur_goal in anchor_xy:
            goal_dist = float(np.linalg.norm(anchor_xy[cur_goal] - p_i))
        else:
            goal_dist = 0.0
        goal_eta = goal_dist / max(config.v_meet, 1e-6)

        # Ego-centric pairwise CPA encounters
        encounters: list[CPAEncounter] = []
        for j in range(n_agents):
            if j == i:
                continue
            d_ij = dists[:, i, j]
            cpa_idx = int(np.argmin(d_ij))
            d_cpa = float(d_ij[cpa_idx])
            t_cpa = float(cpa_idx * dt)
            # Trigger if within encounter radius for >= t_thres OR CPA is very close
            within_count = int((d_ij <= r_enc).sum())
            if within_count < min_run and d_cpa > config.social_thres:
                continue

            cur_d = float(d_ij[0])
            end_d = float(d_ij[-1])
            if speeds[j] < 0.15:
                role = "stationary_at"
            elif j in comove_adj[i]:
                role = "co-moving"
            elif end_d < cur_d - 0.3:
                role = "approaching"
            else:
                role = "passing"

            vis_group = sorted({j, *comove_adj[j]}) if comove_adj[j] else []
            encounters.append(
                CPAEncounter(
                    other_id=j,
                    t_cpa=round(t_cpa, 2),
                    d_cpa=round(d_cpa, 2),
                    current_dist=round(cur_d, 2),
                    motion_role=role,
                    heading_anchor=headings[j],
                    visible_group=vis_group,
                    in_conversation=(j in in_conv),
                )
            )
        encounters.sort(key=lambda e: (e.t_cpa, e.d_cpa))

        # Anchor crowding + objective detour costs
        crowding_list: list[AnchorCrowding] = []
        detour_costs: dict[str, float] = {}
        for name in anchor_names:
            d_self = float(np.linalg.norm(anchor_xy[name] - p_i))
            eta_self = d_self / max(config.v_meet, 1e-6)
            delta = crowding_end[name] - crowding_now[name]
            trend = "filling" if delta >= 2 else ("clearing" if delta <= -2 else "stable")
            meta = anchor_meta.get(name, {})
            crowding_list.append(
                AnchorCrowding(
                    anchor=name,
                    count=crowding_now[name],
                    trend=trend,
                    distance_from_self=round(d_self, 2),
                    eta_from_self=round(eta_self, 2),
                    capacity=meta.get("capacity"),
                    status=str(meta.get("status", "open")),
                )
            )
            if cur_goal and cur_goal in anchor_xy and name != cur_goal:
                d_via = d_self + float(np.linalg.norm(anchor_xy[cur_goal] - anchor_xy[name]))
                detour_costs[name] = max(0.0, (d_via - goal_dist) / max(config.v_meet, 1e-6))

        since_last = (
            obs.elapsed - st.last_decision_time if st.last_decision_time > -1e8 else obs.elapsed
        )
        observations.append(
            AgentObservation(
                agent_id=i,
                elapsed=obs.elapsed,
                remaining_time=remaining,
                since_last_decision=max(0.0, since_last),
                position=(float(p_i[0]), float(p_i[1])),
                current_goal=cur_goal,
                goal_dist=goal_dist,
                goal_eta=goal_eta,
                reached_goal=bool(obs.reach[i]),
                encounters=encounters,
                anchor_crowding=crowding_list,
                world_events=list(world_events_by_agent.get(i, [])),
                realization_outcomes=outcomes_by_agent[i],
                detour_costs=detour_costs,
            )
        )

    return observations
