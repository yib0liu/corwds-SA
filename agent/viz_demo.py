"""Closed-loop AgentRuntime + FakeOptimizer visualization rendered to an annotated GIF.

Shows:
- Left panel: 2D arena, anchors with live crowding counts, agent trails, target dashed lines,
  active attraction rings (TALK / GO_TOGETHER / RENDEZVOUS), per-agent intent tags, live
  speech bubbles, and exogenous world-event banners.
- Right panel: Complete live state inspector labeling every agent's Big Five traits, intent,
  goal, mood/energy/social_desire, spatial beliefs, active commitment ledger, physical
  realization outcomes, and recent event/decision feed.

Submit via Slurm: `sbatch slurms/agent_viz_gif.sh`
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent import (  # noqa: E402
    AgentRuntime,
    AgentSystemConfig,
    SimStepObservation,
    WorldEvent,
)
from agent.fake_optimizer import fake_optimize  # noqa: E402
from agent.llm_backend import build_backend  # noqa: E402
from agent.population import build_population, load_scenario_bundle  # noqa: E402


# Diverse Big Five overrides for club1 (6 students) to showcase contrasting personalities
CLUB1_OVERRIDES: dict[str, dict[str, Any]] = {
    "0": {
        "name": "Alex",
        "role": "visitor",
        "initial_mood": "excited",
        "initial_social_desire": 0.85,
        "traits": {"openness": 0.85, "conscientiousness": 0.70, "extraversion": 0.85, "agreeableness": 0.80, "negative_emotionality": 0.25},
        "interests": {"photography club": 0.9, "music club": 0.7, "gaming club": 0.4},
    },
    "1": {
        "name": "Jamie",
        "role": "visitor",
        "initial_mood": "curious",
        "initial_social_desire": 0.80,
        "traits": {"openness": 0.75, "conscientiousness": 0.65, "extraversion": 0.80, "agreeableness": 0.75, "negative_emotionality": 0.30},
        "interests": {"gaming club": 0.9, "photography club": 0.7, "music club": 0.5},
    },
    "2": {
        "name": "Leo",
        "role": "visitor",
        "initial_mood": "cheerful",
        "initial_social_desire": 0.85,
        "traits": {"openness": 0.80, "conscientiousness": 0.45, "extraversion": 0.90, "agreeableness": 0.85, "negative_emotionality": 0.20},
        "interests": {"gaming club": 0.8, "music club": 0.8, "hiking club": 0.6},
    },
    "3": {
        "name": "Sarah",
        "role": "hurried_visitor",
        "initial_mood": "in a hurry",
        "initial_social_desire": 0.15,
        "traits": {"openness": 0.35, "conscientiousness": 0.90, "extraversion": 0.15, "agreeableness": 0.40, "negative_emotionality": 0.55},
        "interests": {"biking club": 0.95, "hiking club": 0.5},
    },
    "4": {
        "name": "Chris",
        "role": "visitor",
        "initial_mood": "enthusiastic",
        "initial_social_desire": 0.80,
        "traits": {"openness": 0.90, "conscientiousness": 0.50, "extraversion": 0.80, "agreeableness": 0.75, "negative_emotionality": 0.30},
        "interests": {"photography club": 0.85, "music club": 0.75, "climbing club": 0.5},
    },
    "5": {
        "name": "Morgan",
        "role": "visitor",
        "initial_mood": "focused",
        "initial_social_desire": 0.40,
        "traits": {"openness": 0.70, "conscientiousness": 0.75, "extraversion": 0.35, "agreeableness": 0.65, "negative_emotionality": 0.40},
        "interests": {"music club": 0.9, "photography club": 0.6, "gaming club": 0.5},
    },
}

AGENT_COLORS = [
    "#2E6F9E",  # blue
    "#D95F02",  # orange
    "#1B9E77",  # teal
    "#7570B3",  # purple
    "#E7298A",  # magenta
    "#66A61E",  # olive green
    "#E6AB02",  # ochre
    "#A6761D",  # brown
    "#0284C7",  # sky
    "#BE123C",  # crimson
]


def _extract_speaker_bubbles(
    conversations: list[dict[str, Any]],
    t_global: float,
    per_word: float,
) -> dict[int, str]:
    """Return {agent_id: current_utterance} for active conversations at t_global."""
    bubbles: dict[int, str] = {}
    for conv in conversations:
        if conv["status"] not in ("active", "completed"):
            continue
        t0 = float(conv["t0_global"])
        t1 = float(conv["t1_global"])
        if not (t0 <= t_global <= t1 + 0.5):
            continue
        turns = conv.get("turns", [])
        if not turns:
            continue
        cursor = t0
        for turn in turns:
            txt = str(turn.get("text", ""))
            dur = max(0.8, len(txt.split()) * per_word)
            if cursor <= t_global <= cursor + dur + 0.35:
                bubbles[int(turn["speaker"])] = txt
                break
            cursor += dur
        else:
            # Hold last turn briefly at end of window
            last = turns[-1]
            bubbles[int(last["speaker"])] = str(last.get("text", ""))
    return bubbles


def run_simulation(
    *,
    scenario_dir: Path,
    model_path: str,
    sim_time: float,
    out_dir: Path,
    backend_name: str = "transformers",
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Run closed-loop AgentRuntime + FakeOptimizer and capture full per-frame state history."""
    bundle = load_scenario_bundle(scenario_dir)
    agents_raw = bundle["agents_raw"]
    anchors = bundle["anchors"]
    n_agents = len(agents_raw)

    overrides = CLUB1_OVERRIDES if scenario_dir.name == "club1" else bundle["agent_overrides"]
    prior_graph = (
        [{"from": 0, "to": 4, "affinity": 0.75, "trust": 0.7, "familiarity": 0.8, "note": "Both love photography"}]
        if scenario_dir.name == "club1"
        else bundle["prior_social_graph"]
    )
    world_events = list(bundle["world_events"])
    if scenario_dir.name == "club1" and not world_events:
        world_events = [
            WorldEvent(
                event_id="we_music_live",
                time=14.0,
                description="PA Announcement: Live acoustic jam starting at music club!",
                anchor="music club",
                radius=-1.0,
            )
        ]

    cfg = AgentSystemConfig(
        sim_time=sim_time,
        opt_ahead=10.0,
        window=4.0,
        min_step=1.0,
        sim_fps=60,
        model_path=model_path,
        backend=backend_name,
        enable_thinking=enable_thinking,
        max_rounds_per_boundary=6,
        default_review_seconds=18.0,
        seed=42,
    )

    identities, states = build_population(
        agents_raw,
        anchors,
        agent_overrides=overrides,
        prior_social_graph=prior_graph,
        default_review_seconds=cfg.default_review_seconds,
    )
    backend = build_backend(cfg, repo_root=REPO_ROOT)
    rt = AgentRuntime(
        identities=identities,
        states=states,
        anchors=anchors,
        environment=bundle["environment"],
        config=cfg,
        backend=backend,
        anchor_meta=bundle["anchor_meta"],
        world_events=world_events,
        log_dir=out_dir / "logs",
        scenario_dir=str(scenario_dir),
    )

    # Initial starts and goals
    starts = np.asarray([a["start"] for a in agents_raw], dtype=np.float64)
    ends = np.asarray([anchors[ident.initial_goal] for ident in identities], dtype=np.float64)
    reach = [False] * n_agents

    elapsed = 0.0
    prev_step = 0.0
    it = 0
    vis_fps = 10
    stride = max(1, cfg.sim_fps // vis_fps)

    # Initial trajectory plan before iter 0
    pos, info = fake_optimize(starts, ends, [], horizon=cfg.opt_ahead, sim_fps=cfg.sim_fps)

    frames: list[dict[str, Any]] = []
    decision_feed: list[str] = []
    realization_feed: list[str] = []

    t_wall0 = time.perf_counter()
    while elapsed < sim_time - 1e-6:
        horizon = min(cfg.opt_ahead, sim_time - elapsed)
        obs = SimStepObservation(
            pos=pos,
            reach=list(reach),
            info=info,
            elapsed=elapsed,
            iteration=it,
            horizon=max(horizon, 1.0),
            prev_time_step=prev_step,
        )
        t_step0 = time.perf_counter()
        req = rt.step(obs)
        dt_step = time.perf_counter() - t_step0

        # Collect recent decision summaries for the feed
        for st in rt.states:
            if abs(st.last_decision_time - elapsed) < 1e-4:
                ep = rt.memories[st.agent_id].episodic[-1] if rt.memories[st.agent_id].episodic else None
                if ep:
                    name = rt.identities[st.agent_id].name
                    decision_feed.append(f"t={elapsed:4.1f}s A{st.agent_id} {name}: {ep.summary[:68]}")

        # Collect recent realization outcomes
        for mem in rt.memories:
            if mem.episodic and mem.episodic[-1].kind == "realization" and abs(mem.episodic[-1].timestamp - elapsed) < 1e-4:
                msg = f"t={elapsed:4.1f}s {mem.episodic[-1].summary[:72]}"
                if msg not in realization_feed:
                    realization_feed.append(msg)

        print(
            f"[demo][iter={it:02d} t={elapsed:5.1f}s] wall={dt_step:5.2f}s step={req.time_step:.2f}s "
            f"goals={req.goals} attract={req.attraction} dialogs={len(req.dialog_exports)}"
        )

        # Solve fake trajectory for this horizon with the compiled request
        pos, info = fake_optimize(
            starts,
            req.ends,
            req.attraction,
            horizon=max(horizon, 1.0),
            sim_fps=cfg.sim_fps,
            attr_sigma=cfg.attr_sigma,
            reach_tol=cfg.reach_tol,
        )

        tsf = min(pos.shape[0] - 1, max(1, int(round(req.time_step * cfg.sim_fps))))
        handoff = pos[tsf]
        reach = [bool(np.linalg.norm(handoff[i] - req.ends[i]) < cfg.reach_tol) for i in range(n_agents)]

        # Snapshot ledger & states for rendering this segment's frames
        state_snap = [copy.deepcopy(s.to_dict()) for s in rt.states]
        conv_snap = [c.to_dict() for c in rt.ledger.conversations.values()]
        comm_snap = [c.to_dict() for c in rt.ledger.commitments.values()]
        active_we = [we.description for we in world_events if we.time <= elapsed + 1e-6 and elapsed - we.time <= 6.0]

        for f_idx in range(0, tsf, stride):
            t_cur = elapsed + f_idx / float(cfg.sim_fps)
            if t_cur > sim_time + 1e-6:
                break
            frames.append(
                {
                    "t": t_cur,
                    "iter": it,
                    "time_step": req.time_step,
                    "xy": pos[f_idx].copy(),
                    "ends": req.ends.copy(),
                    "goals": list(req.goals),
                    "reach": list(reach),
                    "states": state_snap,
                    "conversations": conv_snap,
                    "commitments": comm_snap,
                    "attraction_global": [
                        [ids, [elapsed + w0, elapsed + w1], prov.get("kind", "attract")]
                        for (ids, (w0, w1)), prov in zip(req.attraction, req.provenance)
                    ],
                    "world_banner": active_we[-1] if active_we else "",
                    "decision_feed": list(decision_feed[-5:]),
                    "realization_feed": list(realization_feed[-3:]),
                }
            )

        starts = handoff.copy()
        elapsed += req.time_step
        prev_step = req.time_step
        it += 1

    total_wall = time.perf_counter() - t_wall0
    rt.close()
    summary = {
        "total_wall_s": round(total_wall, 2),
        "iterations": it,
        "frames": len(frames),
        "llm_calls": rt.backend.total_calls,
        "llm_batches": rt.backend.total_batches,
        "prompt_tokens": rt.backend.total_prompt_tokens,
        "completion_tokens": rt.backend.total_completion_tokens,
        "llm_wall_s": round(rt.backend.total_wall_s, 2),
        "agent_stats": rt.stats,
    }
    print("\n[demo] simulation summary:", json.dumps(summary, indent=2))
    map_grid = None
    map_file = scenario_dir / "map.txt"
    if map_file.is_file():
        try:
            map_grid = np.loadtxt(map_file)
        except Exception:
            map_grid = None

    return {
        "identities": [i.to_dict() for i in identities],
        "anchors": anchors,
        "frames": frames,
        "config": cfg,
        "summary": summary,
        "map_grid": map_grid,
        "scene_name": scenario_dir.name,
    }


def render_gif(data: dict[str, Any], gif_path: Path, fps: int = 10) -> None:
    """Render a 2-panel SIGGRAPH-style state-annotated GIF."""
    identities = data["identities"]
    anchors: dict[str, list[float]] = data["anchors"]
    frames = data["frames"]
    cfg: AgentSystemConfig = data["config"]
    map_grid = data.get("map_grid")
    scene_name = data.get("scene_name", "scene")
    n_agents = len(identities)

    if not frames:
        raise RuntimeError("No frames recorded to render")

    # Determine arena bounds
    all_xy = np.vstack([f["xy"] for f in frames] + [np.asarray(list(anchors.values()), dtype=np.float64)])
    if map_grid is not None and map_grid.ndim == 2:
        xmin, xmax = -0.5, map_grid.shape[1] - 0.5
        ymin, ymax = -0.5, map_grid.shape[0] - 0.5
    else:
        xmin, ymin = all_xy.min(axis=0) - 3.0
        xmax, ymax = all_xy.max(axis=0) + 3.5

    fig = plt.figure(figsize=(15.5, 8.2), dpi=105, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.06, left=0.04, right=0.98, top=0.92, bottom=0.05)
    ax_map = fig.add_subplot(gs[0, 0])
    ax_info = fig.add_subplot(gs[0, 1])

    trail_len = 28

    def draw_frame(idx: int) -> None:
        fr = frames[idx]
        t_cur = fr["t"]
        xy = fr["xy"]
        ends = fr["ends"]

        # ---------------- Left Panel: 2D World Arena ----------------
        ax_map.clear()
        ax_map.set_facecolor("#FAFBFD")
        ax_map.set_xlim(xmin, xmax)
        ax_map.set_ylim(ymin, ymax)
        ax_map.set_aspect("equal", adjustable="box")
        ax_map.grid(True, linestyle=":", linewidth=0.6, color="#D8DEE9", alpha=0.8)
        ax_map.set_xlabel("x (m)", fontsize=9, color="#4C566A")
        ax_map.set_ylabel("y (m)", fontsize=9, color="#4C566A")
        ax_map.set_title(
            f"{scene_name} (Fake Optimizer)  |  t = {t_cur:5.1f}s / {cfg.sim_time:.0f}s  |  iter {fr['iter']}",
            fontsize=11,
            fontweight="bold",
            color="#2E3440",
            pad=8,
        )

        # Draw occupancy map walls/obstacles if available
        if map_grid is not None and map_grid.ndim == 2:
            ax_map.imshow(
                map_grid,
                origin="lower",
                cmap="Greys",
                vmin=0.0,
                vmax=3.5,
                alpha=0.35,
                interpolation="nearest",
                zorder=1,
            )

        # World event banner
        if fr["world_banner"]:
            ax_map.text(
                0.5,
                0.97,
                fr["world_banner"],
                transform=ax_map.transAxes,
                ha="center",
                va="top",
                fontsize=8.5,
                fontweight="bold",
                color="#7C2D12",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF3C7", edgecolor="#D97706", linewidth=1.1),
                zorder=20,
            )

        # Draw anchors with live occupancy counts
        for name, (ax_x, ax_y) in anchors.items():
            occ = int((np.linalg.norm(xy - np.array([ax_x, ax_y]), axis=-1) <= cfg.anchor_crowd_radius).sum())
            ax_map.scatter([ax_x], [ax_y], marker="s", s=130, facecolor="#EBF3FA", edgecolor="#4A7FB5", linewidth=1.4, zorder=3)
            ax_map.text(
                ax_x,
                ax_y - 1.05,
                f"{name}\n({occ} nearby)" if occ > 0 else name,
                ha="center",
                va="top",
                fontsize=7.8,
                fontweight="bold",
                color="#334155",
                zorder=4,
            )

        # Draw active attraction rings (conversations / go_together / rendezvous)
        active_talk_agents: set[int] = set()
        active_group_agents: set[int] = set()
        for ids, (gt0, gt1), kind in fr["attraction_global"]:
            if not (gt0 <= t_cur <= gt1 + 0.15):
                continue
            pts = xy[ids]
            cx, cy = pts.mean(axis=0)
            rad = max(cfg.attr_sigma, float(np.linalg.norm(pts - np.array([cx, cy]), axis=-1).max()) + 0.55)
            is_talk = kind == "conversation"
            ec = "#3B8C75" if is_talk else "#6B5CA5"
            fc = "#D1FAE5" if is_talk else "#EDE9FE"
            circ = Circle((cx, cy), rad, facecolor=fc, edgecolor=ec, linestyle="--", linewidth=1.6, alpha=0.45, zorder=2)
            ax_map.add_patch(circ)
            lbl = f"{'TALK' if is_talk else kind.upper()} {ids}"
            ax_map.text(cx, cy + rad + 0.35, lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ec, zorder=9)
            if is_talk:
                active_talk_agents.update(ids)
            else:
                active_group_agents.update(ids)

        # Draw trails + dashed goal lines + agent circles + inline state tags
        t_start_idx = max(0, idx - trail_len)
        bubbles = _extract_speaker_bubbles(fr["conversations"], t_cur, cfg.per_word)

        for i in range(n_agents):
            col = AGENT_COLORS[i % len(AGENT_COLORS)]
            trail = np.array([frames[k]["xy"][i] for k in range(t_start_idx, idx + 1)])
            if len(trail) >= 2:
                ax_map.plot(trail[:, 0], trail[:, 1], color=col, linewidth=1.8, alpha=0.55, zorder=5)
            # Faint target vector
            ax_map.plot([xy[i, 0], ends[i, 0]], [xy[i, 1], ends[i, 1]], color=col, linestyle=":", linewidth=0.9, alpha=0.35, zorder=4)

            # Agent marker
            ax_map.scatter([xy[i, 0]], [xy[i, 1]], s=155, facecolor=col, edgecolor="white", linewidth=1.5, zorder=10)
            ax_map.text(xy[i, 0], xy[i, 1], f"{i}", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=11)

            st = fr["states"][i]
            intent_t = st["current_intent"]["type"]
            goal_s = fr["goals"][i] or st["current_intent"].get("anchor", "")
            short_goal = goal_s.replace(" club", "")
            if i in active_talk_agents:
                badge = f"A{i} {identities[i]['name']} [TALK]"
            elif i in active_group_agents:
                badge = f"A{i} {identities[i]['name']} [GRP→{short_goal}]"
            elif intent_t in ("DWELL", "STAY", "WAIT_FOR"):
                badge = f"A{i} {identities[i]['name']} [{intent_t}]"
            else:
                badge = f"A{i} {identities[i]['name']} [GO→{short_goal}]"

            ax_map.text(
                xy[i, 0] + 0.55,
                xy[i, 1] - 0.35,
                badge,
                ha="left",
                va="top",
                fontsize=7.3,
                fontweight="bold",
                color=col,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=col, alpha=0.85, linewidth=0.7),
                zorder=12,
            )

            # Live speech bubble
            if i in bubbles:
                wrapped = textwrap.fill(f"\"{bubbles[i]}\"", width=26)
                ax_map.text(
                    xy[i, 0],
                    xy[i, 1] + 0.95,
                    wrapped,
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#1E293B",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor=col, linewidth=1.1, alpha=0.95),
                    zorder=18,
                )

        # ---------------- Right Panel: Live State Inspector ----------------
        ax_info.clear()
        ax_info.set_xlim(0.0, 1.0)
        ax_info.set_ylim(0.0, 1.0)
        ax_info.axis("off")

        ax_info.text(
            0.01,
            0.99,
            "LIVE AGENT STATES, COMMITMENT LEDGER & FEEDBACK",
            ha="left",
            va="top",
            fontsize=10.5,
            fontweight="bold",
            color="#1E293B",
        )

        # Per-agent state cards (top 63% of right panel, scaled cleanly for 6-10+ agents)
        y_top = 0.950
        cards_total_h = 0.63 if n_agents > 6 else 0.57
        card_h = min(0.095, cards_total_h / max(n_agents, 1))
        pad_y = min(0.008, card_h * 0.12)
        fs_hdr = 6.3 if n_agents > 7 else 7.5
        fs_sub = 6.0 if n_agents > 7 else 7.2
        fs_bel = 5.8 if n_agents > 7 else 6.9
        for i in range(n_agents):
            col = AGENT_COLORS[i % len(AGENT_COLORS)]
            ident = identities[i]
            st = fr["states"][i]
            tr = ident["traits"]
            subj = st["subjective"]
            intent = st["current_intent"]
            beliefs = st.get("spatial_beliefs", [])
            rels = st.get("relationships", {})
            y0 = y_top - (i + 1) * card_h + pad_y
            box_h = max(0.02, card_h - pad_y * 1.4)

            rect = FancyBboxPatch(
                (0.01, y0),
                0.98,
                box_h,
                boxstyle="round,pad=0.004,rounding_size=0.010",
                facecolor="#F8FAFC",
                edgecolor=col,
                linewidth=1.0,
            )
            ax_info.add_patch(rect)

            trait_str = (
                f"O={tr['openness']:.1f} C={tr['conscientiousness']:.1f} "
                f"E={tr['extraversion']:.1f} A={tr['agreeableness']:.1f} N={tr['negative_emotionality']:.1f}"
            )
            reach_tag = " [REACHED]" if fr["reach"][i] else ""
            header = f"A{i} {ident['name']} ({ident['role']})  |  {trait_str}  |  v{st['version']}"
            line2 = (
                f"Intent: {intent['type']}({fr['goals'][i] or intent.get('anchor', '-')}) {reach_tag}  |  "
                f"Mood: {subj['mood']}  |  E={subj['energy']:.2f}  Soc={subj['social_desire']:.2f}"
            )
            belief_txt = (
                f"Belief: {beliefs[-1]['subject']}='{beliefs[-1]['claim'][:38]}' [{beliefs[-1]['provenance']}]"
                if beliefs
                else f"Relationships: {len(rels)} known"
            )
            ax_info.text(0.022, y0 + box_h * 0.90, header, ha="left", va="top", fontsize=fs_hdr, fontweight="bold", color=col)
            ax_info.text(0.022, y0 + box_h * 0.56, line2, ha="left", va="top", fontsize=fs_sub, color="#1E293B")
            ax_info.text(0.022, y0 + box_h * 0.24, belief_txt, ha="left", va="top", fontsize=fs_bel, color="#475569")

        # Ledger & Active Commitments box
        y_led_top = y_top - n_agents * card_h - 0.008
        led_h = 0.155 if n_agents > 6 else 0.175
        y_led_bot = y_led_top - led_h
        ax_info.add_patch(
            FancyBboxPatch(
                (0.01, y_led_bot),
                0.98,
                led_h,
                boxstyle="round,pad=0.006,rounding_size=0.012",
                facecolor="#F5F3FF",
                edgecolor="#6B5CA5",
                linewidth=1.1,
            )
        )
        ax_info.text(0.025, y_led_top - 0.010, "Commitment Ledger & Active Physical Constraints", ha="left", va="top", fontsize=8.0, fontweight="bold", color="#4C1D95")

        led_lines: list[str] = []
        for conv in fr["conversations"][-3:]:
            led_lines.append(
                f"• CONV {conv['conv_id']} {conv['active_participants']} [{conv['status']}] "
                f"window=[{conv['t0_global']:.1f}s, {conv['t1_global']:.1f}s] turns={len(conv['turns'])}"
            )
        for comm in fr["commitments"][-3:]:
            led_lines.append(
                f"• {comm['activity'].upper()} {comm['commit_id']} {comm['active_members']} -> {comm['anchor']} "
                f"[{comm['status']} r{comm['revision_id']}]"
            )
        if not led_lines:
            led_lines = ["• No active conversations or commitments yet (agents walking independently)."]
        ax_info.text(0.025, y_led_top - 0.036, "\n".join(led_lines[:5]), ha="left", va="top", fontsize=7.0, color="#1E293B", linespacing=1.35)

        # Recent Decisions & Physical Realization Feed
        y_feed_top = y_led_bot - 0.015
        feed_h = max(0.14, y_feed_top - 0.01)
        ax_info.add_patch(
            FancyBboxPatch(
                (0.01, 0.01),
                0.98,
                feed_h,
                boxstyle="round,pad=0.006,rounding_size=0.012",
                facecolor="#EFF6FF",
                edgecolor="#3B82F6",
                linewidth=1.0,
            )
        )
        ax_info.text(0.025, y_feed_top - 0.010, "Recent Decisions & Realization Feedback", ha="left", va="top", fontsize=8.0, fontweight="bold", color="#1D4ED8")
        feed_lines = fr["decision_feed"][-4:] + [f"[PHYS] {r}" for r in fr["realization_feed"][-2:]]
        if not feed_lines:
            feed_lines = ["(waiting for first boundary event)"]
        ax_info.text(0.025, y_feed_top - 0.036, "\n".join(feed_lines[:6]), ha="left", va="top", fontsize=6.8, color="#1E293B", linespacing=1.3)

    anim = FuncAnimation(fig, draw_frame, frames=len(frames), interval=int(1000 / fps), blit=False)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(gif_path), writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"[demo] saved annotated GIF ({len(frames)} frames @ {fps} fps) -> {gif_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default=str(REPO_ROOT / "world" / "files" / "club1"))
    ap.add_argument("--model", default=str(REPO_ROOT / "llm" / "Qwen3-4B"))
    ap.add_argument("--backend", default="transformers", choices=["transformers", "vllm", "mock"])
    ap.add_argument("--sim_time", type=float, default=26.0)
    ap.add_argument("--out_gif", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--thinking", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = run_simulation(
        scenario_dir=Path(args.scenario),
        model_path=args.model,
        sim_time=args.sim_time,
        out_dir=out_dir,
        backend_name=args.backend,
        enable_thinking=bool(args.thinking),
    )
    render_gif(data, Path(args.out_gif), fps=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
