import copy
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation


parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAJOPT_DIR = os.path.join(parent_dir, "trajopt")
# `insert(0, …)` so our local modules (`bezier`, `utils`, ...) win over
# any same-named third-party package in site-packages (e.g. PyPI's `bezier`).
if TRAJOPT_DIR in sys.path:
    sys.path.remove(TRAJOPT_DIR)
sys.path.insert(0, TRAJOPT_DIR)

import utils
from sdf_utils import build_vertex_sdf, sdf_interpolation_numpy
import opt_multi
import trajectory  # noqa: F401  (kept for parity with the original skeleton)
from config import TrajOptConfig

DEVICE = "cpu"

# Global anchor catalog. The LLM only picks names from this list when it
# proposes new starts/ends or position-anchor targets; coords stay sane.
ANCHORS = [
    {"name": "lobby",     "p": [15.0, 20.0]},
    {"name": "exit",      "p": [16.0, 16.0]},
]

class WorldState:
    def __init__(self, num):
        self.num = num
        self.environment = ""
        self.friendship = np.zeros((num, num), dtype=np.int64)
        self.ids = list(range(num))
        self.personality = [""] * num
        self.pos = np.zeros((num, 2), dtype=np.float64)
        self.heading = np.tile(np.array([0.0, 1.0]), (num, 1))
        self.goal = [""] * num
        self.history = [[] for _ in range(num)]
        self.dialog_history = [[] for _ in range(num)]


# ----------------------- trajectory utilities -----------------------------

def _agents_nsec(agent_payload, frame_dt=1.0):
    return len(agent_payload["agents"][0]["status_seq"]) * float(frame_dt)


def evaluate_trajectories(multi, x_flat, nsec, fps=10):
    """Sample positions of every agent over [0, nsec].

    Returns:
        times: (T,) float64 numpy
        pos:   (T, N, 2) float64 numpy (world coords)
    """
    T = max(2, int(round(nsec * fps)) + 1)
    t_eval = torch.linspace(0.0, float(nsec), T,
                            device=multi.device, dtype=torch.float64)
    x_t = torch.from_numpy(np.asarray(x_flat, dtype=np.float64)).to(multi.device)
    positions = []
    with torch.no_grad():
        for i, prob in enumerate(multi.probs):
            s, e = multi.slices[i]
            p = x_t[s:e]
            xy_flat, u_flat = prob._split_param(p)
            c = prob.unpacker.unpack(xy_flat)
            prob.traj.set_u_param(u_flat)
            pts = prob.traj.evaluate_batch(c, t_eval).reshape(-1, 2)
            positions.append(pts.cpu().numpy())
    return t_eval.cpu().numpy(), np.stack(positions, axis=1)  # (T, N, 2)


def compute_velocity_at_t(multi, x_flat, t_query, eps=1e-3):
    """Forward-difference world velocity (N, 2) at physical time `t_query`.

    Uses the same `prob.traj.evaluate_batch` that produces world-space
    positions, so the result is in world units / second.
    """
    eps_t = float(eps)
    t_eval = torch.tensor([float(t_query), float(t_query) + eps_t],
                          dtype=torch.float64, device=multi.device)
    x_t = torch.from_numpy(np.asarray(x_flat, dtype=np.float64)).to(multi.device)
    out = []
    with torch.no_grad():
        for i, prob in enumerate(multi.probs):
            s, e = multi.slices[i]
            p = x_t[s:e]
            xy_flat, u_flat = prob._split_param(p)
            c = prob.unpacker.unpack(xy_flat)
            prob.traj.set_u_param(u_flat)
            pts = prob.traj.evaluate_batch(c, t_eval).reshape(-1, 2).cpu().numpy()
            out.append((pts[1] - pts[0]) / eps_t)
    return np.array(out)


def make_p_seconds(snap_xy, world_vel, scale=0.5):
    """Geometric C1 only: P1 = start + scale * unit(velocity).

    Picks an arbitrary unit direction when the agent is (nearly) stationary.
    `scale` is in world meters; the rest of the curve (P2..P_last) is left
    free for the optimizer to adjust around this fixed start tangent.
    """
    p_seconds = []
    for k in range(len(snap_xy)):
        v = np.asarray(world_vel[k], dtype=np.float64)
        n = float(np.linalg.norm(v))
        v_hat = (v / n) if n > 1e-8 else np.array([1.0, 0.0])
        p_seconds.append(np.asarray(snap_xy[k], dtype=np.float64)
                         + float(scale) * v_hat)
    return p_seconds


def sample_iter_positions(multi, x_flat, t_end, fps):
    """Sample every agent's optimized trajectory over local time [0, t_end].

    Returns:
        times: (T,) float64 numpy
        agents_pos: list[N] of (T, 2) float64 numpy
    """
    T = max(2, int(round(float(t_end) * fps)) + 1)
    t_eval = torch.linspace(0.0, float(t_end), T,
                            device=multi.device, dtype=torch.float64)
    x_t = torch.from_numpy(np.asarray(x_flat, dtype=np.float64)).to(multi.device)
    agents_pos = []
    with torch.no_grad():
        for i, prob in enumerate(multi.probs):
            s, e = multi.slices[i]
            p = x_t[s:e]
            xy_flat, u_flat = prob._split_param(p)
            c = prob.unpacker.unpack(xy_flat)
            prob.traj.set_u_param(u_flat)
            pts = prob.traj.evaluate_batch(c, t_eval).reshape(-1, 2).cpu().numpy()
            agents_pos.append(pts)
    return t_eval.cpu().numpy(), agents_pos


def render_global_animation(sdf, agent_pos_global, times_global, radii,
                            anchors=None, save_path=None,
                            world_size=30.0, dense_res=100, fps=10, show=False):
    """Animate the stitched-together per-iteration trajectories.

    Reuses `utils.save_matplotlib_animation` and `sdf_utils.sdf_interpolation_numpy`
    so this stays consistent with `utils.plot_multi_agent`.

    agent_pos_global: list[N] of (T_total, 2) float64
    times_global:     (T_total,) float64
    """
    N = len(agent_pos_global)
    T_total = int(times_global.shape[0])
    colors = plt.cm.tab10(np.linspace(0, 1, max(N, 3)))

    fig, ax = plt.subplots(figsize=(10, 10))

    xd = np.linspace(0, world_size, dense_res)
    yd = np.linspace(0, world_size, dense_res)
    Xd, Yd = np.meshgrid(xd, yd)
    Zd = sdf_interpolation_numpy(
        sdf, np.stack([Xd.ravel(), Yd.ravel()], axis=1), world_size,
    ).reshape(dense_res, dense_res)
    im = ax.pcolormesh(Xd, Yd, Zd, cmap="RdBu", alpha=0.5, shading="auto")
    ax.contour(Xd, Yd, Zd, levels=[0], colors="black", linewidths=1.5)
    fig.colorbar(im, ax=ax, label="SDF", shrink=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(0, world_size)
    ax.set_ylim(0, world_size)

    if anchors:
        for a in anchors:
            ax.scatter(a["p"][0], a["p"][1], marker="*", s=120,
                       edgecolor="black", facecolor="gold", zorder=12)
            ax.text(a["p"][0] + 0.3, a["p"][1] + 0.3, a["name"],
                    fontsize=8, alpha=0.85, zorder=12)

    for i, traj in enumerate(agent_pos_global):
        ax.plot(traj[:, 0], traj[:, 1], "-", color=colors[i],
                linewidth=1.0, alpha=0.35, label=f"Agent {i} path")

    disks = []
    for i in range(N):
        disk = mpatches.Circle(
            (float(agent_pos_global[i][0, 0]), float(agent_pos_global[i][0, 1])),
            float(radii[i]), color=colors[i], alpha=0.7, zorder=10,
        )
        ax.add_patch(disk)
        disks.append(disk)

    time_text = ax.text(0.02, 0.98, "", transform=ax.transAxes,
                        fontsize=11, verticalalignment="top",
                        bbox=dict(boxstyle="round,pad=0.5", fc="wheat", alpha=0.7))

    def update(frame):
        for i, d in enumerate(disks):
            d.center = (float(agent_pos_global[i][frame, 0]),
                        float(agent_pos_global[i][frame, 1]))
        time_text.set_text(
            f"frame {frame}/{T_total - 1}\nt = {times_global[frame]:.2f}s"
        )
        return disks + [time_text]

    interval_ms = max(1, int(round(1000.0 / float(fps))))
    ani = FuncAnimation(
        fig, update, frames=T_total, interval=interval_ms,
        blit=False, repeat=False,
    )
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()

    if save_path is not None:
        utils.save_matplotlib_animation(ani, save_path,
                                         fps=float(fps), dpi=100)
        print(f"[viz] saved animation -> {save_path} (fps={fps})")
    if show:
        plt.show()
    plt.close(fig)
    return fig, ani


def find_first_meet(times, positions, radii, threshold, t_min=0.0):
    """First (frame_idx, i, j) where ||p_i - p_j|| - r_i - r_j < threshold.

    `t_min` skips the very first frames so we don't repeatedly trigger on
    the same pair just because they started this iteration in contact.
    """
    T, N, _ = positions.shape
    radii = np.asarray(radii, dtype=np.float64)
    for fi in range(T):
        if times[fi] <= t_min:
            continue
        p = positions[fi]
        diff = p[:, None, :] - p[None, :, :]
        d = np.linalg.norm(diff, axis=-1)
        gap = d - (radii[:, None] + radii[None, :])
        np.fill_diagonal(gap, np.inf)
        i_arr, j_arr = np.where(np.triu(gap < threshold, k=1))
        if i_arr.size:
            k = int(np.argmin(gap[i_arr, j_arr]))
            return fi, int(i_arr[k]), int(j_arr[k])
    return None


# ------------------------------ LLM glue ---------------------------------

def _llm_one_round(prompt, system=None):
    """Optional OpenAI call; returns the text or None on failure / no key."""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=key)
        msgs = [{"role": "system", "content": system}] if system else []
        msgs.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=msgs,
            temperature=0.7,
            max_tokens=400,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as ex:
        print(f"[llm error] {ex!r}")
        return None


def llm_dialog_decision(world, agent_i, agent_j, t_meet):
    """Returns (want_chat: bool, dialog_text: str)."""
    prompt = (
        f"At t={t_meet:.1f}s in a museum, agent {agent_i} ({world.personality[agent_i] or 'visitor'}) "
        f"and agent {agent_j} ({world.personality[agent_j] or 'visitor'}) bump into each other. "
        f'Reply with strict JSON only: {{"chat": true|false, "dialog": "2-4 short lines"}}.'
    )
    out = _llm_one_round(prompt)
    if out:
        try:
            j = json.loads(out)
            return bool(j.get("chat", True)), str(j.get("dialog", ""))
        except json.JSONDecodeError:
            pass
    return True, f"agent {agent_i}: hi.\nagent {agent_j}: hello."


def llm_plan_future(world, agent_i, agent_j, dialog,
                    anchors, current_starts, current_ends):
    """Plan next-iter end/positions/social for the meeting pair.

    Returns dict with keys: end_i, end_j, position, social. The LLM only
    picks anchor *names* from `anchors`; we map names -> coords here.
    """
    names = [a["name"] for a in anchors]
    prompt = (
        f"After this dialog: {dialog!r}, agents {agent_i} and {agent_j} "
        f"each pick one new destination (from {names}) and optionally "
        "schedule a future meet. Return strict JSON ONLY:\n"
        '{"end_i": "<name>", "end_j": "<name>", '
        '"position": [{"agent": <int>, "name": "<anchor>", "t_range": [t0, t1]}], '
        '"social":   [{"agents": [<int>, <int>], "t_range": [t0, t1]}]}'
    )
    out = _llm_one_round(prompt)
    parsed = None
    if out:
        try:
            parsed = json.loads(out)
        except json.JSONDecodeError:
            parsed = None
    if parsed is None:
        # Stub: send each agent to a deterministic *far* anchor.
        names_dict = {a["name"]: a["p"] for a in anchors}

        def pick_far(exclude, base_xy):
            best, best_d = None, -1.0
            base = np.asarray(base_xy, dtype=np.float64)
            for nm, p in names_dict.items():
                if nm in exclude:
                    continue
                d = float(np.linalg.norm(base - np.asarray(p)))
                if d > best_d:
                    best, best_d = nm, d
            return best

        end_i = pick_far(set(), current_starts[agent_i])
        end_j = pick_far({end_i}, current_starts[agent_j])
        parsed = {"end_i": end_i, "end_j": end_j, "position": [], "social": []}
    return parsed


def _anchor_xy(anchors, name):
    for a in anchors:
        if a["name"] == name:
            return [float(a["p"][0]), float(a["p"][1])]
    raise KeyError(f"unknown anchor {name!r}")


# ---------------------- payload update + logging --------------------------

def update_payloads(agent_payload, social_payload, position_payload,
                    snapshot_xy, agent_i, agent_j, plan, anchors):
    """Build deep-copied next-iteration payloads in memory.

    snapshot_xy: (N, 2) numpy of every agent's position at t_meet.
    """
    new_agent = copy.deepcopy(agent_payload)
    new_social = copy.deepcopy(social_payload) if social_payload else {"events": []}
    new_position = copy.deepcopy(position_payload) if position_payload else {"events": []}
    new_social.setdefault("events", [])
    new_position.setdefault("events", [])

    for idx, a in enumerate(new_agent["agents"]):
        a["start"] = [float(snapshot_xy[idx, 0]), float(snapshot_xy[idx, 1])]

    for who_idx, end_key in ((agent_i, "end_i"), (agent_j, "end_j")):
        nm = plan.get(end_key)
        if nm:
            new_agent["agents"][who_idx]["end"] = _anchor_xy(anchors, nm)

    for ev in plan.get("social") or []:
        new_social["events"].append({
            "agents": [int(x) for x in ev["agents"]],
            "t_range": [float(ev["t_range"][0]), float(ev["t_range"][1])],
        })
    for ev in plan.get("position") or []:
        new_position["events"].append({
            "agent": int(ev["agent"]),
            "p": _anchor_xy(anchors, ev["name"]),
            "t_range": [float(ev["t_range"][0]), float(ev["t_range"][1])],
        })

    return new_agent, new_social, new_position


def save_iteration_log(log_dir, it, agent_payload, social_payload,
                       position_payload, x_opt, dialog_text, meet_info):
    iter_dir = os.path.join(log_dir, f"iter_{it:03d}")
    os.makedirs(iter_dir, exist_ok=True)
    with open(os.path.join(iter_dir, "agents.json"), "w") as f:
        json.dump(agent_payload, f, indent=2)
    with open(os.path.join(iter_dir, "social.json"), "w") as f:
        json.dump(social_payload or {"events": []}, f, indent=2)
    with open(os.path.join(iter_dir, "position.json"), "w") as f:
        json.dump(position_payload or {"events": []}, f, indent=2)
    if x_opt is not None:
        np.save(os.path.join(iter_dir, "x_opt.npy"), np.asarray(x_opt))
    with open(os.path.join(iter_dir, "dialog.txt"), "w") as f:
        f.write((dialog_text or "") + "\n")
        if meet_info is not None:
            f.write(f"meet={meet_info}\n")


# --------------------------------- main -----------------------------------

if __name__ == "__main__":
    sim_time = 10.0
    export_fps = 60                # traj for mm
    EXPORT = False
    ANIM_SAVE_MP4 = None # './files/multi_agent_pos.mp4'

    map_path = os.path.join(TRAJOPT_DIR, "files", "museum2_map1.txt")
    gridnp, gridnp_binary = utils.readfile(map_path)
    sdf = build_vertex_sdf(gridnp_binary)

    agent_fp = os.path.join(TRAJOPT_DIR, "files", "agents.json")
    social_fp = os.path.join(TRAJOPT_DIR, "files", "social.json")
    position_fp = os.path.join(TRAJOPT_DIR, "files", "position.json")
    with open(agent_fp, "r") as f:
        agent_json = json.load(f)
    with open(social_fp, "r") as f:
        social_json = json.load(f)
    with open(position_fp, "r") as f:
        position_json = json.load(f)

    cfg = TrajOptConfig(
        # weights: [mutual_collision, length, acceleration, u_slope,
        #           social_attract, position_attract]
        weights=[100.0, 0.9, 0.0, 10.0, 1.0, 1.0],
    )

    n_agents = len(agent_json["agents"])
    world = WorldState(n_agents)

    log_dir = os.path.join(
        os.path.dirname(__file__), "logs",
        f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    os.makedirs(log_dir, exist_ok=True)
    print(f"[run] logs -> {log_dir}")

    # Cooldown: skip pairs that just talked for `dialog_cooldown` seconds.
    dialog_cooldown = 1.0
    last_pair = None
    elapsed = 0.0
    it = 0
    last_dialog = ""

    # Per-segment trajectory samples; concatenated and rendered after the loop.
    sample_fps = max(10, int(cfg.per_sec_samples))
    global_times_chunks: list = []                          # list of (T_iter,) arrays
    global_pos_chunks: list = [[] for _ in range(n_agents)]  # per-agent list of (T_iter, 2)
    global_offset = 0.0

    # `p_seconds_next` clamps each agent's P1 in the NEXT iter's first
    # Bezier segment, fixing the start tangent direction. None on iter 0
    # (a fresh A*-seeded curve has no previous tangent to match).
    p_seconds_next = None
    p1_scale = 0.5  # meters; geometry-only: |P1 - P0| is a fixed heuristic

    while elapsed < sim_time:
        print(f"\n===== iter {it}  elapsed={elapsed:.2f}s =====")

        x_opt, multi = opt_multi.optimize_multi(
            gridnp, sdf, agent_json, social_json, position_json,
            p_seconds=p_seconds_next,
            cfg=cfg, DEVICE=DEVICE,
        )
        if x_opt is None:
            print("[run] optimization failed; aborting loop")
            break

        nsec = _agents_nsec(agent_json, frame_dt=cfg.frame_dt)

        eval_fps = max(10, cfg.per_sec_samples)
        times_arr, pos_tn2 = evaluate_trajectories(multi, x_opt, nsec, fps=eval_fps)

        radii = list(agent_json["radii"])
        # Reuse the mutual-collision activation distance as the "meet" threshold.
        threshold = float(cfg.d_mutual)
        # Skip first frames if the previously-met pair is still in contact at t=0.
        t_min = dialog_cooldown if last_pair is not None else 0.0

        meet = find_first_meet(times_arr, pos_tn2, radii,
                               threshold=threshold, t_min=t_min)

        if meet is None:
            # No new meeting in this horizon: take the full segment as the
            # final episode tail, log, and stop.
            t_seg, agents_pos = sample_iter_positions(
                multi, x_opt, t_end=nsec, fps=sample_fps,
            )
            skip = 1 if it > 0 else 0  # avoid duplicating last sample of prev iter
            global_times_chunks.append(t_seg[skip:] + global_offset)
            for k in range(n_agents):
                global_pos_chunks[k].append(agents_pos[k][skip:])
            global_offset += float(t_seg[-1])
            save_iteration_log(log_dir, it, agent_json, social_json,
                               position_json, x_opt, last_dialog,
                               meet_info="none")
            elapsed += nsec
            print(f"[run] no meet in [0, {nsec:.1f}]s; stopping")
            break

        fi, i, j = meet
        t_meet = float(times_arr[fi])
        snap = pos_tn2[fi]
        for k in range(n_agents):
            world.pos[k] = snap[k]
        elapsed += t_meet
        print(f"[run] meet @ t={t_meet:.2f}s pair=({i},{j}) "
              f"d={float(np.linalg.norm(snap[i] - snap[j])):.2f}m")

        # Sample this iter's trajectories on [0, t_meet] BEFORE the LLM
        # rewrites the JSONs, and append to the global stitched timeline.
        t_seg, agents_pos = sample_iter_positions(
            multi, x_opt, t_end=t_meet, fps=sample_fps,
        )
        skip = 1 if it > 0 else 0
        global_times_chunks.append(t_seg[skip:] + global_offset)
        for k in range(n_agents):
            global_pos_chunks[k].append(agents_pos[k][skip:])
        global_offset += float(t_seg[-1])

        chat, dialog = llm_dialog_decision(world, i, j, t_meet)
        if chat:
            world.dialog_history[i].append(dialog)
            world.dialog_history[j].append(dialog)
            last_dialog = dialog
            print(f"[dialog]\n{dialog}")
        else:
            last_dialog = "(no chat)"
            print("[dialog] skipped by llm")

        plan = llm_plan_future(
            world, i, j, dialog, ANCHORS,
            current_starts=[a["start"] for a in agent_json["agents"]],
            current_ends=[a["end"] for a in agent_json["agents"]],
        )
        print(f"[plan] {plan}")

        save_iteration_log(log_dir, it, agent_json, social_json,
                           position_json, x_opt, last_dialog,
                           meet_info=f"({i},{j})@{t_meet:.2f}")

        # Compute the world-velocity tangent at t_meet from THIS iter's
        # solution, so the NEXT iter's first Bezier segment starts in the
        # same direction (geometric C1 stitching at the meeting point).
        v_world = compute_velocity_at_t(multi, x_opt, t_meet)
        p_seconds_next = make_p_seconds(snap, v_world, scale=p1_scale)

        agent_json, social_json, position_json = update_payloads(
            agent_json, social_json, position_json,
            snap, i, j, plan, ANCHORS,
        )
        last_pair = (i, j)
        it += 1

    # ----- stitch & visualize the global trajectory -----
    if global_times_chunks:
        times_global = np.concatenate(global_times_chunks)
        agent_pos_global = [
            np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 2))
            for chunks in global_pos_chunks
        ]
        npz_path = os.path.join(log_dir, "global_trajectory.npz")
        np.savez(
            npz_path,
            times=times_global,
            **{f"agent_{k}": p for k, p in enumerate(agent_pos_global)},
        )
        print(f"[viz] saved trajectory data -> {npz_path}  "
              f"(T={len(times_global)} frames, {n_agents} agents)")

        try:
            mp4_path = os.path.join(log_dir, "global_trajectory.mp4")
            render_global_animation(
                sdf, agent_pos_global, times_global,
                radii=[float(r) for r in agent_json["radii"]],
                anchors=ANCHORS, save_path=mp4_path,
                fps=sample_fps, show=False,
            )
        except Exception as ex:
            print(f"[viz] mp4 render failed ({ex!r}); trying gif fallback")
            try:
                gif_path = os.path.join(log_dir, "global_trajectory.gif")
                render_global_animation(
                    sdf, agent_pos_global, times_global,
                    radii=[float(r) for r in agent_json["radii"]],
                    anchors=ANCHORS, save_path=gif_path,
                    fps=sample_fps, show=False,
                )
            except Exception as ex2:
                print(f"[viz] gif render also failed: {ex2!r}")
    else:
        print("[viz] no trajectory chunks captured; skipping render")

    print(f"\n[run] done. iterations={it}, elapsed={elapsed:.2f}s, log={log_dir}")
