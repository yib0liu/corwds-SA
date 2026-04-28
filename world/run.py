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

_WORLD_DIR = os.path.dirname(os.path.abspath(__file__))
if _WORLD_DIR not in sys.path:
    sys.path.insert(0, _WORLD_DIR)
from dialog import (
    DialogScript,
    active_line_at,
    add_dialog_social_event,
    parse_dialog,
)


parent_dir = os.path.dirname(_WORLD_DIR)
TRAJOPT_DIR = os.path.join(parent_dir, "trajopt")
# insert(0) so local trajopt/* wins over same-named site-packages (e.g. `bezier`).
if TRAJOPT_DIR in sys.path:
    sys.path.remove(TRAJOPT_DIR)
sys.path.insert(0, TRAJOPT_DIR)

import utils
from sdf_utils import build_vertex_sdf, sdf_interpolation_numpy
import opt_multi
import trajectory  # noqa: F401
from config import TrajOptConfig

DEVICE = "cpu"

# Optional offline plan source: WORLD_PLAN_DIR=/abs/path  ->  files
# `iter_<NNN>.json` (NNN = next iter index, zero-padded to 3) override LLM.
PLAN_DIR = os.environ.get("WORLD_PLAN_DIR") or None

# ANCHORS: list[{"name": str, "p": [x, y]}]   # LLM picks new ends from these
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
    """
    Returns
        times : (T,) float64
        pos   : (T, N, 2) float64   # world coords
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


def compute_pos_vel_at_t(multi, x_flat, t_query, eps=1e-3):
    """
    Returns
        pos : (N, 2)   # b_k(t_query)         exact
        vel : (N, 2)   # m/s, forward diff at t_query
    """
    eps_t = float(eps)
    t_eval = torch.tensor([float(t_query), float(t_query) + eps_t],
                          dtype=torch.float64, device=multi.device)
    x_t = torch.from_numpy(np.asarray(x_flat, dtype=np.float64)).to(multi.device)
    pos_out, vel_out = [], []
    with torch.no_grad():
        for i, prob in enumerate(multi.probs):
            s, e = multi.slices[i]
            p = x_t[s:e]
            xy_flat, u_flat = prob._split_param(p)
            c = prob.unpacker.unpack(xy_flat)
            prob.traj.set_u_param(u_flat)
            pts = prob.traj.evaluate_batch(c, t_eval).reshape(-1, 2).cpu().numpy()
            pos_out.append(pts[0])
            vel_out.append((pts[1] - pts[0]) / eps_t)
    return np.array(pos_out), np.array(vel_out)


def make_p0_p_seconds(pos_at_t, world_vel, scale=0.5):
    """
    pos_at_t  : (N, 2)   # b(t_meet) -- exact P0 of next iter
    world_vel : (N, 2)   # m/s; P1 = pos + scale * unit(vel)
    Returns   : (p0_exacts: list[N] of (2,), p_seconds: list[N] of (2,))
    """
    p0_exacts, p_seconds = [], []
    for k in range(len(pos_at_t)):
        p0 = np.asarray(pos_at_t[k], dtype=np.float64)
        v = np.asarray(world_vel[k], dtype=np.float64)
        n = float(np.linalg.norm(v))
        v_hat = (v / n) if n > 1e-8 else np.array([1.0, 0.0])
        p0_exacts.append(p0)
        p_seconds.append(p0 + float(scale) * v_hat)
    return p0_exacts, p_seconds


def sample_iter_positions(multi, x_flat, t_end, fps):
    """
    Returns
        times      : (T,) float64
        agents_pos : list[N] of (T, 2) float64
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


def render_global_animation(sdf, iter_records, n_agents, radii,
                            anchors=None, save_path=None,
                            world_size=30.0, dense_res=100, fps=10, show=False):
    """
    iter_records : list of dicts, each:
        't0_global'              : float
        't_window'               : float
        't_full'                 : (T_full,)
        'pos_full'               : list[N] of (T_full, 2)
        't_lived'                : (T_lived,)
        'pos_lived'              : list[N] of (T_lived, 2)
        'incoming_dialog_script' : DialogScript | None  # spoken at iter start
    """
    if not iter_records:
        return None, None

    N = int(n_agents)
    colors = plt.cm.tab10(np.linspace(0, 1, max(N, 3)))

    windows = np.array([rec['t_window'] for rec in iter_records], dtype=np.float64)
    iter_ends = np.cumsum(windows)
    iter_starts = np.concatenate([[0.0], iter_ends[:-1]])
    total_window = float(iter_ends[-1])

    n_frames = max(2, int(round(total_window * fps)) + 1)
    frame_times = np.linspace(0.0, total_window, n_frames)
    frame_iter_idx = np.clip(
        np.searchsorted(iter_ends, frame_times, side='right'),
        0, len(iter_records) - 1,
    )
    frame_t_local = frame_times - iter_starts[frame_iter_idx]

    disk_pos = np.zeros((n_frames, N, 2), dtype=np.float64)
    for fi in range(n_frames):
        idx = int(frame_iter_idx[fi])
        rec = iter_records[idx]
        for k in range(N):
            disk_pos[fi, k, 0] = np.interp(frame_t_local[fi], rec['t_full'], rec['pos_full'][k][:, 0])
            disk_pos[fi, k, 1] = np.interp(frame_t_local[fi], rec['t_full'], rec['pos_full'][k][:, 1])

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

    history_lines = []
    plan_lines = []
    for k in range(N):
        hl, = ax.plot([], [], "-", color=colors[k], linewidth=1.8, alpha=0.95,
                      label=f"Agent {k} history")
        pl, = ax.plot([], [], "--", color=colors[k], linewidth=1.6, alpha=0.55,
                      label=f"Agent {k} plan" if k == 0 else None)
        history_lines.append(hl)
        plan_lines.append(pl)

    disks = []
    for k in range(N):
        disk = mpatches.Circle(
            (float(disk_pos[0, k, 0]), float(disk_pos[0, k, 1])),
            float(radii[k]), color=colors[k], alpha=0.7, zorder=10,
        )
        ax.add_patch(disk)
        disks.append(disk)

    dialog_offset = [float(r) + 0.4 for r in radii]   # text sits above disk
    dialog_texts = [
        ax.text(0.0, 0.0, "", fontsize=8, color="black", zorder=12,
                ha="center", va="bottom", visible=False,
                bbox=dict(boxstyle="round,pad=0.25",
                          fc="white", ec=colors[k], alpha=0.85))
        for k in range(N)
    ]

    time_text = ax.text(0.02, 0.98, "", transform=ax.transAxes,
                        fontsize=11, verticalalignment="top",
                        bbox=dict(boxstyle="round,pad=0.5", fc="wheat", alpha=0.7))

    cur_iter = [-1]

    def update(frame):
        idx = int(frame_iter_idx[frame])
        if idx != cur_iter[0]:
            cur_iter[0] = idx
            rec = iter_records[idx]
            for k in range(N):
                plan = rec['pos_full'][k]
                plan_lines[k].set_data(plan[:, 0], plan[:, 1])

        rec = iter_records[idx]
        script = rec.get("incoming_dialog_script")
        line = active_line_at(script, float(frame_t_local[frame]))

        for k in range(N):
            history_lines[k].set_data(disk_pos[:frame + 1, k, 0],
                                      disk_pos[:frame + 1, k, 1])
            cx, cy = float(disk_pos[frame, k, 0]), float(disk_pos[frame, k, 1])
            disks[k].center = (cx, cy)
            if line is not None and line.speaker == k:
                dialog_texts[k].set_text(line.text)
                dialog_texts[k].set_position((cx, cy + dialog_offset[k]))
                dialog_texts[k].set_visible(True)
            else:
                dialog_texts[k].set_visible(False)

        time_text.set_text(
            f"frame {frame}/{n_frames - 1}\n"
            f"t = {frame_times[frame]:.2f}s\n"
            f"iter {idx}"
        )
        return list(disks) + history_lines + plan_lines + dialog_texts + [time_text]

    interval_ms = max(1, int(round(1000.0 / float(fps))))
    ani = FuncAnimation(
        fig, update, frames=n_frames, interval=interval_ms,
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
    """
    Returns first (frame_idx, i, j) with ||p_i - p_j|| - r_i - r_j < threshold,
    or None. Frames with times[fi] <= t_min are skipped.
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


def _load_plan_from_dir(plan_dir, iter_num):
    """Return parsed JSON from `<plan_dir>/iter_<NNN>.json`, or None."""
    if not plan_dir or iter_num is None:
        return None
    path = os.path.join(plan_dir, f"iter_{int(iter_num):03d}.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r") as f:
            obj = json.load(f)
        print(f"[plan] loaded {path}")
        return obj
    except Exception as ex:
        print(f"[plan] failed to load {path}: {ex!r}")
        return None


def _stub_dialog_and_plan(participants, anchors, current_starts):
    """
    participants : list[int]   # agents involved in this conversation
    Hardcoded sample LLM output: dialog + new ends for each participant.
    NO position / social events.
    """
    if len(participants) >= 2:
        a, b = participants[0], participants[1]
        dialog = (
            f"agent {a}: hey, fancy meeting you here.\n"
            f"agent {b}: yeah, let's catch up later. I am heading to lobby.\n"
            f"agent {a}: sounds good, see you. I am heading to exit.\n"
        )
    else:
        dialog = ""

    return {
        "chat": True,
        "dialog": dialog,
        "ends": [
			{"agent": int(a), "name": "exit"},
			{"agent": int(b), "name": "lobby"}
		],
        "position": [],
        "social": [],
    }


def llm_dialog_and_plan(world, participants, t_meet,
                        anchors, current_starts, current_ends,
                        iter_num=None, next_horizon=10.0, plan_dir=None):
    """
    participants : list[int]   # agents involved in this conversation
    Single round-trip: dialog + long-term plan. The dialog-window social
    constraint is NOT part of this output; it is added separately from the
    dialog length. `position` / `social` are semantic long-term goals only
    (e.g. "let's meet at the cafe at t=8s").

    Returns {
        "chat":   bool,
        "dialog": str,
        "ends":   [{"agent": int, "name": str}, ...],          # one per participant
        "position": [{"agent": int, "name": str, "t_range": [t0, t1]}, ...],  # may be []
        "social":   [{"agents": [int, ...], "t_range": [t0, t1]}, ...],        # may be []
    }
    """
    parsed = _load_plan_from_dir(plan_dir, iter_num)
    if parsed is None:
        names = [a["name"] for a in anchors]
        roster = ", ".join(
            f"agent {k} ({world.personality[k] or 'visitor'})"
            for k in participants
        )
        prompt = (
            f"At t={t_meet:.1f}s in a museum, the following agents bump into "
            f"each other: {roster}. Decide whether they chat, write 2-4 short "
            f"dialog lines if so, then choose ONE new destination per agent "
            f"from {names}. Optionally add semantic long-term goals "
            f"(position visits / future meetings) within the next "
            f"{next_horizon:.0f}s. Return strict JSON ONLY:\n"
            '{"chat": true|false, "dialog": "<lines>", '
            '"ends": [{"agent": <int>, "name": "<anchor>"}, ...], '
            '"position": [{"agent": <int>, "name": "<anchor>", "t_range": [t0, t1]}], '
            '"social":   [{"agents": [<int>, ...], "t_range": [t0, t1]}]}'
        )
        out = _llm_one_round(prompt)
        if out:
            try:
                parsed = json.loads(out)
            except json.JSONDecodeError:
                parsed = None
    if parsed is None:
        parsed = _stub_dialog_and_plan(participants, anchors, current_starts)

    parsed.setdefault("ends", [])
    parsed.setdefault("position", [])
    parsed.setdefault("social", [])
    parsed.setdefault("chat", True)
    parsed.setdefault("dialog", "")
    return parsed


def _anchor_xy(anchors, name):
    for a in anchors:
        if a["name"] == name:
            return [float(a["p"][0]), float(a["p"][1])]
    raise KeyError(f"unknown anchor {name!r}")


# ---------------------- payload update + logging --------------------------

def update_payloads(agent_payload, social_payload, position_payload,
                    snapshot_xy, plan, anchors):
    """
    snapshot_xy : (N, 2)   # positions at t_meet
    plan["ends"]: [{"agent": int, "name": str}, ...]   # any number of agents
    Returns     : (new_agent_payload, new_social_payload, new_position_payload)
    """
    new_agent = copy.deepcopy(agent_payload)
    new_social = copy.deepcopy(social_payload) if social_payload else {"events": []}
    new_position = copy.deepcopy(position_payload) if position_payload else {"events": []}
    new_social.setdefault("events", [])
    new_position.setdefault("events", [])

    for idx, a in enumerate(new_agent["agents"]):
        a["start"] = [float(snapshot_xy[idx, 0]), float(snapshot_xy[idx, 1])]

    for ev in plan.get("ends") or []:
        idx = int(ev["agent"])
        nm = ev.get("name")
        if nm:
            new_agent["agents"][idx]["end"] = _anchor_xy(anchors, nm)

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
    sim_time =5.0
    export_fps = 10                # traj for mm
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

    elapsed = 0.0
    it = 0
    last_dialog = ""

    sample_fps = max(10, int(cfg.per_sec_samples))
    iter_records: list = []   # one per iter: {t0_global, t_window, t_full, pos_full, t_lived, pos_lived}
    global_offset = 0.0

    # next-iter P0 / P1 clamps for C0+C1 stitching; None on iter 0
    p0_exacts_next = None
    p_seconds_next = None
    p1_scale = 1  # meters

    # DialogScript spoken at the meet THAT TRIGGERED THIS iter (None on iter 0).
    pending_script = None   # DialogScript | None

    while elapsed < sim_time:
        print(f"\n===== iter {it}  elapsed={elapsed:.2f}s =====")

        try:
            x_opt, multi = opt_multi.optimize_multi(
                gridnp, sdf, cfg, agent_json, social_json, position_json,
                p1=p_seconds_next, p0_exacts=p0_exacts_next,
                DEVICE=DEVICE,
            )
        except RuntimeError as ex:
            print(f"[run] planner failed: {ex}; aborting loop")
            break
        if x_opt is None:
            print("[run] optimization failed; aborting loop")
            break

        nsec = _agents_nsec(agent_json, frame_dt=cfg.frame_dt)

        # Full planned trajectory over [0, nsec] (incl. future steps).
        t_full_local, pos_full_local = sample_iter_positions(
            multi, x_opt, t_end=nsec, fps=sample_fps,
        )

        eval_fps = max(10, cfg.per_sec_samples)
        times_arr, pos_tn2 = evaluate_trajectories(multi, x_opt, nsec, fps=eval_fps)

        radii = list(agent_json["radii"])
        threshold = float(cfg.d_mutual)
        # Skip the leading slice consumed by the dialog that started at the
        # top of THIS iter: during that window the participants are still
        # being held together by the dialog-social event we wrote into
        # `social_json`, so finding a "meet" there is just the conversation
        # itself, not a new trigger.
        t_min = (
            float(pending_script.total_duration)
            if pending_script is not None else 0.0
        )

        meet = find_first_meet(times_arr, pos_tn2, radii,
                               threshold=threshold, t_min=t_min)

        if meet is None:
            iter_records.append({
                "t0_global": global_offset,
                "t_window": float(nsec),
                "t_full": t_full_local,
                "pos_full": pos_full_local,
                "t_lived": t_full_local,
                "pos_lived": pos_full_local,
                "incoming_dialog_script": pending_script,
            })
            global_offset += float(nsec)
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

        t_lived_local, pos_lived_local = sample_iter_positions(
            multi, x_opt, t_end=t_meet, fps=sample_fps,
        )
        iter_records.append({
            "t0_global": global_offset,
            "t_window": float(t_meet),
            "t_full": t_full_local,
            "pos_full": pos_full_local,
            "t_lived": t_lived_local,
            "pos_lived": pos_lived_local,
            "incoming_dialog_script": pending_script,
        })
        global_offset += float(t_meet)

        participants = [int(i), int(j)]
        out = llm_dialog_and_plan(
            world, participants, t_meet, ANCHORS,
            current_starts=[a["start"] for a in agent_json["agents"]],
            current_ends=[a["end"] for a in agent_json["agents"]],
            iter_num=it + 1, next_horizon=nsec, plan_dir=PLAN_DIR,
        )
        chat, dialog = bool(out.get("chat", True)), str(out.get("dialog", ""))
        plan = {k: out.get(k) for k in ("ends", "position", "social")}

        if chat and dialog.strip():
            for k in participants:
                world.dialog_history[k].append(dialog)
            last_dialog = dialog
            pending_script = parse_dialog(dialog, participants)
            add_dialog_social_event(
                social_json, participants,
                duration=pending_script.total_duration, t0_local=0.0,
            )
            print(f"[dialog] (T={pending_script.total_duration:.2f}s, "
                  f"{len(pending_script.lines)} lines)\n{dialog}")
        else:
            last_dialog = "(no chat)"
            pending_script = None
            print("[dialog] skipped")

        print(f"[plan] {plan}")

        save_iteration_log(log_dir, it, agent_json, social_json,
                           position_json, x_opt, last_dialog,
                           meet_info=f"({i},{j})@{t_meet:.2f}")

        # Use the EXACT b(t_meet) (not the eval-fps `snap`) so the next iter
        # starts at the same point in float, then build P1 along the tangent.
        pos_exact, v_world = compute_pos_vel_at_t(multi, x_opt, t_meet)
        p0_exacts_next, p_seconds_next = make_p0_p_seconds(
            pos_exact, v_world, scale=p1_scale,
        )

        agent_json, social_json, position_json = update_payloads(
            agent_json, social_json, position_json,
            pos_exact, plan, ANCHORS,
        )
        it += 1

    if iter_records:
        # Stitch lived chunks for npz back-compat (history only, no future).
        agent_hist = [np.zeros((0, 2), dtype=np.float64) for _ in range(n_agents)]
        time_hist_chunks: list = []
        offset = 0.0
        for it_idx, rec in enumerate(iter_records):
            t_lived = rec["t_lived"]
            pos_lived = rec["pos_lived"]
            skip = 1 if it_idx > 0 else 0
            time_hist_chunks.append(t_lived[skip:] + offset)
            for k in range(n_agents):
                if pos_lived[k].shape[0] > skip:
                    agent_hist[k] = np.concatenate(
                        [agent_hist[k], pos_lived[k][skip:]], axis=0,
                    )
            offset += float(t_lived[-1])
        times_global = np.concatenate(time_hist_chunks) if time_hist_chunks else np.zeros((0,))

        npz_path = os.path.join(log_dir, "global_trajectory.npz")
        np.savez(
            npz_path,
            times=times_global,
            **{f"agent_{k}": p for k, p in enumerate(agent_hist)},
        )
        print(f"[viz] saved trajectory data -> {npz_path}  "
              f"(T={len(times_global)} frames, {n_agents} agents)")

        try:
            mp4_path = os.path.join(log_dir, "global_trajectory.mp4")
            render_global_animation(
                sdf, iter_records, n_agents,
                radii=[float(r) for r in agent_json["radii"]],
                anchors=ANCHORS, save_path=mp4_path,
                fps=sample_fps, show=False,
            )
        except Exception as ex:
            print(f"[viz] mp4 render failed ({ex!r}); trying gif fallback")
            try:
                gif_path = os.path.join(log_dir, "global_trajectory.gif")
                render_global_animation(
                    sdf, iter_records, n_agents,
                    radii=[float(r) for r in agent_json["radii"]],
                    anchors=ANCHORS, save_path=gif_path,
                    fps=sample_fps, show=False,
                )
            except Exception as ex2:
                print(f"[viz] gif render also failed: {ex2!r}")
    else:
        print("[viz] no iter records captured; skipping render")

    print(f"\n[run] done. iterations={it}, elapsed={elapsed:.2f}s, log={log_dir}")

    # plt.close("all")
    # sys.stdout.flush()
    # sys.stderr.flush()
    # os._exit(0)
