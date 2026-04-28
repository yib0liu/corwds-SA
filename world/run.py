import copy
import json
import os
import re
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


_DIALOG_PREFIX_RE = re.compile(r"^\s*[Aa]gent\s+(\d+)\s*[:：]\s*(.*)$")


def split_dialog_by_speaker(dialog, pair):
    """
    dialog : str | None    # multi-line; lines like "agent 0: hi"
    pair   : (i, j) | None
    Returns dict {agent_idx: str}   # joined lines per speaker (default i)
    """
    if not dialog or pair is None:
        return {}
    i, j = int(pair[0]), int(pair[1])
    bag: dict[int, list[str]] = {i: [], j: []}
    for raw in str(dialog).splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _DIALOG_PREFIX_RE.match(line)
        if m:
            who = int(m.group(1))
            text = m.group(2).strip()
            target = who if who in bag else i
            bag[target].append(text or line)
        else:
            bag[i].append(line)
    return {a: "\n".join(lines) for a, lines in bag.items() if lines}


def render_global_animation(sdf, iter_records, n_agents, radii,
                            anchors=None, save_path=None,
                            world_size=30.0, dense_res=100, fps=10, show=False):
    """
    iter_records : list of dicts, each:
        't0_global' : float            # global sim time when iter started
        't_window'  : float            # iter's live duration
        't_full'    : (T_full,)        # local times of FULL plan
        'pos_full'  : list[N] of (T_full, 2)   # plan incl. future
        't_lived'   : (T_lived,)
        'pos_lived' : list[N] of (T_lived, 2)  # actually executed segment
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

            speaker_text = split_dialog_by_speaker(
                rec.get("incoming_dialog"), rec.get("incoming_pair"),
            )
            for k in range(N):
                txt = speaker_text.get(k)
                if txt:
                    dialog_texts[k].set_text(txt)
                    dialog_texts[k].set_visible(True)
                else:
                    dialog_texts[k].set_text("")
                    dialog_texts[k].set_visible(False)

        for k in range(N):
            history_lines[k].set_data(disk_pos[:frame + 1, k, 0],
                                      disk_pos[:frame + 1, k, 1])
            cx, cy = float(disk_pos[frame, k, 0]), float(disk_pos[frame, k, 1])
            disks[k].center = (cx, cy)
            dialog_texts[k].set_position((cx, cy + dialog_offset[k]))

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
    """
    Returns {"end_i": str, "end_j": str,
             "position": [{"agent": int, "name": str, "t_range": [t0, t1]}, ...],
             "social":   [{"agents": [int, int], "t_range": [t0, t1]}, ...]}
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
    """
    snapshot_xy : (N, 2)   # positions at t_meet
    Returns     : (new_agent_payload, new_social_payload, new_position_payload)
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

    dialog_cooldown = 1.0
    last_pair = None
    elapsed = 0.0
    it = 0
    last_dialog = ""

    sample_fps = max(10, int(cfg.per_sec_samples))
    iter_records: list = []   # one per iter: {t0_global, t_window, t_full, pos_full, t_lived, pos_lived}
    global_offset = 0.0

    # next-iter P0 / P1 clamps for C0+C1 stitching; None on iter 0
    p0_exacts_next = None
    p_seconds_next = None
    p1_scale = 0.5  # meters

    # Dialog spoken at the meet THAT TRIGGERED THIS iter (None on iter 0).
    pending_dialog = None   # str | None
    pending_pair = None     # (i, j) | None

    while elapsed < sim_time:
        print(f"\n===== iter {it}  elapsed={elapsed:.2f}s =====")

        x_opt, multi = opt_multi.optimize_multi(
            gridnp, sdf, agent_json, social_json, position_json,
            p_seconds=p_seconds_next, p0_exacts=p0_exacts_next,
            cfg=cfg, DEVICE=DEVICE,
        )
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
        t_min = dialog_cooldown if last_pair is not None else 0.0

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
                "incoming_dialog": pending_dialog,
                "incoming_pair": pending_pair,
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
            "incoming_dialog": pending_dialog,
            "incoming_pair": pending_pair,
        })
        global_offset += float(t_meet)

        chat, dialog = llm_dialog_decision(world, i, j, t_meet)
        if chat:
            world.dialog_history[i].append(dialog)
            world.dialog_history[j].append(dialog)
            last_dialog = dialog
            pending_dialog = dialog
            pending_pair = (int(i), int(j))
            print(f"[dialog]\n{dialog}")
        else:
            last_dialog = "(no chat)"
            pending_dialog = None
            pending_pair = None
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

        # Use the EXACT b(t_meet) (not the eval-fps `snap`) so the next iter
        # starts at the same point in float, then build P1 along the tangent.
        pos_exact, v_world = compute_pos_vel_at_t(multi, x_opt, t_meet)
        p0_exacts_next, p_seconds_next = make_p0_p_seconds(
            pos_exact, v_world, scale=p1_scale,
        )

        agent_json, social_json, position_json = update_payloads(
            agent_json, social_json, position_json,
            pos_exact, i, j, plan, ANCHORS,
        )
        last_pair = (i, j)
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
