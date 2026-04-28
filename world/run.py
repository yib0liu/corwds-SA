import copy
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch


parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAJOPT_DIR = os.path.join(parent_dir, "trajopt")
# `insert(0, …)` so our local modules (`bezier`, `utils`, ...) win over
# any same-named third-party package in site-packages (e.g. PyPI's `bezier`).
if TRAJOPT_DIR in sys.path:
    sys.path.remove(TRAJOPT_DIR)
sys.path.insert(0, TRAJOPT_DIR)

import utils
from sdf_utils import build_vertex_sdf
import opt_multi
import trajectory  # noqa: F401  (kept for parity with the original skeleton)
from config import TrajOptConfig

DEVICE = "cpu"

# Global anchor catalog. The LLM only picks names from this list when it
# proposes new starts/ends or position-anchor targets; coords stay sane.
ANCHORS = [
    {"name": "lobby",     "p": [3.0, 13.0]},
    {"name": "exit",      "p": [3.0, 15.0]},
    {"name": "exhibit_a", "p": [19.0, 8.0]},
    {"name": "exhibit_b", "p": [21.0, 21.0]},
    {"name": "exhibit_c", "p": [11.0, 21.0]},
    {"name": "cafeteria", "p": [18.0, 10.0]},
    {"name": "garden",    "p": [15.0, 22.0]},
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
    sim_time = 60.0
    export_fps = 60                # traj for mm
    EXPORT = False
    ANIM_SAVE_MP4 = './files/multi_agent_pos.mp4'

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

    while elapsed < sim_time:
        print(f"\n===== iter {it}  elapsed={elapsed:.2f}s =====")

        x_opt, multi = opt_multi.optimize_multi(
            gridnp, sdf, agent_json, social_json, position_json,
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
            # No new meeting in this horizon: snapshot the final state and stop.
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

        agent_json, social_json, position_json = update_payloads(
            agent_json, social_json, position_json,
            snap, i, j, plan, ANCHORS,
        )
        last_pair = (i, j)
        it += 1

    print(f"\n[run] done. iterations={it}, elapsed={elapsed:.2f}s, log={log_dir}")
