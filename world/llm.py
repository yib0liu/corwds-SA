import os
import sys
import json
from pathlib import Path

import matplotlib.pyplot as plt

CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent
TRAJOPT_DIR = PARENT_DIR / "trajopt"

for p in [str(CURRENT_DIR), str(TRAJOPT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

plt.switch_backend("Agg") # 替代 matplotlib.use("Agg")
DEVICE = "cpu"
PLAN_DIR = os.environ.get("WORLD_PLAN_DIR")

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