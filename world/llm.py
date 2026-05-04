from typing import List
import os
import sys
import json
from openai import OpenAI

# ------------------------------ LLM glue ---------------------------------

def _llm_call(prompt, system=None):
    """Optional OpenAI call; returns the text or None on failure / no key."""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        return None
    try:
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

def llm_dialog(cfg, world, group: List[int], debug: bool = False):
    with open(cfg.prompt_path, "r") as f:
        prompt = f.read()
    prompt_filled = prompt.replace("<agent>", str(group)).replace(
        "<world>", world.to_json()
    )
    prompt = prompt_filled
    out = _llm_call(prompt)
    if out is None:
        out = f"""
        {
            "dialog": [
                [{group[0]}, "Hi, where are you heading to?"],
                [{group[1]}, "Ice cream stand, wanna join?"],
                [{group[0]}, "Sure!"]
            ],
            "attarct": [
                [1, 3]
            ],
            "goal": [
                [1, "icecream stand"],
                [3, "icecream stand"]
            ]
        }
        """
    if debug:
        head = (out or "")[:400].replace("\n", " ")
        print(f"[debug-export][llm] raw head: {head!r} len={len(out or '')}")
    return json.loads(out)

def llm_grouping(world, cluster, debug: bool = False):
    # cluster: list of agent ids
    prompt = \
    "according to the agents descriptions, partition the agents into groups for potiential dialog. "\
    "An agent is not necesarily in a group for a dialog.\n"\
    "The candidate agents are:\n <agent>.\n"\
    "The descriptions are:\n <world>.\n"\
    "Output format strictly follows: [[id1, id2, ...], [id3, id4, ...], ...]"
    prompt_filled = prompt.replace("<agent>", str(cluster)).replace(
        "<world>", world
    )
    prompt = prompt_filled
    out = _llm_call(prompt)
    if out is None:
        out = "[[1,3],[2,0]]"
    if debug:
        head = (out or "")[:400].replace("\n", " ")
        print(f"[debug-export][llm] raw head: {head!r} len={len(out or '')}")
    return json.loads(out)
