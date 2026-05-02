from typing import List
import os
import sys
import json
from openai import OpenAI

# ------------------------------ LLM glue ---------------------------------

def _llm_call(prompt, system=None):
    """Optional OpenAI call; returns the text or None on failure / no key."""
    sample_out = """
    {
        "involved": [1,3],
        "dialog": [
            [1, "Hi, where are you heading to?"],
            [3, "Ice cream stand, wanna join?"],
            [1, "Sure!"]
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
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        return sample_out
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
        return sample_out

def llm_dialog(cfg,world,group: List[int]):
    with open(cfg.prompt_path, "r") as f:
        prompt = f.read()
    prompt.replace("<agent>",str(group))
    prompt.replace("<world>",world.to_json())
    out = _llm_call(prompt)
    return json.loads(out)
