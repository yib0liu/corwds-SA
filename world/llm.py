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

def llm_dialog(cfg,world,group: List[int]):
    prompt = json.load(cfg.prompt_path)
    prompt.replace("<agent>",str(group))
    prompt.replace("<world>",world.to_json())
    out = _llm_call(prompt)
    return json.loads(out)
