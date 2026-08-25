"""LLM glue for sim loop, backed by local Qwen model.

- Uses fixed local model path (hard-coded)
- No OpenAI API/network dependency
- Keeps the same JSON schema contract for grouping/dialog parsing
"""

from __future__ import annotations

import json
from typing import List, Optional

import torch

SYSTEM_PROMPT_GROUPING = """
Task: Partition agents into cohesive groups for potential dialogue. Each group can contain one or more agents.

Constraints:
1. Participation: Not every agent needs to be in a group.
2. Disjoint Groups: Each agent can belong to at most one group.
3. Maximum group size is 4.

Output Specification:
- Return ONLY the nested list of IDs.
- Provide the result in a single line of raw JSON. No conversational filler, no Markdown, just the data.
- Format: [[id1, id2, ...], [id3, id4, ...]]
"""

SYSTEM_PROMPT_DIALOG = """
Task: Act as a social behavior engine for crowd simulation.
Generate a natural dialogue among agents and update their social/spatial states.

Constraints:
0. According to the personality, Decide if generating a dialog for the given group or not, if not, return empty list for each field.
1. Dialogue: Dynamic participation; agents can join or leave naturally. For one agent group, generate a one round monologue instead of a dialog.
2. Dialogue content: Continue from dialogue history, but do not repeat the same sentence, hallucinate about the next content.
3. Attract: If agents agree to move together, group their IDs in a sub-list. Use only IDs from the input.
4. Goal: Assign a logical "anchor" (destination) for each active agent based on the dialogue. Select from the world anchors list.
5. Content: Topic and decision can be diverse. One sentence for one round, each sentence within 8 words, total 2-3 rounds.
6. Provide the result in a single line of raw JSON. No conversational filler, no Markdown, just the data.

Output JSON Structure:
{
  "dialog": [[id, "text"], ...],
  "attract": [[id1, id2, ...], [id3, id4], ...],
  "goal": [[id, "anchor_name"], ...]
}
"""

_EMPTY_DIALOG = {"dialog": [], "attract": [], "goal": []}
_DEFAULT_MODEL = "/jizhi/jizhi2/worker/trainer/hfmodels/Qwen2.5-VL-72B-Instruct"

_VL_MODEL = None
_VL_PROCESSOR = None
_VL_MODEL_PATH: Optional[str] = None


def _get_vl_chat(model_path: str):
    global _VL_MODEL, _VL_PROCESSOR, _VL_MODEL_PATH
    if _VL_MODEL is not None and _VL_PROCESSOR is not None and _VL_MODEL_PATH == model_path:
        return _VL_MODEL, _VL_PROCESSOR

    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    _VL_PROCESSOR = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    _VL_MODEL = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    _VL_MODEL_PATH = model_path
    print(f"[llm] loaded local qwen-vl model from: {model_path}")
    return _VL_MODEL, _VL_PROCESSOR


def _llm_call(*, system_prompt: Optional[str], user_input: str) -> Optional[str]:
    """Local Qwen-VL chat call (text-only is supported); returns text or None on error."""
    model_path = _DEFAULT_MODEL
    try:
        model, processor = _get_vl_chat(model_path)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": (system_prompt or "").strip()}]},
            {"role": "user", "content": [{"type": "text", "text": user_input.strip()}]},
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], return_tensors="pt")

        try:
            device = next(model.parameters()).device
            inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        except Exception:
            pass

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=400,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )

        in_len = int(inputs["input_ids"].shape[-1])
        gen_ids = output_ids[0][in_len:]
        text = processor.decode(gen_ids, skip_special_tokens=True)
        return text.strip() if text else None
    except Exception as ex:
        print(f"[llm error] local qwen-vl failed: {ex!r}")
        return None


def _strip_fences(text: str) -> str:
    return text.replace("```json", "").replace("```", "").strip()


def llm_dialog(world: str, group: List[int], debug: bool = False) -> dict:
    """Dialog for one group. Returns {"dialog": [[id, text]...], "attract": [...], "goal": [...]}."""
    user_input = f"""
    Candidate Agents:
    {group!s}

    World Context:
    {world}
    """
    out = _llm_call(system_prompt=SYSTEM_PROMPT_DIALOG.strip(), user_input=user_input)
    if debug:
        print(f"[debug][llm] DIALOG LLM INPUT:\n {user_input}")
        print(f"[debug][llm] DIALOG LLM OUTPUT:\n {out}")
    if out is None:
        print("[llm] dialog llm not called (local model load/infer error); empty result")
        return dict(_EMPTY_DIALOG)
    try:
        parsed = json.loads(_strip_fences(out))
    except json.JSONDecodeError as ex:
        print(f"[llm] dialog output not valid JSON ({ex}); empty result")
        return dict(_EMPTY_DIALOG)
    return {
        "dialog": parsed.get("dialog", []) or [],
        # tolerate the historical "attarct" typo some models copy from context
        "attract": parsed.get("attract", parsed.get("attarct", [])) or [],
        "goal": parsed.get("goal", []) or [],
    }


def llm_grouping(world: str, cluster: List[int], debug: bool = False) -> list[list[int]]:
    """Partition one proximity cluster into dialog groups. Returns [[ids], ...]."""
    user_input = f"""
    Candidate Agents:
    {cluster!s}

    World Context:
    {world}
    """
    out = _llm_call(system_prompt=SYSTEM_PROMPT_GROUPING.strip(), user_input=user_input)
    if debug:
        print(f"[debug][llm] GROUPING LLM INPUT:\n {user_input}")
        print(f"[debug][llm] GROUPING LLM OUTPUT:\n {out}")
    if out is None:
        print("[llm] grouping llm not called (local model load/infer error); no groups")
        return []
    try:
        groups = json.loads(_strip_fences(out))
    except json.JSONDecodeError as ex:
        print(f"[llm] grouping output not valid JSON ({ex}); no groups")
        return []
    return [[int(a) for a in g] for g in groups if g]
