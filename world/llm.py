from typing import List, Optional
import os
import sys
import json
from openai import OpenAI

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
0. According to the personality, Decide if generating a dialog for the given group or not, if not, return enpty list for each field.	
1. Dialogue: Dynamic participation; agents can join or leave naturally. For one agent group, generate a one round monologue instead of a dialog.
2. Dialogue content: Continue from dialogue history, but do not repeat the same sentence, hallucinate about the next content.
3. Attract: If agents agree to move together, group their IDs in a sub-list. Use only IDs from the input. 
4. Goal: Assign a logical "anchor" (destination) for each active agent based on the dialogue. Select from the world anchors list.
5. Content: Topic and decision can be diverse. One sentence for one round, each sentence within 10 words, total 2-4 rounds.
6. Provide the result in a single line of raw JSON. No conversational filler, no Markdown, just the data.

Output JSON Structure:
{
  "dialog": [[id, "text"], ...],
  "attract": [[id1, id2, ...], [id3, id4], ...],
  "goal": [[id, "anchor_name"], ...]
}
"""

# ------------------------------ LLM glue ---------------------------------

def _llm_call(*, system_prompt: Optional[str], user_input: str) -> Optional[str]:
	"""Optional OpenAI call; system vs user content are separate. Returns text or None."""
	key = os.environ.get("OPENAI_API_KEY", "").strip()
	if not key:
		return None
	try:
		client = OpenAI(api_key=key)
		msgs: list[dict[str, str]] = []
		if system_prompt and system_prompt.strip():
			msgs.append({"role": "system", "content": system_prompt.strip()})
		msgs.append({"role": "user", "content": user_input})
		resp = client.chat.completions.create(
			model="gpt-4o",
			messages=msgs,
			temperature=0.7,
			max_tokens=400,
		)
		return (resp.choices[0].message.content or "").strip()
	except Exception as ex:
		print(f"[llm error] {ex!r}")
		return None

def llm_dialog(world, group: List[int], debug: bool = False):
	user_input = f"""
	Candidate Agents: 
	{str(group)}

	World Context: 
	{world}
	"""

	out = _llm_call(
		system_prompt=SYSTEM_PROMPT_DIALOG.strip(),
		user_input=user_input,
	)
	if out is None:
		print(f"[debug][llm] dialog llm not called")
		a0, a1 = int(group[0]), int(group[1])
		out = out.replace("```json","").replace("```","")
		out = json.dumps({
			"dialog": [],
			"attarct": [],
			"goal": [],
		})
		# out = json.dumps({
		# 	"dialog": [
		# 		[a0, "Hi, where are you heading to?"],
		# 		[a1, "Ice cream stand, wanna join?"],
		# 		[a0, "Sure!"],
		# 	],
		# 	"attarct": [[a0, a1]],
		# 	"goal": [[a0, "icecream stand"], [a1, "icecream stand"]],
		# })
	if debug:
		print(f"[debug][llm] DIALOG LLM INPUT:\n {user_input}")
		print(f"[debug][llm] DIALOG LLM OUTPUT:\n {out}")
	return json.loads(out), out

def llm_grouping(world, cluster, debug: bool = False):
	# cluster: list of agent ids
	user_input = f"""
	Candidate Agents: 
	{str(cluster)}

	World Context: 
	{world}
	"""
	out = _llm_call(system_prompt=SYSTEM_PROMPT_GROUPING.strip(), user_input=user_input)
	out = out.replace("```json","").replace("```","")
	if debug:
		print(f"[debug][llm] GROUPING LLM INPUT:\n {user_input}")
		print(f"[debug][llm] GROUPING LLM OUTPUT:\n {out}")
	if out is None:
		print(f"[debug][llm] grouping llm not called")
		out = f"[]"
	return json.loads(out), out
