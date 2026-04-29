"""Dialog timing helpers: parse LLM lines, schedule them by word count,
emit social events for joint attraction during the conversation, and look
up the line currently being spoken at a given local time.

Used by `run.py` (state) and `render_global_animation` (rendering).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional


_DIALOG_PREFIX_RE = re.compile(r"^\s*[Aa]gent\s+(\d+)\s*[:：]\s*(.*)$")

SECS_PER_WORD = 0.3
MIN_LINE_SECS = 0.4


@dataclass
class DialogLine:
    """
    speaker : int        # agent index
    text    : str
    t_start : float      # seconds, local to dialog start
    t_end   : float
    """

    speaker: int
    text: str
    t_start: float
    t_end: float


@dataclass
class DialogScript:
    """
    participants    : list[int]              # all agents involved (>=2)
    lines           : list[DialogLine]       # in spoken order, non-overlapping
    total_duration  : float                  # seconds (lines[-1].t_end if any)
    raw             : str
    """

    participants: List[int] = field(default_factory=list)
    lines: List[DialogLine] = field(default_factory=list)
    total_duration: float = 0.0
    raw: str = ""


def _to_list(participants: Iterable[int]) -> List[int]:
    return [int(x) for x in participants]


def parse_dialog(
    raw: str,
    participants: Iterable[int],
    secs_per_word: float = SECS_PER_WORD,
    min_line_secs: float = MIN_LINE_SECS,
) -> DialogScript:
    """
    raw           : "agent 0: hi there\\nagent 1: hello"
    participants  : list of agent indices in the conversation (>=2)
    Returns DialogScript with t_start/t_end starting at 0.
    """
    plist = _to_list(participants)
    if not raw or not plist:
        return DialogScript(participants=plist, lines=[],
                            total_duration=0.0, raw="")

    fallback = plist[0]
    valid = set(plist)

    lines: List[DialogLine] = []
    cursor = 0.0
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _DIALOG_PREFIX_RE.match(line)
        if m:
            who = int(m.group(1))
            text = m.group(2).strip() or line
            speaker = who if who in valid else fallback
        else:
            speaker = fallback
            text = line
        n_words = max(1, len(text.split()))
        dur = max(float(min_line_secs), n_words * float(secs_per_word))
        lines.append(
            DialogLine(speaker=speaker, text=text,
                       t_start=cursor, t_end=cursor + dur)
        )
        cursor += dur

    return DialogScript(participants=plist, lines=lines,
                        total_duration=float(cursor), raw=raw)


def active_line_at(script: Optional[DialogScript],
                   t_local: float) -> Optional[DialogLine]:
    """
    script  : DialogScript | None
    t_local : seconds since dialog start
    Returns the DialogLine being spoken, or None if outside [0, total].
    """
    if script is None or not script.lines:
        return None
    if t_local < 0.0 or t_local >= script.total_duration:
        return None
    for ln in script.lines:
        if ln.t_start <= t_local < ln.t_end:
            return ln
    return None


def make_social_event(
    participants: Iterable[int],
    duration: float,
    t0_local: float = 0.0,
) -> dict:
    """
    participants : agents that should stay close during the conversation
    duration     : seconds
    t0_local     : dialog start within the next iter's local frame
    Returns       :
        {"agents": [..ids..], "t_range": [t0_local, t0_local + duration]}
    """
    return {
        "agents": _to_list(participants),
        "t_range": [float(t0_local), float(t0_local) + float(duration)],
    }


def add_dialog_social_event(
    social_json: Optional[dict],
    participants: Iterable[int],
    duration: float,
    t0_local: float = 0.0,
) -> dict:
    """
    Mutates `social_payload` in place: replace any previous event for the
    SAME group of agents, then append a fresh one matching `duration`.

    If `social_payload` is None, a fresh dict is created and returned;
    callers should always rebind to the return value.
    """
    if social_json is None:
        social_json = {"events": []}
    if duration <= 0.0:
        return social_json

    plist = _to_list(participants)
    key = tuple(sorted(plist))
    social_json.setdefault("events", [])
    social_json["events"] = [
        ev for ev in social_json["events"]
        if tuple(sorted(int(x) for x in ev.get("agents", []))) != key
    ]
    social_json["events"].append(
        make_social_event(plist, duration, t0_local)
    )
    return social_json
