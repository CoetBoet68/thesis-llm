"""Supplement extracted minutes with explicit commitments and possible disputes."""
from __future__ import annotations

import re

from app.services.minutes import render

# A selected passage is a quotation, not an instruction to perform a write.
# Retain a possible disagreement without deciding which person is correct.
_DISPUTE = re.compile(
    r"\b(?:conflict(?:ing|s)?|disputed?|disagree(?:ment|s)?|contradict(?:s|ion|ory)?|"
    r"unresolved|unclear|inconsistent|in dispute|discrepancy|yet to resolve)\b", re.I
)
_EXPLICIT = re.compile(
    r"\b(?:will|must|agreed|assigned|assigns|accepted|committed|decided|approved|voted|"
    r"chose|signed off|responsible for|volunteered|due (?:by|on)|takes? over|"
    r"handed over|takes? place (?:at|in)|scheduled for)\b|"
    r"\b(?:action|decision|owner|deadline|due date|city|venue|location|room|start time)"
    r"(?:\s*:|\s+(?:is|was|will be|by)\b)", re.I
)
_EXCLUDE = re.compile(
    r"\b(?:may|might|maybe|suggest(?:s|ed|ion)?|propos(?:e|ed|al)|"
    r"outdated|superseded|not agreed|no (?:decision|assignment|agreement)|"
    r"no one has agreed|tentative|provisional)\b", re.I
)
WARNING = "These notes mention a possible disagreement. Check the original before acting."


def evidence(lines: list[str], selected: list[int] | None) -> list[int] | None:
    if selected is None:
        return None
    ids = set(selected)
    for position, line in enumerate(lines, 1):
        if line.endswith("?"):
            ids.discard(position)
        elif _DISPUTE.search(line):
            ids.add(position)
        elif _EXCLUDE.search(line):
            # A previously rejected proposal is relevant only when the text
            # explicitly says that the proposal was later accepted.
            if not re.search(r"\b(?:approved|accepted)\b", line, re.I):
                ids.discard(position)
        elif _EXPLICIT.search(line):
            ids.add(position)
    return sorted(ids)


def guarded_text(lines: list[str], ids: list[int] | None) -> str:
    excerpts = render(lines, ids)
    if ids and any(_DISPUTE.search(lines[k-1]) for k in ids):
        return WARNING + "\n\n" + excerpts
    return excerpts
