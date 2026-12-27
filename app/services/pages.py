"""Counts refer to the current projected page only. Never infer a provider-wide total."""
from __future__ import annotations

import re
from collections import Counter

from app.services.grounding import CALENDAR, GITHUB, JIRA, LISTS, _label

_SUBJECT = {
    JIRA: r"(?:jira )?(?:issues?|tickets?|tasks?)",
    GITHUB: r"(?:github )?(?:prs?|pull requests?)",
    CALENDAR: r"(?:calendar )?(?:events?|meetings?|entries)",
}
_STATES = {
    JIRA: ("open", "closed", "blocked", "to do", "done", "in progress", "in review", "resolved"),
    GITHUB: ("open", "closed"),
    CALENDAR: ("confirmed", "tentative", "cancelled"),
}
_GROUP = re.compile(
    r"(?:(?:give|show) me (?:a )?)?(?:(?:group|break down|split|summari[sz]e) "
    r"(?:(?:(?:the|these|this) )?(?P<subject>.+?) )?by (?:status|state)|"
    r"(?:status|state) breakdown(?: (?:of|for) (?:(?:these|the|this) )?(?P<obj>.+))?)"
)
_FOLLOWUP = re.compile(r"(?:how many|count|number of|what(?:'s| is) the count of)\b")
_REFUSE = "I can count the returned rows or group them by status. I can't verify that filter from this page."


def _status_filter(text: str, endpoint: str, subject: str) -> str | None:
    states = "(?:" + "|".join(_STATES[endpoint]) + ")"
    suffix = (
        r"(?: (?:are (?:there|shown|listed)|did (?:you|we) (?:find|get)|were returned|are returned))?"
        r"(?: (?:are )?(?:here|on this page|in these results))?"
    )
    body = _FOLLOWUP.sub("", text, count=1).strip()
    match = re.fullmatch(
        rf"(?:(?:the|these|returned) )?(?:(?P<first>{states}) )?{subject}{suffix}", body
    )
    if match:
        return match["first"] or ""
    match = re.fullmatch(
        rf"(?:(?:(?:of )?(?:the |these |those )?{subject}|of (?:these|them|those)) )?"
        rf"(?:are|were) (?:still )?(?P<last>{states}){suffix}", body
    )
    if match:
        return match["last"]
    if body in ("", "are there", "of these", "are on this page"):
        return ""
    return None


def page_answer(prompt: str, api: dict) -> str | None:
    """Return one verified projection for a plain count or status overview."""
    endpoint = api.get("endpoint")
    if api.get("status_code") != 200 or endpoint not in LISTS:
        return None
    key, label = LISTS[endpoint]
    data = api.get("response")
    rows = data if key is None else (data.get(key) if isinstance(data, dict) else None)
    if not isinstance(rows, list) or not all(isinstance(item, dict) and item for item in rows):
        return None  # The existing list path reports malformed responses.
    text = " ".join(prompt.casefold().replace("’", "'").split()).rstrip("?.!")
    text = re.sub(r"^(?:(?:can|could|would) you (?:tell me )?|please )", "", text)
    subject = rf"(?:{_SUBJECT[endpoint]}|results?|records?|rows?|items?|page|them|these|those)"
    count = _FOLLOWUP.match(text)
    group = _GROUP.fullmatch(text)
    summary = len(rows) > 1 and re.fullmatch(
        rf"(?:summari[sz]e|recap|(?:give|show) me (?:an? )?(?:brief |short )?(?:summary|overview) of) "
        rf"(?:(?:the|these|those|this|returned|available) )?{subject}", text
    )
    criterion = ""
    if count:
        criterion = _status_filter(text, endpoint, subject)
        if criterion is None:
            return _REFUSE
    elif group:
        obj = group["subject"] or group["obj"]
        if obj and not re.fullmatch(subject, obj):
            return _REFUSE
    elif not summary:
        return None

    field = "state" if endpoint == GITHUB else "status"
    identity = {GITHUB: "html_url", JIRA: "key", CALENDAR: "id"}[endpoint]
    seen = set()
    states = Counter()
    for row in rows:
        key_id = row.get(identity)
        if endpoint == CALENDAR and not key_id:
            key_id = row.get("htmlLink")
        if isinstance(key_id, str) and key_id.strip():
            value = key_id.strip()
            if endpoint == JIRA:
                value = value.upper()
            if value in seen:
                return "The returned page repeats an identifier. I can't verify a unique count."
            seen.add(value)
        state = row.get(field)
        clean = " ".join(state.split()) if isinstance(state, str) else ""
        states[clean or None] += 1
    total = len(rows)
    heading = f"This page returned {total} {label}{'s' if total != 1 else ''}."
    if not total:
        return heading
    if criterion:
        if None in states:
            return "Some returned rows have no status. I can't verify that count."
        n = sum(value for k, value in states.items() if k.casefold() == criterion)
        return f"On this page, {n} of {total} returned {label}{'s' if total != 1 else ''} {'is' if n == 1 else 'are'} marked {_label(criterion)}."
    if count:
        return heading
    bullets = [heading]
    for name, n in states.items():
        # Preserve ordinary status spelling without passing through role delimiters.
        display = _label(name.replace("<", "‹").replace(">", "›")) if name else "Status unavailable"
        bullets.append(f"- {display} · {n}")
    return "\n".join(bullets)
