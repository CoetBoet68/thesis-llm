"""One-record dialogue with validation before either HTTP response starts."""
from __future__ import annotations

import re
from typing import Any

from app.services.dialogue import sentences
from app.services.grounding import CALENDAR, GITHUB, JIRA, LISTS, _event_start, _link, _literal

SOURCE = "qwen-dialogue-v1"
CANONICAL = "qwen-dialogue-canonical-v1"
FALLBACK = "records-fallback-v1"
_COLLECTION = re.compile(
    r"\b(list|all(?![ -]day)|each|every|per (?:item|record)|rows?|bullets?|table|"
    r"how many|count|compare|sort|filter|rank|exclude|issues|tasks|tickets|prs|"
    r"pull requests|meetings|events|results|entries|keys|titles|authors|statuses|locations)\b"
)
_UNSUPPORTED = re.compile(
    r"\b(why|reasons?|risks?|should we|what should|next steps?|analysis|analys[ei]|"
    r"recommend\w*|what changed|diff|comments?|reviewers?|assignee|attendees|duration|"
    r"deadlines?|priority|reschedule|cancel|approve|delete|close|assign|end time)\b"
)
_SUMMARY = re.compile(
    r"\b(summari[sz]\w*|summary|condense|recap|sentence|paragraph|overview|rundown|"
    r"update|brief|briefly|describe|explain|outline|gist|status|state|sum up|"
    r"refresh my memory|tell me about|what's going on|what is going on|what's the story|"
    r"how (?:is|far)|what (?:is|was)|what's|where does|stage|still open|blocked|resolved|"
    r"fill me in|bring me up to speed|read (?:it|this|that)|remind me|catch me up|how's|"
    r"finished|progress|stand|doing|ready|recall|snapshot|sum (?:it|this|that) up)\b"
)
_AUTHOR = re.compile(r"\b(who|whose|author|opened|submitted|open|closed)\b")
_START = re.compile(r"\b(when|where|day|date|time|start|place|venue|location|scheduled|room)\b")
_TICKET = re.compile(r"\b[a-z][a-z0-9_]*-\d+\b", re.I)


def candidate(prompt: str, api: dict) -> dict[str, Any] | None:
    """Return one projected record for supported questions and successful reads."""
    endpoint = api.get("endpoint")
    if api.get("status_code") != 200 or endpoint not in LISTS:
        return None
    data = api.get("response")
    key, _ = LISTS[endpoint]
    rows = data if key is None else (data.get(key) if isinstance(data, dict) else None)
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        return None
    text = " ".join(prompt.casefold().replace("’", "'").split())
    if not text or _COLLECTION.search(text) or _UNSUPPORTED.search(text):
        return None
    if not (_SUMMARY.search(text) or (endpoint == GITHUB and _AUTHOR.search(text))
            or (endpoint == CALENDAR and _START.search(text))):
        return None
    item = rows[0]
    title = _literal(item.get("title" if endpoint == GITHUB else "summary"))
    status = _literal(item.get("state" if endpoint == GITHUB else "status"))
    link = ""
    if endpoint == JIRA:
        record = dict(kind="jira", key=_literal(item.get("key")), title=title, status=status)
    elif endpoint == GITHUB:
        record = dict(kind="github", title=title, author=_literal(item.get("user")), status=status)
        link = _link("Pull request", item.get("html_url"))
    else:
        start = _event_start(item.get("start"))
        record = dict(kind="calendar", title=title, status=status, start=start)
        if place := _literal(item.get("location")):
            record["place"] = place
        link = _link("Event", item.get("htmlLink"))
    return dict(prompt=prompt, record=record, link=link)


def blocked(row: dict) -> str | None:
    """Prevent inference for missing fields, conflicting IDs or oversized inputs."""
    record, prompt = row["record"], row["prompt"]
    if not all(record.values()) or record.get("start") == "start unavailable":
        return "The returned record is missing details needed to verify this answer."
    if record["kind"] == "jira":
        keys = {key.upper() for key in _TICKET.findall(prompt)}
        if not _TICKET.fullmatch(record["key"]) or (keys and keys != {record["key"].upper()}):
            return "The returned issue does not match the requested key. Please check the issue key."
    if record["kind"] == "github":
        ids = set(re.findall(r"#(\d+)\b", prompt))
        if ids and (len(ids) != 1 or not re.search(r"/pull/" + next(iter(ids)) + r"(?:[?#/]|\))", row["link"])):
            return "I could not match the requested pull request number to this record."
    if len(prompt.encode()) + sum(len(v.encode()) for v in record.values()) > 750:
        return include_link(row, sentences(record)[0])
    return None


def include_link(row: dict, answer: str) -> str:
    # Construct Markdown after checking every generated character. Never accept
    # a model-authored URL, even if it is only one character off.
    if row["link"].startswith("["):
        return answer + " " + row["link"]
    return answer


def surface_forms(record: dict) -> tuple[str, ...]:
    """Include audited alternatives without accepting a change to any value."""
    original = sentences(record)
    title = f"“{record['title']}”"
    status = record["status"]
    if record["kind"] == "github":
        return (*original, f"The status of {title} by {record['author']} is {status}.")
    if record["kind"] == "calendar" and record.get("place"):
        start, place = record["start"], record["place"]
        return (
            *original,
            f"The calendar shows {start} for {title} ({status}) at {place}.",
            f"The calendar shows {start} for {title} ({status}, {place}).",
        )
    return original


def verify(row: dict, answer: str, sha: str) -> tuple[str, str]:
    record = row["record"]
    allowed = surface_forms(record)
    if answer in allowed:
        return include_link(row, answer), f"{SOURCE}:{sha}"
    # Some GitHub answers prefix the supplied login with @ or capitalise
    # its initial. Check the entire sentence against those two variants.
    # Restore the original spelling, even if the same word occurs in the title.
    if record["kind"] == "github" and re.fullmatch(r"[a-zA-Z0-9-]+", record["author"]):
        author = record["author"]
        for variant in ("@" + author, author[0].upper() + author[1:]):
            alternatives = surface_forms({**record, "author": variant})
            if answer in alternatives:
                original = allowed[alternatives.index(answer)]
                return include_link(row, original), f"{CANONICAL}:{sha}"
    return include_link(row, allowed[0]), FALLBACK
