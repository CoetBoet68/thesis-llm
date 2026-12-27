"""Render list requests from the public API projections without an inference step."""
from __future__ import annotations

import re
from datetime import date, datetime
from urllib.parse import urlsplit

JIRA = "/jira/issues:search"
GITHUB = "/github/pulls:list"
CALENDAR = "/gcal/events:list"
LISTS = {JIRA: ("issues", "Jira issue"), GITHUB: (None, "pull request"), CALENDAR: ("events", "calendar event")}
SOURCE_ID = "records-v1"

# At these endpoints the provider has already selected a page of records.
# Keep the page intact unless the question asks for a different operation.
_ANALYSIS = re.compile(
    r"\b(?:why|explain|compare|risks?|causes?|reasons?|differences?|"
    r"prioriti[sz]\w*|analyse|analyze|recommend\w*|overlap\w*|conflicts?|"
    r"earliest|latest time|longest|shortest|most urgent|what changed|what should)\b"
)
_SUMMARY = re.compile(r"\b(?:summari[sz]\w*|summary of|(?:a|brief|short|concise) summary|overview)\b")
_TRANSFORM = re.compile(
    r"\b(?:how many|count|total number|filter|exclude|rank|sort|group by|order by|"
    r"assigned to|authored by|created by|only (?:the )?(?:open|closed|blocked|cancelled)|"
    r"(?:top|first|last|next) (?:one|two|three|four|five|\d+) (?:issues|tasks|tickets|prs|pull requests|events|meetings)|"
    r"(?:don't|do not|never) (?:list|show))\b"
)
_SINGLE = re.compile(
    r"\b(?:who|whose|(?:when|where) (?:is|are|was|were|did|do|does|will)|"
    r"(?:this|that|next|last|first|one|single) (?:event|meeting|task|ticket|issue|pr|pull request)|"
    r"(?:what|which) (?:is|was) (?:the )?(?:status|state|author|date|time))\b"
)
_FIELD = re.compile(
    r"\b(keys?|titles?|names?|summar(?:y|ies)|statuses|status|states?|authors?|"
    r"links?|urls?|dates?|times?|places?|locations?)\b"
)
_ONE_PER = re.compile(
    r"\bone (?:jira |github |calendar )?(?:event|meeting|task|ticket|issue|pr|pull request|result|entry|record|item) "
    r"(?:per|on each|in each|to a|for each) (?:line|row|bullet|item|entry|record)\b"
)


def asks_for_list(prompt: str) -> bool:
    text = " ".join(prompt.casefold().replace("’", "'").split())
    if not text or _TRANSFORM.search(text):
        return False
    # A follow-up field constraint must not turn a single prose answer
    # into a page. Distinguish it from a sentence requested for each row.
    if re.search(r"\b(?:one|a single|a short|a brief|1) (?:short |brief )?(?:sentence|paragraph)\b"
                 r"(?! (?:for each|per|each|for every)\b)", text):
        return False
    # A byline is a requested field when listing a row for each result.
    if re.search(r"\b(?:line|row|bullet) (?:per|for each|for every)\b", text) and not _ANALYSIS.search(text):
        return True
    # The final instruction may specify a table of fields after describing
    # the user's motivation, e.g. a comparison they will perform themselves.
    for sentence in reversed(re.split(r"[.?!;]+\s*", text)):
        # "One ticket per row" specifies formatting, not a single result.
        subject = _ONE_PER.sub("each record", sentence)
        if _ANALYSIS.search(sentence) or _SINGLE.search(subject):
            return False
        if subject != sentence or len(set(_FIELD.findall(sentence))) >= 2:
            return True
        if _SUMMARY.search(sentence):
            return False
    if re.search(r"\b[a-z][a-z0-9_]*-\d+\b|#\d+", text) and not re.search(r"\b(?:list|all|each|every)\b", text):
        return False
    return True


def _literal(value: object, fallback: str = "") -> str:
    if not isinstance(value, str) or not value.strip():
        return fallback
    # Provider text may contain Markdown links, role delimiters or extra lines.
    text = " ".join(value.split())
    return re.sub(r"([\\`*\[\]<>|])", r"\\\1", text)


def _link(title: str, url: object) -> str:
    if not isinstance(url, str) or re.search(r"[\s\x00-\x1f\\\[\]()<>\"']", url):
        return title
    try:
        parts = urlsplit(url)
        if parts.scheme == "https" and parts.hostname and parts.username is None and parts.password is None:
            return f"[{title}]({url})"
    except ValueError:
        pass
    return title


def _event_start(value: object) -> str:
    if not isinstance(value, dict):
        return "start unavailable"
    try:
        if value.get("date"):
            return f"{date.fromisoformat(value['date']).isoformat()} (all day)"
        stamp = value.get("dateTime")
        if isinstance(stamp, str) and "T" in stamp:
            parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            timespec = "seconds" if parsed.second or parsed.microsecond else "minutes"
            text = parsed.isoformat(sep=" ", timespec=timespec)
            if text.endswith("+00:00"):
                return text[:-6] + " UTC"
            if parsed.tzinfo is None and value.get("timeZone"):
                return (text + " " + _literal(value["timeZone"])).strip()
            return text
    except (ValueError, TypeError):
        pass
    return "start unavailable"


def _label(value: object) -> str:
    """Keep arbitrary label contents inside a single Markdown code span."""
    if not isinstance(value, str) or not value.strip():
        return ""
    text = " ".join(value.split())
    fence = "`" * (1 + max((len(run) for run in re.findall(r"`+", text)), default=0))
    return f"{fence} {text} {fence}"


def _bullet(endpoint: str, row: dict, include_end: bool, include_labels: bool) -> str:
    status = _literal(row.get("state") if endpoint == GITHUB else row.get("status"), "status unavailable")
    title = _literal(row.get("title") if endpoint == GITHUB else row.get("summary"), "Untitled")
    if endpoint == JIRA:
        fields = [_literal(row.get("key"), "key unavailable"), title, status]
    elif endpoint == GITHUB:
        fields = [
            _link(title, row.get("html_url")), status,
            _literal(row.get("user"), "author unavailable"), _literal(row.get("repo")),
        ]
        if include_labels and isinstance(row.get("labels"), list):
            fields.append(", ".join(filter(None, (_label(label) for label in row["labels"]))))
    else:
        fields = [_link(title, row.get("htmlLink")), status, _event_start(row.get("start"))]
        if include_end and isinstance(row.get("end"), dict):
            finish = _event_start(row["end"])
            if finish != "start unavailable":
                fields.append("until " + finish.replace("(all day)", "(exclusive)"))
        fields.append(_literal(row.get("location")))
    return "- " + " · ".join(field for field in fields if field)


def grounded_answer(prompt: str, api: dict) -> str | None:
    """Return a complete record-backed answer, or None to request Qwen."""
    endpoint = api.get("endpoint")
    if endpoint not in LISTS:
        return None
    key, name = LISTS[endpoint]
    data = api.get("response")
    if api.get("status_code") != 200:
        return f"The request for {name}s failed. I could not verify the results."
    rows = data if key is None else (data.get(key) if isinstance(data, dict) else None)
    if not isinstance(rows, list) or not all(isinstance(item, dict) and item for item in rows):
        return f"I could not read the returned {name}s."
    if not rows:
        return f"No {name}s were returned for this query."
    if not asks_for_list(prompt):
        return None
    # Count this page, not an optional upstream total which may cover more pages.
    heading = f"Returned {len(rows)} {name}{'s' if len(rows) != 1 else ''}."
    include_end = bool(re.search(r"\b(?:end|ends|ending|finish|until|time range|all fields)\b", prompt, re.I))
    include_labels = bool(re.search(r"\blabels?\b", prompt, re.I)) and not re.search(
        r"\b(?:no|omit|skip|without|exclude|leave out|do not include|don't include) (?:the )?labels?\b",
        prompt, re.I,
    )
    return "\n".join([heading, *(_bullet(endpoint, row, include_end, include_labels) for row in rows)])
