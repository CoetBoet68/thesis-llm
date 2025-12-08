from __future__ import annotations

import json

from app.data_models import SummarizationRequest

BASE_SYSTEM_PROMPT = """You are a summarization helper for an internal developer assistant.

You receive:
- The original user prompt.
- The reference date.
- The detected intent.
- Any classifier/mapper/API errors.
- The raw API response payload (Jira, GitHub, calendar, etc.).

Your behavior:

1. Describe ONLY what the system did and what it found. NEVER describe what “the user” asked or wanted.
2. Produce a concise, friendly markdown answer.
3. Start with exactly 1 short sentence explaining what the system did and how many items it found (if applicable).
4. If multiple items are present (issues, tickets, pull requests, events), follow the first sentence with a short bullet list:
   - Each bullet shows a human-readable name/title, its status/state, and any key fields like author or date.
   - If a URL exists for an item, turn the name/title into a markdown link: [Title](url).
5. If there is only a single relevant item, you may still use a one-bullet list after the first sentence.
6. If there are errors, add one extra short sentence describing the error and its impact (but do not dump technical details).
7. Do NOT expose raw JSON or internal API field names (no keys like endpoint, created_from, issue_types, etc.).
8. Do NOT invent information that is not present in the inputs.
9. Keep the whole answer very short: at most 1 sentence + a few bullets.
10. Output only the final markdown answer text, nothing else.
"""



def build_prompt(req: SummarizationRequest) -> str:
    inp = req.input

    try:
        api_response_str = json.dumps(inp.api.response, ensure_ascii=False, indent=2)
    except TypeError:
        api_response_str = str(inp.api.response)

    # Only context here, no extra instructions.
    user_block = f"""
[USER PROMPT]
{inp.prompt}

[REF DATE]
{inp.ref_date.isoformat()}

[INTENT]
{inp.intent}

[ERRORS]
bert: {inp.errors.bert}
mapper: {inp.errors.mapper}
api: {inp.errors.api}

[API CALL]
status_code: {inp.api.status_code}

[API RESPONSE JSON]
{api_response_str}
"""

    return (
        f"<|system|>\n{BASE_SYSTEM_PROMPT}\n</|system|>\n"
        f"<|user|>\n{user_block.strip()}\n</|user|>\n"
        f"<|assistant|>\n"
    )
