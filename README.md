# thesis-llm

[Reproduce the thesis results](evaluation/README.md)

The assistant sends a `SummarizationRequest` to `POST /infer` for JSON or `POST /infer/stream` for streamed plain text. Both routes require the existing `X-API-Key` header and use the same answer logic.

## List results

On successful reads from `/jira/issues:search`, `/github/pulls:list` and `/gcal/events:list`, [grounding.py](app/services/grounding.py) handles explicit list requests, including summaries that ask for specific fields per item. It reports the size of the returned page and renders each row from the public projection. The JSON route reports `records-v1` in `model_id` for this path. The stream delivers the complete text as one chunk.

The renderer keeps supplied links when they are well-formed HTTPS URLs, preserves local starts and UTC offsets, treats date-only events as all day and never constructs a Jira URL. Empty results, malformed pages and reported errors receive distinct messages. This path does not query any provider, infer missing fields, filter records or confirm that upstream routing was correct.

## Page counts and status summaries

[Page handling](app/services/pages.py) recognises questions such as “How many of these are open?” and “Group the results by status.” It also groups plain requests to summarise a page of several records. Both routes identify these responses as `page-v1`. The count describes returned rows, even if an upstream total covers more pages. The service has no conversation cache. The caller must provide the relevant page with each request.

An unrecognised count filter, repeated identifier or missing status for a filtered count requires clarification. This path does not estimate account-wide totals, infer an assignee or follow pagination. Ordinary lists retain their row formatting and source identifier.

## Extractive meeting summaries

The optional `LLM_NOTES_ADAPTER` selects short passages from the supplied private notes. It applies only to `local_notes`. The bridge supplies the current note text under `api.response.notes`. The server splits it into statements in order and processes at most eight windows of twelve statements. No pasted note text is written to the model cache.

The decoder proposes line numbers. [Selection checks](app/services/minutes.py) reject repeated, unsorted or unavailable numbers. [Additional rules](app/services/notes_guard.py) retain explicit commitments, venues and signs of disagreement. The app returns quoted source passages only after every window has passed validation. A disagreement message asks the reader to check ownership. A selection can still miss a qualifier, include background, or overlook contradictory statements in another window. Keep the original notes available for verification.

Both routes identify completed selections as `qwen-notes-v1:<sha256>`. For incomplete or oversized input, `notes-unavailable-v1` asks the caller to check or shorten the notes. These requests never call external providers. The app continues to use the ordinary model on notes when this setting is absent.

Stage a reviewed, distinct GGUF at `$MODEL_CACHE_DIR/adapters/<sha256>.gguf` before setting this variable to its lowercase SHA-256 digest. The server verifies both files and loads a separate decoder for notes. Confirm the notes digest in the startup log and compare the two HTTP modes with a fictional assignment, a question and a conflict. Remove this variable and restart to disable only the notes adapter.

## Single-record dialogue

The optional KAN-41 adapter answers brief questions about a single Jira issue, GitHub pull request or Calendar event. For example, “Who opened this PR?” can lead with the author. A general summary can lead with the title. [Routing and verification](app/services/conversation.py) use the supplied read result. The adapter does not look up a record, resolve pronouns across turns or perform writes.

The service sends the question and a small set of fields to a separate Qwen decoder. It generates one sentence greedily. The service checks the complete answer against [two training formats](app/services/dialogue.py) and [equivalent wording](app/services/conversation.py) for GitHub status and calendar venues. All forms require the exact fields in their proper positions. It then attaches the supplied GitHub or Calendar link when safe. An unverified answer is discarded before streaming. Conflicting issue identifiers and incomplete records produce a clarification or a limitation. An oversized input or failed sentence check uses a record-backed response.

Both routes identify the actual path. Read `model_id` on the JSON route and `X-Answer-Source` on the stream.

| Source | Meaning |
| --- | --- |
| `qwen-dialogue-v1:<digest>` | The generated sentence matched verbatim. |
| `qwen-dialogue-canonical-v1:<digest>` | The only difference was an added @ or a capitalised first letter on the GitHub login. The service restored the exact supplied login. |
| `records-fallback-v1` | A deterministic replacement or clarification was returned. |
| `records-v1` | The existing list or error path handled the request. |
| Base model identifier | A general answer was generated. |

The adapter and list paths deliver their response in one chunk. Always count verbatim answers, corrected logins and replacements separately.

### Activation and rollback

1. Use the pinned Qwen2.5-1.5B-Instruct Q4_0 base. Place the approved GGUF adapter on the private model volume at `$MODEL_CACHE_DIR/adapters/<digest>.gguf`, using its full lowercase SHA-256 digest.
2. Set `LLM_DIALOGUE_ADAPTER` to that digest and restart the service. An absent configuration leaves the base and list paths enabled. With an explicit digest, an absent file or an unexpected adapter or base hash fails startup.
3. Check both authenticated routes on a one-record summary, an explicit list, a missing-field case and an unrelated question. Verify the source identifiers. Generated answers and replacement answers count separately in evaluation.
4. To roll back, remove the variable and restart. Keep the last known working image digest available. The image contains no adapter weights.

## Open-ended questions

General summaries, meeting notes, record details and other requests still use the configured Qwen model. [prompt.py](app/services/prompt.py) builds ChatML with the question and records in a JSON value, escaping pasted role delimiters. Generation honours the configured temperature and token cap. Both routes use the same llama.cpp stream settings and suppress control markers. The model warms up on a summary request.

The distinction between listing and interpreting records is an English-language heuristic. Ambiguous prompts can take the wrong path. Generated answers can still contain mistakes or reach the token cap. No adapter or credentials are part of the image.

Prompt processing and token generation each use at most four llama.cpp threads and no more than the reported CPU count. When the count is unknown the service uses one thread. The cap limits contention with concurrent mapper inference on a shared node. Measure its latency on the target host under load.

## Offline checks

With the service dependencies and `httpx` installed, run the following from the repository root. Tests use synthetic requests, an in-process ASGI client and a stub generator. They require no model download, provider credentials or server connection.

```sh
python -B -m unittest discover -s tests -v
docker build -t thesis-llm:check .
docker run --rm --network none thesis-llm:check python -B -c 'from app.main import app; import llama_cpp; print(llama_cpp.__version__)'
```

The last command checks imports only. Verify generation, streamed delivery and startup with the target GGUF on the deployment hardware before release.

For production amd64 images, llama.cpp is built with native CPU detection disabled and AVX2, FMA, F16C and BMI2 enabled. The Docker build checks the reported instruction set before publication. Verify a non-list request on the actual deployment computer after every rebuild. An import or list-only test does not exercise Qwen generation.
