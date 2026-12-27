# thesis-llm

The assistant sends a `SummarizationRequest` to `POST /infer` for JSON or `POST /infer/stream` for streamed plain text. Both routes require the existing `X-API-Key` header and use the same answer logic.

## List results

On successful reads from `/jira/issues:search`, `/github/pulls:list` and `/gcal/events:list`, [grounding.py](app/services/grounding.py) handles explicit list requests, including summaries that ask for specific fields per item. It reports the size of the returned page and renders each row from the public projection. The JSON route reports `records-v1` in `model_id` for this path. The stream delivers the complete text as one chunk.

The renderer keeps supplied links when they are well-formed HTTPS URLs, preserves local starts and UTC offsets, treats date-only events as all day and never constructs a Jira URL. Empty results, malformed pages and reported errors receive distinct messages. This path does not query any provider, infer missing fields, filter records or confirm that upstream routing was correct.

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
