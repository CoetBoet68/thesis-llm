from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional

from huggingface_hub import hf_hub_download

from app.core.config import settings
from app.data_models import (
    SummarizationRequest,
    SummarizationInput,
    ErrorInfo,
    ApiInfo,
)
from app.services import conversation, dialogue
from app.services.grounding import SOURCE_ID, grounded_answer
from app.services.pages import page_answer
from app.services.prompt import STOP, build_prompt

if TYPE_CHECKING:
    from llama_cpp import Llama

logger = logging.getLogger("llm.model")

_LLM: Optional[Llama] = None
_DIALOGUE: Optional[Llama] = None
_BASE_SHA = "dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb"
_GENERATION_LOCK = threading.Lock()


def get_model_id() -> str:
    provider = settings.llm_upstream_provider.lower()
    if provider == "hf":
        return f"{settings.llm_hf_repo_id}:{settings.llm_hf_filename}"
    return provider


def _ensure_hf_model_file() -> str:
    if not settings.llm_hf_repo_id or not settings.llm_hf_filename:
        raise RuntimeError(
            "HF upstream not configured: set LLM_HF_REPO_ID and LLM_HF_FILENAME."
        )

    cache_root = Path(settings.model_cache_dir).expanduser()
    safe_repo = settings.llm_hf_repo_id.replace("/", "__")
    cache_dir = cache_root / "hf" / safe_repo
    cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "[Model] Ensuring HF model in cache: repo=%s, filename=%s, cache_dir=%s",
        settings.llm_hf_repo_id,
        settings.llm_hf_filename,
        cache_dir,
    )

    token = settings.hf_token or os.getenv("HF_TOKEN") or None

    local_path = hf_hub_download(
        repo_id=settings.llm_hf_repo_id,
        filename=settings.llm_hf_filename,
        cache_dir=str(cache_dir),
        token=token,
    )

    logger.info("[Model] Model ready at %s", local_path)
    return local_path


def _ensure_model_file() -> str:
    provider = settings.llm_upstream_provider.lower()

    if provider == "hf":
        return _ensure_hf_model_file()

    raise RuntimeError(f"Unsupported LLM_UPSTREAM_PROVIDER={provider!r}")


def _verified_adapter(base_path: str) -> str | None:
    digest = settings.llm_dialogue_adapter
    if not digest:
        return None
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Expected the SHA-256 digest of a dialogue adapter")
    directory = Path(settings.model_cache_dir).expanduser() / "adapters"
    adapter = directory / (digest + ".gguf")
    for path, expected in ((adapter, digest), (Path(base_path), _BASE_SHA)):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Unexpected dialogue adapter or base model digest")
    return str(adapter)


def load_model() -> None:
    global _LLM, _DIALOGUE

    if _LLM is not None:
        logger.info("[Model] Already loaded, skipping.")
        return

    from llama_cpp import Llama

    model_path = _ensure_model_file()
    adapter = _verified_adapter(model_path)

    logger.info(
        "[Model] Loading LLM from %s (ctx=%d)",
        model_path,
        settings.llm_context_length,
    )

    # Leave CPU time for the mapper and other workloads on the shared node.
    threads = min(4, os.cpu_count() or 1)
    options = dict(
        model_path=model_path,
        n_ctx=settings.llm_context_length,
        n_threads=threads,
        n_threads_batch=threads,
        logits_all=False,
        vocab_only=False,
        use_mmap=True,
        use_mlock=False,
        verbose=False,
    )
    # Keep separate decoder contexts. Changing LoRA state on a shared context
    # would contaminate the prefix cache for ordinary summarisation.
    base = Llama(**options)
    if adapter:
        try:
            _DIALOGUE = Llama(**options, lora_path=adapter)
        except Exception:
            base.close()
            raise
        logger.info("[Model] Loaded dialogue adapter %s", settings.llm_dialogue_adapter)
    _LLM = base

    logger.info("[Model] LLM loaded successfully")


def _get_llm() -> Llama:
    if _LLM is None:
        load_model()
    assert _LLM is not None
    return _LLM


def _grounded(req: SummarizationRequest) -> str | None:
    item = req.input
    if item.errors.api or item.errors.bert or item.errors.mapper:
        return "The request did not complete successfully. I could not verify the results."
    return grounded_answer(item.prompt, item.api.model_dump())


def _visible_text(parts: Iterator[str]) -> Iterator[str]:
    """Keep control tokens out of replies even when the last delimiter is cut short."""
    pending = ""
    for part in parts:
        text = pending + part
        positions = [text.index(marker) for marker in STOP if marker in text]
        if positions:
            if min(positions):
                yield text[:min(positions)]
            return
        pending = ""
        boundary = text.rfind("<")
        if boundary >= 0 and any(marker.startswith(text[boundary:]) for marker in STOP):
            pending = text[boundary:]
            text = text[:boundary]
        if text:
            yield text


def _generate(req: SummarizationRequest) -> Iterator[str]:
    prompt = build_prompt(req)
    # llama.cpp owns mutable decoder state. Never interleave two generations.
    with _GENERATION_LOCK:
        llm = _get_llm()
        stream = llm(
            prompt,
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
            stop=list(STOP),
            echo=False,
            stream=True,
        )
        yield from _visible_text(chunk["choices"][0].get("text", "") for chunk in stream)


def _dialogue_reply(req: SummarizationRequest) -> tuple[str, str] | None:
    item = req.input
    if not settings.llm_dialogue_adapter or item.errors.api or item.errors.bert or item.errors.mapper:
        return None
    row = conversation.candidate(item.prompt, item.api.model_dump())
    if row is None:
        return None
    if fixed := conversation.blocked(row):
        return fixed, conversation.FALLBACK
    with _GENERATION_LOCK:
        if _DIALOGUE is None:
            load_model()
        if _DIALOGUE is None:
            raise RuntimeError("The dialogue adapter was not loaded")
        result = _DIALOGUE(
            dialogue.build_prompt(row),
            max_tokens=dialogue.LIMIT,
            temperature=0,
            repeat_penalty=1.0,
            stop=dialogue.STOP,
            echo=False,
            stream=False,
        )
    generated = result["choices"][0]["text"].strip()
    return conversation.verify(row, generated, settings.llm_dialogue_adapter)


def stream_with_source(req: SummarizationRequest) -> tuple[Iterator[str], str]:
    item = req.input
    if not (item.errors.api or item.errors.bert or item.errors.mapper):
        answer = page_answer(item.prompt, item.api.model_dump())
        if answer:
            return iter((answer,)), "page-v1"
    # Only emit dialogue after its entire output passes validation.
    if reply := _dialogue_reply(req):
        text, source = reply
        return iter((text,)), source
    answer = _grounded(req)
    if answer is not None:
        return iter((answer,)), SOURCE_ID
    return _generate(req), get_model_id()


def summarize_with_source(req: SummarizationRequest) -> tuple[str, str]:
    chunks, source = stream_with_source(req)
    return "".join(chunks).strip(), source


def summarize(req: SummarizationRequest) -> str:
    return summarize_with_source(req)[0]


def summarize_stream(req: SummarizationRequest) -> Iterator[str]:
    yield from stream_with_source(req)[0]


def run_warmup() -> None:
    dummy_input = SummarizationInput(
        prompt="Summarise the change in this pull request.",
        ref_date=datetime(2025, 12, 8, 15, 30, 57, 55943, tzinfo=timezone.utc),
        intent="github_context",
        errors=ErrorInfo(bert=None, mapper=None, api=None),
        api=ApiInfo(
            response=[
                {
                    "html_url": "https://github.com/CoetBoet68/thesis-bert/pull/1",
                    "state": "open",
                    "user": "CoetBoet68",
                    "title": "Delete .gitignore",
                    "labels": [],
                }
            ],
            endpoint="/github/pulls:list",
            status_code=200,
        ),
    )

    dummy_req = SummarizationRequest(input=dummy_input)

    try:
        _ = summarize(dummy_req)
        logger.info("[Model] Warmup inference completed")
    except Exception as exc:
        logger.warning("[Model] Warmup inference failed: %r", exc)
