from __future__ import annotations

import logging
import os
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
from app.services.grounding import SOURCE_ID, grounded_answer
from app.services.prompt import STOP, build_prompt

if TYPE_CHECKING:
    from llama_cpp import Llama

logger = logging.getLogger("llm.model")

_LLM: Optional[Llama] = None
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


def load_model() -> None:
    global _LLM

    if _LLM is not None:
        logger.info("[Model] Already loaded, skipping.")
        return

    from llama_cpp import Llama

    model_path = _ensure_model_file()

    logger.info(
        "[Model] Loading LLM from %s (ctx=%d)",
        model_path,
        settings.llm_context_length,
    )

    # Leave CPU time for the mapper and other workloads on the shared node.
    threads = min(4, os.cpu_count() or 1)
    _LLM = Llama(
        model_path=model_path,
        n_ctx=settings.llm_context_length,
        n_threads=threads,
        n_threads_batch=threads,
        logits_all=False,
        vocab_only=False,
        use_mmap=True,
        use_mlock=False,
    )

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


def summarize_with_source(req: SummarizationRequest) -> tuple[str, str]:
    answer = _grounded(req)
    if answer is not None:
        return answer, SOURCE_ID
    return "".join(_generate(req)).strip(), get_model_id()


def summarize(req: SummarizationRequest) -> str:
    return summarize_with_source(req)[0]


def summarize_stream(req: SummarizationRequest) -> Iterator[str]:
    answer = _grounded(req)
    if answer is not None:
        yield answer
    else:
        yield from _generate(req)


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
