from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from huggingface_hub import hf_hub_download
from llama_cpp import Llama

from app.core.config import settings
from app.data_models import (
    SummarizationRequest,
    SummarizationInput,
    ErrorInfo,
    ApiInfo,
)
from app.services.prompt import build_prompt

logger = logging.getLogger("llm.model")

_LLM: Optional[Llama] = None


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

    model_path = _ensure_model_file()

    logger.info(
        "[Model] Loading LLM from %s (ctx=%d)",
        model_path,
        settings.llm_context_length,
    )

    _LLM = Llama(
        model_path=model_path,
        n_ctx=settings.llm_context_length,
        n_threads=os.cpu_count() or 4,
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


def summarize(req: SummarizationRequest) -> str:
    llm = _get_llm()
    prompt = build_prompt(req)

    result = llm(
        prompt,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
        stop=["<|user|>", "<|system|>"],
    )

    text = result["choices"][0]["text"]
    return text.strip()


def summarize_stream(req: SummarizationRequest) -> Iterator[str]:
    """
    Stream tokens as they are generated.
    """
    llm = _get_llm()
    prompt = build_prompt(req)

    for chunk in llm(
        prompt,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
        stop=["<|user|>", "<|system|>"],
        stream=True,
    ):
        part = chunk["choices"][0].get("text", "")
        if part:
            yield part


def run_warmup() -> None:
    dummy_input = SummarizationInput(
        prompt="What work is open in thesis-bert",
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
