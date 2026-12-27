from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv(override=True)


@dataclass
class Settings:
    api_key: str | None

    model_cache_dir: str

    llm_upstream_provider: str
    llm_hf_repo_id: str
    llm_hf_filename: str
    hf_token: str | None

    llm_context_length: int
    llm_max_tokens: int
    llm_temperature: float
    llm_dialogue_adapter: str = ""
    llm_notes_adapter: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        provider = os.getenv("LLM_UPSTREAM_PROVIDER", "hf").strip() or "hf"

        return cls(
            api_key=os.getenv("API_KEY") or None,
            model_cache_dir=os.getenv("MODEL_CACHE_DIR", "./models"),

            llm_upstream_provider=provider,
            llm_hf_repo_id=os.getenv("LLM_HF_REPO_ID", "").strip(),
            llm_hf_filename=os.getenv("LLM_HF_FILENAME", "").strip(),
            hf_token=os.getenv("HF_TOKEN") or None,

            llm_context_length=int(os.getenv("LLM_CONTEXT_LENGTH", "2048")),
            llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "256")),
            llm_dialogue_adapter=os.getenv("LLM_DIALOGUE_ADAPTER", "").strip(),
            llm_notes_adapter=os.getenv("LLM_NOTES_ADAPTER", "").strip(),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.3")),
        )


settings = Settings.from_env()
