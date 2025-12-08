from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class ErrorInfo(BaseModel):
    bert: Optional[str] = None
    mapper: Optional[str] = None
    api: Optional[str] = None


class ApiInfo(BaseModel):
    response: Any
    endpoint: str
    status_code: int


class SummarizationInput(BaseModel):
    prompt: str = Field(..., description="Original user prompt")
    ref_date: datetime = Field(..., description="Reference datetime used for mapping")
    intent: str = Field(..., description="Intent predicted by BERT/mapper")
    errors: ErrorInfo
    api: ApiInfo


class SummarizationRequest(BaseModel):
    input: SummarizationInput


class ResourceUsage(BaseModel):
    cpu_percent_avg: Optional[float] = Field(
        None,
        description="Average process CPU usage percent during inference (approx).",
    )
    ram_mb_avg: Optional[float] = Field(
        None,
        description="Average process RSS memory (MiB) during inference (approx).",
    )
    gpu_percent_avg: Optional[float] = Field(
        None,
        description="Average GPU utilization percent during inference, if available.",
    )
    gpu_mem_mb_avg: Optional[float] = Field(
        None,
        description="Average GPU memory used (MiB) during inference, if available.",
    )


class SummarizationResponse(BaseModel):
    output: Optional[str] = Field(
        None,
        description="Summarized textual explanation, or null if an error occurred.",
    )
    error: Optional[str] = Field(
        None,
        description="Error message if summarization failed, otherwise null.",
    )
    latency_ms: float = Field(
        ...,
        description="End-to-end latency for this inference in milliseconds.",
    )
    model_id: Optional[str] = Field(
        None,
        description="Identifier for the model used (e.g. HF repo + filename).",
    )
    resource_usage: Optional[ResourceUsage] = Field(
        None,
        description="Approximate average resource usage during inference.",
    )
