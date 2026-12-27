from __future__ import annotations

import threading
import time
from typing import Iterator, Optional

import psutil
from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

try:
    import pynvml

    pynvml.nvmlInit()
    _GPU_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
    _GPU_ENABLED = True
except Exception:
    _GPU_HANDLE = None
    _GPU_ENABLED = False

from app.core.security import verify_api_key
from app.data_models import (
    SummarizationRequest,
    SummarizationResponse,
    ResourceUsage,
)
from app.services.model_loader import summarize_with_source, stream_with_source, get_model_id

router = APIRouter(
    prefix="/infer",
    tags=["inference"],
    dependencies=[Depends(verify_api_key)],
)


class ResourceSampler:
    def __init__(self, interval: float = 0.1) -> None:
        self.interval = interval
        self._proc = psutil.Process()

        self._cpu_samples: list[float] = []
        self._ram_samples: list[float] = []
        self._gpu_util_samples: list[float] = []
        self._gpu_mem_samples: list[float] = []

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _sample_once(self) -> None:
        cpu = self._proc.cpu_percent(interval=None)
        self._cpu_samples.append(cpu)

        mem = self._proc.memory_info().rss / (1024 * 1024)
        self._ram_samples.append(mem)

        if _GPU_ENABLED and _GPU_HANDLE is not None:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(_GPU_HANDLE).gpu
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(_GPU_HANDLE)
                mem_used_mb = mem_info.used / (1024 * 1024)
                self._gpu_util_samples.append(float(util))
                self._gpu_mem_samples.append(float(mem_used_mb))
            except Exception:
                pass

    def _run(self) -> None:
        self._proc.cpu_percent(interval=None)
        while not self._stop.is_set():
            self._sample_once()
            time.sleep(self.interval)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def get_usage(self) -> ResourceUsage:
        def avg(values: list[float]) -> Optional[float]:
            return sum(values) / len(values) if values else None

        return ResourceUsage(
            cpu_percent_avg=avg(self._cpu_samples),
            ram_mb_avg=avg(self._ram_samples),
            gpu_percent_avg=avg(self._gpu_util_samples) if _GPU_ENABLED else None,
            gpu_mem_mb_avg=avg(self._gpu_mem_samples) if _GPU_ENABLED else None,
        )


@router.post("", response_model=SummarizationResponse)
async def infer_endpoint(payload: SummarizationRequest) -> SummarizationResponse:
    start = time.perf_counter()
    model_id = get_model_id()

    sampler = ResourceSampler(interval=0.1)
    sampler.start()

    try:
        try:
            text, model_id = await run_in_threadpool(summarize_with_source, payload)
            error = None
        except Exception as exc:
            text = None
            error = str(exc)
    finally:
        sampler.stop()

    latency_ms = (time.perf_counter() - start) * 1000.0
    usage = sampler.get_usage()

    return SummarizationResponse(
        output=text,
        error=error,
        latency_ms=latency_ms,
        model_id=model_id,
        resource_usage=usage,
    )


@router.post("/stream")
async def infer_stream_endpoint(payload: SummarizationRequest):
    """
    Streaming endpoint: returns plain text as it is generated.
    """

    chunks, source = await run_in_threadpool(stream_with_source, payload)

    def iter_text() -> Iterator[bytes]:
        for chunk in chunks:
            yield chunk.encode("utf-8")

    return StreamingResponse(
        iter_text(), media_type="text/plain; charset=utf-8", headers={"X-Answer-Source": source}
    )
