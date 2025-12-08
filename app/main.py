from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool

from app.routes import inference_router, auth_router, health_router
from app.services.model_loader import load_model, run_warmup

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("llm.app")

app = FastAPI(title="Summarization LLM Microservice")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def on_startup() -> None:
    logger.info("[App] Startup: loading LLM")
    load_model()
    logger.info("[App] Running warmup inference")
    await run_in_threadpool(run_warmup)
    logger.info("[App] Startup complete")


@app.on_event("shutdown")
async def on_shutdown() -> None:
    logger.info("[App] Shutdown complete")


app.include_router(health_router)
app.include_router(auth_router)
app.include_router(inference_router)
