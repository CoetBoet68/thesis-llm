from .inference import router as inference_router
from .auth import router as auth_router
from .health import router as health_router

__all__ = [
    "inference_router",
    "auth_router",
    "health_router",
]
