import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.v1 import endpoints
from app.core.config import settings
from app.core.logging_config import setup_logging
from app.services.fraud_service import get_fraud_service

setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Application startup")
    try:
        get_fraud_service()
        logger.info("Fraud detection service initialized")
    except Exception as e:
        logger.warning("Could not initialize fraud service on startup", extra={"extra_fields": {"error": str(e)}})
    yield
    logger.info("Application shutdown")


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)

app.include_router(endpoints.router, prefix="/api/v1", tags=["Fraud Prediction"])


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    logger.info(
        "HTTP request",
        extra={
            "extra_fields": {
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round(duration * 1000, 2),
            }
        },
    )
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(
        "Unhandled exception",
        extra={
            "extra_fields": {
                "method": request.method,
                "path": str(request.url),
                "error": str(exc),
            }
        },
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred"},
    )
