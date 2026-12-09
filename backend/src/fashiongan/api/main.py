"""Application factory. Run with ``uvicorn fashiongan.api.main:app``."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from .. import __version__
from .routes import router
from .service import GeneratorService
from .settings import Settings, get_settings

log = logging.getLogger("fashiongan.api")


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def create_app(
    settings: Settings | None = None, service: GeneratorService | None = None
) -> FastAPI:
    """Build the app. Tests pass ``service`` to skip loading a model from disk."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.service is None:
            app.state.service = GeneratorService.load(settings.model_dir, settings.allow_untrained)
        yield

    app = FastAPI(
        title="FashionGAN API",
        version=__version__,
        description="Generate Fashion-MNIST style clothing images with a conditional GAN.",
        lifespan=lifespan,
        docs_url="/api/docs" if settings.enable_docs else None,
        redoc_url=None,
        openapi_url="/api/openapi.json" if settings.enable_docs else None,
    )
    app.state.settings = settings
    app.state.service = service

    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception(
                "unhandled error id=%s %s %s", request_id, request.method, request.url.path
            )
            response = JSONResponse({"detail": "Internal server error"}, status_code=500)
        ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        if request.url.path != "/api/v1/health":
            log.info(
                "%s %s -> %d (%.1f ms) id=%s",
                request.method,
                request.url.path,
                response.status_code,
                ms,
                request_id,
            )
        return response

    app.include_router(router)
    return app


def build() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    return create_app(settings)


app = build()
