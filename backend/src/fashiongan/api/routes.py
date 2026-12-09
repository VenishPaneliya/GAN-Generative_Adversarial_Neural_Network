"""HTTP endpoints. Handlers are plain ``def`` so FastAPI runs inference in its threadpool
instead of blocking the event loop."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from .. import __version__
from ..ml.config import CLASS_NAMES
from .schemas import (
    ClassInfo,
    Frame,
    GeneratedImage,
    GenerateRequest,
    GenerateResponse,
    Health,
    HistoryPoint,
    InterpolateRequest,
    InterpolateResponse,
    ModelInfo,
)
from .service import GeneratorService
from .settings import Settings

router = APIRouter(prefix="/api/v1")


def get_service(request: Request) -> GeneratorService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model is not loaded")
    return service


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


ServiceDep = Annotated[GeneratorService, Depends(get_service)]
SettingsDep = Annotated[Settings, Depends(get_app_settings)]


@router.get("/health", response_model=Health, tags=["ops"])
def health(request: Request) -> Health:
    service = getattr(request.app.state, "service", None)
    return Health(
        status="ok" if service else "degraded",
        model_loaded=service is not None,
        model_trained=bool(service and service.trained),
        version=__version__,
    )


@router.get("/model", response_model=ModelInfo, tags=["model"])
def model_info(service: ServiceDep, settings: SettingsDep) -> ModelInfo:
    meta = service.metadata
    return ModelInfo(
        trained=service.trained,
        epochs_trained=int(meta.get("epochs_trained", 0)),
        latent_dim=service.latent_dim,
        image_size=int(meta.get("image_size", 28)),
        classes=[ClassInfo(id=i, name=n) for i, n in enumerate(CLASS_NAMES)],
        history=[HistoryPoint(**h) for h in meta.get("history", [])],
        updated_at=meta.get("updated_at"),
        real_diversity=meta.get("real_diversity"),
        max_images=settings.max_images,
        max_frames=settings.max_frames,
    )


@router.post("/generate", response_model=GenerateResponse, tags=["model"])
def generate(body: GenerateRequest, service: ServiceDep, settings: SettingsDep) -> GenerateResponse:
    if body.count > settings.max_images:
        raise HTTPException(
            422,
            f"count must be <= {settings.max_images}",
        )
    seed, images = service.generate(body.count, body.class_id, body.seed, body.truncation)
    return GenerateResponse(
        seed=seed,
        model_trained=service.trained,
        images=[
            GeneratedImage(
                index=i,
                seed=img.seed,
                class_id=img.class_id,
                label=service.label(img.class_id),
                image=img.data_uri,
            )
            for i, img in enumerate(images)
        ],
    )


@router.post("/interpolate", response_model=InterpolateResponse, tags=["model"])
def interpolate(
    body: InterpolateRequest, service: ServiceDep, settings: SettingsDep
) -> InterpolateResponse:
    if body.steps > settings.max_frames:
        raise HTTPException(
            422,
            f"steps must be <= {settings.max_frames}",
        )
    frames = service.interpolate(
        body.seed_start,
        body.seed_end,
        body.class_start,
        body.class_end,
        body.steps,
        body.truncation,
    )
    return InterpolateResponse(
        model_trained=service.trained,
        frames=[Frame(index=i, t=t, image=img.data_uri) for i, (t, img) in enumerate(frames)],
    )
