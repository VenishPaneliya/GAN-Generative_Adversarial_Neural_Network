"""Request and response models (these also drive the OpenAPI docs)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..ml.config import NUM_CLASSES

SEED_MAX = 2**32 - 1


class GenerateRequest(BaseModel):
    count: int = Field(default=16, ge=1, description="Number of images (capped by server).")
    class_id: int | None = Field(
        default=None,
        ge=0,
        le=NUM_CLASSES - 1,
        description="Clothing class to generate. Null picks a random class for each image.",
    )
    seed: int | None = Field(
        default=None, ge=0, le=SEED_MAX, description="Same seed + settings = same images."
    )
    truncation: float | None = Field(
        default=None,
        ge=0.5,
        le=3.0,
        description="Truncation trick: resample noise beyond this many std devs. "
        "Lower = cleaner but less varied. Null = off.",
    )


class InterpolateRequest(BaseModel):
    seed_start: int = Field(ge=0, le=SEED_MAX)
    seed_end: int = Field(ge=0, le=SEED_MAX)
    class_start: int = Field(ge=0, le=NUM_CLASSES - 1)
    class_end: int = Field(ge=0, le=NUM_CLASSES - 1)
    steps: int = Field(default=16, ge=2, description="Frames including both ends.")
    truncation: float | None = Field(default=None, ge=0.5, le=3.0)


class GeneratedImage(BaseModel):
    index: int
    seed: int = Field(description="Seed that reproduces this one image (batch seed + index).")
    class_id: int
    label: str
    image: str = Field(description="PNG as a data: URI (28x28 grayscale).")


class GenerateResponse(BaseModel):
    seed: int
    model_trained: bool
    images: list[GeneratedImage]


class Frame(BaseModel):
    index: int
    t: float = Field(description="Position along the path, 0..1.")
    image: str


class InterpolateResponse(BaseModel):
    model_trained: bool
    frames: list[Frame]


class ClassInfo(BaseModel):
    id: int
    name: str


class HistoryPoint(BaseModel):
    epoch: int
    d_loss: float
    g_loss: float
    d_acc_real: float | None = None
    d_acc_fake: float | None = None
    seconds: float | None = None
    diversity: float | None = Field(
        default=None, description="Within-class variety of samples; ~0 means mode collapse."
    )


class ModelInfo(BaseModel):
    trained: bool
    epochs_trained: int
    latent_dim: int
    image_size: int
    classes: list[ClassInfo]
    history: list[HistoryPoint]
    updated_at: str | None
    real_diversity: float | None = Field(
        default=None, description="The same diversity measure on real Fashion-MNIST images."
    )
    max_images: int
    max_frames: int


class Health(BaseModel):
    status: str
    model_loaded: bool
    model_trained: bool
    version: str
