"""Constants and training configuration shared by training and serving."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

CLASS_NAMES: tuple[str, ...] = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)
NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 28
LATENT_DIM = 128

# File names inside a model directory.
GENERATOR_FILE = "generator.keras"
DISCRIMINATOR_FILE = "discriminator.keras"
METADATA_FILE = "metadata.json"
SAMPLES_DIR = "samples"
METADATA_FORMAT_VERSION = 1


@dataclass
class TrainConfig:
    """Hyperparameters for one training run."""

    epochs: int = 30
    batch_size: int = 128
    latent_dim: int = LATENT_DIM
    g_learning_rate: float = 2e-4
    d_learning_rate: float = 2e-4
    beta_1: float = 0.5
    # One-sided label smoothing: real targets become 1 - label_smoothing.
    label_smoothing: float = 0.1
    seed: int = 42
    output_dir: str = "artifacts"
    # Train on only the first N images (useful for smoke tests). None = all 70k.
    limit: int | None = None

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch_size < 2:
            raise ValueError("batch_size must be >= 2")
        if not 0.0 <= self.label_smoothing < 0.5:
            raise ValueError("label_smoothing must be in [0, 0.5)")
        if self.limit is not None and self.limit < self.batch_size:
            raise ValueError("limit must be >= batch_size")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
