"""Loads the generator once and turns requests into images."""

from __future__ import annotations

import base64
import logging
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..ml import artifacts
from ..ml.config import CLASS_NAMES, GENERATOR_FILE, NUM_CLASSES
from ..ml.imaging import png_bytes, to_uint8

log = logging.getLogger(__name__)


class ModelNotAvailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class Image:
    class_id: int
    png: bytes
    seed: int = 0

    @property
    def data_uri(self) -> str:
        return "data:image/png;base64," + base64.b64encode(self.png).decode("ascii")


def sample_noise(
    rng: np.random.Generator, n: int, dim: int, truncation: float | None
) -> np.ndarray:
    """Standard-normal noise; with truncation, values beyond +/-truncation are resampled."""
    z = rng.standard_normal((n, dim))
    if truncation is not None:
        mask = np.abs(z) > truncation
        while mask.any():
            z[mask] = rng.standard_normal(int(mask.sum()))
            mask = np.abs(z) > truncation
    return z.astype("float32")


SEED_SPACE = 2**32


def noise_for_seed(seed: int, dim: int, truncation: float | None) -> np.ndarray:
    """The single latent vector that a seed stands for. Generation and interpolation both use
    this, so any generated image can be reproduced or used as a morph endpoint by its seed."""
    return sample_noise(np.random.default_rng(seed), 1, dim, truncation)[0]


def slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Spherical interpolation. Gaussian noise lives near a hypersphere, and a straight line
    between two points would cut through the low-density middle, giving washed-out frames."""
    a_n, b_n = a / np.linalg.norm(a), b / np.linalg.norm(b)
    omega = np.arccos(np.clip(np.dot(a_n, b_n), -1.0, 1.0))
    t = t[:, None]
    if omega < 1e-6:
        return (1 - t) * a + t * b
    so = np.sin(omega)
    return (np.sin((1 - t) * omega) / so) * a + (np.sin(t * omega) / so) * b


class GeneratorService:
    def __init__(self, generator: Any, metadata: dict[str, Any], trained: bool) -> None:
        self._generator = generator
        self.metadata = metadata
        self.trained = trained
        self.latent_dim = int(metadata["latent_dim"])
        # Keras models are not guaranteed thread-safe; inference takes milliseconds, so a lock
        # costs little and avoids surprises under FastAPI's threadpool.
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- loading
    @classmethod
    def load(cls, model_dir: Path, allow_untrained: bool = True) -> GeneratorService:
        import keras

        model_dir = Path(model_dir)
        model_path = model_dir / GENERATOR_FILE
        metadata = artifacts.read_metadata(model_dir)
        if model_path.exists() and metadata is not None:
            generator = keras.models.load_model(model_path, compile=False)
            trained = metadata.get("epochs_trained", 0) > 0
            log.info("Loaded generator from %s (%d epochs)", model_path, metadata["epochs_trained"])
        elif allow_untrained:
            from ..ml.models import build_generator

            log.warning(
                "No trained model in %s; serving an UNTRAINED generator (noise output). "
                "Train one with: python -m fashiongan.ml.train",
                model_dir,
            )
            keras.utils.set_random_seed(0)
            metadata = artifacts.default_metadata()
            generator = build_generator(metadata["latent_dim"])
            trained = False
        else:
            raise ModelNotAvailableError(
                f"No trained model found in {model_dir} and GAN_ALLOW_UNTRAINED is false"
            )
        service = cls(generator, metadata, trained)
        service.generate(count=1, class_id=0, seed=0)  # warm up the graph before traffic
        return service

    # ----------------------------------------------------------------- inference
    def _run(self, noise: np.ndarray, labels: np.ndarray) -> np.ndarray:
        with self._lock:
            out = self._generator([noise, labels], training=False)
        return to_uint8(np.asarray(out))

    def generate(
        self,
        count: int,
        class_id: int | None = None,
        seed: int | None = None,
        truncation: float | None = None,
    ) -> tuple[int, list[Image]]:
        """Image ``i`` of a batch uses seed ``seed + i``, so each image is reproducible alone."""
        seed = secrets.randbits(32) if seed is None else seed
        seeds = [(seed + i) % SEED_SPACE for i in range(count)]
        noise = np.stack([noise_for_seed(s, self.latent_dim, truncation) for s in seeds])
        if class_id is None:
            # Separate stream so the class choice does not shift the noise.
            class_ids = np.random.default_rng([seed, 1]).integers(0, NUM_CLASSES, size=count)
        else:
            class_ids = np.full(count, class_id)
        labels = np.eye(NUM_CLASSES, dtype="float32")[class_ids]
        pixels = self._run(noise, labels)
        return seed, [
            Image(int(c), png_bytes(p), s) for c, p, s in zip(class_ids, pixels, seeds, strict=True)
        ]

    def interpolate(
        self,
        seed_start: int,
        seed_end: int,
        class_start: int,
        class_end: int,
        steps: int,
        truncation: float | None = None,
    ) -> list[tuple[float, Image]]:
        """Walk from (seed_start, class_start) to (seed_end, class_end).

        Noise moves along a great circle; the class moves linearly between one-hot vectors,
        which works because the model reads labels through a Dense layer.
        """
        z0 = noise_for_seed(seed_start, self.latent_dim, truncation)
        z1 = noise_for_seed(seed_end, self.latent_dim, truncation)
        t = np.linspace(0.0, 1.0, steps, dtype="float32")
        noise = slerp(z0, z1, t).astype("float32")
        eye = np.eye(NUM_CLASSES, dtype="float32")
        labels = (1 - t)[:, None] * eye[class_start] + t[:, None] * eye[class_end]
        pixels = self._run(noise, labels.astype("float32"))
        dominant = np.where(t < 0.5, class_start, class_end)
        return [
            (float(ti), Image(int(c), png_bytes(p)))
            for ti, c, p in zip(t, dominant, pixels, strict=True)
        ]

    @staticmethod
    def label(class_id: int) -> str:
        return CLASS_NAMES[class_id]
