"""Reading and writing the model directory (generator, discriminator, metadata.json)."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    LATENT_DIM,
    METADATA_FILE,
    METADATA_FORMAT_VERSION,
)


def default_metadata(latent_dim: int = LATENT_DIM) -> dict[str, Any]:
    return {
        "format_version": METADATA_FORMAT_VERSION,
        "epochs_trained": 0,
        "latent_dim": latent_dim,
        "image_size": IMAGE_SIZE,
        "class_names": list(CLASS_NAMES),
        "history": [],
        "real_diversity": None,
        "config": {},
        "updated_at": None,
    }


def read_metadata(model_dir: Path) -> dict[str, Any] | None:
    path = Path(model_dir) / METADATA_FILE
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format_version") != METADATA_FORMAT_VERSION:
        raise ValueError(f"Unsupported metadata format_version in {path}")
    return data


def write_metadata(model_dir: Path, metadata: dict[str, Any]) -> None:
    """Write atomically so a crash mid-write never leaves a corrupt file behind."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    metadata = {**metadata, "updated_at": datetime.now(UTC).isoformat(timespec="seconds")}
    fd, tmp = tempfile.mkstemp(dir=model_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        os.replace(tmp, model_dir / METADATA_FILE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_model_atomic(model: Any, path: Path) -> None:
    """Save a Keras model to a temp file then rename, so readers never see a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    model.save(tmp)
    os.replace(tmp, path)
