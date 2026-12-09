"""Cheap health metrics for GAN training (numpy only)."""

from __future__ import annotations

import numpy as np


def class_diversity(images: np.ndarray, labels: np.ndarray) -> float:
    """Average within-class pixel standard deviation, in [0, 1].

    ``images`` are in [-1, 1]. For each class, take the per-pixel std across that class's
    images, average it, then average over classes. Near 0 means every image of a class is the
    same (intra-class mode collapse). Compare against the same number for real data.
    """
    images = np.asarray(images, dtype="float32")
    labels = np.asarray(labels)
    scores = [
        float(images[labels == c].std(axis=0).mean()) / 2.0  # /2 maps [-1,1] units to [0,1]
        for c in np.unique(labels)
        if (labels == c).sum() > 1
    ]
    if not scores:
        raise ValueError("need at least two images of one class")
    return round(float(np.mean(scores)), 5)


def real_diversity(
    images: np.ndarray, labels: np.ndarray, per_class: int = 64, seed: int = 0
) -> float:
    """``class_diversity`` of a fixed random subset of real data: the target to aim for."""
    rng = np.random.default_rng(seed)
    idx = np.concatenate(
        [
            rng.choice(np.flatnonzero(labels == c), size=per_class, replace=False)
            for c in np.unique(labels)
            if (labels == c).sum() >= per_class
        ]
    )
    return class_diversity(images[idx], labels[idx])
