"""Fashion-MNIST loading and the tf.data input pipeline."""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def normalize(images: np.ndarray) -> np.ndarray:
    """uint8 (N, 28, 28) -> float32 (N, 28, 28, 1) scaled to [-1, 1] to match the tanh output."""
    x = images.astype("float32")
    x = (x - 127.5) / 127.5
    return x[..., np.newaxis]


def load_fashion_mnist(limit: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load all 70k Fashion-MNIST images (train + test; a GAN needs no held-out split)."""
    import keras

    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    images = np.concatenate([x_train, x_test])
    labels = np.concatenate([y_train, y_test]).astype("int32")
    if limit is not None:
        images, labels = images[:limit], labels[:limit]
    return normalize(images), labels


def make_dataset(
    images: np.ndarray, labels: np.ndarray, batch_size: int, seed: int
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    ds = ds.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
    # Equal-sized batches keep the traced train step to a single graph.
    ds = ds.batch(batch_size, drop_remainder=True)
    return ds.prefetch(tf.data.AUTOTUNE)
