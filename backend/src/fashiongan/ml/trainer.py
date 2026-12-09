"""Conditional GAN training loop."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import keras
import numpy as np
import tensorflow as tf

from . import artifacts
from .config import (
    DISCRIMINATOR_FILE,
    GENERATOR_FILE,
    NUM_CLASSES,
    SAMPLES_DIR,
    TrainConfig,
)
from .imaging import make_grid, png_bytes, to_uint8
from .metrics import class_diversity

log = logging.getLogger(__name__)

EpochCallback = Callable[[dict[str, float]], None]


class GANTrainer:
    """Alternates one discriminator update and one generator update per batch."""

    def __init__(
        self,
        generator: keras.Model,
        discriminator: keras.Model,
        config: TrainConfig,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        self.generator = generator
        self.discriminator = discriminator
        self.config = config
        self.num_classes = num_classes

        self.g_opt = keras.optimizers.Adam(config.g_learning_rate, beta_1=config.beta_1)
        self.d_opt = keras.optimizers.Adam(config.d_learning_rate, beta_1=config.beta_1)
        # Build optimizer slots eagerly so the traced step never creates variables.
        self.g_opt.build(self.generator.trainable_variables)
        self.d_opt.build(self.discriminator.trainable_variables)
        self.bce = keras.losses.BinaryCrossentropy(from_logits=True)

        self._step = tf.function(self._train_step, reduce_retracing=True)

        # Fixed noise for the per-epoch sample grid: one row per class, same noise per column,
        # which makes it easy to see that the class label controls the output.
        rng = np.random.default_rng(config.seed)
        cols = 10
        noise = rng.standard_normal((cols, config.latent_dim)).astype("float32")
        self._sample_noise = np.tile(noise, (num_classes, 1))
        self._sample_labels = np.repeat(np.eye(num_classes, dtype="float32"), cols, axis=0)
        self._sample_cols = cols

        # Larger fixed probe for the diversity metric: 64 noise vectors per class.
        probe = 64
        self._probe_noise = rng.standard_normal((num_classes * probe, config.latent_dim)).astype(
            "float32"
        )
        self._probe_classes = np.repeat(np.arange(num_classes), probe)
        self._probe_labels = np.eye(num_classes, dtype="float32")[self._probe_classes]

    # ------------------------------------------------------------------ step
    def _train_step(self, real_images: tf.Tensor, labels: tf.Tensor) -> dict[str, tf.Tensor]:
        batch = tf.shape(real_images)[0]
        latent_dim = self.config.latent_dim
        onehot = tf.one_hot(labels, self.num_classes)

        noise = tf.random.normal((batch, latent_dim))

        # One generator forward pass feeds both losses (the generator is the expensive part).
        with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:
            fake_images = self.generator([noise, onehot], training=True)
            real_logits = self.discriminator([real_images, onehot], training=True)
            fake_logits = self.discriminator([fake_images, onehot], training=True)

            # Discriminator: real -> 1 (one-sided smoothing), fake -> 0.
            real_targets = tf.ones_like(real_logits) * (1.0 - self.config.label_smoothing)
            d_loss = self.bce(real_targets, real_logits) + self.bce(
                tf.zeros_like(fake_logits), fake_logits
            )
            # Generator (non-saturating loss): wants its fakes classified as real.
            g_loss = self.bce(tf.ones_like(fake_logits), fake_logits)

        d_vars = self.discriminator.trainable_variables
        g_vars = self.generator.trainable_variables
        d_grads = d_tape.gradient(d_loss, d_vars)
        g_grads = g_tape.gradient(g_loss, g_vars)
        self.d_opt.apply_gradients(zip(d_grads, d_vars, strict=True))
        self.g_opt.apply_gradients(zip(g_grads, g_vars, strict=True))

        return {
            "d_loss": d_loss,
            "g_loss": g_loss,
            "d_acc_real": tf.reduce_mean(tf.cast(real_logits > 0, tf.float32)),
            "d_acc_fake": tf.reduce_mean(tf.cast(fake_logits < 0, tf.float32)),
        }

    def train_step(self, real_images: Any, labels: Any) -> dict[str, float]:
        return {k: float(v) for k, v in self._step(real_images, labels).items()}

    # ------------------------------------------------------------------ loop
    def fit(
        self,
        dataset: tf.data.Dataset,
        epochs: int,
        output_dir: Path,
        metadata: dict[str, Any],
        on_epoch_end: EpochCallback | None = None,
    ) -> dict[str, Any]:
        """Train for ``epochs`` more epochs, saving models, samples and metadata after each one.

        Saving every epoch means an interrupted run (Ctrl+C, crash, preemption) still leaves a
        usable model and can be resumed with ``--resume``.
        """
        output_dir = Path(output_dir)
        start_epoch = int(metadata.get("epochs_trained", 0))
        history: list[dict[str, float]] = list(metadata.get("history", []))

        for epoch in range(start_epoch + 1, start_epoch + epochs + 1):
            t0 = time.perf_counter()
            totals: dict[str, float] = {}
            steps = 0
            for images, labels in dataset:
                for k, v in self.train_step(images, labels).items():
                    totals[k] = totals.get(k, 0.0) + v
                steps += 1
            if steps == 0:
                raise ValueError("Dataset produced no batches; is it smaller than batch_size?")

            record = {"epoch": epoch, **{k: round(v / steps, 5) for k, v in totals.items()}}
            record["seconds"] = round(time.perf_counter() - t0, 2)
            record["diversity"] = self.diversity()
            history.append(record)

            metadata = {
                **metadata,
                "epochs_trained": epoch,
                "history": history,
                "config": self.config.to_dict(),
            }
            self.save(output_dir, metadata, epoch)
            log.info(
                "epoch %d | d_loss %.4f | g_loss %.4f | D(real) acc %.2f | D(fake) acc %.2f"
                " | diversity %.3f | %.1fs",
                epoch,
                record["d_loss"],
                record["g_loss"],
                record["d_acc_real"],
                record["d_acc_fake"],
                record["diversity"],
                record["seconds"],
            )
            if on_epoch_end:
                on_epoch_end(record)
        return metadata

    # ------------------------------------------------------------------ io
    def diversity(self) -> float:
        """Within-class variety of generated images (see metrics.class_diversity)."""
        images = self.generator([self._probe_noise, self._probe_labels], training=False)
        return class_diversity(np.asarray(images), self._probe_classes)

    def sample_grid(self) -> np.ndarray:
        images = self.generator([self._sample_noise, self._sample_labels], training=False)
        return make_grid(to_uint8(np.asarray(images)), self.num_classes, self._sample_cols)

    def save(self, output_dir: Path, metadata: dict[str, Any], epoch: int) -> None:
        artifacts.save_model_atomic(self.generator, output_dir / GENERATOR_FILE)
        artifacts.save_model_atomic(self.discriminator, output_dir / DISCRIMINATOR_FILE)
        samples = output_dir / SAMPLES_DIR
        samples.mkdir(parents=True, exist_ok=True)
        (samples / f"epoch_{epoch:03d}.png").write_bytes(png_bytes(self.sample_grid(), scale=2))
        # Metadata last: it is the "commit" marker that says the models above are complete.
        artifacts.write_metadata(output_dir, metadata)
