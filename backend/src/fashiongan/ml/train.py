"""Command-line entry point: ``python -m fashiongan.ml.train --epochs 30``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import DISCRIMINATOR_FILE, GENERATOR_FILE, TrainConfig

log = logging.getLogger("fashiongan.train")


def parse_args(argv: list[str] | None = None) -> tuple[TrainConfig, bool]:
    d = TrainConfig()
    p = argparse.ArgumentParser(description="Train the conditional Fashion-MNIST GAN.")
    p.add_argument("--epochs", type=int, default=d.epochs, help="epochs to train (added on resume)")
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--g-lr", type=float, default=d.g_learning_rate, help="generator learning rate")
    p.add_argument("--d-lr", type=float, default=d.d_learning_rate, help="discriminator lr")
    p.add_argument("--label-smoothing", type=float, default=d.label_smoothing)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--output-dir", default=d.output_dir, help="where models are written")
    p.add_argument("--limit", type=int, default=None, help="use only the first N images")
    p.add_argument("--resume", action="store_true", help="continue from models in --output-dir")
    a = p.parse_args(argv)
    cfg = TrainConfig(
        epochs=a.epochs,
        batch_size=a.batch_size,
        g_learning_rate=a.g_lr,
        d_learning_rate=a.d_lr,
        label_smoothing=a.label_smoothing,
        seed=a.seed,
        output_dir=a.output_dir,
        limit=a.limit,
    )
    cfg.validate()
    return cfg, a.resume


def run(config: TrainConfig, resume: bool = False) -> dict:
    # Heavy imports here so `--help` is instant.
    import keras
    import tensorflow as tf

    from . import artifacts
    from .data import load_fashion_mnist, make_dataset
    from .metrics import real_diversity
    from .models import build_discriminator, build_generator
    from .trainer import GANTrainer

    # Grappler's remapper logs a harmless "remapper failed" error for this graph; skip it.
    tf.config.optimizer.set_experimental_options({"remapping": False})
    keras.utils.set_random_seed(config.seed)
    out = Path(config.output_dir)

    metadata = artifacts.read_metadata(out) if resume else None
    if resume and metadata is None:
        raise SystemExit(f"--resume given but no metadata.json found in {out}")
    if metadata is not None:
        log.info("Resuming from epoch %d in %s", metadata["epochs_trained"], out)
        generator = keras.models.load_model(out / GENERATOR_FILE)
        discriminator = keras.models.load_model(out / DISCRIMINATOR_FILE)
        if metadata["latent_dim"] != config.latent_dim:
            raise SystemExit("latent_dim of saved model does not match config")
    else:
        if (out / GENERATOR_FILE).exists():
            log.warning("Overwriting existing model in %s (use --resume to continue it)", out)
        metadata = artifacts.default_metadata(config.latent_dim)
        generator = build_generator(config.latent_dim)
        discriminator = build_discriminator()

    log.info("Loading Fashion-MNIST...")
    images, labels = load_fashion_mnist(config.limit)
    dataset = make_dataset(images, labels, config.batch_size, config.seed)
    if metadata.get("real_diversity") is None and config.limit is None:
        metadata["real_diversity"] = real_diversity(images, labels)
        log.info(
            "Real-data diversity (target for generated samples): %.3f", metadata["real_diversity"]
        )
    log.info("Training on %d images for %d epoch(s)", len(images), config.epochs)

    trainer = GANTrainer(generator, discriminator, config)
    try:
        return trainer.fit(dataset, config.epochs, out, metadata)
    except KeyboardInterrupt:
        log.warning("Interrupted. The last completed epoch is saved; continue with --resume.")
        return artifacts.read_metadata(out) or metadata


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config, resume = parse_args(argv)
    meta = run(config, resume)
    log.info("Done: %d epoch(s) trained, model in %s", meta["epochs_trained"], config.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
