"""Score a trained generator: ``python -m fashiongan.ml.evaluate --model-dir artifacts``.

GAN losses say little about image quality, so this trains a separate Fashion-MNIST classifier
(the "judge", cached as ``judge.keras``) and uses it to measure:

* conditional accuracy: is a generated "Sneaker" recognised as a sneaker?
* Frechet distance between generated and real images in the judge's feature space
  (FID-style; comparable between runs of this project, not with published Inception FIDs)
* within-class diversity, against the same measure on real images

Results go to ``evaluation.json`` and ``evaluation_grid.png`` in the model directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .config import CLASS_NAMES, GENERATOR_FILE, NUM_CLASSES
from .imaging import make_grid, png_bytes, to_uint8
from .metrics import class_diversity

log = logging.getLogger("fashiongan.evaluate")

JUDGE_FILE = "judge.keras"
REPORT_FILE = "evaluation.json"
GRID_FILE = "evaluation_grid.png"


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussians fitted to two feature sets (rows = samples)."""
    mu1, mu2 = a.mean(axis=0), b.mean(axis=0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # trace(sqrtm(s1 @ s2)) = sum of sqrt of its eigenvalues, which are real and >= 0 up to
    # rounding for covariance matrices; this avoids a SciPy dependency.
    eig = np.linalg.eigvals(s1 @ s2).real.clip(min=0)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(eig).sum())


def build_judge() -> Any:
    import keras
    from keras import layers

    inp = keras.Input((28, 28, 1))
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inp)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.3)(x)
    feats = layers.Dense(128, activation="relu", name="features")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(feats)
    judge = keras.Model(inp, out, name="judge")
    judge.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return judge


def evaluate(
    generator: Any,
    judge: Any,
    real_images: np.ndarray,
    real_labels: np.ndarray,
    per_class: int = 1000,
    latent_dim: int = 128,
    seed: int = 1,
) -> tuple[dict[str, Any], np.ndarray]:
    """Return the report and a (10 x 12) sample grid. Images are in [-1, 1]."""
    import keras

    features = keras.Model(judge.input, judge.get_layer("features").output)

    classes = np.repeat(np.arange(NUM_CLASSES), per_class)
    noise = np.random.default_rng(seed).standard_normal((len(classes), latent_dim))
    labels = np.eye(NUM_CLASSES, dtype="float32")[classes]
    fake = np.asarray(
        generator.predict([noise.astype("float32"), labels], batch_size=500, verbose=0)
    )

    probs = judge.predict(fake, verbose=0)
    pred = probs.argmax(axis=1)
    real_pred = judge.predict(real_images, verbose=0).argmax(axis=1)

    half = len(real_images) // 2
    f_real = features.predict(real_images, verbose=0)
    f_fake = features.predict(fake, verbose=0)

    per_class_rows = []
    for c, name in enumerate(CLASS_NAMES):
        m = classes == c
        confusions = np.bincount(pred[m], minlength=NUM_CLASSES)
        confusions[c] = 0
        real_m = real_labels == c
        per_class_rows.append(
            {
                "class": name,
                "accuracy": round(float((pred[m] == c).mean()), 4),
                "mistaken_for": CLASS_NAMES[int(confusions.argmax())] if confusions.sum() else None,
                "diversity": class_diversity(fake[m], classes[m]),
                "real_diversity": class_diversity(real_images[real_m], real_labels[real_m]),
            }
        )

    report = {
        "samples_per_class": per_class,
        "judge_accuracy_on_real": round(float((real_pred == real_labels).mean()), 4),
        "conditional_accuracy": round(float((pred == classes).mean()), 4),
        "mean_confidence": round(float(probs.max(axis=1).mean()), 4),
        "frechet_distance": round(frechet_distance(f_fake, f_real), 3),
        # Distance between two halves of the real set: the best score you can hope for.
        "frechet_distance_floor": round(frechet_distance(f_real[:half], f_real[half:]), 3),
        "diversity": class_diversity(fake, classes),
        "real_diversity": class_diversity(real_images, real_labels),
        "per_class": per_class_rows,
    }
    cols = min(12, per_class)
    pick = np.concatenate([np.flatnonzero(classes == c)[:cols] for c in range(NUM_CLASSES)])
    grid = make_grid(to_uint8(fake[pick]), NUM_CLASSES, cols)
    return report, grid


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Evaluate a trained generator.")
    p.add_argument("--model-dir", default="artifacts")
    p.add_argument("--samples-per-class", type=int, default=1000)
    p.add_argument("--judge-epochs", type=int, default=4)
    p.add_argument("--retrain-judge", action="store_true")
    a = p.parse_args(argv)

    import keras

    from . import artifacts
    from .data import normalize

    model_dir = Path(a.model_dir)
    metadata = artifacts.read_metadata(model_dir)
    if metadata is None or not (model_dir / GENERATOR_FILE).exists():
        raise SystemExit(f"No trained model in {model_dir}")

    keras.utils.set_random_seed(0)
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    x_train, x_test = normalize(x_train), normalize(x_test)

    judge_path = model_dir / JUDGE_FILE
    if judge_path.exists() and not a.retrain_judge:
        judge = keras.models.load_model(judge_path)
    else:
        log.info("Training the judge classifier (%d epochs)...", a.judge_epochs)
        judge = build_judge()
        judge.fit(x_train, y_train, epochs=a.judge_epochs, batch_size=256, verbose=0)
        judge.save(judge_path)

    generator = keras.models.load_model(model_dir / GENERATOR_FILE, compile=False)
    report, grid = evaluate(
        generator,
        judge,
        x_test,
        y_test.astype("int32"),
        per_class=a.samples_per_class,
        latent_dim=int(metadata["latent_dim"]),
    )
    report = {"epochs_trained": metadata["epochs_trained"], **report}
    (model_dir / REPORT_FILE).write_text(json.dumps(report, indent=2), encoding="utf-8")
    (model_dir / GRID_FILE).write_bytes(png_bytes(grid, scale=2))

    log.info(
        "epoch %d | class accuracy %.1f%% (judge on real: %.1f%%) | Frechet %.2f (floor %.2f)"
        " | diversity %.3f (real %.3f)",
        report["epochs_trained"],
        100 * report["conditional_accuracy"],
        100 * report["judge_accuracy_on_real"],
        report["frechet_distance"],
        report["frechet_distance_floor"],
        report["diversity"],
        report["real_diversity"],
    )
    for row in report["per_class"]:
        log.info(
            "  %-12s accuracy %5.1f%%  diversity %.3f / real %.3f%s",
            row["class"],
            100 * row["accuracy"],
            row["diversity"],
            row["real_diversity"],
            f"  (often mistaken for {row['mistaken_for']})" if row["accuracy"] < 0.9 else "",
        )
    log.info("Wrote %s and %s", model_dir / REPORT_FILE, model_dir / GRID_FILE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
