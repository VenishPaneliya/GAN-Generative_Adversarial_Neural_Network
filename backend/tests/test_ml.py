import json

import keras
import numpy as np
import pytest

from fashiongan.ml import artifacts
from fashiongan.ml.config import (
    GENERATOR_FILE,
    LATENT_DIM,
    METADATA_FILE,
    NUM_CLASSES,
    TrainConfig,
)
from fashiongan.ml.data import make_dataset, normalize
from fashiongan.ml.imaging import make_grid, png_bytes, to_uint8
from fashiongan.ml.models import build_discriminator, build_generator
from fashiongan.ml.trainer import GANTrainer


def test_generator_output_shape_and_range(generator):
    noise = np.random.randn(4, LATENT_DIM).astype("float32")
    labels = np.eye(NUM_CLASSES, dtype="float32")[[0, 3, 7, 9]]
    out = np.asarray(generator([noise, labels], training=False))
    assert out.shape == (4, 28, 28, 1)
    assert out.min() >= -1.0 and out.max() <= 1.0


def test_discriminator_outputs_one_logit_per_image():
    d = build_discriminator()
    out = d([np.zeros((3, 28, 28, 1), "float32"), np.eye(NUM_CLASSES, dtype="float32")[:3]])
    assert tuple(out.shape) == (3, 1)


def test_normalize_maps_to_tanh_range():
    x = normalize(np.array([[[0, 255]]], dtype="uint8"))
    assert x.shape == (1, 1, 2, 1)
    np.testing.assert_allclose(x.ravel(), [-1.0, 1.0])


def test_to_uint8_round_trip():
    np.testing.assert_array_equal(to_uint8(np.array([[[-1.0, 0.0, 1.0]]])), [[[0, 128, 255]]])


def test_make_grid_layout():
    imgs = np.full((3, 2, 2), 200, dtype="uint8")
    grid = make_grid(imgs, rows=2, cols=2, padding=1)
    assert grid.shape == (7, 7)
    assert grid[1, 1] == 200 and grid[4, 4] == 0  # 4th cell empty
    with pytest.raises(ValueError):
        make_grid(imgs, rows=1, cols=2)


def test_png_bytes_signature_and_scale():
    from io import BytesIO

    from PIL import Image

    data = png_bytes(np.zeros((28, 28), "uint8"), scale=3)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert Image.open(BytesIO(data)).size == (84, 84)


def test_train_config_validation():
    with pytest.raises(ValueError):
        TrainConfig(epochs=0).validate()
    with pytest.raises(ValueError):
        TrainConfig(batch_size=64, limit=10).validate()


def test_trainer_runs_saves_and_reloads(tmp_path):
    """One tiny epoch end to end: losses are finite and the saved model is servable."""
    keras.utils.set_random_seed(1)
    cfg = TrainConfig(epochs=1, batch_size=8, limit=16, output_dir=str(tmp_path))
    images = np.random.uniform(-1, 1, (16, 28, 28, 1)).astype("float32")
    labels = np.random.randint(0, NUM_CLASSES, 16).astype("int32")
    trainer = GANTrainer(build_generator(), build_discriminator(), cfg)

    meta = trainer.fit(
        make_dataset(images, labels, cfg.batch_size, cfg.seed),
        epochs=1,
        output_dir=tmp_path,
        metadata=artifacts.default_metadata(),
    )

    assert meta["epochs_trained"] == 1
    record = meta["history"][0]
    assert np.isfinite(record["d_loss"]) and np.isfinite(record["g_loss"])
    assert 0.0 <= record["diversity"] <= 1.0
    saved = json.loads((tmp_path / METADATA_FILE).read_text())
    assert saved["epochs_trained"] == 1 and saved["config"]["batch_size"] == 8
    assert (tmp_path / "samples" / "epoch_001.png").exists()

    reloaded = keras.models.load_model(tmp_path / GENERATOR_FILE, compile=False)
    out = reloaded([np.zeros((1, LATENT_DIM), "float32"), np.eye(NUM_CLASSES, dtype="float32")[:1]])
    assert tuple(out.shape) == (1, 28, 28, 1)


def test_read_metadata_rejects_unknown_format(tmp_path):
    (tmp_path / METADATA_FILE).write_text(json.dumps({"format_version": 999}))
    with pytest.raises(ValueError):
        artifacts.read_metadata(tmp_path)
    assert artifacts.read_metadata(tmp_path / "missing") is None


def test_class_diversity_detects_collapse():
    from fashiongan.ml.metrics import class_diversity, real_diversity

    labels = np.repeat([0, 1], 8)
    same = np.tile(np.random.uniform(-1, 1, (1, 28, 28, 1)), (16, 1, 1, 1))
    varied = np.random.uniform(-1, 1, (16, 28, 28, 1))
    assert class_diversity(same, labels) == 0.0
    assert class_diversity(varied, labels) > 0.2
    assert real_diversity(varied, labels, per_class=4) > 0.2
    with pytest.raises(ValueError):
        class_diversity(varied[:1], labels[:1])


def test_minibatch_stddev_layer_and_discriminator_round_trip(tmp_path):
    """The custom layer must survive save/load, or --resume breaks."""
    from fashiongan.ml.models import MinibatchStdDev

    x = np.random.randn(4, 7, 7, 3).astype("float32")
    out = np.asarray(MinibatchStdDev()(x))
    assert out.shape == (4, 7, 7, 4)
    np.testing.assert_allclose(out[..., -1], np.sqrt(x.var(axis=0) + 1e-8).mean(), rtol=1e-4)

    d = build_discriminator()
    d.save(tmp_path / "d.keras")
    reloaded = keras.models.load_model(tmp_path / "d.keras")
    batch = [np.zeros((2, 28, 28, 1), "float32"), np.eye(NUM_CLASSES, dtype="float32")[:2]]
    np.testing.assert_allclose(np.asarray(d(batch)), np.asarray(reloaded(batch)), atol=1e-5)


def test_frechet_distance():
    from fashiongan.ml.evaluate import frechet_distance

    rng = np.random.default_rng(0)
    a = rng.standard_normal((4000, 8))
    b = rng.standard_normal((4000, 8))
    assert frechet_distance(a, b) < 0.05
    # Shifting the mean by 2 in every dimension adds 8 * 2**2 = 32.
    assert abs(frechet_distance(a, b + 2.0) - 32.0) < 0.5


def test_evaluate_report_shape(generator):
    from fashiongan.ml.evaluate import build_judge, evaluate

    real = np.random.uniform(-1, 1, (40, 28, 28, 1)).astype("float32")
    labels = np.repeat(np.arange(NUM_CLASSES), 4).astype("int32")
    report, grid = evaluate(generator, build_judge(), real, labels, per_class=3)
    assert len(report["per_class"]) == NUM_CLASSES
    assert 0.0 <= report["conditional_accuracy"] <= 1.0
    assert report["frechet_distance"] >= 0.0
    assert grid.shape == (10 * 28 + 11 * 2, 3 * 28 + 4 * 2)
