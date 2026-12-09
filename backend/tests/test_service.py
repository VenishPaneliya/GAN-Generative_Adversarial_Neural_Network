import numpy as np
import pytest

from fashiongan.api.service import GeneratorService, ModelNotAvailableError, sample_noise, slerp


def test_same_seed_gives_same_images(service):
    seed_a, imgs_a = service.generate(count=4, class_id=None, seed=123)
    seed_b, imgs_b = service.generate(count=4, class_id=None, seed=123)
    assert seed_a == seed_b == 123
    assert [i.png for i in imgs_a] == [i.png for i in imgs_b]
    assert [i.class_id for i in imgs_a] == [i.class_id for i in imgs_b]


def test_fixed_class_and_random_seed(service):
    seed, imgs = service.generate(count=3, class_id=7)
    assert 0 <= seed < 2**32
    assert {i.class_id for i in imgs} == {7}
    assert imgs[0].data_uri.startswith("data:image/png;base64,")


def test_truncation_bounds_noise():
    z = sample_noise(np.random.default_rng(0), 64, 128, truncation=0.7)
    assert np.abs(z).max() <= 0.7


def test_slerp_endpoints():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(16), rng.standard_normal(16)
    path = slerp(a, b, np.array([0.0, 1.0]))
    np.testing.assert_allclose(path[0], a, atol=1e-6)
    np.testing.assert_allclose(path[1], b, atol=1e-6)


def test_each_image_is_reproducible_by_its_own_seed(service):
    _, batch = service.generate(count=3, class_id=4, seed=2**32 - 2)
    assert [i.seed for i in batch] == [2**32 - 2, 2**32 - 1, 0]  # wraps around
    _, single = service.generate(count=1, class_id=4, seed=batch[2].seed)
    assert single[0].png == batch[2].png


def test_interpolate_frames(service):
    frames = service.interpolate(1, 2, class_start=0, class_end=9, steps=5)
    assert [round(t, 2) for t, _ in frames] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert frames[0][1].class_id == 0 and frames[-1][1].class_id == 9
    # The endpoints match plain generation with the same seed and class.
    _, start = service.generate(count=1, class_id=0, seed=1)
    assert frames[0][1].png == start[0].png


def test_load_without_model(tmp_path):
    with pytest.raises(ModelNotAvailableError):
        GeneratorService.load(tmp_path, allow_untrained=False)
    svc = GeneratorService.load(tmp_path, allow_untrained=True)
    assert svc.trained is False
