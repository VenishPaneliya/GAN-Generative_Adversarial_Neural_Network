import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import pytest
from fastapi.testclient import TestClient

from fashiongan.api.main import create_app
from fashiongan.api.service import GeneratorService
from fashiongan.api.settings import Settings
from fashiongan.ml import artifacts
from fashiongan.ml.models import build_generator


@pytest.fixture(scope="session")
def generator():
    keras.utils.set_random_seed(0)
    return build_generator()


@pytest.fixture(scope="session")
def service(generator):
    return GeneratorService(generator, artifacts.default_metadata(), trained=False)


@pytest.fixture
def settings(tmp_path):
    return Settings(model_dir=tmp_path, max_images=32, max_frames=12, cors_origins="")


@pytest.fixture
def client(settings, service):
    with TestClient(create_app(settings, service)) as c:
        yield c
