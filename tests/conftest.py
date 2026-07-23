from __future__ import annotations

import os

from fastapi.testclient import TestClient
import pytest

os.environ["MODEL_PROVIDER"] = "demo"

import app.main as main_module


@pytest.fixture
def client() -> TestClient:
    with TestClient(main_module.app) as test_client:
        yield test_client


@pytest.fixture
def main_app_module():
    return main_module
