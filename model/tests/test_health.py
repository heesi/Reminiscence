"""冒烟测试：导入 core modules 并调用 /v1/health（无需 GPU）。"""

from __future__ import annotations

from fastapi.testclient import TestClient

from model.api.main import create_app
from model.core.settings import get_settings


def test_health_endpoint_returns_json():
    client = TestClient(create_app())
    response = client.get("/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert "status" in body
    assert "version" in body
    assert "checkpoint_root" in body


def test_settings_checkpoint_root_exists():
    settings = get_settings()
    assert settings.checkpoint_root.name == "checkpoints"


def test_restore_options_hr_requires_scratch():
    import pytest

    from model.pipeline.config import RestoreOptions

    with pytest.raises(ValueError):
        RestoreOptions(hr=True, with_scratch=False)
