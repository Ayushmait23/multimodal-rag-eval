"""Unit tests for configuration management and Qdrant client initialization."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

from src.config import Settings, create_qdrant_client


def test_loads_defaults_from_config_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify core parameters and CI thresholds load from configs/config.yaml."""
    monkeypatch.delenv("VISION__VISION_BACKEND", raising=False)
    monkeypatch.delenv("QDRANT_URL", raising=False)

    settings = Settings(_env_file=None)

    assert settings.project.name == "multimodal-rag-eval"
    assert settings.vision.vision_backend == "colpali"
    assert settings.ingestion.dpi == 200
    assert settings.retrieval.top_k == 5
    assert settings.evaluation.ci_thresholds.min_faithfulness == pytest.approx(0.85)
    assert settings.evaluation.ci_thresholds.min_context_precision == pytest.approx(0.80)


def test_env_vars_override_yaml_and_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify environment variables take precedence over YAML values."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("WANDB_API_KEY", "wandb-test-key")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")
    monkeypatch.setenv("VISION__VISION_BACKEND", "openclip")
    monkeypatch.setenv("RETRIEVAL__TOP_K", "10")

    settings = Settings(_env_file=None)

    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "sk-test-key"
    assert settings.wandb_api_key is not None
    assert settings.wandb_api_key.get_secret_value() == "wandb-test-key"
    assert settings.qdrant_url == "http://127.0.0.1:6333"
    assert settings.vision.vision_backend == "openclip"
    assert settings.retrieval.top_k == 10


def test_rejects_invalid_vision_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify invalid vision_backend values fail Pydantic validation."""
    monkeypatch.setenv("VISION__VISION_BACKEND", "invalid_backend")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_qdrant_client_initialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify QdrantClient initializes cleanly from Settings."""
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    settings = Settings(_env_file=None)

    client = create_qdrant_client(settings)

    assert isinstance(client, QdrantClient)
    client.close()


def test_qdrant_live_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify live Qdrant reachability when the Docker container is running."""
    settings = Settings(_env_file=None)
    client = create_qdrant_client(settings, timeout=2.0)
    try:
        collections = client.get_collections()
        assert collections is not None
    except Exception as exc:
        pytest.skip(f"Qdrant not reachable at {settings.qdrant_url}: {exc}")
    finally:
        client.close()
