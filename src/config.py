"""Centralized configuration management merging configs/config.yaml and environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from qdrant_client import QdrantClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class ProjectConfig(BaseModel):
    name: str = "multimodal-rag-eval"
    environment: Literal["development", "staging", "production"] = "development"


class PathsConfig(BaseModel):
    raw_pdfs_dir: Path = Path("data/raw_pdfs")
    processed_images_dir: Path = Path("data/processed_images")


class IngestionConfig(BaseModel):
    dpi: int = Field(default=200, ge=72, le=600)
    image_format: Literal["png", "jpeg"] = "png"


class VisionConfig(BaseModel):
    vision_backend: Literal["colpali", "openclip"] = "colpali"
    colpali_model: str = "vidore/colpali-v1.2"
    openclip_model: str = "ViT-B-32"
    openclip_pretrained: str = "laion2b_s34b_b79k"
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"


class RetrievalConfig(BaseModel):
    collection_name: str = "multimodal_documents"
    top_k: int = Field(default=5, ge=1, le=100)
    sparse_model: str = "Qdrant/bm25"


class GenerationConfig(BaseModel):
    vlm_model: str = "gpt-4o"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=64, le=16384)


class CIThresholdsConfig(BaseModel):
    min_faithfulness: float = Field(default=0.85, ge=0.0, le=1.0)
    min_context_precision: float = Field(default=0.80, ge=0.0, le=1.0)


class EvaluationConfig(BaseModel):
    wandb_project: str = "multimodal-rag-eval"
    ci_thresholds: CIThresholdsConfig = Field(default_factory=CIThresholdsConfig)


class _YamlConfigSettingsSource(PydanticBaseSettingsSource):
    """Loads structured settings from a YAML file with lower priority than env vars."""

    def __init__(self, settings_cls: type[BaseSettings], yaml_path: Path) -> None:
        super().__init__(settings_cls)
        self.yaml_path = yaml_path
        self._data = self._read_yaml()

    def _read_yaml(self) -> dict[str, Any]:
        if not self.yaml_path.exists():
            return {}
        with self.yaml_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        return loaded if isinstance(loaded, dict) else {}

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return self._data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return dict(self._data)


class Settings(BaseSettings):
    """Application settings merged from env vars, .env, and configs/config.yaml.

    Precedence (highest to lowest):
      1. Explicit constructor kwargs
      2. Environment variables (nested overrides use '__', e.g., VISION__VISION_BACKEND=openclip)
      3. .env file
      4. configs/config.yaml
      5. Field defaults
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # Secrets & infrastructure endpoints (sourced from environment / .env)
    openai_api_key: SecretStr | None = Field(default=None, alias="OPENAI_API_KEY")
    wandb_api_key: SecretStr | None = Field(default=None, alias="WANDB_API_KEY")
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_api_key: SecretStr | None = Field(default=None, alias="QDRANT_API_KEY")

    # Structured configuration sections (sourced from configs/config.yaml)
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_source = _YamlConfigSettingsSource(settings_cls, DEFAULT_CONFIG_PATH)
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            yaml_source,
            file_secret_settings,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings singleton."""
    return Settings()


def create_qdrant_client(settings: Settings | None = None, timeout: float = 10.0) -> QdrantClient:
    """Instantiate a QdrantClient from application settings."""
    cfg = settings or get_settings()
    api_key = cfg.qdrant_api_key.get_secret_value() if cfg.qdrant_api_key else None
    return QdrantClient(url=cfg.qdrant_url, api_key=api_key, timeout=timeout)
