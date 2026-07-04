"""Application configuration: YAML file layered under environment variables.

Precedence (highest first): env vars (``GD_*``) > YAML file > defaults here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_MODEL = "claude-opus-4-8"


class AgentConfig(BaseModel):
    model: str = DEFAULT_MODEL
    max_turns: int = 30


class LineFormerConfig(BaseModel):
    enabled: bool = True
    python: Path = Path(".venv-lineformer/bin/python")
    runner: Path = Path("vendor/lineformer_runner/runner.py")
    weights: Path = Path("vendor/lineformer_weights/iter_3000.pth")
    config_file: Path = Path("vendor/lineformer/lineformer_swin_t_config.py")
    timeout_s: int = 300


class DeplotConfig(BaseModel):
    enabled: bool = True
    model_name: str = "google/deplot"
    max_new_tokens: int = 1024


class PreprocessConfig(BaseModel):
    denoise: bool = True
    deskew: bool = True
    max_deskew_deg: float = 10.0
    clahe: bool = True


class PostprocessConfig(BaseModel):
    smoothing: bool = False
    smoothing_window: int = 7
    resample_points: int | None = None


class QCConfig(BaseModel):
    score_threshold: float = 0.6
    max_retries: int = 1


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GD_", env_nested_delimiter="__", extra="ignore"
    )

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings):  # type: ignore[override]
        # YAML values arrive via init kwargs; env vars must still win over them.
        return (env_settings, dotenv_settings, init_settings, file_secret_settings)

    runs_dir: Path = Path("runs")
    log_level: str = "INFO"
    emit_max_retries: int = 2

    agents: dict[str, AgentConfig] = Field(
        default_factory=lambda: {
            "page-analyst": AgentConfig(),
            "axis-analyst": AgentConfig(),
            "curve-tracer": AgentConfig(),
            "reconciler": AgentConfig(),
            "qc-judge": AgentConfig(),
        }
    )
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)
    qc: QCConfig = Field(default_factory=QCConfig)
    lineformer: LineFormerConfig = Field(default_factory=LineFormerConfig)
    deplot: DeplotConfig = Field(default_factory=DeplotConfig)

    def agent(self, name: str) -> AgentConfig:
        return self.agents.get(name, AgentConfig())


def load_config(yaml_path: Path | None = None) -> AppConfig:
    """Build AppConfig from an optional YAML file, letting GD_* env vars win."""
    data: dict[str, Any] = {}
    path = yaml_path or Path("configs/default.yaml")
    if path.exists():
        data = yaml.safe_load(path.read_text()) or {}
    return AppConfig(**data)
