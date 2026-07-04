"""Config layering: defaults < YAML < GD_* environment variables."""

from pathlib import Path

from graph_digitizer.config import AppConfig, load_config


def test_defaults():
    cfg = AppConfig()
    assert cfg.agent("page-analyst").model == "claude-opus-4-8"
    assert cfg.agent("nonexistent").max_turns == 30
    assert cfg.qc.max_retries == 1


def test_yaml_layering(tmp_path: Path):
    yaml_file = tmp_path / "cfg.yaml"
    yaml_file.write_text("log_level: DEBUG\nqc: { score_threshold: 0.9 }\n")
    cfg = load_config(yaml_file)
    assert cfg.log_level == "DEBUG"
    assert cfg.qc.score_threshold == 0.9
    assert cfg.qc.max_retries == 1  # untouched default


def test_env_overrides_yaml(tmp_path: Path, monkeypatch):
    yaml_file = tmp_path / "cfg.yaml"
    yaml_file.write_text("log_level: DEBUG\n")
    monkeypatch.setenv("GD_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("GD_QC__SCORE_THRESHOLD", "0.75")
    cfg = load_config(yaml_file)
    assert cfg.log_level == "WARNING"
    assert cfg.qc.score_threshold == 0.75


def test_default_yaml_matches_schema():
    cfg = load_config(Path("configs/default.yaml"))
    assert set(cfg.agents) == {
        "page-analyst",
        "axis-analyst",
        "curve-tracer",
        "reconciler",
        "qc-judge",
    }
