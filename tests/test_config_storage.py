"""Deterministic storage output and the shipped example configs."""

from __future__ import annotations

from pathlib import Path

import pytest

from gap_radar.config import ConfigError, load_config, load_interests
from gap_radar.storage import load_state, read_jsonl, save_state, write_jsonl

ROOT = Path(__file__).resolve().parent.parent


def test_jsonl_output_is_deterministic_and_roundtrips(tmp_path):
    a = [{"id": "x", "b": 1, "a": {"z": 1, "y": "한글"}}]
    b = [{"a": {"y": "한글", "z": 1}, "b": 1, "id": "x"}]  # same data, different key order
    write_jsonl(tmp_path / "a.jsonl", a)
    write_jsonl(tmp_path / "b.jsonl", b)
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert read_jsonl(tmp_path / "a.jsonl") == a


def test_state_default_and_roundtrip(tmp_path):
    path = tmp_path / "state.json"
    assert load_state(path) == {"schema_version": 1}
    save_state(path, {"schema_version": 1, "pending": None})
    assert load_state(path)["pending"] is None


def test_example_config_loads_and_resolves_paths():
    config = load_config(ROOT / "config.example.yaml")
    assert config.model and config.cache_path.is_absolute()
    assert config.replay_cache_path.name == "sample_cache.json"
    assert config.cooldown_days == 3 and config.later_days == 14


def test_config_requires_model(tmp_path):
    text = (ROOT / "config.example.yaml").read_text(encoding="utf-8")
    broken = tmp_path / "config.yaml"
    broken.write_text(text.replace("model: gemini-2.5-flash", "model: ''"), encoding="utf-8")
    with pytest.raises(ConfigError, match="llm.model"):
        load_config(broken)


def test_example_interests_define_extraction_fields():
    interests = load_interests(ROOT / "interests.example.yaml")
    names = [f.name for f in interests.extraction_fields]
    assert "apr_stage" in names and len(interests.coverage_axes) == len(names)
    assert len(interests.schema_hash()) == 64


def test_interests_reject_reserved_field_name(tmp_path):
    bad = tmp_path / "interests.yaml"
    bad.write_text(
        "topics: []\nextraction_fields:\n  - {name: title, type: free_list}\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="reserved"):
        load_interests(bad)
