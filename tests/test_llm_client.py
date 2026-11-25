"""Cache-key determinism and --replay behaviour of the LLM client (no network, no API key)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from gap_radar.config import Config
from gap_radar.llm_client import (
    CacheMissError,
    DailyLimitExceededError,
    LLMClient,
    LLMError,
    make_cache_key,
)
from gap_radar.storage import read_jsonl


def make_config(tmp_path: Path, *, daily_call_limit: int = 100) -> Config:
    return Config(
        base_dir=tmp_path,
        papers_inbox=tmp_path / "papers_inbox",
        obsidian_vault=None,
        corpus_path=tmp_path / "corpus.jsonl",
        state_path=tmp_path / "state.json",
        cache_path=tmp_path / "cache.json",
        call_log_path=tmp_path / "calls.jsonl",
        replay_cache_path=tmp_path / "cache.json",
        provider="gemini",
        model="test-model",
        temperature=0.0,
        prompt_version="1",
        daily_call_limit=daily_call_limit,
        cooldown_days=3,
        later_days=14,
    )


class FakeBackend:
    def __init__(self, reply: str = "answer"):
        self.reply = reply
        self.calls = 0

    def __call__(self, **kwargs) -> str:
        self.calls += 1
        return self.reply


class ForbiddenBackend:
    def __call__(self, **kwargs) -> str:
        raise AssertionError("the API must not be called")


KEY_ARGS = dict(model="m", temperature=0.0, prompt_version="1")


# (a) cache key determinism -------------------------------------------------


def test_cache_key_is_deterministic_and_normalizes_whitespace():
    base = make_cache_key("Hello\nworld", **KEY_ARGS)
    assert base == make_cache_key("Hello\nworld", **KEY_ARGS)
    assert len(base) == 64
    assert base == make_cache_key("  Hello  \r\nworld  \n\n", **KEY_ARGS)  # CRLF / trailing space


@pytest.mark.parametrize(
    "override",
    [
        {"prompt": "Hello\nWorld"},
        {"model": "other"},
        {"temperature": 0.7},
        {"prompt_version": "2"},
        {"system": "be brief"},
        {"json_mode": True},
    ],
)
def test_cache_key_changes_with_each_input(override):
    args = {"prompt": "Hello\nworld", **KEY_ARGS, **override}
    prompt = args.pop("prompt")
    assert make_cache_key(prompt, **args) != make_cache_key("Hello\nworld", **KEY_ARGS)


# (b) --replay ----------------------------------------------------------------


def test_replay_hit_returns_cached_response_without_api(tmp_path):
    config = make_config(tmp_path)
    live = LLMClient(config, backend=FakeBackend("cached answer"))
    assert live.generate("question") == "cached answer"

    replay = LLMClient(config, replay=True, backend=ForbiddenBackend())
    assert replay.generate("question") == "cached answer"


def test_replay_miss_raises_cache_miss_error_and_never_calls_api(tmp_path):
    config = make_config(tmp_path)
    replay = LLMClient(config, replay=True, backend=ForbiddenBackend())
    with pytest.raises(CacheMissError):
        replay.generate("never cached")


def test_replay_miss_when_prompt_differs_from_cached_one(tmp_path):
    config = make_config(tmp_path)
    LLMClient(config, backend=FakeBackend()).generate("question")
    replay = LLMClient(config, replay=True, backend=ForbiddenBackend())
    with pytest.raises(CacheMissError):
        replay.generate("question", prompt_version="2")


# live mode: cache and daily limit -------------------------------------------


def test_live_call_is_cached_and_logged(tmp_path):
    config = make_config(tmp_path)
    backend = FakeBackend()
    client = LLMClient(config, backend=backend)
    assert client.generate("q") == client.generate("q") == "answer"
    assert backend.calls == 1
    assert [r["status"] for r in read_jsonl(config.call_log_path)] == ["ok"]


def test_daily_limit_blocks_new_calls_but_not_cache_hits(tmp_path):
    config = make_config(tmp_path, daily_call_limit=1)
    now = lambda: datetime(2026, 1, 1, 12, 0, 0)
    backend = FakeBackend()
    client = LLMClient(config, backend=backend, now=now)

    client.generate("first")
    assert client.generate("first") == "answer"  # cache hit is free
    with pytest.raises(DailyLimitExceededError):
        client.generate("second")
    assert backend.calls == 1

    tomorrow = LLMClient(config, backend=backend, now=lambda: datetime(2026, 1, 2, 9, 0, 0))
    assert tomorrow.generate("second") == "answer"


def test_empty_response_is_not_cached(tmp_path):
    config = make_config(tmp_path)
    client = LLMClient(config, backend=FakeBackend(reply="  "))
    with pytest.raises(LLMError):
        client.generate("q")
    replay = LLMClient(config, replay=True, backend=ForbiddenBackend())
    with pytest.raises(CacheMissError):
        replay.generate("q")
