"""Gemini wrapper with a deterministic response cache, --replay mode and a daily call limit."""

from __future__ import annotations

import hashlib
import os
import unicodedata
from datetime import datetime
from typing import Any, Callable, Protocol

from .config import Config
from .storage import append_jsonl, canonical_dumps, read_json, read_jsonl, write_json

CACHE_FORMAT_VERSION = 1


class LLMError(RuntimeError):
    """The model call failed or returned nothing usable."""


class CacheMissError(LLMError):
    """--replay was requested but the cache has no entry for this request."""

    def __init__(self, key: str, cache_path: object):
        self.key = key
        self.cache_path = cache_path
        super().__init__(
            f"Replay cache miss (key {key[:12]}...) in {cache_path}. "
            "Replay never calls the API; regenerate the cache with a live run."
        )


class DailyLimitExceededError(LLMError):
    """Today's live API call budget (llm.daily_call_limit) is used up."""


# ---------------------------------------------------------------------------
# Prompt normalization and cache keys
# ---------------------------------------------------------------------------


def normalize_prompt(text: str) -> str:
    """NFC, LF line endings, no trailing spaces, no leading/trailing blank space."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def dump_for_prompt(obj: Any) -> str:
    """Embed structured data in a prompt with sorted keys so the prompt text is stable."""
    return canonical_dumps(obj)


def make_cache_key(
    prompt: str,
    *,
    model: str,
    temperature: float,
    prompt_version: str,
    system: str | None = None,
    json_mode: bool = False,
) -> str:
    """SHA-256 over the normalized request. Callers must build prompts deterministically
    (e.g. sort corpus records, use dump_for_prompt) or the key will not repeat."""
    payload = {
        "prompt": normalize_prompt(prompt),
        "system": normalize_prompt(system) if system else None,
        "model": model,
        "temperature": float(temperature),
        "prompt_version": str(prompt_version),
        "json_mode": bool(json_mode),
    }
    return hashlib.sha256(canonical_dumps(payload).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


class ResponseCache:
    """JSON file of {key: entry}. Entries carry no timestamps so the file is reproducible."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = path
        data = read_json(path, default=None) or {}
        self._entries: dict[str, dict[str, Any]] = dict(data.get("entries", {}))

    def get(self, key: str) -> dict[str, Any] | None:
        return self._entries.get(key)

    def put(self, key: str, entry: dict[str, Any]) -> None:
        self._entries[key] = entry
        write_json(self.path, {"version": CACHE_FORMAT_VERSION, "entries": self._entries})

    def __len__(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


class Backend(Protocol):
    def __call__(
        self, *, prompt: str, system: str | None, model: str, temperature: float, json_mode: bool
    ) -> str: ...


class GeminiBackend:
    """google-genai SDK call. The SDK is imported lazily so replay/tests need neither it nor a key."""

    def __init__(self, api_key: str | None = None, timeout_seconds: float = 120.0):
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            api_key = self._api_key or os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise LLMError("GEMINI_API_KEY is not set (see .env.example)")
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise LLMError("google-genai is not installed: pip install google-genai") from exc
            # One attempt per call: retry/back-off is ours (and counted), not the SDK's hidden loop.
            options = types.HttpOptions(
                timeout=int(self._timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            self._client = genai.Client(api_key=api_key, http_options=options)
        return self._client

    def __call__(
        self, *, prompt: str, system: str | None, model: str, temperature: float, json_mode: bool
    ) -> str:
        from google.genai import types

        client = self._get_client()
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system,
            response_mime_type="application/json" if json_mode else None,
        )
        response = client.models.generate_content(model=model, contents=prompt, config=config)
        return response.text or ""


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class LLMClient:
    def __init__(
        self,
        config: Config,
        *,
        replay: bool = False,
        backend: Backend | None = None,
        now: Callable[[], datetime] = datetime.now,
    ):
        if backend is None and not replay and config.provider != "gemini":
            raise LLMError(f"Unsupported llm.provider {config.provider!r} (only 'gemini')")
        self.config = config
        self.replay = replay
        self._backend = backend
        self._now = now
        # Replay reads the committed sample cache; live runs use (and extend) the personal cache.
        self._cache = ResponseCache(config.replay_cache_path if replay else config.cache_path)

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        prompt_version: str | None = None,
        temperature: float | None = None,
    ) -> str:
        version = self.config.prompt_version if prompt_version is None else prompt_version
        temp = self.config.temperature if temperature is None else temperature
        key = make_cache_key(
            prompt,
            model=self.config.model,
            temperature=temp,
            prompt_version=version,
            system=system,
            json_mode=json_mode,
        )

        entry = self._cache.get(key)
        if entry is not None:
            return entry["response"]

        if self.replay:
            raise CacheMissError(key, self._cache.path)

        self._check_daily_limit()
        backend = self._backend or GeminiBackend(timeout_seconds=self.config.timeout_seconds)
        try:
            text = backend(
                prompt=normalize_prompt(prompt),
                system=normalize_prompt(system) if system else None,
                model=self.config.model,
                temperature=temp,
                json_mode=json_mode,
            )
        except Exception as exc:
            self._log_call(key, prompt, status="error", error=str(exc))
            if isinstance(exc, LLMError):
                raise
            raise LLMError(f"Model call failed: {exc}") from exc

        if not text or not text.strip():
            self._log_call(key, prompt, status="error", error="empty response")
            raise LLMError("Model returned an empty response")

        self._cache.put(
            key,
            {
                "response": text,
                "model": self.config.model,
                "temperature": float(temp),
                "prompt_version": str(version),
                "json_mode": bool(json_mode),
            },
        )
        self._log_call(key, prompt, status="ok")
        return text

    # -- daily limit / call log ------------------------------------------------

    def calls_today(self) -> int:
        today = self._now().date().isoformat()
        return sum(1 for rec in read_jsonl(self.config.call_log_path) if rec.get("date") == today)

    def _check_daily_limit(self) -> None:
        limit = self.config.daily_call_limit
        used = self.calls_today()
        if used >= limit:
            raise DailyLimitExceededError(
                f"Daily live-call limit reached ({used}/{limit}). Raise llm.daily_call_limit "
                "or wait until tomorrow; cached responses are still free."
            )

    def _log_call(self, key: str, prompt: str, *, status: str, error: str | None = None) -> None:
        now = self._now()
        record: dict[str, Any] = {
            "timestamp": now.isoformat(timespec="seconds"),
            "date": now.date().isoformat(),
            "key": key,
            "model": self.config.model,
            "prompt_chars": len(prompt),
            "status": status,
        }
        if error:
            record["error"] = error
        append_jsonl(self.config.call_log_path, record)
