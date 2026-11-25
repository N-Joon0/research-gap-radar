"""Loaders for config.yaml (runtime settings) and interests.yaml (domain profile)."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when config.yaml or interests.yaml is missing, malformed or inconsistent."""


# ---------------------------------------------------------------------------
# config.yaml
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    base_dir: Path
    papers_inbox: Path
    obsidian_vault: Path | None
    corpus_path: Path
    state_path: Path
    cache_path: Path
    call_log_path: Path
    replay_cache_path: Path
    provider: str
    model: str
    temperature: float
    prompt_version: str
    daily_call_limit: int
    cooldown_days: int
    later_days: int
    adapters: dict[str, bool] = field(default_factory=dict)
    fulltext_dir: Path | None = None
    interests_path: Path | None = None
    reports_dir: Path | None = None
    context_path: Path | None = None
    http_cache_path: Path | None = None
    contact_email: str | None = None
    min_interval_seconds: float = 1.5
    max_retries: int = 3
    fallback_chars: int = 40000
    timeout_seconds: float = 120.0

    def adapter_enabled(self, name: str) -> bool:
        return bool(self.adapters.get(name, False))


def resolve_config_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Explicit path > $GAP_RADAR_CONFIG > ./config.yaml."""
    candidate = explicit or os.environ.get("GAP_RADAR_CONFIG") or "config.yaml"
    path = Path(candidate).expanduser()
    if not path.is_file():
        raise ConfigError(
            f"Config file not found: {path}. Copy config.example.yaml to config.yaml "
            "or pass --config."
        )
    return path


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    config_path = resolve_config_path(path).resolve()
    raw = _read_yaml_mapping(config_path)
    base_dir = config_path.parent

    paths = _section(raw, "paths")
    llm = _section(raw, "llm")
    queue = _section(raw, "queue")
    adapters_raw = raw.get("adapters") or {}
    if not isinstance(adapters_raw, dict) or not all(
        isinstance(k, str) and isinstance(v, bool) for k, v in adapters_raw.items()
    ):
        raise ConfigError("'adapters' must be a mapping of name -> true/false")

    cache_path = _path(paths, "cache_path", base_dir)
    vault = _optional_path(paths, "obsidian_vault", base_dir)
    replay_cache = _optional_path(paths, "replay_cache_path", base_dir)

    model = llm.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ConfigError("llm.model is required (the model name is never hardcoded)")

    network = raw.get("network") or {}
    ingest = raw.get("ingest") or {}
    if not isinstance(network, dict) or not isinstance(ingest, dict):
        raise ConfigError("'network' and 'ingest' must be mappings")
    email = network.get("contact_email")
    if email is not None and not isinstance(email, str):
        raise ConfigError("network.contact_email must be a string or null")

    return Config(
        base_dir=base_dir,
        papers_inbox=_path(paths, "papers_inbox", base_dir),
        obsidian_vault=vault,
        corpus_path=_path(paths, "corpus_path", base_dir),
        state_path=_path(paths, "state_path", base_dir),
        cache_path=cache_path,
        call_log_path=_path(paths, "call_log_path", base_dir),
        replay_cache_path=replay_cache or cache_path,
        provider=str(llm.get("provider", "gemini")),
        model=model.strip(),
        temperature=_number(llm, "temperature", default=0.0, minimum=0.0),
        prompt_version=str(llm.get("prompt_version", "1")),
        daily_call_limit=_integer(llm, "daily_call_limit", minimum=0),
        cooldown_days=_integer(queue, "cooldown_days", minimum=0),
        later_days=_integer(queue, "later_days", minimum=0),
        adapters=dict(adapters_raw),
        timeout_seconds=_number(llm, "timeout_seconds", default=120.0, minimum=1.0),
        fulltext_dir=_optional_path(paths, "fulltext_dir", base_dir)
        or (base_dir / "data/private/fulltext"),
        interests_path=_optional_path(paths, "interests_path", base_dir) or (base_dir / "interests.yaml"),
        reports_dir=_optional_path(paths, "reports_dir", base_dir) or (base_dir / "data/private/reports"),
        context_path=_optional_path(paths, "context_path", base_dir) or (base_dir / "my_context.md"),
        http_cache_path=_optional_path(paths, "http_cache_path", base_dir)
        or (base_dir / "data/private/http_cache.json"),
        contact_email=email or None,
        min_interval_seconds=_number(network, "min_interval_seconds", default=1.5, minimum=0.0),
        max_retries=_integer({"max_retries": network.get("max_retries", 3)}, "max_retries", minimum=0),
        fallback_chars=_integer(
            {"fallback_chars": ingest.get("fallback_chars", 40000)}, "fallback_chars", minimum=1000
        ),
    )


# ---------------------------------------------------------------------------
# interests.yaml
# ---------------------------------------------------------------------------

FIELD_TYPES = ("multi_select", "single_select", "free_list")
VERIFY_MODES = ("none", "mention")
FIELD_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
# Record keys owned by the core; domain fields live under record["fields"] and must not shadow them.
RESERVED_FIELD_NAMES = frozenset(
    {
        "id", "citekey", "title", "year", "venue", "origin", "dataset", "source",
        "abstract_missing", "limitations", "schema_version", "extraction_schema_hash",
        "model", "fields", "abstract", "abstract_source", "authors", "doi", "arxiv_id",
        "text_path", "section_parse", "extraction",
    }
)


@dataclass(frozen=True)
class Topic:
    name: str
    weight: float
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class ExtractionField:
    name: str
    type: str
    description: str = ""
    values: tuple[str, ...] = ()
    aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    verify: str = "none"
    coverage_axis: bool = False


@dataclass(frozen=True)
class Interests:
    profile_name: str
    profile_description: str
    arxiv_categories: tuple[str, ...]
    topics: tuple[Topic, ...]
    extraction_fields: tuple[ExtractionField, ...]

    @property
    def coverage_axes(self) -> tuple[ExtractionField, ...]:
        return tuple(f for f in self.extraction_fields if f.coverage_axis)

    def schema_hash(self) -> str:
        """Stable hash of the field definitions (independent of field order)."""
        payload = sorted((asdict(f) for f in self.extraction_fields), key=lambda d: d["name"])
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_interests(path: str | os.PathLike[str]) -> Interests:
    interests_path = Path(path).expanduser()
    if not interests_path.is_file():
        raise ConfigError(
            f"Interests file not found: {interests_path}. "
            "Copy interests.example.yaml to interests.yaml."
        )
    raw = _read_yaml_mapping(interests_path)

    profile = raw.get("profile") or {}
    if not isinstance(profile, dict):
        raise ConfigError("'profile' must be a mapping")

    topics = tuple(_parse_topic(t) for t in _list(raw, "topics"))
    fields = tuple(_parse_field(f) for f in _list(raw, "extraction_fields"))
    _check_fields(fields)

    categories = raw.get("arxiv_categories") or []
    if not isinstance(categories, list) or not all(isinstance(c, str) for c in categories):
        raise ConfigError("'arxiv_categories' must be a list of strings")

    return Interests(
        profile_name=str(profile.get("name", "")),
        profile_description=str(profile.get("description", "")),
        arxiv_categories=tuple(categories),
        topics=topics,
        extraction_fields=fields,
    )


def _parse_topic(raw: Any) -> Topic:
    if not isinstance(raw, dict) or not isinstance(raw.get("name"), str):
        raise ConfigError(f"Each topic needs a 'name': {raw!r}")
    keywords = raw.get("keywords") or []
    if not isinstance(keywords, list) or not all(isinstance(k, str) for k in keywords):
        raise ConfigError(f"Topic {raw['name']!r}: 'keywords' must be a list of strings")
    weight = raw.get("weight", 1.0)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight < 0:
        raise ConfigError(f"Topic {raw['name']!r}: 'weight' must be a number >= 0")
    return Topic(name=raw["name"], weight=float(weight), keywords=tuple(keywords))


def _parse_field(raw: Any) -> ExtractionField:
    if not isinstance(raw, dict) or not isinstance(raw.get("name"), str):
        raise ConfigError(f"Each extraction field needs a 'name': {raw!r}")
    name = raw["name"]
    ftype = raw.get("type")
    if ftype not in FIELD_TYPES:
        raise ConfigError(f"Field {name!r}: 'type' must be one of {FIELD_TYPES}, got {ftype!r}")
    verify = raw.get("verify", "none")
    if verify not in VERIFY_MODES:
        raise ConfigError(f"Field {name!r}: 'verify' must be one of {VERIFY_MODES}, got {verify!r}")
    values = raw.get("values") or []
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ConfigError(f"Field {name!r}: 'values' must be a list of strings")
    aliases_raw = raw.get("aliases") or {}
    if not isinstance(aliases_raw, dict):
        raise ConfigError(f"Field {name!r}: 'aliases' must be a mapping")
    aliases: dict[str, tuple[str, ...]] = {}
    for key, alts in aliases_raw.items():
        if not isinstance(alts, list) or not all(isinstance(a, str) for a in alts):
            raise ConfigError(f"Field {name!r}: aliases for {key!r} must be a list of strings")
        aliases[str(key)] = tuple(alts)
    coverage = raw.get("coverage_axis", False)
    if not isinstance(coverage, bool):
        raise ConfigError(f"Field {name!r}: 'coverage_axis' must be true/false")
    return ExtractionField(
        name=name,
        type=ftype,
        description=str(raw.get("description", "")),
        values=tuple(values),
        aliases=aliases,
        verify=verify,
        coverage_axis=coverage,
    )


def _check_fields(fields: tuple[ExtractionField, ...]) -> None:
    seen: set[str] = set()
    for f in fields:
        if not FIELD_NAME_RE.match(f.name):
            raise ConfigError(f"Field name {f.name!r} must match {FIELD_NAME_RE.pattern}")
        if f.name in RESERVED_FIELD_NAMES:
            raise ConfigError(f"Field name {f.name!r} is reserved by the core record schema")
        if f.name in seen:
            raise ConfigError(f"Duplicate extraction field {f.name!r}")
        seen.add(f.name)
        if f.type in ("multi_select", "single_select") and not f.values:
            raise ConfigError(f"Field {f.name!r}: {f.type} requires a non-empty 'values' list")
        unknown = [k for k in f.aliases if f.values and k not in f.values]
        if unknown:
            raise ConfigError(f"Field {f.name!r}: aliases refer to unknown values {unknown}")


# ---------------------------------------------------------------------------
# .env
# ---------------------------------------------------------------------------


def load_dotenv(path: str | os.PathLike[str] = ".env") -> bool:
    """Load KEY=VALUE pairs into os.environ without overriding existing variables."""
    env_path = Path(path)
    if not env_path.is_file():
        return False
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)
    return True


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")
    return data


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    section = raw.get(name)
    if not isinstance(section, dict):
        raise ConfigError(f"Missing or invalid section '{name}'")
    return section


def _list(raw: dict[str, Any], name: str) -> list[Any]:
    value = raw.get(name)
    if not isinstance(value, list):
        raise ConfigError(f"'{name}' must be a list")
    return value


def _resolve(value: str, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def _path(section: dict[str, Any], key: str, base_dir: Path) -> Path:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"paths.{key} is required")
    return _resolve(value, base_dir)


def _optional_path(section: dict[str, Any], key: str, base_dir: Path) -> Path | None:
    value = section.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"paths.{key} must be a path string or null")
    return _resolve(value, base_dir)


def _integer(section: dict[str, Any], key: str, *, minimum: int) -> int:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"'{key}' must be an integer >= {minimum}")
    return value


def _number(section: dict[str, Any], key: str, *, default: float, minimum: float) -> float:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < minimum:
        raise ConfigError(f"'{key}' must be a number >= {minimum}")
    return float(value)
