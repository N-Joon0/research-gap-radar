"""Deterministic JSON / JSONL helpers for corpus.jsonl and state.json."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

PathLike = str | os.PathLike[str]

DEFAULT_STATE: dict[str, Any] = {"schema_version": 1}


def canonical_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Serialize with sorted keys so equal data always yields identical text."""
    separators = (",", ":") if indent is None else (",", ": ")
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, indent=indent, separators=separators
    )


def atomic_write_text(path: PathLike, text: str) -> None:
    """Write via a temp file in the same directory, then rename (no partial files)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


# --- JSON (state.json, caches) ------------------------------------------------


def read_json(path: PathLike, default: Any = None) -> Any:
    target = Path(path)
    if not target.is_file():
        return default
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {target}: {exc}") from exc


def write_json(path: PathLike, obj: Any) -> None:
    atomic_write_text(path, canonical_dumps(obj, indent=2) + "\n")


# --- JSONL (corpus.jsonl) -----------------------------------------------------


def read_jsonl(path: PathLike) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.is_file():
        return []
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {target}:{line_no}: {exc}") from exc
    return records


def write_jsonl(path: PathLike, records: Iterable[dict[str, Any]]) -> None:
    text = "".join(canonical_dumps(record) + "\n" for record in records)
    atomic_write_text(path, text)


def append_jsonl(path: PathLike, record: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical_dumps(record) + "\n")


# --- Convenience wrappers -----------------------------------------------------


def load_corpus(path: PathLike) -> list[dict[str, Any]]:
    return read_jsonl(path)


def save_corpus(path: PathLike, records: Iterable[dict[str, Any]]) -> None:
    write_jsonl(path, records)


def load_state(path: PathLike) -> dict[str, Any]:
    state = read_json(path, default=None)
    return dict(DEFAULT_STATE) if state is None else state


def save_state(path: PathLike, state: dict[str, Any]) -> None:
    write_json(path, state)
