"""extract: schema-driven structured extraction with code-level evidence verification.

The domain fields come from interests.yaml (`extraction_fields`); nothing here names a domain field.
Core, domain-independent parts: `limitations` with verbatim `evidence`, bibliographic data, `source`.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .config import ExtractionField, Interests
from .ingest import build_extraction_text, clean_text, normalize_for_match
from .llm_client import CacheMissError, DailyLimitExceededError, LLMError
from .storage import read_json

EXTRACT_PROMPT_VERSION = "extract-v1"
NOT_STATED = "not_stated"
MAX_LIMITATIONS = 6


class ExtractionError(ValueError):
    """The model answer could not be parsed into the expected structure."""


class LLM(Protocol):
    def generate(self, prompt: str, **kwargs: Any) -> str: ...


# ---------------------------------------------------------------------------
# Prompt (built from the field definitions)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a careful information extraction assistant for research papers. "
    "Use ONLY the paper text provided. Never use outside knowledge and never guess: if the text does "
    "not state something, say so with the designated empty value. Answer with a single JSON object."
)


def describe_field(f: ExtractionField) -> str:
    if f.type == "multi_select":
        rule = f"a JSON array containing zero or more of: {json.dumps(list(f.values), ensure_ascii=False)}"
    elif f.type == "single_select":
        rule = f'one of {json.dumps(list(f.values), ensure_ascii=False)}, or "{NOT_STATED}"'
    else:
        rule = "a JSON array of short names copied as written in the text (empty array if none)"
    if f.type == "multi_select":
        rule += "; use [] if the text does not state it"
    desc = f" ({f.description})" if f.description else ""
    return f'- "{f.name}"{desc}: {rule}'


def build_prompt(interests: Interests, *, title: str, source_label: str, text: str) -> str:
    fields = "\n".join(describe_field(f) for f in interests.extraction_fields) or "- (no domain fields)"
    domain = interests.profile_name or "the given research area"
    return (
        f"Research area: {domain}. {interests.profile_description}\n\n"
        f"Paper title: {title}\n"
        f"Text provided ({source_label}); section names appear as '## NAME' lines:\n"
        f"<paper>\n{text}\n</paper>\n\n"
        "Return a JSON object with exactly two keys.\n"
        '1. "fields": an object with these keys:\n'
        f"{fields}\n"
        f'2. "limitations": an array of at most {MAX_LIMITATIONS} objects describing limitations, threats '
        "to validity, or unsolved problems that the AUTHORS THEMSELVES state in the text. Each object has:\n"
        '   - "text": a short paraphrase of the limitation (one sentence);\n'
        '   - "evidence": ONE sentence copied VERBATIM from the paper text above (no edits, no '
        "ellipses, no merging of sentences);\n"
        '   - "section": the section name the sentence appears under (e.g. "LIMITATIONS").\n'
        "   Use an empty array if the text states no limitations. Do not infer limitations the authors do "
        "not state.\n"
    )


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def load_json_object(text: str) -> dict[str, Any]:
    """Parse a model answer into a JSON object (tolerates code fences and surrounding prose)."""
    body = _FENCE.sub("", text.strip()).strip()
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        start, end = body.find("{"), body.rfind("}")
        if start < 0 or end <= start:
            raise ExtractionError("no JSON object in the model answer") from None
        try:
            data = json.loads(body[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ExtractionError(f"invalid JSON in the model answer: {exc}") from exc
    if not isinstance(data, dict):
        raise ExtractionError("the model answer must be a JSON object")
    return data


def parse_response(text: str) -> dict[str, Any]:
    data = load_json_object(text)
    if not isinstance(data.get("fields", {}), dict):
        raise ExtractionError("answer must be an object with a 'fields' object")
    if not isinstance(data.get("limitations", []), list):
        raise ExtractionError("'limitations' must be an array")
    return data


# ---------------------------------------------------------------------------
# Verification (pure code, no LLM)
# ---------------------------------------------------------------------------


@dataclass
class Verification:
    limitations_total: int = 0
    limitations_verified: int = 0
    values_checked: int = 0
    values_verified: int = 0
    unverified_values: list[dict[str, str]] = field(default_factory=list)
    invalid_values: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "limitations_total": self.limitations_total,
            "limitations_verified": self.limitations_verified,
            "values_checked": self.values_checked,
            "values_verified": self.values_verified,
            "unverified_values": self.unverified_values,
            "invalid_values": self.invalid_values,
        }


def mentioned_in(text_norm: str, text_clean: str, value: str, aliases: tuple[str, ...] = ()) -> bool:
    """Does the value (or an alias) occur as a whole word/phrase in the source text? Very short
    candidates (<= 2 chars, e.g. "C") are matched case-sensitively to avoid false hits."""
    for cand in (value, *aliases):
        cand = cand.strip()
        if not cand:
            continue
        if len(cand) <= 2:
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(cand)}(?![A-Za-z0-9])", text_clean):
                return True
        elif re.search(rf"(?<![a-z0-9]){re.escape(normalize_for_match(cand))}(?![a-z0-9])", text_norm):
            return True
    return False


def _as_list(value: Any) -> list[str]:
    if value is None or value == NOT_STATED:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(v) for v in value if isinstance(v, (str, int, float)) and str(v).strip()]
    return []


def normalize_fields(
    raw_fields: dict[str, Any], interests: Interests, source_text: str
) -> tuple[dict[str, Any], dict[str, list[str]], Verification]:
    """Apply the field definitions: enforce allowed values, then check `verify: mention` fields
    against the source text. Returns (verified fields, rejected-by-mention values, stats)."""
    text_norm, text_clean = normalize_for_match(source_text), clean_text(source_text)
    stats = Verification()
    fields: dict[str, Any] = {}
    rejected: dict[str, list[str]] = {}
    for f in interests.extraction_fields:
        values = _as_list(raw_fields.get(f.name))
        if f.type in ("multi_select", "single_select"):
            allowed = {v.casefold(): v for v in f.values}
            kept = []
            for v in values:
                canonical = allowed.get(v.strip().casefold())
                if canonical is None:
                    stats.invalid_values.append({"field": f.name, "value": v})
                elif canonical not in kept:
                    kept.append(canonical)
            values = kept
        else:
            values = list(dict.fromkeys(v.strip() for v in values))
        if f.type == "single_select":
            values = values[:1]

        if f.verify == "mention":
            verified = []
            for v in values:
                stats.values_checked += 1
                if mentioned_in(text_norm, text_clean, v, f.aliases.get(v, ())):
                    stats.values_verified += 1
                    verified.append(v)
                else:
                    stats.unverified_values.append({"field": f.name, "value": v})
                    rejected.setdefault(f.name, []).append(v)
            values = verified

        fields[f.name] = (values[0] if values else NOT_STATED) if f.type == "single_select" else values
    return fields, rejected, stats


def verify_limitations(raw: list[Any], source_text: str, stats: Verification) -> list[dict[str, Any]]:
    """Keep well-formed items; `verified` is True iff the evidence sentence occurs verbatim in the
    source text (after NFKC / whitespace / hyphenation normalization). This proves the quote exists,
    not that `text` follows from it."""
    haystack = normalize_for_match(source_text)
    out: list[dict[str, Any]] = []
    for item in raw[:MAX_LIMITATIONS]:
        if not isinstance(item, dict) or not str(item.get("text", "")).strip():
            continue
        evidence = " ".join(str(item.get("evidence", "")).split())
        verified = bool(evidence) and normalize_for_match(evidence) in haystack
        out.append(
            {
                "text": " ".join(str(item["text"]).split()),
                "evidence": evidence,
                "section": str(item.get("section", "")).strip(),
                "verified": verified,
            }
        )
        stats.limitations_total += 1
        stats.limitations_verified += verified
    return out


# ---------------------------------------------------------------------------
# Per-record extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceText:
    text: str
    label: str
    used_fallback: bool
    truncated: tuple[str, ...] = ()

    @property
    def digest(self) -> str:
        """Hash of the exact text sent to the model; a change means the extraction input changed."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def source_text_for(record: dict[str, Any], base_dir: Path, *, max_chars: int) -> SourceText | None:
    """The text to read for a record, or None if there is nothing to read."""
    if record.get("source") == "full-text" and record.get("text_path"):
        path = Path(record["text_path"])
        fulltext = read_json(path if path.is_absolute() else base_dir / path, default=None)
        if fulltext:
            built = build_extraction_text(fulltext, max_chars=max_chars)
            if built.text.strip():
                return SourceText(built.text, "full-text sections", built.used_fallback, built.truncated)
    abstract = (record.get("abstract") or "").strip()
    if abstract and not record.get("abstract_missing"):
        return SourceText(f"## ABSTRACT\n{abstract}", "abstract only", False)
    return None


def needs_extraction(
    record: dict[str, Any],
    interests: Interests,
    model: str,
    prompt_version: str,
    *,
    input_hash: str | None = None,
) -> bool:
    """True unless the stored extraction used the same schema, model, prompt and (when a hash is
    given) the same input text as would be sent now."""
    ex = record.get("extraction") or {}
    return not (
        ex.get("status") == "ok"
        and record.get("extraction_schema_hash") == interests.schema_hash()
        and record.get("model") == model
        and ex.get("prompt_version") == prompt_version
        and ex.get("input") == record.get("source")
        and (input_hash is None or ex.get("input_hash") == input_hash)
    )


def extract_record(
    record: dict[str, Any],
    llm: LLM,
    interests: Interests,
    *,
    model: str,
    base_dir: Path,
    max_chars: int,
    prompt_version: str = EXTRACT_PROMPT_VERSION,
) -> dict[str, Any]:
    """Extract one record in place and return it. Raises LLMError / ExtractionError on failure."""
    material = source_text_for(record, base_dir, max_chars=max_chars)
    if material is None:
        record["extraction"] = {"status": "skipped", "reason": "no text (abstract_missing)"}
        return record
    text, label, fallback = material.text, material.label, material.used_fallback
    prompt = build_prompt(interests, title=record.get("title", ""), source_label=label, text=text)
    answer = llm.generate(
        prompt, system=SYSTEM_PROMPT, json_mode=True, prompt_version=prompt_version
    )
    data = parse_response(answer)

    fields, rejected, stats = normalize_fields(data.get("fields", {}), interests, text)
    limitations = verify_limitations(data.get("limitations", []), text, stats)

    record["fields"] = fields
    record["limitations"] = limitations
    record["extraction_schema_hash"] = interests.schema_hash()
    record["model"] = model
    record["extraction"] = {
        "status": "ok",
        "prompt_version": prompt_version,
        "input": record.get("source"),
        "text_chars": len(text),
        "input_hash": material.digest,
        "truncated_sections": list(material.truncated),
        "used_fallback": fallback,
        "fields_rejected": rejected,
        "verification": stats.to_dict(),
    }
    return record


@dataclass
class ExtractStats:
    extracted: int = 0
    skipped_done: int = 0
    skipped_no_text: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    stopped_early: str | None = None
    limitations_total: int = 0
    limitations_verified: int = 0
    values_checked: int = 0
    values_verified: int = 0


def run_extract(
    records: list[dict[str, Any]],
    llm: LLM,
    interests: Interests,
    *,
    model: str,
    base_dir: Path,
    max_chars: int,
    prompt_version: str = EXTRACT_PROMPT_VERSION,
    selected: Callable[[dict[str, Any]], bool] = lambda _r: True,
    force: bool = False,
    limit: int | None = None,
    on_done: Callable[[dict[str, Any]], None] = lambda _r: None,
    progress: Callable[[str], None] = lambda _m: None,
    max_consecutive_errors: int = 3,
) -> ExtractStats:
    stats = ExtractStats()
    consecutive_errors = 0
    for record in records:
        if not selected(record):
            continue
        if not force:
            material = source_text_for(record, base_dir, max_chars=max_chars)
            current_hash = material.digest if material else None
            if not needs_extraction(record, interests, model, prompt_version, input_hash=current_hash):
                stats.skipped_done += 1
                continue
        if limit is not None and stats.extracted >= limit:
            break
        key = record.get("citekey", record.get("id", "?"))
        try:
            extract_record(
                record, llm, interests, model=model, base_dir=base_dir, max_chars=max_chars,
                prompt_version=prompt_version,
            )
        except DailyLimitExceededError as exc:
            stats.stopped_early = str(exc)
            break
        except (LLMError, ExtractionError) as exc:
            if isinstance(exc, CacheMissError):
                raise
            record["extraction"] = {"status": "error", "error": str(exc)[:300]}
            stats.failed.append((key, str(exc)[:200]))
            consecutive_errors += 1
            progress(f"{key}: FAILED ({str(exc)[:80]})")
            if consecutive_errors >= max_consecutive_errors:
                stats.stopped_early = f"{consecutive_errors} consecutive errors, last: {str(exc)[:120]}"
                break
            continue
        consecutive_errors = 0
        ex = record["extraction"]
        if ex["status"] == "skipped":
            stats.skipped_no_text += 1
            progress(f"{key}: skipped ({ex['reason']})")
            continue
        v = ex["verification"]
        stats.extracted += 1
        stats.limitations_total += v["limitations_total"]
        stats.limitations_verified += v["limitations_verified"]
        stats.values_checked += v["values_checked"]
        stats.values_verified += v["values_verified"]
        progress(
            f"{key}: ok, limitations {v['limitations_verified']}/{v['limitations_total']} verified, "
            f"values {v['values_verified']}/{v['values_checked']} verified"
        )
        on_done(record)
    return stats

