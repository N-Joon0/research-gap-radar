"""obsidian_adapter: notes with a tool-managed block, frontmatter helpers, dashboard.

Rule: the tool only ever rewrites the text BETWEEN the two markers of a note it manages. Everything
outside (frontmatter, "## My Thoughts", anything the user adds) is left byte-identical. The single
exception is `decision_processed`, one frontmatter key of a recommendation note that sync-decisions
flips after it has read the user's decision.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .config import Interests
from .storage import atomic_write_text

MARKER_START = "<!-- gap-radar:start -->"
MARKER_END = "<!-- gap-radar:end -->"
USER_SECTION = "## My Thoughts\n\n"

INBOX_DIR = "00_Inbox"
LITERATURE_DIR = "10_Literature"
REPORTS_DIR = "reports"
DASHBOARD_FILE = "00_Dashboard.md"

CREATED, UPDATED, UNCHANGED = "created", "updated", "unchanged"
SKIPPED_UNMANAGED, SKIPPED_MALFORMED = "skipped_unmanaged", "skipped_malformed"


# ---------------------------------------------------------------------------
# Frontmatter
# ---------------------------------------------------------------------------

_FRONTMATTER = re.compile(r"\A---[ \t]*\n(.*?\n)?---[ \t]*(?:\n|\Z)", re.DOTALL)


def render_frontmatter(data: dict[str, Any]) -> str:
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False)
    return f"---\n{body}---\n"


def parse_frontmatter(text: str) -> dict[str, Any]:
    match = _FRONTMATTER.match(text)
    if not match:
        return {}
    try:
        data = yaml.safe_load(match.group(1) or "")
    except yaml.YAMLError:
        return {}
    return data if isinstance(data, dict) else {}


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)  # JSON strings/lists are valid YAML flow values


def set_frontmatter_value(text: str, key: str, value: Any) -> str:
    """Set one frontmatter key, touching only that line (comments and other keys stay as they are)."""
    match = _FRONTMATTER.match(text)
    if not match:
        raise ValueError("note has no frontmatter")
    inner = match.group(1) or ""
    line = f"{key}: {_yaml_scalar(value)}\n"
    pattern = re.compile(rf"^{re.escape(key)}[ \t]*:.*\n?", re.MULTILINE)
    new_inner = pattern.sub(line, inner, count=1) if pattern.search(inner) else inner + line
    start, end = match.span(1) if match.group(1) is not None else (4, 4)  # "---\n---" has no inner text
    return text[:start] + new_inner + text[end:]


# ---------------------------------------------------------------------------
# Managed block
# ---------------------------------------------------------------------------


def managed_block(content: str) -> str:
    return f"{MARKER_START}\n{content.strip()}\n{MARKER_END}"


def find_managed_span(text: str) -> tuple[int, int] | None:
    """(start, end) of the marker block including both markers; None if absent or not well-formed
    (exactly one start before exactly one end)."""
    if text.count(MARKER_START) != 1 or text.count(MARKER_END) != 1:
        return None
    start, end = text.index(MARKER_START), text.index(MARKER_END)
    return (start, end + len(MARKER_END)) if start < end else None


def upsert_note(
    path: str | Path,
    content: str,
    *,
    frontmatter: dict[str, Any] | None = None,
    user_section: str = USER_SECTION,
) -> str:
    """Create the note, or replace only its managed block. Returns the status constant.

    A note that exists without (well-formed) markers is not ours to rewrite: it is left untouched."""
    target = Path(path)
    block = managed_block(content)
    if not target.exists():
        head = render_frontmatter(frontmatter) if frontmatter else ""
        atomic_write_text(target, f"{head}{block}\n\n{user_section}")
        return CREATED
    text = target.read_text(encoding="utf-8")
    span = find_managed_span(text)
    if span is None:
        return SKIPPED_MALFORMED if MARKER_START in text or MARKER_END in text else SKIPPED_UNMANAGED
    new_text = text[: span[0]] + block + text[span[1] :]
    if new_text == text:
        return UNCHANGED
    atomic_write_text(target, new_text)
    return UPDATED


def read_frontmatter(path: str | Path) -> dict[str, Any]:
    return parse_frontmatter(Path(path).read_text(encoding="utf-8"))


def set_note_frontmatter_value(path: str | Path, key: str, value: Any) -> None:
    target = Path(path)
    atomic_write_text(target, set_frontmatter_value(target.read_text(encoding="utf-8"), key, value))


# ---------------------------------------------------------------------------
# Literature notes (10_Literature/<citekey>.md)
# ---------------------------------------------------------------------------


def _inline(key: str, value: Any) -> str:
    """Dataview inline field (`key:: a, b`); a comma separated value is read as a list by Dataview."""
    if isinstance(value, list):
        value = ", ".join(str(v) for v in value)
    return f"{key}:: {value}" if str(value).strip() else f"{key}::"


def literature_block(record: dict[str, Any], interests: Interests) -> str:
    fields = record.get("fields") or {}
    lines = [
        f"# {record.get('title', record['citekey'])}",
        "",
        # citekey, title and year live in the frontmatter (Dataview reads those too): no duplicates here
        _inline("venue", record.get("venue") or ""),
        _inline("dataset", record.get("dataset") or ""),
        _inline("source", record.get("source") or ""),
    ]
    if record.get("doi"):
        lines.append(_inline("doi", record["doi"]))
    if record.get("authors"):
        lines.append(_inline("authors", "; ".join(record["authors"])))
    for f in interests.extraction_fields:
        value = fields.get(f.name, [])
        lines.append(_inline(f.name, "" if value == "not_stated" else value))
    lines += ["", "## Limitations (stated by the authors)", ""]
    limitations = record.get("limitations") or []
    for lim in limitations:
        mark = "verified" if lim.get("verified") else "UNVERIFIED quote"
        quote = f' "{lim["evidence"]}"' if lim.get("evidence") else ""
        lines.append(f"- {lim['text']} ({mark}, {lim.get('section') or '?'}){quote}")
    if not limitations:
        lines.append("- none extracted")
    lines += ["", "## Abstract", "", (record.get("abstract") or "(missing)").strip()]
    return "\n".join(lines)


def literature_frontmatter(record: dict[str, Any]) -> dict[str, Any]:
    """Written once. status and rating are yours to change; the tool never touches frontmatter again."""
    return {
        "citekey": record["citekey"],
        "title": record.get("title", ""),
        "year": record.get("year"),
        "status": "unread",
        "rating": 0,
    }


def write_literature_note(vault: str | Path, record: dict[str, Any], interests: Interests) -> tuple[Path, str]:
    path = Path(vault) / LITERATURE_DIR / f"{record['citekey']}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    status = upsert_note(path, literature_block(record, interests), frontmatter=literature_frontmatter(record))
    return path, status


# ---------------------------------------------------------------------------
# Reports (reports/<name>.md)
# ---------------------------------------------------------------------------


def write_report_note(vault: str | Path, name: str, markdown: str, *, kind: str, date: str) -> tuple[Path, str]:
    path = Path(vault) / REPORTS_DIR / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    status = upsert_note(path, markdown, frontmatter={"type": kind, "date": date})
    return path, status


# ---------------------------------------------------------------------------
# Dashboard (00_Dashboard.md): Dataview Literature Matrix, columns come from interests.yaml
# ---------------------------------------------------------------------------


def dashboard_block(interests: Interests) -> str:
    columns = ", ".join(["year", "dataset", "source", *[f.name for f in interests.extraction_fields]])
    return "\n".join(
        [
            "# Literature dashboard",
            "",
            "Requires the Dataview plugin. The columns follow `extraction_fields` in interests.yaml.",
            "",
            "## Literature matrix",
            "",
            "```dataview",
            f"TABLE {columns}",
            f'FROM "{LITERATURE_DIR}"',
            "WHERE citekey",
            "SORT year DESC",
            "```",
            "",
            "## Papers still unread",
            "",
            "```dataview",
            "TABLE year, dataset",
            f'FROM "{LITERATURE_DIR}"',
            'WHERE status = "unread"',
            "SORT year DESC",
            "```",
            "",
            "## Pending recommendations",
            "",
            "```dataview",
            "TABLE decision, reason",
            f'FROM "{INBOX_DIR}"',
            'WHERE rec_id AND decision = "pending"',
            "```",
        ]
    )


def write_dashboard(vault: str | Path, interests: Interests) -> tuple[Path, str]:
    path = Path(vault) / DASHBOARD_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    return path, upsert_note(path, dashboard_block(interests), user_section="## My notes\n\n")


# ---------------------------------------------------------------------------
# Recommendation notes (00_Inbox/Rec_YYYY-MM-DD.md): the decision UI
# ---------------------------------------------------------------------------


def recommendation_block(rec: dict[str, Any]) -> str:
    paper = rec["paper"]
    related = ", ".join(f"`{k}`" for k in rec.get("related_citekeys", [])) or "none"
    lines = [
        f"# Recommendation: {paper['title']}",
        "",
        f"- link: {paper.get('url') or paper['id']}",
        f"- year: {paper.get('year') or '?'} | relevance score: {rec.get('score', '?')}/10",
        f"- related papers in my corpus: {related}",
        "",
        "## Summary",
        "",
        rec.get("summary") or "(none)",
        "",
        "## Why it may matter to me",
        "",
        rec.get("why_relevant") or rec.get("reason") or "(none)",
        "",
        "## How to decide",
        "",
        "Edit the frontmatter at the top of this note: set `decision` to `add`, `skip` or `later` "
        "(optionally `reason`: off-topic, already-known, weak, not-now), then run `gap-radar sync-decisions`.",
    ]
    return "\n".join(lines)


def write_recommendation_note(vault: str | Path, rec: dict[str, Any], *, date: str) -> Path:
    folder = Path(vault) / INBOX_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"Rec_{date}.md"
    n = 2
    while path.exists():  # a second recommendation on the same day never overwrites the first
        path = folder / f"Rec_{date}-{n}.md"
        n += 1
    upsert_note(
        path,
        recommendation_block(rec),
        frontmatter={
            "rec_id": rec["rec_id"],
            "paper_id": rec["paper"]["id"],
            "decision": "pending",
            "reason": "",
            "decision_processed": False,
        },
    )
    return path


@dataclass(frozen=True)
class RecommendationNote:
    path: Path
    rec_id: str
    decision: str
    reason: str
    processed: bool


def read_recommendation_notes(vault: str | Path) -> list[RecommendationNote]:
    notes: list[RecommendationNote] = []
    folder = Path(vault) / INBOX_DIR
    for path in sorted(folder.glob("Rec_*.md")) if folder.is_dir() else []:
        fm = read_frontmatter(path)
        if not fm.get("rec_id"):
            continue
        notes.append(
            RecommendationNote(
                path=path,
                rec_id=str(fm["rec_id"]),
                decision=str(fm.get("decision") or "pending").strip().lower(),
                reason=str(fm.get("reason") or "").strip().lower(),
                processed=bool(fm.get("decision_processed")),
            )
        )
    return notes


def mark_note_processed(path: str | Path) -> None:
    set_note_frontmatter_value(path, "decision_processed", True)
