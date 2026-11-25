"""ingest: PDF text extraction, text normalization, metadata hints and section splitting."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .storage import write_json
# ---------------------------------------------------------------------------
# Text normalization (shared with evidence verification in extract)
# ---------------------------------------------------------------------------

_SOFT_HYPHEN = "\u00ad"
_HYPHEN_BREAK = re.compile(r"(\w)-\n(?=[a-z])")
_MULTISPACE = re.compile(r"[ \t\u00a0]+")


def clean_text(text: str) -> str:
    """NFKC (also resolves ligatures such as ﬁ), drop soft hyphens, join words split at line ends."""
    text = unicodedata.normalize("NFKC", text).replace(_SOFT_HYPHEN, "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1", text)
    text = "\n".join(_MULTISPACE.sub(" ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def normalize_for_match(text: str) -> str:
    """Aggressive normalization for substring checks: case-folded, all whitespace collapsed,
    hyphen line-breaks joined, typographic quotes/dashes unified."""
    text = clean_text(text).casefold()
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# PDF -> text
# ---------------------------------------------------------------------------


class PdfError(RuntimeError):
    """The PDF could not be opened or contains no extractable text."""


def read_pdf_pages(path: str | Path) -> list[str]:
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover
        raise PdfError("PyMuPDF is not installed: pip install pymupdf") from exc
    try:
        with pymupdf.open(str(path)) as doc:
            pages = [page.get_text("text") for page in doc]
    except Exception as exc:
        raise PdfError(f"Cannot read {path}: {exc}") from exc
    if not "".join(pages).strip():
        raise PdfError(f"No extractable text in {path} (scanned PDF?)")
    return pages


# ---------------------------------------------------------------------------
# Metadata hints (first pages)
# ---------------------------------------------------------------------------

_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>{}|\\^`]+)")
_ARXIV_RE = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)


def find_doi(text: str) -> str | None:
    for match in _DOI_RE.finditer(text):
        doi = match.group(1).rstrip(".,;:)]")
        if len(doi) > 8:
            return doi.lower()
    return None


def find_arxiv_id(text: str) -> str | None:
    match = _ARXIV_RE.search(text)
    return match.group(1) if match else None


# ---------------------------------------------------------------------------
# Section splitting
# ---------------------------------------------------------------------------

SECTION_PATTERNS: dict[str, str] = {
    "abstract": r"abstract",
    "introduction": r"introduction",
    "evaluation": (
        r"(?:experimental\s+)?(?:evaluation|experiments?|results?)(?:\s+and\s+(?:discussion|analysis))?"
        r"|empirical\s+(?:evaluation|study)"
        r"|experiment(?:al)?\s+(?:setups?|settings?|design)"
    ),
    "limitations": (
        r"(?:limitations?|threats\s+to\s+validity|discussions?)"
        r"(?:\s*(?:and|&)\s*(?:limitations?|threats\s+to\s+validity|discussions?|future\s+work))*"
    ),
    "conclusion": r"(?:conclusions?|concluding\s+remarks)(?:\s+and\s+future\s+(?:work|directions))?",
}
CORE_SECTIONS = ("abstract", "introduction", "evaluation", "limitations", "conclusion")
# Sections whose parts may be scattered (e.g. "Experiment Setup" ... "Results", several "Discussion"s):
# every occurrence is appended instead of keeping only the first.
MERGEABLE_SECTIONS = ("introduction", "evaluation", "limitations", "conclusion")

_NUM_PREFIX = r"^\s*(?:(?:\d+(?:\.\d+)*\.?|[IVX]+\.|[A-Z]\.)\s+)?"
_KNOWN_HEADINGS = {
    name: re.compile(_NUM_PREFIX + "(?:" + pat + r")\s*[:.\u2014\-]?\s*$", re.I)
    for name, pat in SECTION_PATTERNS.items()
}
_REFERENCES = re.compile(_NUM_PREFIX + r"(?:references|bibliography)\s*$", re.I)
_GENERIC_HEADING = re.compile(r"^\s*(?:\d+\.?|[IVX]{1,5}\.)\s+[A-Z][^\n]{1,70}$")
# Numbered subsections such as 5.1 or 6.2.3 do not end their parent section.
_SUBSECTION = re.compile(r"^\s*\d+\.\d+")


def _heading_kind(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return None
    for name, pattern in _KNOWN_HEADINGS.items():
        if pattern.match(stripped):
            return name
    if _REFERENCES.match(stripped):
        return "references"
    return None


@dataclass
class ParsedDocument:
    sections: dict[str, str] = field(default_factory=dict)
    body: str = ""  # whole text before the reference list
    section_parse: str = "failed"  # ok | partial | failed
    abstract_guessed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "sections": self.sections,
            "body": self.body,
            "section_parse": self.section_parse,
            "abstract_guessed": self.abstract_guessed,
        }


def _looks_like_heading_text(line: str) -> bool:
    stripped = line.strip()
    return (
        0 < len(stripped) <= 60
        and stripped[0].isupper()
        and not stripped.endswith((".", ",", ";", ":"))
        and len(stripped.split()) <= 8
    )


def _join_split_headings(lines: list[str]) -> list[str]:
    """Some layouts put the section number and title on separate lines ("1" / "INTRODUCTION")."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        is_number = re.fullmatch(r"\s*(?:\d{1,2}\.?|[IVX]{1,5}\.)\s*", lines[i])
        if is_number and i + 1 < len(lines) and (
            _heading_kind(lines[i + 1]) or _looks_like_heading_text(lines[i + 1])
        ):
            out.append(f"{lines[i].strip()} {lines[i + 1].strip()}")
            i += 2
        else:
            out.append(lines[i])
            i += 1
    return out


def _boundary_flags(lines: list[str], kinds: list[str | None], end: int) -> list[bool]:
    """Which lines end the current section. Known headings always do. A numbered line counts as a
    top-level heading only if its number follows the previous top-level number (+1 or +2), which keeps
    table rows such as "50 Number of bugs" or "9 Closure" from being mistaken for section titles."""
    flags = [False] * len(lines)
    last = 0
    for i in range(min(end, len(lines))):
        stripped = lines[i].strip()
        top_level = re.match(r"^(\d{1,2})\.?\s", stripped)
        if kinds[i]:
            flags[i] = True
            if top_level and not _SUBSECTION.match(stripped):
                last = int(top_level.group(1))
        elif _GENERIC_HEADING.match(stripped) and not _SUBSECTION.match(stripped):
            if not top_level:  # roman numeral headings are not sequence-checked
                flags[i] = True
            elif last < int(top_level.group(1)) <= last + 2:
                flags[i] = True
                last = int(top_level.group(1))
    return flags


def split_sections(text: str, *, max_section_chars: int = 30000) -> ParsedDocument:
    """Split cleaned text into canonical sections. A known heading (case-insensitive, optionally
    numbered) opens a section; the next known or top-level numbered heading closes it."""
    lines = _join_split_headings(text.split("\n"))
    kinds = [_heading_kind(line) for line in lines]

    ref_idx = None
    for idx in range(len(lines) - 1, -1, -1):  # last "References" heading (skips a ToC mention)
        if kinds[idx] == "references":
            ref_idx = idx
            break
    end = ref_idx if ref_idx is not None else len(lines)
    body = "\n".join(lines[:end]).strip()
    boundary = _boundary_flags(lines, kinds, end)

    sections: dict[str, str] = {}
    idx = 0
    while idx < end:
        kind = kinds[idx]
        if kind and kind != "references" and (kind not in sections or kind in MERGEABLE_SECTIONS):
            j = idx + 1
            while j < end and not boundary[j]:
                j += 1
            content = "\n".join(lines[idx + 1 : j]).strip()
            if content:
                merged = f"{sections[kind]}\n\n{content}" if kind in sections else content
                sections[kind] = merged[:max_section_chars]
            idx = j
        else:
            idx += 1

    guessed = False
    if "abstract" not in sections and "introduction" in sections:
        intro_idx = next(i for i in range(end) if kinds[i] == "introduction")
        head = "\n".join(lines[:intro_idx]).strip()
        if len(head) > 200:  # text before the introduction: title, authors, abstract
            sections["abstract"] = head[-3000:]
            guessed = True

    found = [s for s in CORE_SECTIONS if s in sections]
    if "introduction" in found and len(found) >= 3:
        status = "ok"
    elif found:
        status = "partial"
    else:
        status = "failed"
    return ParsedDocument(sections=sections, body=body, section_parse=status, abstract_guessed=guessed)


# ---------------------------------------------------------------------------
# One PDF -> full-text record
# ---------------------------------------------------------------------------


@dataclass
class IngestedPdf:
    citekey: str
    pdf_name: str
    n_pages: int
    doi: str | None
    arxiv_id: str | None
    first_pages: str
    parsed: ParsedDocument
    n_chars: int

    def to_fulltext_dict(self) -> dict[str, Any]:
        return {
            "citekey": self.citekey,
            "pdf": self.pdf_name,
            "n_pages": self.n_pages,
            "n_chars": self.n_chars,
            "doi": self.doi,
            "arxiv_id": self.arxiv_id,
            **self.parsed.to_dict(),
        }


def citekey_from_path(path: str | Path) -> str:
    """Citekeys compare case-insensitively (Windows/Linux file systems differ)."""
    return Path(path).stem.lower()


def ingest_pdf(path: str | Path) -> IngestedPdf:
    pages = read_pdf_pages(path)
    cleaned = [clean_text(p) for p in pages]
    first_pages = "\n".join(cleaned[:2])
    text = "\n\n".join(cleaned)
    return IngestedPdf(
        citekey=citekey_from_path(path),
        pdf_name=Path(path).name,
        n_pages=len(pages),
        doi=find_doi(first_pages),
        arxiv_id=find_arxiv_id(first_pages),
        first_pages=first_pages,
        parsed=split_sections(text),
        n_chars=len(text),
    )


TRUNCATION_MARK = "\n[... truncated ...]"
# Always kept whole (they hold what the authors admit and conclude); only if they alone exceed the
# budget are they cut. The remaining budget is shared by the shrinkable sections below.
PROTECTED_SECTIONS = ("abstract", "limitations", "conclusion")
SHRINKABLE_SECTIONS = ("introduction", "evaluation")


@dataclass(frozen=True)
class ExtractionText:
    text: str
    used_fallback: bool
    truncated: tuple[str, ...] = ()


def _section_block(name: str, content: str) -> str:
    return f"## {name.upper()}\n{content}"


def _shrink(content: str, budget: int) -> str:
    if len(content) <= budget:
        return content
    keep = max(0, budget - len(TRUNCATION_MARK))
    return content[:keep].rstrip() + TRUNCATION_MARK


def _allocate(lengths: dict[str, int], total: int) -> dict[str, int]:
    """Equal shares of `total`; a section shorter than its share keeps its length and the unused
    part is redistributed to the longer ones."""
    alloc: dict[str, int] = {}
    remaining = dict(lengths)
    budget = max(0, total)
    while remaining:
        share = budget // len(remaining)
        small = {k: v for k, v in remaining.items() if v <= share}
        if not small:
            alloc.update({k: share for k in remaining})
            break
        for key, length in small.items():
            alloc[key] = length
            budget -= length
            del remaining[key]
    return alloc


def build_extraction_text(fulltext: dict[str, Any], *, max_chars: int) -> ExtractionText:
    """Text sent to the model for one paper, within max_chars.

    Protected sections (abstract, limitations, conclusion) are included whole. The leftover budget is
    shared by introduction and evaluation (equal shares; a short one frees budget for the other) and
    only those two are cut, from their end, when they do not fit. Only if the protected sections alone
    exceed the budget are they shortened too. If section parsing failed, the truncated body
    (references excluded) is used instead."""
    if fulltext.get("section_parse") == "failed":
        return ExtractionText(str(fulltext.get("body", ""))[:max_chars], True)
    sections: dict[str, str] = fulltext.get("sections", {})
    present = [n for n in CORE_SECTIONS if sections.get(n, "").strip()]
    fixed = {n: len(_section_block(n, "")) + 2 for n in present}  # "## NAME\n" plus the "\n\n" separator
    protected = {n: len(sections[n]) for n in present if n in PROTECTED_SECTIONS}
    shrinkable = {n: len(sections[n]) for n in present if n in SHRINKABLE_SECTIONS}

    room = max_chars - sum(fixed.values())
    if sum(protected.values()) <= room:
        alloc = dict(protected)
        alloc.update(_allocate(shrinkable, room - sum(protected.values())))
    else:
        alloc = _allocate(protected, room)
        alloc.update({n: 0 for n in shrinkable})

    parts: list[str] = []
    truncated: list[str] = []
    for name in present:
        content, limit = sections[name], alloc[name]
        if len(content) > limit:
            if limit < len(TRUNCATION_MARK) + 50:  # no meaningful room left: leave the section out
                truncated.append(name)
                continue
            content = _shrink(content, limit)
            truncated.append(name)
        parts.append(_section_block(name, content))
    return ExtractionText("\n\n".join(parts), False, tuple(truncated))


def select_text_for_extraction(
    fulltext: dict[str, Any], *, max_chars: int, sections: tuple[str, ...] = CORE_SECTIONS
) -> tuple[str, bool]:
    """Return (text, used_fallback); see build_extraction_text."""
    built = build_extraction_text(fulltext, max_chars=max_chars)
    return built.text, built.used_fallback


# ---------------------------------------------------------------------------
# ingest: PDFs -> full-text files + corpus records
# ---------------------------------------------------------------------------


@dataclass
class IngestReport:
    ingested: list[str] = field(default_factory=list)
    unmatched_pdfs: list[str] = field(default_factory=list)
    title_matched: list[tuple[str, str]] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    records_without_pdf: list[str] = field(default_factory=list)
    parse_status: dict[str, str] = field(default_factory=dict)


def _title_tokens(title: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", title.casefold()) if len(t) >= 3}


def _match_record_by_title(
    pdf: IngestedPdf, records: list[dict[str, Any]], *, threshold: float = 0.9
) -> dict[str, Any] | None:
    """Fallback when the file name is not a known citekey: the record whose title words (almost)
    all appear in the first pages, if exactly one qualifies."""
    page_tokens = _title_tokens(pdf.first_pages)
    hits = []
    for rec in records:
        toks = _title_tokens(rec.get("title", ""))
        if len(toks) >= 3 and len(toks & page_tokens) / len(toks) >= threshold:
            hits.append(rec)
    return hits[0] if len(hits) == 1 else None


def ingest_into_corpus(
    records: list[dict[str, Any]],
    pdf_dir: str | Path,
    fulltext_dir: str | Path,
    *,
    base_dir: str | Path,
    progress: Any = lambda _m: None,
) -> tuple[list[dict[str, Any]], IngestReport]:
    """Extract every PDF in pdf_dir, store sections under fulltext_dir/<citekey>.json and update the
    matching corpus record (source=full-text, text_path, section_parse; fills a missing abstract)."""
    by_key = {r["citekey"].lower(): r for r in records}
    report = IngestReport()
    matched_keys: set[str] = set()
    for pdf_path in sorted(Path(pdf_dir).glob("*.pdf")):
        try:
            pdf = ingest_pdf(pdf_path)
        except PdfError as exc:
            report.failed.append((pdf_path.name, str(exc)))
            continue
        record = by_key.get(pdf.citekey)
        if record is None:
            record = _match_record_by_title(pdf, records)
            if record is None:
                report.unmatched_pdfs.append(pdf_path.name)
                continue
            report.title_matched.append((pdf_path.name, record["citekey"]))
        key = record["citekey"].lower()
        matched_keys.add(key)
        target = Path(fulltext_dir) / f"{key}.json"
        payload = pdf.to_fulltext_dict()
        payload["citekey"] = key
        write_json(target, payload)
        record["source"] = "full-text"
        record["section_parse"] = pdf.parsed.section_parse
        try:
            record["text_path"] = target.resolve().relative_to(Path(base_dir).resolve()).as_posix()
        except ValueError:
            record["text_path"] = str(target)
        pdf_abstract = pdf.parsed.sections.get("abstract")
        if record.get("abstract_missing") and pdf_abstract and not pdf.parsed.abstract_guessed:
            record.update(
                abstract=" ".join(pdf_abstract.split())[:3000], abstract_source="pdf", abstract_missing=False
            )
        report.ingested.append(key)
        report.parse_status[key] = pdf.parsed.section_parse
        progress(f"{key}: {pdf.parsed.section_parse}, {pdf.n_pages}p")
    report.records_without_pdf = sorted(k for k in by_key if k not in matched_keys)
    return records, report
