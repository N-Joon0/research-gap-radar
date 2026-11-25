"""import-bib / make-bib: BibTeX parsing and writing, reference-list parsing, abstract enrichment,
deduplication and corpus record creation."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .ingest import IngestedPdf
from .scholarly_api import (
    HttpClient,
    HttpError,
    arxiv_abstract,
    crossref_by_doi,
    crossref_search,
    normalize_title,
    openalex_abstract,
    openalex_work,
    semantic_scholar_abstract,
)

Entry = dict[str, str]  # BibTeX entry: "type", "key" + lower-case field names

# ---------------------------------------------------------------------------
# BibTeX parsing / writing
# ---------------------------------------------------------------------------

_ENTRY_START = re.compile(r"@(\w+)\s*\{", re.ASCII)
_FIELD_START = re.compile(r"\s*,?\s*([A-Za-z][\w\-:]*)\s*=\s*")


def plain(value: str) -> str:
    """BibTeX field value as plain text (braces and simple escapes removed, whitespace collapsed)."""
    value = re.sub(r"\\([&%$#_{}])", r"\1", value)
    value = value.replace("{", "").replace("}", "")
    return " ".join(value.split())


def _balanced_block(text: str, start: int) -> tuple[str, int]:
    """text[start] == '{'. Returns (content without outer braces, index after the closing brace)."""
    depth, i = 0, start
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
        i += 1
    return text[start + 1 :], len(text)


def parse_bibtex(text: str) -> list[Entry]:
    entries: list[Entry] = []
    pos = 0
    while True:
        match = _ENTRY_START.search(text, pos)
        if not match:
            break
        etype = match.group(1).lower()
        body, pos = _balanced_block(text, match.end() - 1)
        if etype in ("comment", "string", "preamble"):
            continue
        key, _, rest = body.partition(",")
        entry: Entry = {"type": etype, "key": key.strip()}
        i = 0
        while True:
            fm = _FIELD_START.match(rest, i)
            if not fm:
                break
            name, i = fm.group(1).lower(), fm.end()
            if i >= len(rest):
                break
            if rest[i] == "{":
                value, i = _balanced_block(rest, i)
            elif rest[i] == '"':
                j, depth = i + 1, 0
                while j < len(rest) and not (rest[j] == '"' and depth == 0):
                    depth += {"{": 1, "}": -1}.get(rest[j], 0)
                    j += 1
                value, i = rest[i + 1 : j], j + 1
            else:
                m = re.match(r"[^,\s]+", rest[i:])
                value = m.group(0) if m else ""
                i += len(value)
            entry[name] = " ".join(value.split())
        if entry["key"]:
            entries.append(entry)
    return entries


_FIELD_ORDER = (
    "author", "title", "booktitle", "journal", "year", "volume", "number", "pages", "publisher",
    "doi", "eprint", "archiveprefix", "url", "abstract", "note",
)


def _braced(value: str) -> str:
    if value.count("{") != value.count("}"):
        value = value.replace("{", "").replace("}", "")
    return "{" + value + "}"


def format_bibtex(entries: list[Entry]) -> str:
    chunks = []
    for entry in sorted(entries, key=lambda e: e["key"]):
        names = [k for k in entry if k not in ("type", "key")]
        ordered = [f for f in _FIELD_ORDER if f in names] + sorted(n for n in names if n not in _FIELD_ORDER)
        lines = [f"@{entry['type']}{{{entry['key']},"]
        lines += [f"  {name} = {_braced(entry[name])}," for name in ordered if entry[name]]
        lines.append("}")
        chunks.append("\n".join(lines))
    return "\n\n".join(chunks) + "\n"


def split_authors(value: str) -> list[str]:
    return [plain(a) for a in re.split(r"\s+and\s+", value) if plain(a)]


# ---------------------------------------------------------------------------
# Reference-list parsing ("Authors, Title, Venue, vol, no, pages, year.")
# ---------------------------------------------------------------------------

_INITIALS = re.compile(r"^[A-Z]\.(?:[\s\-]?[A-Z]\.)*$")
_VENUE_START = re.compile(
    r"^(?:Proceedings|Proc\.|IEEE|ACM|Transactions|Journal|arXiv|Advances|Empirical|Linux|USENIX|"
    r"International|Annual|Communications|Symposium|Conference|Workshop|\d+(?:st|nd|rd|th)\b|\d{4}\s)",
)
_PAGES = re.compile(r"^\d+\s*[-\u2013:]\s*\d+(?:\s*[-\u2013:]\s*\d+)?$")


@dataclass
class ParsedRef:
    raw: str
    authors: list[str] = field(default_factory=list)
    title: str | None = None
    venue: str = ""
    year: str | None = None
    volume: str | None = None
    number: str | None = None
    pages: str | None = None
    arxiv_id: str | None = None
    url: str | None = None
    kind: str = "article"  # article | inproceedings | misc


def _strip_conj(seg: str) -> str:
    return re.sub(r"^(?:\.\.\.\s*)?(?:&|and)\s+", "", seg.strip()).strip()


def parse_reference(ref: str) -> ParsedRef:
    raw = " ".join(ref.split())
    parsed = ParsedRef(raw=raw)
    url = re.search(r"https?://\S+?(?=,|\s|$)", raw)
    parsed.url = url.group(0) if url else None
    year = re.search(r",\s*((?:19|20)\d{2})\.?\s*$", raw)
    body = raw[: year.start()] if year else raw
    parsed.year = year.group(1) if year else None
    segs = [s.strip() for s in body.split(", ") if s.strip()]

    i = 0
    others = False
    while i + 1 < len(segs) and _INITIALS.match(segs[i + 1]):
        surname = _strip_conj(segs[i])
        if segs[i].lstrip().startswith("..."):
            others = True
        parsed.authors.append(f"{surname}, {segs[i + 1]}")
        i += 2
    if not parsed.authors:  # "First Last, First Last, and First Last" or a single organisation
        for j, seg in enumerate(segs[:6]):
            if seg.startswith("and ") or " and " in seg:
                parsed.authors = [a.strip() for s in segs[: j + 1] for a in re.split(r"\s+and\s+", _strip_conj(s)) if a.strip()]
                i = j + 1
                break
        else:
            if segs:
                parsed.authors, i = [segs[0]], 1
    if others:
        parsed.authors.append("others")

    title_parts: list[str] = []
    while i < len(segs) and not _VENUE_START.match(segs[i]):
        title_parts.append(segs[i])
        i += 1
    parsed.title = ", ".join(title_parts) or None

    venue_parts: list[str] = []
    for seg in segs[i:]:
        if _PAGES.match(seg):
            parsed.pages = re.sub(r"\s*[-\u2013]\s*", "--", seg)
        elif re.fullmatch(r"\d{1,4}", seg):
            if parsed.volume is None:
                parsed.volume = seg
            elif parsed.number is None:
                parsed.number = seg
        elif not venue_parts or not (parsed.volume or parsed.pages):
            venue_parts.append(seg)
    parsed.venue = ", ".join(venue_parts)

    arxiv = re.search(r"\b(\d{4}\.\d{4,5})\b", raw) if "arxiv" in raw.lower() else None
    parsed.arxiv_id = arxiv.group(1) if arxiv else None
    if parsed.arxiv_id:
        parsed.kind = "misc"
    elif re.search(r"Proceedings|Conference|Symposium|Workshop", parsed.venue):
        parsed.kind = "inproceedings"
    return parsed


def entry_from_parsed_ref(citekey: str, ref: ParsedRef) -> Entry:
    entry: Entry = {"type": ref.kind, "key": citekey}
    if ref.authors:
        entry["author"] = " and ".join(ref.authors)
    if ref.title:
        entry["title"] = ref.title
    if ref.kind == "inproceedings" and ref.venue:
        entry["booktitle"] = ref.venue
    elif ref.kind == "article" and ref.venue:
        entry["journal"] = ref.venue
    for name in ("year", "volume", "number", "pages"):
        if getattr(ref, name):
            entry[name] = getattr(ref, name)
    if ref.arxiv_id:
        entry["eprint"], entry["archiveprefix"] = ref.arxiv_id, "arXiv"
    return entry


# ---------------------------------------------------------------------------
# Reference <-> PDF matching
# ---------------------------------------------------------------------------


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.casefold()) if len(t) >= 3 and not t.isdigit()}


def match_refs_to_pdfs(
    refs: dict[int, ParsedRef], pdfs: dict[str, IngestedPdf], *, min_score: float = 0.6
) -> tuple[dict[int, tuple[str, float, float]], list[int], list[str]]:
    """One-to-one assignment by token overlap between a reference and a PDF's first pages.
    Returns ({ref_no: (citekey, score, margin)}, unmatched ref numbers, unmatched citekeys)."""
    pdf_tokens = {ck: _tokens(p.first_pages) for ck, p in pdfs.items()}
    scores: dict[int, dict[str, float]] = {}
    for no, ref in refs.items():
        whole = _tokens(ref.raw)
        title = _tokens(ref.title) if ref.title else set()
        scores[no] = {}
        for ck, toks in pdf_tokens.items():
            s_whole = len(whole & toks) / max(1, len(whole))
            s_title = len(title & toks) / len(title) if title else s_whole
            scores[no][ck] = 0.7 * s_title + 0.3 * s_whole
    pairs = sorted(((s, no, ck) for no, row in scores.items() for ck, s in row.items()), reverse=True)
    used_refs: set[int] = set()
    used_pdfs: set[str] = set()
    matches: dict[int, tuple[str, float, float]] = {}
    for score, no, ck in pairs:
        if score < min_score:
            break
        if no in used_refs or ck in used_pdfs:
            continue
        runner_up = max((s for c, s in scores[no].items() if c != ck), default=0.0)
        matches[no] = (ck, score, score - runner_up)
        used_refs.add(no)
        used_pdfs.add(ck)
    return (
        matches,
        [no for no in refs if no not in used_refs],
        [ck for ck in pdfs if ck not in used_pdfs],
    )


def read_reference_file(path: str | Path) -> dict[int, str]:
    refs: dict[int, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*\[(\d+)\]\s*(.+)", line)
        if m:
            refs[int(m.group(1))] = m.group(2).strip()
    return refs


# ---------------------------------------------------------------------------
# Metadata + abstract enrichment
# ---------------------------------------------------------------------------


def apply_crossref(entry: Entry, message: dict[str, Any]) -> None:
    title = " ".join(((message.get("title") or [""])[0]).split())
    # Some ACM records carry only a short name ("NPEX"): keep the longer reference title then.
    if title and len(title) >= 0.8 * len(entry.get("title", "")):
        entry["title"] = title
    authors = [
        f"{a['family']}, {a['given']}" if a.get("given") else a["family"]
        for a in message.get("author") or []
        if a.get("family")
    ]
    if authors:
        entry["author"] = " and ".join(authors)
    container = " ".join(((message.get("container-title") or [""])[0]).split())
    if container:
        entry["booktitle" if entry["type"] == "inproceedings" else "journal"] = container
    for src, dst in (("volume", "volume"), ("issue", "number"), ("page", "pages")):
        if message.get(src) and not entry.get(dst):
            entry[dst] = str(message[src]).replace("-", "--") if dst == "pages" else str(message[src])
    if message.get("DOI"):
        entry["doi"] = message["DOI"].lower()
    parts = ((message.get("issued") or {}).get("date-parts") or [[None]])[0]
    if parts and parts[0] and not entry.get("year"):
        entry["year"] = str(parts[0])


def find_abstract(
    http: HttpClient, entry: Entry, warn: Callable[[str], None] = lambda _m: None
) -> tuple[str, str] | None:
    """(abstract, source) from OpenAlex (DOI, then title) -> Semantic Scholar -> arXiv. A source
    that fails (rate limit, offline) is skipped with a warning, never fatal."""
    doi = entry.get("doi") or None
    title = plain(entry.get("title", "")) or None
    arxiv_id = entry.get("eprint") or None

    def attempt(label: str, fn: Callable[[], tuple[str, str] | None]) -> tuple[str, str] | None:
        try:
            return fn()
        except HttpError as exc:
            warn(f"{entry['key']}: {label} unavailable ({exc})")
            return None

    def from_openalex() -> tuple[str, str] | None:
        work = openalex_work(http, doi=doi, title=title)
        text = openalex_abstract(work)
        return (text, "openalex") if text else None

    def from_s2() -> tuple[str, str] | None:
        hit = semantic_scholar_abstract(http, title) if title else None
        return (hit[0], "semanticscholar") if hit else None

    def from_arxiv() -> tuple[str, str] | None:
        hit = arxiv_abstract(http, arxiv_id=arxiv_id, title=title)
        return (hit[0], "arxiv") if hit else None

    sources = [("OpenAlex", from_openalex), ("arXiv", from_arxiv), ("Semantic Scholar", from_s2)]
    if not arxiv_id:  # arXiv title search is the weakest source: only use it when others fail
        sources = [sources[0], sources[2], sources[1]]
    for label, fn in sources:
        found = attempt(label, fn)
        if found:
            return found
    return None


# ---------------------------------------------------------------------------
# make-bib: reference list + PDFs -> .bib
# ---------------------------------------------------------------------------


@dataclass
class MakeBibReport:
    rows: list[dict[str, Any]] = field(default_factory=list)
    unmatched_refs: list[tuple[int, str]] = field(default_factory=list)
    unmatched_pdfs: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def build_bib_from_refs(
    refs: dict[int, str],
    pdfs: dict[str, IngestedPdf],
    http: HttpClient | None,
    *,
    progress: Callable[[str], None] = lambda _m: None,
) -> tuple[list[Entry], MakeBibReport]:
    parsed = {no: parse_reference(text) for no, text in refs.items()}
    matches, unmatched_refs, unmatched_pdfs = match_refs_to_pdfs(parsed, pdfs)
    report = MakeBibReport(
        unmatched_refs=[(no, refs[no]) for no in unmatched_refs], unmatched_pdfs=unmatched_pdfs
    )
    entries: list[Entry] = []
    for no in sorted(matches):
        ck, score, margin = matches[no]
        pdf = pdfs[ck]
        entry = entry_from_parsed_ref(ck, parsed[no])
        row: dict[str, Any] = {"ref": no, "citekey": ck, "match": round(score, 2), "margin": round(margin, 2), "flags": []}
        if pdf.doi:
            entry["doi"] = pdf.doi
        if pdf.arxiv_id and not entry.get("eprint"):
            entry["eprint"], entry["archiveprefix"] = pdf.arxiv_id, "arXiv"
        if score < 0.75 or margin < 0.1:
            row["flags"].append("low-confidence-match")

        if http is not None:
            progress(f"[{no:>2}] {ck}")
            try:
                message = (
                    crossref_by_doi(http, entry["doi"])
                    if entry.get("doi")
                    else crossref_search(http, parsed[no].raw, title=parsed[no].title)
                )
                if message:
                    apply_crossref(entry, message)
                    row["crossref"] = True
            except HttpError as exc:
                report.warnings.append(f"{ck}: Crossref unavailable ({exc})")
            found = find_abstract(http, entry, report.warnings.append)
            if found:
                entry["abstract"], row["abstract_source"] = found
        if "abstract" not in entry:
            pdf_abs = pdf.parsed.sections.get("abstract")
            if pdf_abs and not pdf.parsed.abstract_guessed:
                entry["abstract"], row["abstract_source"] = " ".join(pdf_abs.split())[:3000], "pdf"
            else:
                row["abstract_source"] = None
                row["flags"].append("abstract-missing")
        if not entry.get("doi") and not entry.get("eprint"):
            row["flags"].append("no-doi")
        if not entry.get("title"):
            row["flags"].append("no-title")
        row["doi"] = entry.get("doi")
        report.rows.append(row)
        entries.append(entry)
    return entries, report


def format_report(report: MakeBibReport, n_refs: int, n_pdfs: int) -> str:
    sources: dict[str, int] = {}
    for row in report.rows:
        sources[str(row["abstract_source"])] = sources.get(str(row["abstract_source"]), 0) + 1
    lines = [
        "# refs_generated.bib review",
        "",
        f"- references: {n_refs}, PDFs: {n_pdfs}, matched: {len(report.rows)}",
        "- abstract sources: " + ", ".join(f"{k}={v}" for k, v in sorted(sources.items())),
        "",
        "## Please check (flagged entries)",
        "",
        "| ref | citekey | match | margin | DOI | abstract | flags |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report.rows:
        if row["flags"]:
            lines.append(
                f"| {row['ref']} | {row['citekey']} | {row['match']} | {row['margin']} | "
                f"{row['doi'] or '-'} | {row['abstract_source'] or '-'} | {', '.join(row['flags'])} |"
            )
    lines += ["", "## References without a PDF (non-papers or missing)", ""]
    lines += [f"- [{no}] {text[:110]}" for no, text in report.unmatched_refs] or ["- none"]
    lines += ["", "## PDFs without a reference", ""]
    lines += [f"- {ck}" for ck in report.unmatched_pdfs] or ["- none"]
    lines += ["", "## Warnings", ""]
    lines += [f"- {w}" for w in report.warnings] or ["- none"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# import-bib: .bib -> corpus records
# ---------------------------------------------------------------------------


def record_id(entry: Entry) -> str:
    if entry.get("doi"):
        return f"doi:{entry['doi'].lower()}"
    if entry.get("eprint"):
        return f"arxiv:{entry['eprint']}"
    return "title:" + hashlib.sha1(normalize_title(plain(entry.get("title", ""))).encode()).hexdigest()[:12]


def entry_to_record(entry: Entry, *, dataset: str | None, origin: str = "bib_import") -> dict[str, Any]:
    abstract = plain(entry.get("abstract", ""))
    return {
        "id": record_id(entry),
        "citekey": entry["key"].lower(),
        "title": plain(entry.get("title", "")),
        "authors": split_authors(entry.get("author", "")),
        "year": _year_int(entry),
        "venue": plain(entry.get("booktitle") or entry.get("journal") or entry.get("publisher") or ""),
        "doi": entry.get("doi", "").lower() or None,
        "arxiv_id": entry.get("eprint") or None,
        "origin": origin,
        "dataset": dataset,
        "abstract": abstract,
        "abstract_source": "bib" if abstract else None,
        "abstract_missing": not abstract,
        "source": "abstract-only" if abstract else "title-only",
        "schema_version": 1,
    }


def _year_int(entry: Entry) -> int | None:
    m = re.search(r"(?:19|20)\d{2}", entry.get("year", ""))
    return int(m.group(0)) if m else None


def _identity_keys(record: dict[str, Any]) -> list[str]:
    keys = []
    if record.get("doi"):
        keys.append("doi:" + record["doi"].lower())
    if record.get("arxiv_id"):
        keys.append("arxiv:" + record["arxiv_id"])
    if record.get("title"):
        keys.append("title:" + normalize_title(record["title"]))
    return keys


@dataclass
class MergeStats:
    added: int = 0
    duplicates: int = 0
    filled: int = 0


def merge_records(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], MergeStats]:
    """Add records; a record matching an existing one by DOI -> arXiv ID -> normalized title is a
    duplicate: the existing record is kept and only its missing abstract is filled."""
    merged = [dict(r) for r in existing]
    index: dict[str, dict[str, Any]] = {}
    for rec in merged:
        for key in _identity_keys(rec):
            index.setdefault(key, rec)
    stats = MergeStats()
    for new in incoming:
        match = next((index[k] for k in _identity_keys(new) if k in index), None)
        if match is None:
            merged.append(new)
            for key in _identity_keys(new):
                index.setdefault(key, new)
            stats.added += 1
            continue
        stats.duplicates += 1
        if match.get("abstract_missing") and not new.get("abstract_missing"):
            for name in ("abstract", "abstract_source", "abstract_missing"):
                match[name] = new[name]
            if match.get("source") == "title-only":
                match["source"] = "abstract-only"
            stats.filled += 1
    return merged, stats


def enrich_missing_abstracts(
    entries: list[Entry], http: HttpClient, warn: Callable[[str], None] = lambda _m: None
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in entries:
        if plain(entry.get("abstract", "")):
            continue
        found = find_abstract(http, entry, warn)
        if found:
            entry["abstract"] = found[0]
            counts[found[1]] = counts.get(found[1], 0) + 1
        else:
            counts["missing"] = counts.get("missing", 0) + 1
    return counts
