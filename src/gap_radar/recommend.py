"""recommend / decide / sync-decisions: an on-demand recommendation queue with WIP = 1.

At most one recommendation is pending at a time. While one is pending, `recommend` makes no network
and no LLM call. A decision (add / skip / later) starts the cooldown; `later` hides the paper for
`later_days`. Past decisions are shown to the model as feedback. With a candidate pool file the
queue is bypassed completely (evaluation mode): nothing is read from or written to the real state.
"""

from __future__ import annotations

import re
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Protocol

from .analyze import AnalysisError, _as_str_list, _one_line, _parse
from .config import ConfigError, Interests
from .obsidian_adapter import mark_note_processed, read_recommendation_notes
from .scholarly_api import HttpClient, title_similarity
from .storage import load_state, read_jsonl

RECOMMEND_PROMPT_VERSION = "recommend-v1"
DECISIONS = ("add", "skip", "later")
REASON_TAGS = ("off-topic", "already-known", "weak", "not-now")
FEEDBACK_LIMIT = 10
ABSTRACT_CHARS = 1200
CORPUS_INDEX_LIMIT = 60

STATUS_PENDING = "pending"
STATUS_COOLDOWN = "cooldown"
STATUS_NO_CANDIDATES = "no_candidates"
STATUS_RECOMMENDED = "recommended"
STATUS_POOL_RANKED = "pool_ranked"


class DecisionError(ValueError):
    """The decision cannot be applied (nothing pending, wrong id, bad tag)."""


class LLM(Protocol):
    def generate(self, prompt: str, **kwargs: Any) -> str: ...


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def empty_state() -> dict[str, Any]:
    return {"schema_version": 1, "pending": None, "last_decision_at": None, "history": []}


def load_queue_state(path: str | Path) -> dict[str, Any]:
    state = load_state(path)
    for key, default in empty_state().items():
        state.setdefault(key, default)
    return state


def _iso(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Candidates: arXiv or a pool file
# ---------------------------------------------------------------------------

_ATOM = {"a": "http://www.w3.org/2005/Atom"}


def arxiv_search_url(interests: Interests, max_results: int) -> str:
    keywords: list[str] = []
    for topic in sorted(interests.topics, key=lambda t: (-t.weight, t.name)):
        keywords += [k for k in topic.keywords if k not in keywords]
    parts = []
    if interests.arxiv_categories:
        parts.append("(" + " OR ".join(f"cat:{c}" for c in interests.arxiv_categories) + ")")
    if keywords:
        parts.append("(" + " OR ".join(f'all:"{k}"' for k in keywords[:12]) + ")")
    if not parts:
        raise ConfigError("interests.yaml needs arxiv_categories or topic keywords to search arXiv")
    query = urllib.parse.quote(" AND ".join(parts), safe="")
    return (
        f"https://export.arxiv.org/api/query?search_query={query}"
        f"&sortBy=submittedDate&sortOrder=descending&max_results={max_results}"
    )


def parse_arxiv_feed(xml_text: str) -> list[dict[str, Any]]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise AnalysisError(f"invalid arXiv response: {exc}") from exc
    out = []
    for entry in root.findall("a:entry", _ATOM):
        raw_id = (entry.findtext("a:id", "", _ATOM) or "").rsplit("/abs/", 1)[-1]
        arxiv_id = re.sub(r"v\d+$", "", raw_id)
        summary = " ".join((entry.findtext("a:summary", "", _ATOM) or "").split())
        if not arxiv_id or not summary:
            continue
        published = entry.findtext("a:published", "", _ATOM) or ""
        out.append(
            {
                "id": f"arxiv:{arxiv_id}",
                "title": " ".join((entry.findtext("a:title", "", _ATOM) or "").split()),
                "abstract": summary,
                "year": int(published[:4]) if published[:4].isdigit() else None,
                "authors": [
                    " ".join((a.findtext("a:name", "", _ATOM) or "").split())
                    for a in entry.findall("a:author", _ATOM)
                ],
                "url": f"https://arxiv.org/abs/{arxiv_id}",
            }
        )
    return out


def fetch_arxiv_candidates(http: HttpClient, interests: Interests, max_results: int = 50) -> list[dict[str, Any]]:
    text = http.get_text(arxiv_search_url(interests, max_results))
    return parse_arxiv_feed(text) if text else []


def load_pool(path: str | Path) -> list[dict[str, Any]]:
    """Candidate pool JSONL: id (optional), title, abstract, year/authors/url (optional). Other keys
    (e.g. a gold `label`) are kept on the candidate but never shown to the model."""
    rows = read_jsonl(path)
    pool = []
    for i, row in enumerate(rows, start=1):
        if not str(row.get("title", "")).strip() or not str(row.get("abstract", "")).strip():
            raise ConfigError(f"pool entry {i} needs a title and an abstract")
        pool.append({**row, "id": str(row.get("id") or f"pool:{i}")})
    if not pool:
        raise ConfigError(f"candidate pool {path} is empty")
    return pool


# ---------------------------------------------------------------------------
# Filtering and pre-selection
# ---------------------------------------------------------------------------


def _blocked_ids(state: dict[str, Any], now: datetime) -> set[str]:
    blocked = set()
    for h in state["history"]:
        if h["decision"] in ("add", "skip"):
            blocked.add(h["paper_id"])
        elif h["decision"] == "later" and datetime.fromisoformat(h["later_until"]) > now:
            blocked.add(h["paper_id"])
    return blocked


def filter_candidates(
    candidates: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
    state: dict[str, Any],
    now: datetime,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Drop what is already in the corpus (same arXiv id / DOI / near-identical title) and what a past
    decision hides. Deterministic."""
    blocked = _blocked_ids(state, now)
    known_ids = {f"arxiv:{r['arxiv_id']}" for r in corpus if r.get("arxiv_id")} | {
        f"doi:{r['doi']}" for r in corpus if r.get("doi")
    }
    known_titles = [r["title"] for r in corpus if r.get("title")]
    kept, dropped = [], {"in_corpus": 0, "decided": 0}
    for cand in candidates:
        if cand["id"] in blocked:
            dropped["decided"] += 1
        elif cand["id"] in known_ids or any(title_similarity(cand["title"], t) >= 0.9 for t in known_titles):
            dropped["in_corpus"] += 1
        else:
            kept.append(cand)
    return kept, dropped


def keyword_score(cand: dict[str, Any], interests: Interests) -> float:
    text = f"{cand['title']} {cand['abstract']}".casefold()
    return sum(t.weight * sum(1 for k in t.keywords if k.casefold() in text) for t in interests.topics)


def preselect(cands: list[dict[str, Any]], interests: Interests, limit: int) -> list[dict[str, Any]]:
    """Cheap, deterministic cut before the LLM call (by topic keywords; ties by id)."""
    if len(cands) <= limit:
        return sorted(cands, key=lambda c: c["id"])
    ranked = sorted(cands, key=lambda c: (-keyword_score(c, interests), c["id"]))
    return sorted(ranked[:limit], key=lambda c: c["id"])


# ---------------------------------------------------------------------------
# Prompt / validation
# ---------------------------------------------------------------------------

RECOMMEND_SYSTEM = (
    "You are a research paper triage assistant. Rank candidate papers by how useful they are for the "
    "researcher described below. Use ONLY the candidates, the corpus list and the past decisions given."
)


def corpus_index(corpus: list[dict[str, Any]]) -> list[str]:
    rows = sorted(f"{r['citekey']} | {r.get('title', '')}" for r in corpus if r.get("citekey"))
    return rows[:CORPUS_INDEX_LIMIT]


def feedback_lines(state: dict[str, Any]) -> list[str]:
    lines = []
    for h in state["history"][-FEEDBACK_LIMIT:]:
        reason = f" ({h['reason']})" if h.get("reason") else ""
        lines.append(f"- {h['decision'].upper()}{reason} | {h.get('title', '')}")
    return lines


def build_recommend_prompt(
    context: str,
    interests: Interests,
    candidates: list[dict[str, Any]],
    index: list[str],
    feedback: list[str],
) -> str:
    papers = "\n".join(
        f"{c['id']} | {c['title']} | {c.get('year') or '?'} | {_one_line(c['abstract'])[:ABSTRACT_CHARS]}"
        for c in candidates
    )
    past = "\n".join(feedback) if feedback else "(no decisions yet)"
    return (
        f"Research area: {interests.profile_name}. {interests.profile_description}\n\n"
        f"My research context:\n<context>\n{context.strip()}\n</context>\n\n"
        "Papers already in my corpus (citekey | title):\n"
        f"<corpus>\n{chr(10).join(index) or '(empty)'}\n</corpus>\n\n"
        "My past decisions on recommended papers (ADD = wanted, SKIP = not useful, LATER = not now); "
        "learn my taste from them:\n"
        f"<decisions>\n{past}\n</decisions>\n\n"
        "Candidate papers (id | title | year | abstract):\n"
        f"<candidates>\n{papers}\n</candidates>\n\n"
        "Return one JSON object: "
        '{"ranking": [{"id": str, "score": 1-10, "reason": str, "related_citekeys": [str], '
        '"summary": str, "why_relevant": str}]}\n'
        "Rank EVERY candidate, best first, with a one-sentence reason. For the first item also give "
        '"summary" (at most 3 sentences, based only on its abstract) and "why_relevant" (how it helps '
        'MY research). "related_citekeys" lists corpus citekeys it is close to. Use only ids and '
        "citekeys that appear above."
    )


def validate_recommend_answer(
    answer: str, candidates: list[dict[str, Any]], corpus_keys: set[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    data = _parse(answer)
    by_id = {c["id"]: c for c in candidates}
    notes: list[str] = []
    ranked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for order, item in enumerate(data.get("ranking") or []):
        if not isinstance(item, dict):
            continue
        cid = str(item.get("id", "")).strip()
        if cid not in by_id:
            notes.append(f"dropped unknown candidate id {cid!r}")
            continue
        if cid in seen:
            continue
        seen.add(cid)
        score = item.get("score")
        score = max(1, min(10, int(score))) if isinstance(score, (int, float)) and not isinstance(score, bool) else 1
        ranked.append(
            {
                "id": cid,
                "score": score,
                "reason": _one_line(item.get("reason", "")),
                "related_citekeys": [k for k in _as_str_list(item.get("related_citekeys")) if k in corpus_keys],
                "summary": _one_line(item.get("summary", "")),
                "why_relevant": _one_line(item.get("why_relevant", "")),
                "_order": order,
            }
        )
    ranked.sort(key=lambda r: (-r["score"], r["_order"]))
    for r in ranked:
        del r["_order"]
    unranked = [c["id"] for c in candidates if c["id"] not in seen]
    if unranked:
        notes.append(f"{len(unranked)} candidate(s) were not ranked by the model; placed last")
        ranked += [
            {"id": i, "score": 0, "reason": "(not ranked by the model)", "related_citekeys": [],
             "summary": "", "why_relevant": ""}
            for i in sorted(unranked)
        ]
    return ranked, notes


# ---------------------------------------------------------------------------
# recommend
# ---------------------------------------------------------------------------


@dataclass
class RecommendOutcome:
    status: str
    message: str
    recommendation: dict[str, Any] | None = None
    ranking: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def run_recommend(
    *,
    state: dict[str, Any],
    corpus: list[dict[str, Any]],
    interests: Interests,
    context: str,
    llm: LLM,
    fetch: Callable[[], list[dict[str, Any]]],
    now: datetime,
    cooldown_days: int,
    later_days: int,
    force_now: bool = False,
    pool_mode: bool = False,
    max_candidates: int = 12,
    prompt_version: str = RECOMMEND_PROMPT_VERSION,
) -> RecommendOutcome:
    """Pending and cooldown checks come first and make no calls. In pool mode (evaluation) the queue is
    ignored: the caller passes a fresh temporary state, which is only used for filtering and never saved."""
    if not pool_mode:
        pending = state["pending"]
        if pending:  # WIP = 1: nothing else is recommended, no network, no LLM
            return RecommendOutcome(
                STATUS_PENDING,
                f"A recommendation is waiting for your decision: {pending['paper']['title']!r} "
                f"({pending['rec_id']}). Run `gap-radar decide {pending['rec_id']} add|skip|later`.",
            )
        last = state.get("last_decision_at")
        if last and not force_now:
            ready = datetime.fromisoformat(last) + timedelta(days=cooldown_days)
            if now < ready:
                return RecommendOutcome(
                    STATUS_COOLDOWN,
                    f"Cooldown: next recommendation after {ready.isoformat(timespec='minutes')} "
                    f"(cooldown_days={cooldown_days}). Use --now to override.",
                )

    candidates, dropped = filter_candidates(fetch(), corpus, state, now)
    notes = [f"excluded {n} already in corpus" for k, n in dropped.items() if k == "in_corpus" and n]
    notes += [f"excluded {n} already decided/hidden" for k, n in dropped.items() if k == "decided" and n]
    if not candidates:
        return RecommendOutcome(STATUS_NO_CANDIDATES, "No new candidates.", notes=notes)

    limit = len(candidates) if pool_mode else max_candidates
    chosen = preselect(candidates, interests, limit)
    prompt = build_recommend_prompt(
        context, interests, chosen, corpus_index(corpus), [] if pool_mode else feedback_lines(state)
    )
    answer = llm.generate(prompt, system=RECOMMEND_SYSTEM, json_mode=True, prompt_version=prompt_version)
    ranking, val_notes = validate_recommend_answer(answer, chosen, {r["citekey"] for r in corpus if r.get("citekey")})
    notes += val_notes
    if pool_mode:
        return RecommendOutcome(STATUS_POOL_RANKED, f"Ranked {len(ranking)} pool candidates.", ranking=ranking, notes=notes)

    top = ranking[0]
    paper = next(c for c in chosen if c["id"] == top["id"])
    n = len(state["history"]) + 1
    rec = {
        "rec_id": f"rec-{now:%Y%m%d}-{n}",
        "paper": {k: v for k, v in paper.items() if k in ("id", "title", "abstract", "year", "authors", "url")},
        "score": top["score"],
        "reason": top["reason"],
        "summary": top["summary"] or "(the model gave no summary)",
        "why_relevant": top["why_relevant"] or top["reason"],
        "related_citekeys": top["related_citekeys"],
        "recommended_at": _iso(now),
    }
    state["pending"] = rec
    return RecommendOutcome(STATUS_RECOMMENDED, f"Recommended: {paper['title']!r}", recommendation=rec, ranking=ranking, notes=notes)


# ---------------------------------------------------------------------------
# decide / sync-decisions
# ---------------------------------------------------------------------------

_STOPWORDS = {"a", "an", "the", "of", "on", "for", "and", "in", "to", "with", "via", "from", "towards", "toward", "using"}


def _ascii_lower(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower())


def make_citekey(paper: dict[str, Any], taken: set[str]) -> str:
    """Scholar-style lower-case key: first author's surname + year + first meaningful title word."""
    authors = paper.get("authors") or []
    surname = _ascii_lower(authors[0].split()[-1]) if authors else "anon"
    word = next((w for w in re.findall(r"[A-Za-z0-9]+", paper["title"]) if w.lower() not in _STOPWORDS), "paper")
    base = f"{surname}{paper.get('year') or ''}{_ascii_lower(word)}"
    key, suffix = base, 0
    while key in taken:
        suffix += 1
        key = base + chr(ord("a") + (suffix - 1) % 26) * ((suffix - 1) // 26 + 1)
    return key


def paper_to_record(paper: dict[str, Any], citekey: str, *, dataset: str | None = "recommended") -> dict[str, Any]:
    arxiv_id = paper["id"].split(":", 1)[1] if paper["id"].startswith("arxiv:") else None
    return {
        "id": paper["id"],
        "citekey": citekey,
        "title": paper["title"],
        "authors": paper.get("authors") or [],
        "year": paper.get("year"),
        "venue": "arXiv" if arxiv_id else "",
        "doi": None,
        "arxiv_id": arxiv_id,
        "origin": "recommended",
        "dataset": dataset,
        "abstract": paper.get("abstract", ""),
        "abstract_source": "arxiv" if arxiv_id else "pool",
        "abstract_missing": not paper.get("abstract"),
        "source": "abstract-only",
        "schema_version": 1,
    }


def apply_decision(
    state: dict[str, Any],
    key: str,
    decision: str,
    reason: str | None,
    now: datetime,
    *,
    later_days: int,
) -> dict[str, Any]:
    """Record the decision for the pending recommendation (matched by rec_id or paper id), clear it and
    start the cooldown. Returns the history entry (with the paper under 'paper')."""
    if decision not in DECISIONS:
        raise DecisionError(f"decision must be one of {DECISIONS}")
    if reason and reason not in REASON_TAGS:
        raise DecisionError(f"reason must be one of {REASON_TAGS}")
    pending = state["pending"]
    if not pending:
        raise DecisionError("nothing is pending")
    if key not in (pending["rec_id"], pending["paper"]["id"]):
        raise DecisionError(f"{key!r} is not the pending recommendation ({pending['rec_id']})")
    entry = {
        "rec_id": pending["rec_id"],
        "paper_id": pending["paper"]["id"],
        "title": pending["paper"]["title"],
        "decision": decision,
        "reason": reason or "",
        "recommended_at": pending["recommended_at"],
        "decided_at": _iso(now),
    }
    if decision == "later":
        entry["later_until"] = _iso(now + timedelta(days=later_days))
    state["history"].append(entry)
    state["pending"] = None
    state["last_decision_at"] = _iso(now)
    return {**entry, "paper": pending["paper"]}


@dataclass
class SyncResult:
    applied: list[dict[str, Any]] = field(default_factory=list)  # entries from apply_decision
    stale: list[str] = field(default_factory=list)  # notes whose decision was already recorded
    warnings: list[str] = field(default_factory=list)


def sync_decisions(
    state: dict[str, Any], vault: str | Path, now: datetime, *, later_days: int
) -> SyncResult:
    """Read the decision frontmatter of recommendation notes and apply the ones not yet processed."""
    result = SyncResult()
    decided = {h["rec_id"] for h in state["history"]}
    for note in read_recommendation_notes(vault):
        if note.processed or note.decision == "pending":
            continue
        if note.decision not in DECISIONS:
            result.warnings.append(f"{note.path.name}: unknown decision {note.decision!r} (use add, skip or later)")
            continue
        reason = note.reason or None
        if reason and reason not in REASON_TAGS:
            result.warnings.append(f"{note.path.name}: unknown reason {reason!r} ignored")
            reason = None
        if state["pending"] and state["pending"]["rec_id"] == note.rec_id:
            result.applied.append(apply_decision(state, note.rec_id, note.decision, reason, now, later_days=later_days))
        elif note.rec_id in decided:
            result.stale.append(note.path.name)  # already decided with the CLI; just close the note
        else:
            result.warnings.append(f"{note.path.name}: {note.rec_id} is not the pending recommendation")
            continue
        mark_note_processed(note.path)
    return result
