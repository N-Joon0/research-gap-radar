"""analyze: `gap` (limitation clusters + coverage holes -> grounded hypotheses) and `novelty`
(idea vs corpus). The LLM proposes; code owns every citation: ids are validated against the corpus and
every quote shown in a report is a limitation/abstract sentence that code verified against the source.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import ExtractionField, Interests
from .extract import ExtractionError, load_json_object
from .ingest import normalize_for_match
from .storage import canonical_dumps

GAP_PROMPT_VERSION = "gap-v1"
NOVELTY_PROMPT_VERSION = "novelty-v1"
MAX_HYPOTHESES = 5
MIN_HYPOTHESES = 3
CONFIDENCE_LEVELS = ("low", "medium", "high")
OVERLAP_LEVELS = ("high", "medium", "low")


class AnalysisError(ValueError):
    """The model answer or the inputs are unusable for the requested analysis."""


class LLM(Protocol):
    def generate(self, prompt: str, **kwargs: Any) -> str: ...


def eligible_records(records: list[dict[str, Any]], dataset: str | None = None) -> list[dict[str, Any]]:
    """Successfully extracted records (optionally of one dataset), sorted by citekey so that prompts
    and therefore cache keys do not depend on corpus file order."""
    rows = [
        r for r in records
        if (r.get("extraction") or {}).get("status") == "ok" and (not dataset or r.get("dataset") == dataset)
    ]
    return sorted(rows, key=lambda r: r["citekey"])


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


# ---------------------------------------------------------------------------
# gap: inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LimitationItem:
    lid: str
    citekey: str
    text: str
    evidence: str
    section: str


def collect_limitations(records: list[dict[str, Any]]) -> list[LimitationItem]:
    """Verified limitations of full-text records only (abstract-only records almost never state any)."""
    items: list[LimitationItem] = []
    for rec in records:
        if rec.get("source") != "full-text":
            continue
        for lim in rec.get("limitations", []):
            if lim.get("verified"):
                items.append(
                    LimitationItem(
                        lid=f"L{len(items) + 1:03d}",
                        citekey=rec["citekey"],
                        text=_one_line(lim["text"]),
                        evidence=_one_line(lim["evidence"]),
                        section=str(lim.get("section", "")),
                    )
                )
    return items


def _values(record: dict[str, Any], f: ExtractionField) -> list[str]:
    value = (record.get("fields") or {}).get(f.name)
    if isinstance(value, str):
        return [] if value == "not_stated" else [value]
    return [str(v) for v in value or []]


def coverage_analysis(
    records: list[dict[str, Any]], interests: Interests, *, max_cells: int = 25, free_list_top: int = 8
) -> dict[str, Any]:
    """Counts per `coverage_axis` value and pairs of values (from two different axes) that no paper
    combines although both values occur. Works from abstracts too, so every eligible record counts."""
    axes = list(interests.coverage_axes)
    counts: dict[str, dict[str, int]] = {}
    vocab: dict[str, list[str]] = {}
    for f in axes:
        tally: dict[str, int] = {}
        for rec in records:
            for v in dict.fromkeys(_values(rec, f)):
                tally[v] = tally.get(v, 0) + 1
        counts[f.name] = dict(sorted(tally.items()))
        if f.type == "free_list":  # open vocabulary: only the most frequent values form the grid
            top = sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))[:free_list_top]
            vocab[f.name] = sorted(v for v, _ in top)
        else:
            vocab[f.name] = list(f.values)

    cells: list[dict[str, Any]] = []
    for a, b in itertools.combinations(axes, 2):
        both: dict[tuple[str, str], int] = {}
        for rec in records:
            for va, vb in itertools.product(set(_values(rec, a)), set(_values(rec, b))):
                both[(va, vb)] = both.get((va, vb), 0) + 1
        for va in vocab[a.name]:
            for vb in vocab[b.name]:
                na, nb = counts[a.name].get(va, 0), counts[b.name].get(vb, 0)
                if na and nb and both.get((va, vb), 0) == 0:
                    cells.append({"axes": [a.name, b.name], "values": [va, vb], "support": [na, nb]})
    cells.sort(key=lambda c: (-(c["support"][0] + c["support"][1]), c["axes"], c["values"]))
    cells = cells[:max_cells]
    for i, cell in enumerate(cells, start=1):
        cell["id"] = f"C{i:02d}"
    return {"n_records": len(records), "axes": [f.name for f in axes], "counts": counts, "empty_cells": cells}


# ---------------------------------------------------------------------------
# gap: prompt, validation, report
# ---------------------------------------------------------------------------

GAP_SYSTEM = (
    "You are a research analyst who identifies unexplored problems in a body of literature. You may use "
    "ONLY the numbered limitations and the coverage data given. Never invent papers, results or ids."
)


def build_gap_prompt(
    context: str, interests: Interests, limitations: list[LimitationItem], coverage: dict[str, Any]
) -> str:
    lims = "\n".join(f"{x.lid} | {x.citekey} | {x.text}" for x in limitations) or "(none)"
    cells = "\n".join(
        f"{c['id']} | {c['axes'][0]}={c['values'][0]} x {c['axes'][1]}={c['values'][1]} "
        f"(each value appears in {c['support'][0]} and {c['support'][1]} papers, together in 0)"
        for c in coverage["empty_cells"]
    ) or "(none)"
    return (
        f"Research area: {interests.profile_name}. {interests.profile_description}\n\n"
        f"My research context:\n<context>\n{context.strip()}\n</context>\n\n"
        "Limitations stated by the authors of papers in my corpus (id | paper | limitation):\n"
        f"<limitations>\n{lims}\n</limitations>\n\n"
        "Coverage holes: pairs of values that each occur in the corpus but never together "
        "(a hole can be meaningless, judge it):\n"
        f"<coverage>\n{cells}\n</coverage>\n\n"
        "Tasks:\n"
        "1. Group the limitations into thematic clusters (semantic, not by wording).\n"
        f"2. Propose {MIN_HYPOTHESES} to {MAX_HYPOTHESES} research gap hypotheses: problems that the "
        "limitations point to and that the corpus does not appear to solve. Each must cite the limitation "
        "ids and/or coverage cell ids it rests on, and state how it relates to MY research context "
        "(supports it, conflicts with it, or is adjacent).\n\n"
        "Return one JSON object:\n"
        '{"clusters": [{"name": str, "summary": str, "limitation_ids": [str]}],\n'
        ' "hypotheses": [{"title": str, "statement": str, "rationale": str, "limitation_ids": [str],\n'
        '   "coverage_cell_ids": [str], "relation_to_context": str, "confidence": "low"|"medium"|"high"}]}\n'
        "Use only ids that appear above. Do not cite papers by anything other than the ids."
    )


@dataclass
class GapResult:
    clusters: list[dict[str, Any]] = field(default_factory=list)
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def validate_gap_answer(
    answer: str, limitations: list[LimitationItem], coverage: dict[str, Any]
) -> GapResult:
    data = _parse(answer)
    lim_ids = {x.lid for x in limitations}
    cell_ids = {c["id"] for c in coverage["empty_cells"]}
    result = GapResult()

    for cl in data.get("clusters") or []:
        if not isinstance(cl, dict):
            continue
        ids = _valid_ids(cl.get("limitation_ids"), lim_ids)
        if ids and str(cl.get("name", "")).strip():
            result.clusters.append(
                {"name": _one_line(cl["name"]), "summary": _one_line(cl.get("summary", "")), "limitation_ids": ids}
            )
        else:
            result.notes.append(f"dropped cluster {cl.get('name')!r}: no valid limitation ids")

    for hyp in data.get("hypotheses") or []:
        if not isinstance(hyp, dict):
            continue
        title = _one_line(hyp.get("title", ""))
        ids = _valid_ids(hyp.get("limitation_ids"), lim_ids)
        cells = _valid_ids(hyp.get("coverage_cell_ids"), cell_ids)
        bad = (len(_as_str_list(hyp.get("limitation_ids"))) - len(ids)) + (
            len(_as_str_list(hyp.get("coverage_cell_ids"))) - len(cells)
        )
        if not title or not (ids or cells):
            result.notes.append(f"dropped hypothesis {title or '(untitled)'!r}: no valid supporting ids")
            continue
        if bad:
            result.notes.append(f"hypothesis {title!r}: {bad} unknown id(s) removed")
        confidence = str(hyp.get("confidence", "")).lower()
        result.hypotheses.append(
            {
                "title": title,
                "statement": _one_line(hyp.get("statement", "")),
                "rationale": _one_line(hyp.get("rationale", "")),
                "relation_to_context": _one_line(hyp.get("relation_to_context", "")),
                "confidence": confidence if confidence in CONFIDENCE_LEVELS else "low",
                "limitation_ids": ids,
                "coverage_cell_ids": cells,
                "basis": "full-text" if ids else "abstract-only",
            }
        )
    if len(result.hypotheses) > MAX_HYPOTHESES:
        result.notes.append(f"kept the first {MAX_HYPOTHESES} of {len(result.hypotheses)} hypotheses")
        result.hypotheses = result.hypotheses[:MAX_HYPOTHESES]
    if len(result.hypotheses) < MIN_HYPOTHESES:
        result.notes.append(f"only {len(result.hypotheses)} grounded hypotheses (expected {MIN_HYPOTHESES}-{MAX_HYPOTHESES})")
    return result


def run_gap(
    records: list[dict[str, Any]],
    llm: LLM,
    interests: Interests,
    *,
    context: str,
    prompt_version: str = GAP_PROMPT_VERSION,
) -> tuple[GapResult, list[LimitationItem], dict[str, Any]]:
    limitations = collect_limitations(records)
    if not limitations:
        raise AnalysisError("no verified limitations from full-text records: run ingest and extract first")
    coverage = coverage_analysis(records, interests)
    prompt = build_gap_prompt(context, interests, limitations, coverage)
    answer = llm.generate(prompt, system=GAP_SYSTEM, json_mode=True, prompt_version=prompt_version)
    return validate_gap_answer(answer, limitations, coverage), limitations, coverage


def render_gap_report(
    result: GapResult,
    limitations: list[LimitationItem],
    coverage: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    date: str,
    model: str,
    dataset: str | None,
    prompt_version: str = GAP_PROMPT_VERSION,
) -> str:
    by_id = {x.lid: x for x in limitations}
    cells = {c["id"]: c for c in coverage["empty_cells"]}
    n_full = sum(1 for r in records if r.get("source") == "full-text")
    papers = sorted({x.citekey for x in limitations})
    lines = [
        f"# Gap report ({date})",
        "",
        f"- dataset: {dataset or 'all'} | records: {len(records)} ({n_full} full-text, "
        f"{len(records) - n_full} abstract-only)",
        f"- verified limitations used: {len(limitations)} from {len(papers)} papers | model: {model} | "
        f"prompt: {prompt_version}",
        "- **Hypotheses are LLM-generated and unverified.** The quotes below are limitation sentences that "
        "code verified verbatim against the paper text; that proves the quote exists, not that the "
        "hypothesis follows from it.",
        "",
        "## Limitation clusters",
        "",
    ]
    for cl in result.clusters:
        keys = sorted({by_id[i].citekey for i in cl["limitation_ids"]})
        lines += [f"### {cl['name']} ({len(cl['limitation_ids'])} limitations, {len(keys)} papers)", ""]
        if cl["summary"]:
            lines += [cl["summary"], ""]
        lines += [f"- `{by_id[i].citekey}` {by_id[i].text}" for i in cl["limitation_ids"]]
        lines.append("")
    if not result.clusters:
        lines += ["(no valid clusters)", ""]

    lines += ["## Gap hypotheses", ""]
    for n, h in enumerate(result.hypotheses, start=1):
        lines += [
            f"### H{n}. {h['title']}",
            "",
            f"- confidence: {h['confidence']} | basis: {h['basis']}",
            f"- statement: {h['statement']}",
            f"- rationale: {h['rationale']}",
            f"- relation to my research: {h['relation_to_context']}",
            "",
        ]
        if h["limitation_ids"]:
            lines += ["| paper | verified quote | section |", "| --- | --- | --- |"]
            for i in h["limitation_ids"]:
                x = by_id[i]
                lines.append(f"| `{x.citekey}` | \"{x.evidence.replace('|', '/')}\" | {x.section} |")
            lines.append("")
        for c in h["coverage_cell_ids"]:
            cell = cells[c]
            lines.append(
                f"- coverage hole {c}: {cell['axes'][0]}={cell['values'][0]} x "
                f"{cell['axes'][1]}={cell['values'][1]} (no paper combines them)"
            )
        if h["coverage_cell_ids"]:
            lines.append("")
    if not result.hypotheses:
        lines += ["(no grounded hypotheses)", ""]

    lines += ["## Notes", ""]
    lines += [f"- {n}" for n in result.notes] or ["- none"]
    lines += ["", "## Coverage axes (value counts)", ""]
    for axis in coverage["axes"]:
        counts = ", ".join(f"{k}={v}" for k, v in coverage["counts"][axis].items()) or "-"
        lines.append(f"- {axis}: {counts}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# novelty
# ---------------------------------------------------------------------------

NOVELTY_SYSTEM = (
    "You are a careful research reviewer assessing the novelty of an idea against a fixed set of papers. "
    "Use ONLY the papers provided; never claim anything about papers that are not listed. If the papers "
    "do not allow a judgement, say so."
)
ABSTRACT_CHARS = 1500


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.casefold()) if len(t) >= 4}


def select_candidates(records: list[dict[str, Any]], idea: str, *, max_candidates: int) -> list[dict[str, Any]]:
    """All records if they fit; otherwise the ones sharing the most words with the idea (ties by citekey)."""
    usable = [r for r in records if (r.get("abstract") or "").strip()]
    if len(usable) <= max_candidates:
        return usable
    idea_tokens = _tokens(idea)
    scored = sorted(
        usable,
        key=lambda r: (-len(idea_tokens & _tokens(f"{r.get('title', '')} {r['abstract']}")), r["citekey"]),
    )
    return sorted(scored[:max_candidates], key=lambda r: r["citekey"])


def _paper_payload(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "citekey": rec["citekey"],
        "title": rec.get("title", ""),
        "year": rec.get("year"),
        "abstract": _one_line(rec["abstract"])[:ABSTRACT_CHARS],
    }


def build_novelty_prompt(idea: str, candidates: list[dict[str, Any]], top: int) -> str:
    papers = "\n".join(canonical_dumps(_paper_payload(r)) for r in candidates)
    return (
        f"My idea:\n<idea>\n{idea.strip()}\n</idea>\n\n"
        "Papers in my corpus (one JSON object per line; title and abstract only):\n"
        f"<papers>\n{papers}\n</papers>\n\n"
        f"Rank the (at most) {top} papers that overlap most with my idea, most similar first. Return one "
        "JSON object:\n"
        '{"ranking": [{"citekey": str, "overlap": "high"|"medium"|"low", "overlapping_aspects": str,\n'
        '   "differentiators": str, "evidence": str}],\n'
        ' "assessment": {"summary": str, "novel_aspects": [str], "confidence": "low"|"medium"|"high",\n'
        '   "caveats": str}}\n'
        '"evidence" must be ONE sentence copied VERBATIM from that paper\'s abstract above. '
        '"differentiators" says what my idea adds or changes relative to that paper. '
        "Use only citekeys listed above."
    )


@dataclass
class NoveltyResult:
    ranking: list[dict[str, Any]] = field(default_factory=list)
    assessment: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def validate_novelty_answer(answer: str, candidates: list[dict[str, Any]], top: int) -> NoveltyResult:
    data = _parse(answer)
    by_key = {r["citekey"]: r for r in candidates}
    result = NoveltyResult()
    seen: set[str] = set()
    for item in data.get("ranking") or []:
        if not isinstance(item, dict):
            continue
        key = str(item.get("citekey", "")).strip()
        if key not in by_key:
            result.notes.append(f"dropped unknown citekey {key!r}")
            continue
        if key in seen:
            continue
        seen.add(key)
        rec = by_key[key]
        evidence = _one_line(item.get("evidence", ""))
        verified = bool(evidence) and normalize_for_match(evidence) in normalize_for_match(rec["abstract"])
        overlap = str(item.get("overlap", "")).lower()
        result.ranking.append(
            {
                "rank": len(result.ranking) + 1,
                "citekey": key,
                "title": rec.get("title", ""),
                "year": rec.get("year"),
                "overlap": overlap if overlap in OVERLAP_LEVELS else "low",
                "overlapping_aspects": _one_line(item.get("overlapping_aspects", "")),
                "differentiators": _one_line(item.get("differentiators", "")),
                "evidence": evidence,
                "evidence_verified": verified,
            }
        )
        if len(result.ranking) >= top:
            break
    raw = data.get("assessment") if isinstance(data.get("assessment"), dict) else {}
    confidence = str(raw.get("confidence", "")).lower()
    result.assessment = {
        "summary": _one_line(raw.get("summary", "")),
        "novel_aspects": [_one_line(x) for x in _as_str_list(raw.get("novel_aspects"))],
        "confidence": confidence if confidence in CONFIDENCE_LEVELS else "low",
        "caveats": _one_line(raw.get("caveats", "")),
    }
    if not result.ranking:
        result.notes.append("the model returned no valid ranking")
    return result


def run_novelty(
    records: list[dict[str, Any]],
    llm: LLM,
    *,
    idea: str,
    top: int = 8,
    max_candidates: int = 60,
    prompt_version: str = NOVELTY_PROMPT_VERSION,
) -> tuple[NoveltyResult, list[dict[str, Any]]]:
    if not idea.strip():
        raise AnalysisError("the idea text is empty")
    candidates = select_candidates(records, idea, max_candidates=max_candidates)
    if not candidates:
        raise AnalysisError("no records with an abstract to compare against")
    prompt = build_novelty_prompt(idea, candidates, top)
    answer = llm.generate(prompt, system=NOVELTY_SYSTEM, json_mode=True, prompt_version=prompt_version)
    return validate_novelty_answer(answer, candidates, top), candidates


def render_novelty_report(
    result: NoveltyResult,
    candidates: list[dict[str, Any]],
    idea: str,
    *,
    date: str,
    model: str,
    dataset: str | None,
    prompt_version: str = NOVELTY_PROMPT_VERSION,
) -> str:
    a = result.assessment
    lines = [
        f"# Novelty report ({date})",
        "",
        f"- dataset: {dataset or 'all'} | compared against {len(candidates)} papers (title + abstract only) | "
        f"model: {model} | prompt: {prompt_version}",
        "- **This compares the idea with the papers in the corpus only. It is not a literature search; an "
        "idea can still exist outside the corpus.** Evidence sentences are checked verbatim against the abstract.",
        "",
        "## Idea",
        "",
        idea.strip(),
        "",
        "## Assessment",
        "",
        f"- confidence: {a.get('confidence', 'low')}",
        f"- summary: {a.get('summary', '')}",
    ]
    lines += [f"- novel aspect: {x}" for x in a.get("novel_aspects", [])]
    if a.get("caveats"):
        lines.append(f"- caveats: {a['caveats']}")
    lines += ["", "## Most similar prior work", ""]
    for r in result.ranking:
        mark = "verified" if r["evidence_verified"] else "NOT verified in abstract"
        lines += [
            f"### {r['rank']}. `{r['citekey']}` ({r['year']}): {r['title']}",
            "",
            f"- overlap: {r['overlap']}",
            f"- overlapping aspects: {r['overlapping_aspects']}",
            f"- how my idea differs: {r['differentiators']}",
            f"- evidence ({mark}): \"{r['evidence']}\"",
            "",
        ]
    if not result.ranking:
        lines += ["(no valid ranking)", ""]
    lines += ["## Notes", ""] + ([f"- {n}" for n in result.notes] or ["- none"])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# shared parsing helpers
# ---------------------------------------------------------------------------


def idea_from_context(context: str) -> str:
    """Text of the '## Ideas in progress' section of a my_context.md (empty if absent)."""
    match = re.search(r"^##\s+Ideas in progress\s*$(.*?)(?=^##\s|\Z)", context, re.MULTILINE | re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _parse(answer: str) -> dict[str, Any]:
    try:
        return load_json_object(answer)
    except ExtractionError as exc:
        raise AnalysisError(str(exc)) from exc


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value if isinstance(v, (str, int))] if isinstance(value, list) else []


def _valid_ids(value: Any, allowed: set[str]) -> list[str]:
    return list(dict.fromkeys(i for i in _as_str_list(value) if i in allowed))
