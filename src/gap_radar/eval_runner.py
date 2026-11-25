"""eval_runner: Track 1 recommendation experiment (leave-k-out + Hard Negatives).

Pool = the pre-registered held-out papers (label 1, removed from the corpus) + Hard Negatives (label 0).
The pool goes through the same code as `recommend --pool`. The model never sees labels or origins:
candidates get neutral hashed ids, and the held-out papers are absent from the corpus listing.
The pre-registration file must still match the hash recorded when it was frozen.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import ConfigError, Interests
from .recommend import LLM, RECOMMEND_PROMPT_VERSION, empty_state, run_recommend
from .scholarly_api import title_similarity

PRIMARY_K = 5  # pre-registered: Top-5 hit count (n/5)


class EvalError(ValueError):
    """The experiment cannot be run as pre-registered."""


# ---------------------------------------------------------------------------
# Pre-registration integrity
# ---------------------------------------------------------------------------


def verify_frozen(doc_path: str | Path, sha_path: str | Path) -> str:
    """Refuse to run if the pre-registration differs from the hash recorded at freeze time."""
    doc, sha = Path(doc_path), Path(sha_path)
    if not doc.is_file() or not sha.is_file():
        raise EvalError(f"pre-registration or its hash file is missing: {doc} / {sha}")
    recorded = sha.read_text(encoding="utf-8").split()[0]
    actual = hashlib.sha256(doc.read_bytes()).hexdigest()
    if recorded != actual:
        raise EvalError(
            f"{doc.name} changed after it was frozen (recorded {recorded[:12]}..., now {actual[:12]}...). "
            "Record changes in its change log and freeze again before running."
        )
    return actual


_HELD_OUT_LINE = re.compile(r"^\s*-\s+((?:`[A-Za-z0-9+\-_.]+`(?:,\s*)?)+)\s*$")


def parse_held_out(text: str) -> list[str]:
    """The held-out citekeys listed under 'held-out' in section 3 of the pre-registration."""
    section = text.split("## 3.", 1)
    if len(section) < 2:
        raise EvalError("section '## 3.' not found in the pre-registration")
    lines = section[1].split("\n")
    start = next((i for i, line in enumerate(lines) if "held-out" in line), None)
    if start is None:
        raise EvalError("no held-out line in section 3")
    for line in lines[start + 1 : start + 6]:
        match = _HELD_OUT_LINE.match(line)
        if match:
            return re.findall(r"`([^`]+)`", match.group(1))
    raise EvalError("held-out citekeys not found after the held-out line")


# ---------------------------------------------------------------------------
# Pool
# ---------------------------------------------------------------------------


def neutral_id(title: str) -> str:
    """Stable id that reveals neither the label nor the origin of a candidate."""
    return "cand:" + hashlib.sha1(title.strip().casefold().encode("utf-8")).hexdigest()[:8]


def check_hard_negatives(rows: list[dict[str, Any]], corpus: list[dict[str, Any]]) -> None:
    """Hard Negatives must not duplicate a corpus paper (by arXiv id or near-identical title)."""
    known_ids = {f"arxiv:{r['arxiv_id']}" for r in corpus if r.get("arxiv_id")}
    titles = [r["title"] for r in corpus if r.get("title")]
    seen: set[str] = set()
    for row in rows:
        for need in ("id", "title", "abstract"):
            if not str(row.get(need, "")).strip():
                raise EvalError(f"hard negative {row.get('id', '?')} lacks {need!r}")
        if row["id"] in seen:
            raise EvalError(f"duplicate hard negative {row['id']}")
        seen.add(row["id"])
        if row["id"] in known_ids or any(title_similarity(row["title"], t) >= 0.9 for t in titles):
            raise EvalError(f"hard negative {row['id']} ({row['title']!r}) duplicates a corpus paper")


def build_pool(
    corpus: list[dict[str, Any]], held_out: list[str], hard_negatives: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """(pool, corpus without the held-out papers, labels by candidate id)."""
    by_key = {r["citekey"].lower(): r for r in corpus}
    missing = [k for k in held_out if k.lower() not in by_key]
    if missing:
        raise EvalError(f"held-out papers not in the corpus: {missing}")
    check_hard_negatives(hard_negatives, corpus)
    held = [by_key[k.lower()] for k in held_out]
    for rec in held:
        if not (rec.get("abstract") or "").strip():
            raise EvalError(f"held-out paper {rec['citekey']} has no abstract")

    pool: list[dict[str, Any]] = []
    labels: dict[str, dict[str, Any]] = {}
    for rec in held:
        cid = neutral_id(rec["title"])
        pool.append({"id": cid, "title": rec["title"], "abstract": rec["abstract"], "year": rec.get("year"), "label": 1})
        labels[cid] = {"label": 1, "group": "held_out", "name": rec["citekey"], "title": rec["title"]}
    for row in hard_negatives:
        cid = neutral_id(row["title"])
        pool.append({"id": cid, "title": row["title"], "abstract": row["abstract"], "year": row.get("year"), "label": 0})
        labels[cid] = {"label": 0, "group": "hard_negative", "name": row["id"], "title": row["title"]}
    if len(labels) != len(pool):
        raise EvalError("two pool papers share a title (neutral id collision)")
    held_keys = {r["citekey"] for r in held}
    return pool, [r for r in corpus if r["citekey"] not in held_keys], labels


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def evaluate_ranking(ranking: list[dict[str, Any]], labels: dict[str, dict[str, Any]], k: int = PRIMARY_K) -> dict[str, Any]:
    order = [r["id"] for r in ranking]
    positives = [i for i in order if labels[i]["label"] == 1]
    negatives = [i for i in order if labels[i]["label"] == 0]
    pos_ranks = {labels[i]["name"]: order.index(i) + 1 for i in positives}
    pairs = [(p, n) for p in positives for n in negatives]
    correct = sum(1 for p, n in pairs if order.index(p) < order.index(n))
    return {
        "k": k,
        "hits_top_k": sum(1 for i in order[:k] if labels[i]["label"] == 1),  # primary, pre-registered
        "n_positive": len(positives),
        "n_negative": len(negatives),
        "positive_ranks": dict(sorted(pos_ranks.items(), key=lambda kv: kv[1])),
        "pairwise_accuracy": round(correct / len(pairs), 4) if pairs else None,  # supplementary
        "chance_hits_top_k": round(k * len(positives) / len(order), 2) if order else None,
    }


@dataclass
class EvalResult:
    ranking: list[dict[str, Any]]
    metrics: dict[str, Any]
    labels: dict[str, dict[str, Any]]
    pool: list[dict[str, Any]]
    notes: list[str]


def run_recommend_evaluation(
    corpus: list[dict[str, Any]],
    interests: Interests,
    context: str,
    llm: LLM,
    held_out: list[str],
    hard_negatives: list[dict[str, Any]],
    *,
    now: datetime,
    k: int = PRIMARY_K,
    prompt_version: str = RECOMMEND_PROMPT_VERSION,
) -> EvalResult:
    pool, remaining_corpus, labels = build_pool(corpus, held_out, hard_negatives)
    outcome = run_recommend(
        state=empty_state(), corpus=remaining_corpus, interests=interests, context=context, llm=llm,
        fetch=lambda: pool, now=now, cooldown_days=0, later_days=0, pool_mode=True,
        max_candidates=len(pool), prompt_version=prompt_version,
    )
    if len(outcome.ranking) != len(pool):
        raise EvalError(f"the ranking covers {len(outcome.ranking)} of {len(pool)} pool papers: {outcome.notes}")
    return EvalResult(outcome.ranking, evaluate_ranking(outcome.ranking, labels, k), labels, pool, outcome.notes)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def render_eval_report(result: EvalResult, *, date: str, model: str, prompt_version: str, pre_reg_sha: str) -> str:
    m = result.metrics
    lines = [
        f"# Track 1 recommendation evaluation ({date})",
        "",
        f"- model: {model} | prompt: {prompt_version} | pre-registration sha256: `{pre_reg_sha}`",
        f"- pool: {m['n_positive']} held-out papers (label 1) + {m['n_negative']} Hard Negatives (label 0); "
        "the model saw neutral ids and no labels",
        "",
        "## Result",
        "",
        f"- **Top-{m['k']} hits (primary, pre-registered): {m['hits_top_k']}/{m['k']}** "
        f"(random ordering would give about {m['chance_hits_top_k']})",
        f"- supplementary: pairwise accuracy (a held-out paper ranked above a Hard Negative) = {m['pairwise_accuracy']}",
        "- held-out ranks: " + ", ".join(f"`{k}`={v}" for k, v in m["positive_ranks"].items()),
        "",
        "## Full ranking",
        "",
        "| rank | score | label | group | paper | model's reason |",
        "| ---: | ---: | :---: | --- | --- | --- |",
    ]
    for rank, r in enumerate(result.ranking, start=1):
        lab = result.labels[r["id"]]
        lines.append(
            f"| {rank} | {r['score']} | {lab['label']} | {lab['group']} | `{lab['name']}` {lab['title'][:70]} | "
            f"{r['reason'].replace('|', '/')[:110]} |"
        )
    lines += ["", "## Notes", ""] + ([f"- {n}" for n in result.notes] or ["- none"])
    lines += [
        "",
        "Interpretation limits: the labels mean 'cited by the KCSE paper' (positives) versus 'adjacent, "
        "non-repair paper' (negatives), so this measures repair-vs-non-repair filtering, a fairly easy task. "
        "With 5 positives the result is a case study, not a statistic.",
    ]
    return "\n".join(lines) + "\n"
