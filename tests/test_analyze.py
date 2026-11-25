"""gap / novelty with a fake LLM: determinism, grounding, quote verification, report content."""

from __future__ import annotations

import json
import random

import pytest

from gap_radar.analyze import (
    AnalysisError,
    build_gap_prompt,
    collect_limitations,
    coverage_analysis,
    eligible_records,
    idea_from_context,
    render_gap_report,
    render_novelty_report,
    run_gap,
    run_novelty,
    select_candidates,
    validate_gap_answer,
)
from gap_radar.config import ExtractionField, Interests

INTERESTS = Interests(
    profile_name="Test area",
    profile_description="",
    arxiv_categories=(),
    topics=(),
    extraction_fields=(
        ExtractionField(name="stage", type="multi_select", values=("A", "B", "C"), coverage_axis=True),
        ExtractionField(name="lang", type="multi_select", values=("Java", "Python"), coverage_axis=True),
        ExtractionField(name="bench", type="free_list", coverage_axis=True),
        ExtractionField(name="note", type="free_list"),  # not a coverage axis
    ),
)


def rec(key, *, source="full-text", stage=(), lang=(), bench=(), lims=(), status="ok", abstract="Abstract of {k}.", dataset="ds"):
    return {
        "citekey": key,
        "title": f"Title {key}",
        "year": 2024,
        "dataset": dataset,
        "source": source,
        "abstract": abstract.format(k=key),
        "fields": {"stage": list(stage), "lang": list(lang), "bench": list(bench), "note": ["x"]},
        "limitations": [
            {"text": f"{key} limitation {i}", "evidence": f"Evidence sentence {key} {i}.", "section": "LIMITATIONS", "verified": ok}
            for i, ok in enumerate(lims)
        ],
        "extraction": {"status": status},
    }


CORPUS = [
    rec("zeta", stage=["A"], lang=["Java"], bench=["D4J"], lims=[True, False]),
    rec("alpha", stage=["B"], lang=["Python"], bench=["BugsInPy"], lims=[True]),
    rec("mid", source="abstract-only", stage=["C"], lang=["Java"], lims=[True]),  # abstract-only: no limitations used
    rec("broken", status="error", stage=["A"]),
    rec("other", stage=["A"], lang=["Java"], dataset="other"),
]


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer if isinstance(answer, str) else json.dumps(answer)
        self.prompts = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return self.answer


def test_eligible_records_are_sorted_and_filtered():
    assert [r["citekey"] for r in eligible_records(CORPUS)] == ["alpha", "mid", "other", "zeta"]
    assert [r["citekey"] for r in eligible_records(CORPUS, "other")] == ["other"]


def test_only_verified_limitations_of_full_text_records_are_collected():
    items = collect_limitations(eligible_records(CORPUS, "ds"))
    assert [(x.lid, x.citekey, x.text) for x in items] == [
        ("L001", "alpha", "alpha limitation 0"),
        ("L002", "zeta", "zeta limitation 0"),  # zeta's unverified limitation and mid's (abstract-only) are excluded
    ]


def test_coverage_holes_use_coverage_axes_only_and_are_deterministic():
    records = eligible_records(CORPUS, "ds")
    cov = coverage_analysis(records, INTERESTS)
    assert cov["axes"] == ["stage", "lang", "bench"]
    assert cov["counts"]["lang"] == {"Java": 2, "Python": 1}
    holes = {(tuple(c["axes"]), tuple(c["values"])) for c in cov["empty_cells"]}
    assert (("stage", "lang"), ("A", "Python")) in holes  # A and Python occur, but never together
    assert (("stage", "lang"), ("A", "Java")) not in holes  # zeta combines them
    assert all("note" not in c["axes"] for c in cov["empty_cells"])
    assert [c["id"] for c in cov["empty_cells"]] == [f"C{i:02d}" for i in range(1, len(holes) + 1)]
    assert cov == coverage_analysis(list(reversed(records)), INTERESTS)  # independent of record order


def test_gap_prompt_does_not_depend_on_corpus_order():
    prompts = []
    for seed in range(4):
        shuffled = list(CORPUS)
        random.Random(seed).shuffle(shuffled)
        records = eligible_records(shuffled, "ds")
        llm = FakeLLM({"hypotheses": [{"title": "t", "limitation_ids": ["L001"]}]})
        run_gap(records, llm, INTERESTS, context="ctx")
        prompts.append(llm.prompts[0])
    assert len(set(prompts)) == 1


GOOD_GAP = {
    "clusters": [
        {"name": "Cluster 1", "summary": "s", "limitation_ids": ["L001", "L002", "L999"]},
        {"name": "Ghost", "summary": "s", "limitation_ids": ["L404"]},
    ],
    "hypotheses": [
        {"title": "H one", "statement": "st", "rationale": "ra", "limitation_ids": ["L001", "L777"],
         "coverage_cell_ids": [], "relation_to_context": "adjacent", "confidence": "HIGH"},
        {"title": "H cells", "statement": "st", "rationale": "ra", "limitation_ids": [],
         "coverage_cell_ids": ["C01"], "relation_to_context": "supports", "confidence": "weird"},
        {"title": "Ungrounded", "statement": "st", "limitation_ids": ["L555"], "coverage_cell_ids": []},
    ],
}


def test_validation_drops_unknown_ids_and_ungrounded_hypotheses():
    records = eligible_records(CORPUS, "ds")
    limitations = collect_limitations(records)
    result = validate_gap_answer(json.dumps(GOOD_GAP), limitations, coverage_analysis(records, INTERESTS))
    assert [c["name"] for c in result.clusters] == ["Cluster 1"]
    assert result.clusters[0]["limitation_ids"] == ["L001", "L002"]
    assert [h["title"] for h in result.hypotheses] == ["H one", "H cells"]
    h1, h2 = result.hypotheses
    assert h1["limitation_ids"] == ["L001"] and h1["basis"] == "full-text" and h1["confidence"] == "high"
    assert h2["basis"] == "abstract-only" and h2["confidence"] == "low"
    assert any("Ungrounded" in n for n in result.notes) and any("unknown id" in n for n in result.notes)
    assert any("only 2 grounded" in n for n in result.notes)


def test_gap_report_quotes_come_from_verified_corpus_evidence_not_from_the_model():
    records = eligible_records(CORPUS, "ds")
    result, limitations, coverage = run_gap(records, FakeLLM(GOOD_GAP), INTERESTS, context="ctx")
    report = render_gap_report(result, limitations, coverage, records, date="2026-01-01", model="m", dataset="ds")
    assert '"Evidence sentence alpha 0."' in report and "`alpha`" in report
    first = coverage["empty_cells"][0]  # hypothesis "H cells" cites C01
    assert f"{first['axes'][0]}={first['values'][0]} x {first['axes'][1]}={first['values'][1]}" in report
    assert "unverified" in report.lower() and "dataset: ds" in report
    assert "3 full-text" not in report and "2 full-text, 1 abstract-only" in report


def test_gap_requires_verified_full_text_limitations():
    only_abstracts = eligible_records([rec("a", source="abstract-only", lims=[True])])
    with pytest.raises(AnalysisError):
        run_gap(only_abstracts, FakeLLM("{}"), INTERESTS, context="ctx")


def test_garbage_model_answer_raises_analysis_error():
    records = eligible_records(CORPUS, "ds")
    with pytest.raises(AnalysisError):
        run_gap(records, FakeLLM("not json at all"), INTERESTS, context="ctx")


# --- novelty -------------------------------------------------------------------

IDEA = "Repair a running program without restarting it."


def test_novelty_validates_citekeys_and_verifies_evidence_against_the_abstract():
    records = eligible_records(CORPUS, "ds")
    answer = {
        "ranking": [
            {"citekey": "alpha", "overlap": "high", "overlapping_aspects": "oa", "differentiators": "d",
             "evidence": "Abstract of alpha."},
            {"citekey": "ghost", "overlap": "high", "evidence": "x"},
            {"citekey": "zeta", "overlap": "bogus", "evidence": "A made-up sentence."},
            {"citekey": "alpha", "overlap": "low"},
        ],
        "assessment": {"summary": "s", "novel_aspects": ["n1"], "confidence": "medium", "caveats": "c"},
    }
    result, candidates = run_novelty(records, FakeLLM(answer), idea=IDEA, top=5)
    assert [r["citekey"] for r in result.ranking] == ["alpha", "zeta"]
    assert [r["evidence_verified"] for r in result.ranking] == [True, False]
    assert result.ranking[1]["overlap"] == "low" and any("ghost" in n for n in result.notes)
    report = render_novelty_report(result, candidates, IDEA, date="2026-01-01", model="m", dataset="ds")
    assert "NOT verified in abstract" in report and "not a literature search" in report
    assert IDEA in report


def test_novelty_prompt_is_order_independent_and_candidate_selection_is_bounded():
    prompts = []
    for seed in range(3):
        shuffled = list(CORPUS)
        random.Random(seed).shuffle(shuffled)
        llm = FakeLLM({"ranking": []})
        run_novelty(eligible_records(shuffled, "ds"), llm, idea=IDEA)
        prompts.append(llm.prompts[0])
    assert len(set(prompts)) == 1

    many = [rec(f"k{i:02d}", abstract="repair running program" if i % 2 else "unrelated topic") for i in range(10)]
    chosen = select_candidates(many, "repair running program", max_candidates=4)
    assert len(chosen) == 4 and all(int(r["citekey"][1:]) % 2 for r in chosen)
    assert [r["citekey"] for r in chosen] == sorted(r["citekey"] for r in chosen)


def test_idea_from_context_reads_the_ideas_section():
    text = "## Current research direction\nfoo\n\n## Ideas in progress\n- Idea A: do x\n\n## Papers I already know well\n- none\n"
    assert idea_from_context(text) == "- Idea A: do x"
    assert idea_from_context("## Other\nx") == ""
    with pytest.raises(AnalysisError):
        run_novelty(eligible_records(CORPUS), FakeLLM("{}"), idea="  ")
