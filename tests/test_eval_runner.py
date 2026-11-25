"""eval_runner: pool construction without label leakage, metrics, freeze check, CLI wiring (fake LLM)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from gap_radar import cli
from gap_radar.config import Interests, Topic
from gap_radar.eval_runner import (
    EvalError,
    build_pool,
    evaluate_ranking,
    neutral_id,
    parse_held_out,
    render_eval_report,
    run_recommend_evaluation,
    verify_frozen,
)
from datetime import datetime

INTERESTS = Interests("Test area", "", (), (Topic("Core", 1.0, ("repair",)),), ())
NOW = datetime(2026, 3, 10, 9, 0, 0)

HELD = ["alpha2020repair", "beta2021patch", "gamma2022fix"]
POSITIVE_TITLES = {
    "alpha2020repair": "Template based fixing of loop conditions",
    "beta2021patch": "Symbolic synthesis of memory safety patches",
    "gamma2022fix": "Genetic search over program variants",
    "delta2019other": "Fault isolation using execution traces",
    "eps2018other": "Neural ranking of candidate edits",
}
CORPUS = [
    {"citekey": k, "title": POSITIVE_TITLES[k], "abstract": f"Abstract about repair, study {i}.", "year": 2020 + i,
     "dataset": "kcse_positive"}
    for i, k in enumerate(HELD + ["delta2019other", "eps2018other"])
]
NEGATIVES = [
    {"id": f"arxiv:2501.{n:05d}", "title": title, "abstract": f"Abstract about testing, study {n}.", "year": 2024}
    for n, title in enumerate(
        ["Unit test generation for dynamic languages", "Code summarization with chat models",
         "Deep vulnerability detection at scale", "Repository level code completion"], start=1)
]


class RankByLabel:
    """Fake LLM: reads labels from the pool it is handed via a closure, ranks in a chosen order."""

    def __init__(self, order_fn):
        self.order_fn, self.prompts = order_fn, []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        ids = [line.split(" | ")[0] for line in prompt.split("<candidates>\n")[1].split("\n</candidates>")[0].split("\n")]
        ordered = self.order_fn(ids, prompt)
        return json.dumps({"ranking": [{"id": i, "score": 10 - n, "reason": f"r{n}"} for n, i in enumerate(ordered)]})


def positives_first(ids, prompt):
    return sorted(ids, key=lambda i: 0 if i in POSITIVE_IDS else 1)


def negatives_first(ids, prompt):
    return sorted(ids, key=lambda i: 1 if i in POSITIVE_IDS else 0)


POSITIVE_IDS = {neutral_id(r["title"]) for r in CORPUS if r["citekey"] in HELD}


def evaluate(order_fn, k=5):
    llm = RankByLabel(order_fn)
    result = run_recommend_evaluation(CORPUS, INTERESTS, "ctx", llm, HELD, NEGATIVES, now=NOW, k=k)
    return result, llm


# --- pool construction -----------------------------------------------------------------------------


def test_pool_has_neutral_ids_labels_and_removes_held_out_from_the_corpus():
    pool, remaining, labels = build_pool(CORPUS, HELD, NEGATIVES)
    assert len(pool) == 7 and [r["citekey"] for r in remaining] == ["delta2019other", "eps2018other"]
    assert sum(1 for v in labels.values() if v["label"] == 1) == 3
    assert all(p["id"].startswith("cand:") and len(p["id"]) == 13 for p in pool)
    assert neutral_id("Same Title ") == neutral_id("same title")  # stable and normalized


def test_model_prompt_reveals_neither_labels_nor_held_out_membership():
    result, llm = evaluate(positives_first)
    prompt = llm.prompts[0]
    assert "kcse" not in prompt.lower() and "label" not in prompt.lower() and "hard_negative" not in prompt
    for key in HELD:  # held-out citekeys are neither in the candidate list nor in the corpus listing
        assert key not in prompt
    assert "delta2019other" in prompt  # the remaining corpus is shown
    assert "(no decisions yet)" in prompt  # isolated: no feedback from the real queue


def test_pool_validation_errors():
    with pytest.raises(EvalError, match="not in the corpus"):
        build_pool(CORPUS, ["nope"], NEGATIVES)
    dup = [{**NEGATIVES[0], "title": "Fault isolation using execution traces"}]  # duplicates a corpus paper
    with pytest.raises(EvalError, match="duplicates a corpus paper"):
        build_pool(CORPUS, HELD, dup)
    with pytest.raises(EvalError, match="duplicate hard negative"):
        build_pool(CORPUS, HELD, [NEGATIVES[0], NEGATIVES[0]])
    with pytest.raises(EvalError, match="lacks 'abstract'"):
        build_pool(CORPUS, HELD, [{"id": "arxiv:x", "title": "T", "abstract": ""}])
    no_abs = [{**r, "abstract": ""} if r["citekey"] == HELD[0] else r for r in CORPUS]
    with pytest.raises(EvalError, match="no abstract"):
        build_pool(no_abs, HELD, NEGATIVES)


# --- metrics ---------------------------------------------------------------------------------------


def test_perfect_and_worst_rankings():
    best, _ = evaluate(positives_first)
    assert best.metrics["hits_top_k"] == 3 and best.metrics["pairwise_accuracy"] == 1.0
    assert sorted(best.metrics["positive_ranks"].values()) == [1, 2, 3]
    worst, _ = evaluate(negatives_first)
    assert worst.metrics["hits_top_k"] == 1 and worst.metrics["pairwise_accuracy"] == 0.0  # 4 negatives, then a positive fills place 5
    assert worst.metrics["chance_hits_top_k"] == round(5 * 3 / 7, 2)


def test_top_k_counts_only_the_first_k_places():
    ranking = [{"id": f"i{n}"} for n in range(6)]
    labels = {f"i{n}": {"label": 1 if n in (0, 5) else 0, "name": f"n{n}"} for n in range(6)}
    m = evaluate_ranking(ranking, labels, k=5)
    assert m["hits_top_k"] == 1 and m["positive_ranks"] == {"n0": 1, "n5": 6} and m["pairwise_accuracy"] == 0.5


def test_an_incomplete_ranking_is_not_silently_accepted(monkeypatch):
    class Partial:
        def generate(self, prompt, **kwargs):
            return json.dumps({"ranking": []})

    # unranked candidates are appended by the recommender, so the ranking stays complete (placed last)
    result = run_recommend_evaluation(CORPUS, INTERESTS, "ctx", Partial(), HELD, NEGATIVES, now=NOW)
    assert len(result.ranking) == 7 and any("not ranked" in n for n in result.notes)


def test_report_shows_labels_only_after_the_run():
    result, _ = evaluate(positives_first)
    text = render_eval_report(result, date="2026-03-10", model="m", prompt_version="v", pre_reg_sha="abc123")
    assert "Top-5 hits (primary, pre-registered): 3/5" in text and "abc123" in text
    assert "held_out" in text and "hard_negative" in text and "repair-vs-non-repair" in text


# --- freeze and held-out parsing -----------------------------------------------------------------------

PRE_REG = """# Pre-registration
## 0. rules
- stuff
## 3. leave-k-out

- **held-out 5편**(후보 풀로 이동): seed로 선정.
  - `koyuncu2020fixminer`, `shariffdeen2021concolic`, `kim2025logs`, `machiry2020spider`, `yin2024thinkrepair`
- 후보 풀 = held-out 5편 + Hard Negative.
"""


def test_held_out_is_read_from_the_pre_registration():
    assert parse_held_out(PRE_REG) == ["koyuncu2020fixminer", "shariffdeen2021concolic", "kim2025logs", "machiry2020spider", "yin2024thinkrepair"]
    with pytest.raises(EvalError):
        parse_held_out("## 3. nothing here\n")
    with pytest.raises(EvalError):
        parse_held_out("no section")


def test_freeze_check_detects_a_modified_document(tmp_path):
    doc = tmp_path / "pre.md"
    doc.write_text(PRE_REG, encoding="utf-8")
    sha = tmp_path / "pre.sha256"
    sha.write_text(f"{hashlib.sha256(doc.read_bytes()).hexdigest()}  pre.md\n", encoding="utf-8")
    assert verify_frozen(doc, sha) == hashlib.sha256(PRE_REG.encode()).hexdigest()
    doc.write_text(PRE_REG + "- edited after freeze\n", encoding="utf-8")
    with pytest.raises(EvalError, match="changed after it was frozen"):
        verify_frozen(doc, sha)
    with pytest.raises(EvalError, match="missing"):
        verify_frozen(tmp_path / "none.md", sha)


# --- CLI ------------------------------------------------------------------------------------------------


def _project(tmp_path: Path, held: list[str]) -> Path:
    private = tmp_path / "data/private"
    private.mkdir(parents=True)
    (tmp_path / "data/sample").mkdir()
    (tmp_path / "data/sample/sample_my_context.md").write_text("## Current research direction\nRepair.\n", encoding="utf-8")
    pre = private / "pre_registration.md"
    pre.write_text(PRE_REG.replace("`koyuncu2020fixminer`, `shariffdeen2021concolic`, `kim2025logs`, `machiry2020spider`, `yin2024thinkrepair`",
                                   ", ".join(f"`{k}`" for k in held)), encoding="utf-8")
    (private / "pre_registration.sha256").write_text(f"{hashlib.sha256(pre.read_bytes()).hexdigest()}  pre_registration.md\n", encoding="utf-8")
    (private / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in CORPUS) + "\n", encoding="utf-8")
    (private / "hard_negatives.jsonl").write_text("\n".join(json.dumps(r) for r in NEGATIVES) + "\n", encoding="utf-8")
    (tmp_path / "interests.yaml").write_text("topics:\n  - {name: Core, weight: 1.0, keywords: [repair]}\nextraction_fields: []\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        "paths:\n  papers_inbox: p\n  corpus_path: data/private/corpus.jsonl\n  state_path: data/private/state.json\n"
        "  cache_path: data/private/c.json\n  call_log_path: data/private/l.jsonl\n  reports_dir: reports\n"
        "llm:\n  model: m\n  daily_call_limit: 5\nqueue:\n  cooldown_days: 3\n  later_days: 14\n", encoding="utf-8")
    return tmp_path / "config.yaml"


def test_cli_eval_recommend_runs_the_pool_and_writes_report_without_touching_state(tmp_path, monkeypatch, capsys):
    config = _project(tmp_path, HELD)
    state = tmp_path / "data/private/state.json"
    state.write_text('{"schema_version": 1, "pending": null}', encoding="utf-8")
    before = state.read_bytes()
    monkeypatch.setattr(cli, "LLMClient", lambda cfg, replay=False: RankByLabel(positives_first))

    assert cli.main(["--config", str(config), "eval-recommend"]) == 0
    out = capsys.readouterr().out
    assert "Top-5 hits: 3/5" in out and state.read_bytes() == before
    reports = list((tmp_path / "reports").glob("track1_*"))
    assert {p.suffix for p in reports} == {".md", ".json", ".jsonl"}
    pool = [json.loads(line) for line in next(p for p in reports if p.suffix == ".jsonl").read_text().splitlines()]
    assert len(pool) == 7 and sum(r["label"] for r in pool) == 3


def test_cli_eval_refuses_to_run_if_the_pre_registration_changed(tmp_path, monkeypatch, capsys):
    config = _project(tmp_path, HELD)
    pre = tmp_path / "data/private/pre_registration.md"
    pre.write_text(pre.read_text(encoding="utf-8") + "- sneaky edit\n", encoding="utf-8")
    called = []
    monkeypatch.setattr(cli, "LLMClient", lambda cfg, replay=False: called.append(1))
    assert cli.main(["--config", str(config), "eval-recommend"]) == 2
    assert "changed after it was frozen" in capsys.readouterr().err and called == []
