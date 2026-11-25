"""recommend / decide / sync-decisions with a fake LLM: WIP=1, cooldown, pool isolation, feedback."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from gap_radar import cli
from gap_radar.config import Interests, Topic
from gap_radar.obsidian_adapter import (
    read_recommendation_notes,
    set_note_frontmatter_value,
    write_recommendation_note,
)
from gap_radar.recommend import (
    DecisionError,
    apply_decision,
    arxiv_search_url,
    build_recommend_prompt,
    empty_state,
    make_citekey,
    paper_to_record,
    parse_arxiv_feed,
    run_recommend,
    sync_decisions,
    validate_recommend_answer,
)

NOW = datetime(2026, 3, 10, 9, 0, 0)
INTERESTS = Interests(
    profile_name="Test area",
    profile_description="",
    arxiv_categories=("cs.SE",),
    topics=(Topic("Core", 1.0, ("program repair", "patch")), Topic("Other", 0.5, ("fuzzing",))),
    extraction_fields=(),
)
CORPUS = [{"citekey": "known2020", "title": "A Known Paper About Repair", "arxiv_id": "2001.00001"}]


def cand(n, title=None, abstract="We study program repair with a patch."):
    return {"id": f"arxiv:2602.{n:05d}", "title": title or f"Candidate paper {n}", "abstract": abstract, "year": 2026,
            "authors": ["Ada Lovelace"], "url": f"https://arxiv.org/abs/2602.{n:05d}"}


class FakeLLM:
    def __init__(self, ranking=None):
        self.ranking = ranking
        self.prompts, self.calls = [], 0

    def generate(self, prompt, **kwargs):
        self.calls += 1
        self.prompts.append(prompt)
        ranking = self.ranking
        if ranking is None:  # default: rank candidates in the order they appear in the prompt, best first
            ids = [line.split(" | ")[0] for line in prompt.split("<candidates>\n")[1].split("\n</candidates>")[0].split("\n")]
            ranking = [{"id": i, "score": 10 - n, "reason": f"r{n}", "related_citekeys": ["known2020", "ghost"],
                        "summary": "S.", "why_relevant": "W."} for n, i in enumerate(ids)]
        return json.dumps({"ranking": ranking})


class Fetch:
    def __init__(self, candidates):
        self.candidates, self.calls = candidates, 0

    def __call__(self):
        self.calls += 1
        return self.candidates


def recommend(state, fetch, llm, *, now=NOW, **kw):
    args = dict(state=state, corpus=CORPUS, interests=INTERESTS, context="my context", llm=llm, fetch=fetch,
                now=now, cooldown_days=3, later_days=14)
    args.update(kw)
    return run_recommend(**args)


def pending_state():
    state = empty_state()
    run = recommend(state, Fetch([cand(1)]), FakeLLM())
    assert run.status == "recommended"
    return state


# --- WIP = 1 and cooldown ---------------------------------------------------------


def test_pending_recommendation_blocks_everything_without_any_call():
    state = pending_state()
    fetch, llm = Fetch([cand(2)]), FakeLLM()
    for force in (False, True):  # --now does not lift WIP=1
        outcome = recommend(state, fetch, llm, force_now=force)
        assert outcome.status == "pending" and "decide" in outcome.message
    assert fetch.calls == 0 and llm.calls == 0


def test_cooldown_counts_from_the_decision_and_now_overrides_it():
    state = pending_state()
    apply_decision(state, state["pending"]["rec_id"], "skip", "weak", NOW, later_days=14)
    fetch, llm = Fetch([cand(2)]), FakeLLM()

    blocked = recommend(state, fetch, llm, now=NOW + timedelta(days=2, hours=23))
    assert blocked.status == "cooldown" and fetch.calls == 0 and llm.calls == 0
    assert recommend(state, fetch, llm, now=NOW + timedelta(days=3)).status == "recommended"

    state2 = copy.deepcopy(state)
    state2["pending"] = None
    assert recommend(state2, fetch, llm, now=NOW + timedelta(hours=1), force_now=True).status == "recommended"


def test_recommendation_sets_pending_with_the_top_scored_paper():
    state = empty_state()
    ranking = [{"id": cand(1)["id"], "score": 4, "reason": "a"}, {"id": cand(2)["id"], "score": 9, "reason": "b",
               "summary": "Sum.", "why_relevant": "Why."}, {"id": "arxiv:bogus", "score": 10}]
    outcome = recommend(state, Fetch([cand(1), cand(2)]), FakeLLM(ranking))
    pending = state["pending"]
    assert pending["paper"]["id"] == cand(2)["id"] and pending["rec_id"] == "rec-20260310-1"
    assert pending["summary"] == "Sum." and any("bogus" in n for n in outcome.notes)
    assert state["last_decision_at"] is None  # a recommendation alone does not start the cooldown


def test_candidates_in_the_corpus_or_already_decided_are_excluded_and_later_expires():
    state = empty_state()
    fetch = Fetch([cand(1), cand(2, title="A known paper about repair"), cand(3), cand(4)])
    first = recommend(state, fetch, FakeLLM())  # corpus duplicate (cand 2) never shown
    shown = {first.recommendation["paper"]["id"]}
    apply_decision(state, state["pending"]["rec_id"], "later", None, NOW, later_days=14)
    second = recommend(state, fetch, FakeLLM(), now=NOW + timedelta(days=3))
    shown.add(second.recommendation["paper"]["id"])
    assert shown == {cand(1)["id"], cand(3)["id"]} or cand(2)["id"] not in shown
    assert cand(2)["id"] not in shown and len(shown) == 2  # the "later" paper stayed hidden

    apply_decision(state, state["pending"]["rec_id"], "skip", "off-topic", NOW + timedelta(days=3), later_days=14)
    after_expiry = recommend(state, fetch, FakeLLM(), now=NOW + timedelta(days=20))
    assert after_expiry.recommendation["paper"]["id"] in {cand(1)["id"], cand(3)["id"], cand(4)["id"]}
    assert after_expiry.recommendation["paper"]["id"] not in {x["paper_id"] for x in state["history"] if x["decision"] == "skip"}


def test_no_candidates_makes_no_llm_call():
    llm = FakeLLM()
    outcome = recommend(empty_state(), Fetch([cand(1, title="A known paper about repair")]), llm)
    assert outcome.status == "no_candidates" and llm.calls == 0


# --- feedback and prompt determinism ----------------------------------------------------


def test_past_decisions_are_injected_as_feedback_and_prompt_ignores_candidate_order():
    state = empty_state()
    state["history"] = [{"rec_id": "x", "paper_id": "p1", "title": "Boring survey", "decision": "skip",
                         "reason": "weak", "decided_at": "2026-01-01T00:00:00"},
                        {"rec_id": "y", "paper_id": "p2", "title": "Useful tool paper", "decision": "add",
                         "reason": "", "decided_at": "2026-01-02T00:00:00"}]
    prompts = []
    for order in ([cand(1), cand(2), cand(3)], [cand(3), cand(1), cand(2)]):
        llm = FakeLLM()
        s = copy.deepcopy(state)
        recommend(s, Fetch(order), llm)
        prompts.append(llm.prompts[0])
    assert prompts[0] == prompts[1]
    assert "SKIP (weak) | Boring survey" in prompts[0] and "ADD | Useful tool paper" in prompts[0]


def test_prompt_is_cut_to_the_most_topical_candidates():
    on_topic = [cand(n) for n in range(1, 4)]
    off_topic = [cand(n, abstract="Cooking recipes.") for n in range(4, 10)]
    llm = FakeLLM()
    recommend(empty_state(), Fetch(on_topic + off_topic), llm, max_candidates=3)
    shown = llm.prompts[0].split("<candidates>\n")[1]
    assert all(c["id"] in shown for c in on_topic) and not any(c["id"] in shown for c in off_topic)


def test_validate_answer_ranks_unranked_candidates_last_and_filters_citekeys():
    cands = [cand(1), cand(2), cand(3)]
    answer = json.dumps({"ranking": [{"id": cands[1]["id"], "score": 7, "reason": "r", "related_citekeys": ["known2020", "ghost"]}]})
    ranked, notes = validate_recommend_answer(answer, cands, {"known2020"})
    assert [r["id"] for r in ranked] == [cands[1]["id"], cands[0]["id"], cands[2]["id"]]
    assert ranked[0]["related_citekeys"] == ["known2020"] and ranked[1]["score"] == 0
    assert any("not ranked" in n for n in notes)


# --- pool mode (evaluation) is isolated -----------------------------------------------------


def test_pool_mode_ignores_and_never_modifies_the_real_queue_state():
    real = pending_state()
    real["history"].append({"rec_id": "z", "paper_id": "arxiv:2602.00002", "title": "Hidden", "decision": "skip",
                            "reason": "", "decided_at": "2026-01-01T00:00:00"})
    before = copy.deepcopy(real)
    pool = [cand(n) for n in range(1, 4)]
    llm = FakeLLM()
    outcome = recommend(empty_state(), Fetch(pool), llm, pool_mode=True)  # what the CLI passes: a fresh state
    assert outcome.status == "pool_ranked" and len(outcome.ranking) == 3 and outcome.recommendation is None
    assert "(no decisions yet)" in llm.prompts[0] and real == before


def _project(tmp_path: Path, *, adapters: str = "") -> Path:
    (tmp_path / "interests.yaml").write_text(
        "topics:\n  - {name: Core, weight: 1.0, keywords: [program repair]}\nextraction_fields: []\n", encoding="utf-8")
    (tmp_path / "my_context.md").write_text("## Current research direction\nRepair.\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data/corpus.jsonl").write_text(json.dumps({"citekey": "known2020", "title": "A Known Paper About Repair"}) + "\n", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(
        "paths:\n  papers_inbox: papers_inbox\n  corpus_path: data/corpus.jsonl\n  state_path: data/state.json\n"
        "  cache_path: data/cache.json\n  call_log_path: data/calls.jsonl\n  reports_dir: reports\n"
        "  obsidian_vault: vault\n  http_cache_path: data/http.json\n"
        f"llm:\n  model: m\n  daily_call_limit: 50\nqueue:\n  cooldown_days: 3\n  later_days: 14\nadapters:\n{adapters or '  obsidian: false'}\n",
        encoding="utf-8",
    )
    return config


def test_cli_pool_mode_leaves_state_json_alone_and_writes_a_ranking(tmp_path, monkeypatch):
    config = _project(tmp_path)
    state_file = tmp_path / "data/state.json"
    state_file.write_text(json.dumps({"schema_version": 1, "pending": {"rec_id": "rec-x", "paper": {"id": "p", "title": "T"}}}), encoding="utf-8")
    before = state_file.read_bytes()
    pool = tmp_path / "pool.jsonl"
    pool.write_text("\n".join(json.dumps({"id": f"c{n}", "title": f"T{n}", "abstract": "Program repair.", "label": n % 2}) for n in range(1, 4)) + "\n", encoding="utf-8")
    monkeypatch.setattr(cli, "LLMClient", lambda cfg, replay=False: FakeLLM())

    assert cli.main(["--config", str(config), "recommend", "--pool", str(pool), "--out", str(tmp_path / "rank.json")]) == 0
    assert state_file.read_bytes() == before  # pending recommendation untouched, no pool data written into it
    ranking = json.loads((tmp_path / "rank.json").read_text())["ranking"]
    assert [r["id"] for r in ranking] == ["c1", "c2", "c3"]


def test_cli_recommend_while_pending_makes_no_llm_or_network_call(tmp_path, monkeypatch, capsys):
    config = _project(tmp_path)
    (tmp_path / "data/state.json").write_text(json.dumps({"schema_version": 1, "pending": {"rec_id": "rec-1", "paper": {"id": "p", "title": "Waiting paper"}}}), encoding="utf-8")

    class Forbidden:
        def generate(self, *a, **k):
            raise AssertionError("LLM must not be called while a recommendation is pending")

    monkeypatch.setattr(cli, "LLMClient", lambda cfg, replay=False: Forbidden())
    monkeypatch.setattr(cli, "fetch_arxiv_candidates", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network")))
    assert cli.main(["--config", str(config), "recommend", "--now"]) == 0
    assert "Waiting paper" in capsys.readouterr().out


def test_cli_arxiv_requires_the_adapter_but_only_when_it_is_needed(tmp_path, monkeypatch, capsys):
    config = _project(tmp_path)  # adapters.arxiv_recommend is not enabled
    monkeypatch.setattr(cli, "LLMClient", lambda cfg, replay=False: FakeLLM())
    assert cli.main(["--config", str(config), "recommend"]) == 2
    assert "arxiv_recommend" in capsys.readouterr().err


# --- decide ---------------------------------------------------------------------------------


def test_decide_records_history_starts_cooldown_and_validates_input():
    state = pending_state()
    rec_id = state["pending"]["rec_id"]
    with pytest.raises(DecisionError):
        apply_decision(state, "rec-other", "add", None, NOW, later_days=14)
    with pytest.raises(DecisionError):
        apply_decision(state, rec_id, "add", "because", NOW, later_days=14)
    with pytest.raises(DecisionError):
        apply_decision(state, rec_id, "maybe", None, NOW, later_days=14)
    entry = apply_decision(state, state["pending"]["paper"]["id"], "later", "not-now", NOW, later_days=14)
    assert state["pending"] is None and state["last_decision_at"] == "2026-03-10T09:00:00"
    assert state["history"][0]["later_until"] == "2026-03-24T09:00:00" and entry["paper"]["title"]
    with pytest.raises(DecisionError):
        apply_decision(state, rec_id, "skip", None, NOW, later_days=14)  # nothing pending any more


def test_citekeys_are_lowercase_scholar_style_and_unique():
    paper = cand(1, title="The Repair of Running Programs")
    assert make_citekey(paper, set()) == "lovelace2026repair"
    assert make_citekey(paper, {"lovelace2026repair"}) == "lovelace2026repaira"
    record = paper_to_record(paper, "lovelace2026repair")
    assert record["arxiv_id"] == "2602.00001" and record["source"] == "abstract-only" and record["origin"] == "recommended"


def test_arxiv_feed_and_query():
    xml = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2602.01234v2</id>
      <published>2026-02-03T00:00:00Z</published><title> A  Title
      here </title><summary> An abstract. </summary><author><name>Ada Lovelace</name></author></entry>
      <entry><id>http://arxiv.org/abs/2602.99999v1</id><title>No abstract</title></entry></feed>"""
    [paper] = parse_arxiv_feed(xml)
    assert paper["id"] == "arxiv:2602.01234" and paper["title"] == "A Title here" and paper["year"] == 2026
    assert paper["authors"] == ["Ada Lovelace"]
    url = arxiv_search_url(INTERESTS, 20)
    assert "cat%3Acs.SE" in url and "max_results=20" in url and "sortBy=submittedDate" in url


# --- sync-decisions (notes edited by the user) -----------------------------------------------------


def _edit_note(path: Path, **frontmatter):
    for key, value in frontmatter.items():
        set_note_frontmatter_value(path, key, value)


def test_sync_applies_note_decisions_marks_notes_and_keeps_the_users_text(tmp_path):
    state = pending_state()
    note = write_recommendation_note(tmp_path, state["pending"], date="2026-03-10")
    note.write_text(note.read_text(encoding="utf-8") + "my private remark\n", encoding="utf-8")

    untouched = sync_decisions(copy.deepcopy(state), tmp_path, NOW, later_days=14)  # still "pending" in the note
    assert untouched.applied == []

    _edit_note(note, decision="skip", reason="weak")
    result = sync_decisions(state, tmp_path, NOW, later_days=14)
    assert [e["decision"] for e in result.applied] == ["skip"] and state["pending"] is None
    assert state["history"][0]["reason"] == "weak"
    assert "my private remark" in note.read_text(encoding="utf-8")
    [parsed] = read_recommendation_notes(tmp_path)
    assert parsed.processed is True and parsed.decision == "skip"
    assert sync_decisions(state, tmp_path, NOW, later_days=14).applied == []  # processed notes are not applied again


def test_sync_handles_unknown_values_and_notes_already_decided_with_the_cli(tmp_path):
    state = pending_state()
    note = write_recommendation_note(tmp_path, state["pending"], date="2026-03-10")
    _edit_note(note, decision="maybe")
    assert "unknown decision" in sync_decisions(state, tmp_path, NOW, later_days=14).warnings[0]
    assert state["pending"] is not None

    _edit_note(note, decision="add", reason="because")
    apply_decision(state, state["pending"]["rec_id"], "skip", None, NOW, later_days=14)  # decided via the CLI first
    result = sync_decisions(state, tmp_path, NOW, later_days=14)
    assert result.applied == [] and result.stale == [note.name] and state["history"][0]["decision"] == "skip"
