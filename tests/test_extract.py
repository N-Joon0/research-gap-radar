"""extract: schema built from interests.yaml (no domain names in code), verification, skip logic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gap_radar.config import ExtractionField, Interests
from gap_radar.extract import (
    ExtractionError,
    build_prompt,
    extract_record,
    needs_extraction,
    parse_response,
    run_extract,
)
from gap_radar.llm_client import CacheMissError, DailyLimitExceededError, LLMError

# A deliberately non-APR profile: the code must work from these definitions alone.
BIO = Interests(
    profile_name="Marine biology",
    profile_description="Coral reef ecology.",
    arxiv_categories=(),
    topics=(),
    extraction_fields=(
        ExtractionField(name="habitat", type="single_select", values=("Reef", "Open_ocean"), verify="none"),
        ExtractionField(name="methods", type="multi_select", values=("Field_survey", "Genomics"), verify="none"),
        ExtractionField(name="species", type="free_list", verify="mention", coverage_axis=True),
        ExtractionField(
            name="lang", type="multi_select", values=("C/C++", "R"),
            aliases={"C/C++": ("C++", "C/C++")}, verify="mention",
        ),
    ),
)

PAPER = (
    "## ABSTRACT\nWe surveyed Acropora cervicornis on the reef and used R for the analysis.\n"
    "## LIMITATIONS\nOur sample covers only shallow sites, so deep-water bleaching\nremains un-\nstudied."
)


class FakeLLM:
    def __init__(self, answer: str | Exception):
        self.answer, self.calls, self.prompts = answer, 0, []

    def generate(self, prompt, **kwargs):
        self.calls += 1
        self.prompts.append((prompt, kwargs))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


GOOD_ANSWER = json.dumps(
    {
        "fields": {
            "habitat": "Reef",
            "methods": ["Field_survey", "genomics", "Telepathy"],
            "species": ["Acropora cervicornis", "Pocillopora damicornis"],
            "lang": ["R", "C/C++"],
        },
        "limitations": [
            {
                "text": "Only shallow sites were sampled.",
                "evidence": "Our sample covers only shallow sites, so deep-water bleaching remains unstudied.",
                "section": "LIMITATIONS",
            },
            {"text": "Invented limitation.", "evidence": "The authors admit nothing here.", "section": "LIMITATIONS"},
            {"text": "", "evidence": "dropped: empty text"},
        ],
    }
)


def make_record(**over):
    record = {"citekey": "k1", "title": "Corals", "source": "abstract-only", "abstract": "x", "abstract_missing": False}
    record.update(over)
    return record


def write_fulltext(tmp_path: Path, record: dict) -> dict:
    body = {"section_parse": "ok", "sections": {"abstract": "A.", "limitations": "Only shallow sites."}, "body": "b"}
    path = tmp_path / "ft.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return {**record, "source": "full-text", "text_path": "ft.json"}


def run(record, llm, tmp_path, interests=BIO):
    return extract_record(record, llm, interests, model="m", base_dir=tmp_path, max_chars=10_000)


def test_prompt_is_built_from_field_definitions():
    prompt = build_prompt(BIO, title="T", source_label="abstract only", text="body")
    assert '"habitat"' in prompt and "Open_ocean" in prompt and '"species"' in prompt
    assert "Marine biology" in prompt and "VERBATIM" in prompt


def test_extract_enforces_values_and_verifies_against_text(tmp_path):
    record = make_record()
    record["abstract"] = PAPER.split("## LIMITATIONS")[0].removeprefix("## ABSTRACT\n").strip()
    llm = FakeLLM(GOOD_ANSWER)
    run(record, llm, tmp_path)

    fields = record["fields"]
    assert fields["habitat"] == "Reef"
    assert fields["methods"] == ["Field_survey", "Genomics"]  # case-insensitive match, unknown value dropped
    assert fields["species"] == ["Acropora cervicornis"]  # Pocillopora is not in the text
    assert fields["lang"] == ["R"]  # "C/C++" is not mentioned in the text
    v = record["extraction"]["verification"]
    assert v["invalid_values"] == [{"field": "methods", "value": "Telepathy"}]
    assert {"field": "species", "value": "Pocillopora damicornis"} in v["unverified_values"]
    assert record["extraction"]["fields_rejected"]["lang"] == ["C/C++"]
    assert record["extraction_schema_hash"] == BIO.schema_hash() and record["model"] == "m"


def test_limitation_evidence_is_checked_with_hyphenation_and_whitespace_normalization(tmp_path):
    record = write_fulltext(tmp_path, make_record())
    record_text = "## ABSTRACT\nA.\n\n## LIMITATIONS\nOur sample covers only shallow sites, so deep-water bleaching\nremains un-\nstudied."
    (tmp_path / "ft.json").write_text(
        json.dumps({"section_parse": "ok", "sections": {"abstract": "A.", "limitations": record_text.split("## LIMITATIONS\n")[1]}, "body": ""}),
        encoding="utf-8",
    )
    run(record, FakeLLM(GOOD_ANSWER), tmp_path)
    lims = record["limitations"]
    assert [item["verified"] for item in lims] == [True, False]  # the empty-text item is dropped
    assert record["extraction"]["verification"]["limitations_verified"] == 1
    assert record["extraction"]["input"] == "full-text"


def test_single_select_not_stated_and_empty_lists(tmp_path):
    answer = json.dumps({"fields": {"habitat": "Moon", "methods": "not_stated"}, "limitations": []})
    record = make_record()
    run(record, FakeLLM(answer), tmp_path)
    assert record["fields"]["habitat"] == "not_stated" and record["fields"]["methods"] == []
    assert record["limitations"] == []


def test_title_only_record_is_skipped_without_calling_the_model(tmp_path):
    llm = FakeLLM(GOOD_ANSWER)
    record = make_record(source="title-only", abstract="", abstract_missing=True)
    run(record, llm, tmp_path)
    assert llm.calls == 0 and record["extraction"]["status"] == "skipped"


def test_parse_response_accepts_code_fences_and_rejects_garbage():
    assert parse_response('```json\n{"fields": {}, "limitations": []}\n```')["fields"] == {}
    assert parse_response('Here you go: {"fields": {"a": 1}}')["fields"] == {"a": 1}
    for bad in ("no json", '{"fields": []}', '{"fields": {}, "limitations": "x"}'):
        with pytest.raises(ExtractionError):
            parse_response(bad)


def test_changed_input_text_triggers_reextraction_of_only_that_record(tmp_path):
    def fulltext(name, limitations):
        (tmp_path / f"{name}.json").write_text(
            json.dumps({"section_parse": "ok", "sections": {"abstract": "A.", "limitations": limitations}, "body": ""}),
            encoding="utf-8",
        )
        return make_record(citekey=name, source="full-text", text_path=f"{name}.json")

    a, b = fulltext("a", "Short."), fulltext("b", "Short.")
    llm = FakeLLM(GOOD_ANSWER)
    kw = dict(model="m", base_dir=tmp_path, max_chars=1000, prompt_version="p1")
    assert run_extract([a, b], llm, BIO, **kw).extracted == 2 and llm.calls == 2
    assert a["extraction"]["input_hash"] and a["extraction"]["truncated_sections"] == []

    assert run_extract([a, b], llm, BIO, **kw).skipped_done == 2 and llm.calls == 2  # unchanged input
    fulltext("b", "A new, longer limitations section after re-parsing.")  # only b's parsed text changes
    stats = run_extract([a, b], llm, BIO, **kw)
    assert stats.extracted == 1 and stats.skipped_done == 1 and llm.calls == 3


def test_up_to_date_records_are_skipped_but_changes_trigger_reextraction(tmp_path):
    record = make_record()
    llm = FakeLLM(GOOD_ANSWER)
    kw = dict(model="m", base_dir=tmp_path, max_chars=1000, prompt_version="p1")
    stats = run_extract([record], llm, BIO, **kw)
    assert stats.extracted == 1 and llm.calls == 1
    assert run_extract([record], llm, BIO, **kw).skipped_done == 1 and llm.calls == 1
    assert not needs_extraction(record, BIO, "m", "p1")
    assert needs_extraction(record, BIO, "other-model", "p1")
    assert needs_extraction(record, BIO, "m", "p2")
    changed = Interests("x", "", (), (), BIO.extraction_fields[:2])
    assert needs_extraction(record, changed, "m", "p1")  # field definitions changed -> new schema hash
    assert run_extract([record], llm, BIO, force=True, **kw).extracted == 1 and llm.calls == 2


def test_run_extract_stops_on_daily_limit_and_after_repeated_errors(tmp_path):
    records = [make_record(citekey=f"k{i}") for i in range(5)]
    stats = run_extract(records, FakeLLM(DailyLimitExceededError("limit")), BIO, model="m", base_dir=tmp_path, max_chars=1000)
    assert stats.stopped_early == "limit" and stats.extracted == 0

    records = [make_record(citekey=f"k{i}") for i in range(5)]
    llm = FakeLLM(LLMError("quota"))
    stats = run_extract(records, llm, BIO, model="m", base_dir=tmp_path, max_chars=1000)
    assert llm.calls == 3 and len(stats.failed) == 3 and "consecutive" in stats.stopped_early
    assert records[0]["extraction"]["status"] == "error"


def test_replay_cache_miss_is_not_swallowed(tmp_path):
    with pytest.raises(CacheMissError):
        run_extract([make_record()], FakeLLM(CacheMissError("abc", "cache.json")), BIO, model="m", base_dir=tmp_path, max_chars=1000)
