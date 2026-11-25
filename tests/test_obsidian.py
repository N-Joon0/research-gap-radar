"""obsidian_adapter: managed-block-only updates, user text preservation, dashboard, notes, CLI export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gap_radar import cli
from gap_radar.config import ExtractionField, Interests
from gap_radar.obsidian_adapter import (
    CREATED,
    MARKER_END,
    MARKER_START,
    SKIPPED_MALFORMED,
    SKIPPED_UNMANAGED,
    UNCHANGED,
    UPDATED,
    dashboard_block,
    literature_block,
    mark_note_processed,
    parse_frontmatter,
    read_frontmatter,
    recommendation_block,
    set_frontmatter_value,
    upsert_note,
    write_dashboard,
    write_literature_note,
    write_recommendation_note,
    write_report_note,
)

# A non-APR profile: columns, inline fields and the dashboard must come from these definitions.
BIO = Interests(
    profile_name="Marine biology",
    profile_description="",
    arxiv_categories=(),
    topics=(),
    extraction_fields=(
        ExtractionField(name="habitat", type="single_select", values=("Reef", "Open_ocean")),
        ExtractionField(name="species", type="free_list"),
    ),
)

RECORD = {
    "citekey": "smith2020coral", "title": "Coral: A Study", "year": 2020, "venue": "J. Reefs", "dataset": "kcse_positive",
    "source": "full-text", "authors": ["Smith, A."], "abstract": "About corals.",
    "fields": {"habitat": "Reef", "species": ["Acropora", "Porites"]},
    "limitations": [{"text": "Only shallow sites.", "evidence": "We sampled only shallow sites.", "section": "LIMITATIONS", "verified": True},
                    {"text": "Odd claim.", "evidence": "x", "section": "", "verified": False}],
}


def test_upsert_creates_then_replaces_only_the_managed_block(tmp_path):
    note = tmp_path / "n.md"
    assert upsert_note(note, "first version", frontmatter={"status": "unread"}) == CREATED
    original = note.read_text(encoding="utf-8")
    assert original.startswith("---\nstatus: unread\n---\n") and "## My Thoughts" in original

    # the user edits outside the markers: frontmatter, a heading, free text before and after
    edited = (original.replace("status: unread", "status: reading\nrating: 4")
              .replace(MARKER_START, "Intro written by me.\n\n" + MARKER_START)
              + "\nMy idea: combine with X.\n")
    note.write_text(edited, encoding="utf-8")

    assert upsert_note(note, "second version") == UPDATED
    updated = note.read_text(encoding="utf-8")
    before, after = edited.split(MARKER_START)[0], edited.split(MARKER_END)[1]
    assert updated.startswith(before) and updated.endswith(after)  # everything outside is byte-identical
    assert "second version" in updated and "first version" not in updated
    assert upsert_note(note, "second version") == UNCHANGED
    assert read_frontmatter(note) == {"status": "reading", "rating": 4}


def test_a_note_without_proper_markers_is_never_rewritten(tmp_path):
    plain = tmp_path / "plain.md"
    plain.write_text("# My own note\nno markers here\n", encoding="utf-8")
    assert upsert_note(plain, "x") == SKIPPED_UNMANAGED and plain.read_text(encoding="utf-8") == "# My own note\nno markers here\n"
    for broken in (f"{MARKER_START}\nonly start\n", f"{MARKER_END}\n{MARKER_START}\n", f"{MARKER_START}{MARKER_START}{MARKER_END}"):
        path = tmp_path / "broken.md"
        path.write_text(broken, encoding="utf-8")
        assert upsert_note(path, "x") == SKIPPED_MALFORMED and path.read_text(encoding="utf-8") == broken


def test_set_frontmatter_value_touches_one_line_only():
    text = "---\n# my comment\nstatus: unread\nrating: 2\n---\n# Body\nstatus: not frontmatter\n"
    assert set_frontmatter_value(text, "status", "done") == text.replace("status: unread", 'status: "done"')
    assert set_frontmatter_value(text, "extra", True).startswith("---\n# my comment\nstatus: unread\nrating: 2\nextra: true\n---\n")
    assert parse_frontmatter(set_frontmatter_value(text, "rating", 5))["rating"] == 5
    with pytest.raises(ValueError):
        set_frontmatter_value("no frontmatter", "a", 1)


def test_literature_note_uses_inline_fields_from_the_profile_and_keeps_user_edits(tmp_path):
    path, status = write_literature_note(tmp_path, RECORD, BIO)
    assert status == CREATED and path == tmp_path / "10_Literature" / "smith2020coral.md"
    text = path.read_text(encoding="utf-8")
    assert "habitat:: Reef" in text and "species:: Acropora, Porites" in text  # fields come from interests, not code
    assert "citekey::" not in text and "year::" not in text  # these are frontmatter keys already
    assert "(verified, LIMITATIONS)" in text and "UNVERIFIED quote" in text
    assert parse_frontmatter(text) == {"citekey": "smith2020coral", "title": "Coral: A Study", "year": 2020, "status": "unread", "rating": 0}

    path.write_text(text.replace("rating: 0", "rating: 5") + "\nI should test this on Porites.\n", encoding="utf-8")
    changed = {**RECORD, "fields": {"habitat": "Open_ocean", "species": []}}
    assert write_literature_note(tmp_path, changed, BIO)[1] == UPDATED
    after = path.read_text(encoding="utf-8")
    assert "habitat:: Open_ocean" in after and "habitat:: Reef" not in after
    assert "rating: 5" in after and "I should test this on Porites." in after


def test_dashboard_columns_follow_extraction_fields_and_user_notes_survive(tmp_path):
    block = dashboard_block(BIO)
    assert "TABLE year, dataset, source, habitat, species" in block and "```dataview" in block
    assert 'FROM "10_Literature"' in block and 'FROM "00_Inbox"' in block
    path, status = write_dashboard(tmp_path, BIO)
    assert status == CREATED
    path.write_text(path.read_text(encoding="utf-8") + "my dashboard remark\n", encoding="utf-8")
    other = Interests("x", "", (), (), (ExtractionField(name="topic", type="free_list"),))
    assert write_dashboard(tmp_path, other)[1] == UPDATED
    text = path.read_text(encoding="utf-8")
    assert "year, dataset, source, topic" in text and "habitat" not in text and "my dashboard remark" in text


def test_report_notes_are_updated_in_place(tmp_path):
    path, status = write_report_note(tmp_path, "gap_1", "# Gap report\nv1", kind="gap-report", date="2026-01-01")
    assert status == CREATED and read_frontmatter(path) == {"type": "gap-report", "date": "2026-01-01"}
    path.write_text(path.read_text(encoding="utf-8") + "my reading notes\n", encoding="utf-8")
    assert write_report_note(tmp_path, "gap_1", "# Gap report\nv2", kind="gap-report", date="2026-01-02")[1] == UPDATED
    text = path.read_text(encoding="utf-8")
    assert "v2" in text and "v1" not in text and "my reading notes" in text


REC = {"rec_id": "rec-20260310-1", "score": 8, "reason": "r", "summary": "A summary.", "why_relevant": "Because.",
       "related_citekeys": ["known2020"], "recommended_at": "2026-03-10T09:00:00",
       "paper": {"id": "arxiv:2602.00001", "title": "Some: Title", "year": 2026, "url": "https://arxiv.org/abs/2602.00001"}}


def test_recommendation_note_is_the_decision_ui_and_marking_it_changes_one_line(tmp_path):
    path = write_recommendation_note(tmp_path, REC, date="2026-03-10")
    assert path == tmp_path / "00_Inbox" / "Rec_2026-03-10.md"
    assert read_frontmatter(path) == {"rec_id": "rec-20260310-1", "paper_id": "arxiv:2602.00001", "decision": "pending",
                                      "reason": "", "decision_processed": False}
    assert "A summary." in path.read_text(encoding="utf-8") and "known2020" in recommendation_block(REC)

    before = path.read_text(encoding="utf-8")
    mark_note_processed(path)
    after = path.read_text(encoding="utf-8")
    assert [a for a, b in zip(after.splitlines(), before.splitlines()) if a != b] == ["decision_processed: true"]
    assert len(after.splitlines()) == len(before.splitlines())

    second = write_recommendation_note(tmp_path, REC, date="2026-03-10")  # same day: a new file, no overwrite
    assert second.name == "Rec_2026-03-10-2.md" and path.read_text(encoding="utf-8") == after


def test_cli_export_notes_writes_notes_and_dashboard_without_touching_foreign_notes(tmp_path):
    (tmp_path / "interests.yaml").write_text("topics: []\nextraction_fields:\n  - {name: habitat, type: free_list}\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data/corpus.jsonl").write_text("\n".join(json.dumps(r) for r in (
        {**RECORD, "fields": {"habitat": ["Reef"]}}, {"citekey": "other2021x", "title": "Other", "dataset": "d"})) + "\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        "paths:\n  papers_inbox: p\n  corpus_path: data/corpus.jsonl\n  state_path: data/state.json\n  cache_path: data/c.json\n"
        "  call_log_path: data/l.jsonl\n  obsidian_vault: vault\nllm:\n  model: m\n  daily_call_limit: 1\nqueue:\n  cooldown_days: 3\n  later_days: 14\n", encoding="utf-8")
    foreign = tmp_path / "vault" / "10_Literature" / "other2021x.md"
    foreign.parent.mkdir(parents=True)
    foreign.write_text("# I wrote this myself\n", encoding="utf-8")

    assert cli.main(["--config", str(tmp_path / "config.yaml"), "export-notes"]) == 0
    assert foreign.read_text(encoding="utf-8") == "# I wrote this myself\n"
    assert "habitat:: Reef" in (tmp_path / "vault/10_Literature/smith2020coral.md").read_text(encoding="utf-8")
    assert "TABLE year, dataset, source, habitat" in (tmp_path / "vault/00_Dashboard.md").read_text(encoding="utf-8")
    assert cli.main(["--config", str(tmp_path / "config.yaml"), "export-notes", "--dataset", "kcse_positive"]) == 0
