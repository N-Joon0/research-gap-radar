"""ingest (normalization, section splitting), BibTeX/reference parsing, dedup and the HTTP client."""

from __future__ import annotations

import io
import urllib.error

import pytest

from gap_radar.import_bib import (
    apply_crossref,
    entry_to_record,
    format_bibtex,
    merge_records,
    parse_bibtex,
    parse_reference,
    plain,
)
from gap_radar.ingest import (
    TRUNCATION_MARK,
    build_extraction_text,
    clean_text,
    normalize_for_match,
    select_text_for_extraction,
    split_sections,
)
from gap_radar.scholarly_api import HttpClient, HttpError, OfflineMiss, title_similarity

# --- ingest ------------------------------------------------------------------


def test_clean_text_joins_hyphenation_and_ligatures():
    assert clean_text("fuzz-\ning of ﬁles") == "fuzzing of files"
    assert "-\n" in clean_text("a well-\nKnown")  # only lower-case continuations are joined


def test_normalize_for_match_is_whitespace_and_case_insensitive():
    a = normalize_for_match("Our  prototype\nstill relies on  “developer-annotated” points.")
    b = normalize_for_match("our prototype still relies on \"developer-annotated\" points.")
    assert a == b


SAMPLE_PAPER = """Some Title
Author One
Abstract
We study repair. It works.
1 Introduction
Bugs are bad.
2 Approach
2.1 Details
We do things.
3 Evaluation
We evaluate on Defects4J.
4 Threats to Validity
Our prototype relies on manual annotations.
5 Conclusion
Done.
References
[1] Someone. A paper.
"""


def test_split_sections_finds_core_sections_and_stops_at_references():
    doc = split_sections(SAMPLE_PAPER)
    assert doc.section_parse == "ok"
    assert doc.sections["introduction"] == "Bugs are bad."
    assert "Defects4J" in doc.sections["evaluation"]
    assert doc.sections["limitations"].startswith("Our prototype")
    assert "Someone" not in doc.body


def test_subsections_do_not_close_their_parent_section():
    doc = split_sections("1 Introduction\nA\n1.1 Motivation\nB\n2 Method\nC\n")
    assert doc.sections["introduction"] == "A\n1.1 Motivation\nB"


def test_heading_number_on_separate_line_is_joined():
    doc = split_sections("Abstract\nText.\n1\nINTRODUCTION\nHello.\n2 Method\nM\n")
    assert doc.sections["introduction"] == "Hello."


def test_experiment_setup_and_discussions_and_threats_headings_are_recognized():
    paper = (
        "Abstract\nA text.\n1 Introduction\nIntro text.\n"
        "4 EXPERIMENT SETUP\nWe implemented it for Java.\n"
        "5 EXPERIMENTAL RESULTS\nIt works.\n"
        "6 Discussions and threats to validity\nOnly small programs were used.\n"
        "7 Conclusion\nDone.\nReferences\n[1] x\n"
    )
    doc = split_sections(paper)
    assert "Java" in doc.sections["evaluation"] and "It works." in doc.sections["evaluation"]  # parts merged
    assert doc.sections["limitations"] == "Only small programs were used."


def test_repeated_discussion_headings_are_merged_into_limitations():
    doc = split_sections(
        "1 Introduction\nIntro text.\n5 Discussion\nFirst.\n6 Results\nR.\n7 Limitations\nSecond.\n8 Conclusion\nC.\n"
    )
    assert doc.sections["limitations"] == "First.\n\nSecond."


def test_table_rows_that_look_like_numbered_headings_do_not_cut_a_section():
    paper = (
        "1 Introduction\nIntro text.\n2 Background\nB.\n3 Evaluation\nWe ran everything.\n"
        "50 Number of bugs triggered\n9 Closure\n26 Lang\nMore results after the table.\n"
        "4 Discussion\nLimits.\n5 Conclusion\nDone.\n"
    )
    doc = split_sections(paper)
    assert "More results after the table." in doc.sections["evaluation"]
    assert doc.sections["limitations"] == "Limits."
    # a heading that follows the previous number is still recognized
    assert split_sections("1 Introduction\nI text.\n2 Method\nM.\n3 Evaluation\nE.\n").sections["introduction"] == "I text."


def test_number_and_generic_title_on_separate_lines_close_the_previous_section():
    doc = split_sections("Abstract\nA.\n1\nINTRODUCTION\nIntro text.\n2\nBackground\nOther text.\n3 Evaluation\nE.\n4 Conclusion\nC.\n")
    assert doc.sections["introduction"] == "Intro text."  # "2 / Background" ends the introduction


def _paper(intro=0, evaluation=0, limitations=0, conclusion=0):
    sections = {"abstract": "A" * 100}
    for name, n in (("introduction", intro), ("evaluation", evaluation), ("limitations", limitations), ("conclusion", conclusion)):
        if n:
            sections[name] = name[0] * n
    return {"section_parse": "ok", "sections": sections, "body": ""}


def test_budget_keeps_limitations_and_conclusion_whole_and_cuts_intro_and_evaluation():
    built = build_extraction_text(_paper(intro=30000, evaluation=30000, limitations=12000, conclusion=2500), max_chars=40000)
    assert len(built.text) <= 40000
    assert "l" * 12000 in built.text and "c" * 2500 in built.text  # protected sections intact
    assert set(built.truncated) == {"introduction", "evaluation"} and built.text.count(TRUNCATION_MARK) == 2
    intro_len, eval_len = built.text.count("i"), built.text.count("e")
    assert abs(intro_len - eval_len) < 300  # equal shares of the leftover budget


def test_short_section_frees_its_share_for_the_other_and_nothing_is_cut_when_it_fits():
    built = build_extraction_text(_paper(intro=500, evaluation=30000, limitations=1000, conclusion=500), max_chars=20000)
    assert "i" * 500 in built.text and built.truncated == ("evaluation",)
    fits = build_extraction_text(_paper(intro=500, evaluation=500, limitations=500, conclusion=500), max_chars=20000)
    assert fits.truncated == () and TRUNCATION_MARK not in fits.text


def test_protected_sections_are_shortened_only_when_they_alone_exceed_the_budget():
    built = build_extraction_text(_paper(intro=5000, evaluation=5000, limitations=30000, conclusion=30000), max_chars=10000)
    assert len(built.text) <= 10000
    assert "introduction" in built.truncated and "evaluation" in built.truncated  # dropped entirely, no room
    assert "## LIMITATIONS" in built.text and "## CONCLUSION" in built.text


def test_failed_parse_falls_back_to_truncated_body():
    built = build_extraction_text({"section_parse": "failed", "sections": {}, "body": "x" * 100}, max_chars=10)
    assert built.used_fallback and built.text == "x" * 10


def test_split_sections_failed_uses_body_fallback():
    doc = split_sections("just some text without headings\nmore text")
    assert doc.section_parse == "failed"
    text, fallback = select_text_for_extraction(doc.to_dict(), max_chars=10)
    assert fallback and text == "just some "


# --- BibTeX -------------------------------------------------------------------

BIB = """@comment{ignored}
@article{le2011genprog,
  title={Genprog: A generic method for automatic software repair},
  author={Le Goues, Claire and Nguyen, ThanhVu},
  journal={Ieee transactions on software engineering},
  volume={38},
  pages={54--72},
  year={2011}
}
@inproceedings{Dup2011,
  title = "GenProg: a generic {method} for automatic software repair",
  author = {Le Goues, Claire},
  year = 2011,
  doi = {10.1109/TSE.2011.104}
}
"""


def test_parse_bibtex_handles_braces_quotes_and_bare_values():
    entries = parse_bibtex(BIB)
    assert [e["key"] for e in entries] == ["le2011genprog", "Dup2011"]
    assert entries[0]["pages"] == "54--72"
    assert plain(entries[1]["title"]) == "GenProg: a generic method for automatic software repair"
    assert entries[1]["year"] == "2011"


def test_bibtex_roundtrip():
    entries = parse_bibtex(BIB)
    assert parse_bibtex(format_bibtex(entries)) == sorted(entries, key=lambda e: e["key"])


def test_merge_deduplicates_by_normalized_title_and_fills_abstract():
    entries = parse_bibtex(BIB)
    entries[1]["abstract"] = "An abstract."
    first = entry_to_record(entries[0], dataset="kcse_positive")
    second = entry_to_record(entries[1], dataset=None)
    assert first["abstract_missing"] and first["source"] == "title-only"
    merged, stats = merge_records([first], [second])
    assert len(merged) == 1 and stats.duplicates == 1 and stats.filled == 1
    assert merged[0]["citekey"] == "le2011genprog"
    assert merged[0]["abstract"] == "An abstract." and merged[0]["source"] == "abstract-only"


# --- reference parsing ----------------------------------------------------------


def test_parse_reference_journal_with_initials():
    ref = parse_reference(
        "Le Goues, C., Nguyen, T., Forrest, S., & Weimer, W., GenProg: A generic method for "
        "automatic software repair, IEEE Transactions on Software Engineering, 38, 1, 54-72, 2012."
    )
    assert ref.authors[0] == "Le Goues, C." and ref.authors[-1] == "Weimer, W."
    assert ref.title == "GenProg: A generic method for automatic software repair"
    assert (ref.kind, ref.volume, ref.number, ref.pages, ref.year) == ("article", "38", "1", "54--72", "2012")


def test_parse_reference_title_containing_commas_and_proceedings():
    ref = parse_reference(
        "Kim, Y., Shin, S., Kim, H., & Yoon, J., Logs In, Patches Out: Automated Vulnerability "
        "Repair, 34th USENIX Security Symposium, 4401-4419, 2025."
    )
    assert ref.title == "Logs In, Patches Out: Automated Vulnerability Repair"
    assert ref.kind == "inproceedings" and ref.pages == "4401--4419"


def test_parse_reference_full_names_and_arxiv():
    ref = parse_reference("Yi Li, Shaohua Wang, and Tien N. Nguyen, DEAR: a novel approach, Proceedings of ICSE, 511-523, 2022.")
    assert ref.authors == ["Yi Li", "Shaohua Wang", "Tien N. Nguyen"] and ref.title == "DEAR: a novel approach"
    pre = parse_reference("Qwen Team, Qwen3 Technical Report, arXiv, 2505.09388, 2025.")
    assert pre.kind == "misc" and pre.arxiv_id == "2505.09388" and pre.authors == ["Qwen Team"]


def test_title_similarity_threshold_behaviour():
    assert title_similarity("GenProg: A Generic Method", "genprog a generic method") == 1.0
    assert title_similarity("Concolic program repair", "Dissecting American Fuzzy Lop") < 0.5


def test_crossref_short_title_does_not_replace_reference_title():
    entry = {"type": "inproceedings", "key": "k", "title": "NPEX: Repairing Java null pointer exceptions without tests"}
    apply_crossref(entry, {"title": ["NPEX"], "DOI": "10.1/x"})
    assert entry["title"].startswith("NPEX: Repairing") and entry["doi"] == "10.1/x"
    apply_crossref(entry, {"title": ["NPEX: Repairing Java Null Pointer Exceptions Without Tests"]})
    assert entry["title"].endswith("Without Tests")


# --- HTTP client ------------------------------------------------------------------


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_http(tmp_path, script, **kw):
    """script: list of items, each a body string or an HTTP status code to raise."""
    calls: list[str] = []
    sleeps: list[float] = []

    def opener(request, timeout):
        calls.append(request.full_url)
        item = script.pop(0)
        if isinstance(item, int):
            raise urllib.error.HTTPError(request.full_url, item, "err", {}, None)
        return FakeResponse(item.encode())

    http = HttpClient(
        cache_path=tmp_path / "http.json", opener=opener, sleep=sleeps.append, min_interval=0, **kw
    )
    return http, calls, sleeps


def test_http_retries_on_429_then_caches(tmp_path):
    http, calls, sleeps = make_http(tmp_path, [429, '{"ok": 1}'])
    assert http.get_json("https://x.test/a") == {"ok": 1}
    assert len(calls) == 2 and sleeps  # one retry with a back-off sleep
    assert http.get_json("https://x.test/a") == {"ok": 1} and len(calls) == 2  # served from cache
    reloaded = HttpClient(cache_path=tmp_path / "http.json", offline=True)
    assert reloaded.get_json("https://x.test/a") == {"ok": 1}


def test_http_404_is_cached_as_none_and_gives_up_after_retries(tmp_path):
    http, calls, _ = make_http(tmp_path, [404])
    assert http.get_text("https://x.test/missing") is None
    assert http.get_text("https://x.test/missing") is None and len(calls) == 1

    http2, calls2, _ = make_http(tmp_path / "b", [503, 503], max_retries=1)
    with pytest.raises(HttpError):
        http2.get_text("https://x.test/down")
    assert len(calls2) == 2


def test_http_offline_miss_raises(tmp_path):
    http = HttpClient(cache_path=tmp_path / "c.json", offline=True)
    with pytest.raises(OfflineMiss):
        http.get_text("https://x.test/never")
