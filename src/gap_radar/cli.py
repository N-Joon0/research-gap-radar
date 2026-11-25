"""Command-line entry point (`gap-radar`)."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

from . import __version__
from .analyze import (
    GAP_PROMPT_VERSION,
    NOVELTY_PROMPT_VERSION,
    AnalysisError,
    eligible_records,
    idea_from_context,
    render_gap_report,
    render_novelty_report,
    run_gap,
    run_novelty,
)
from .config import Config, ConfigError, load_config, load_dotenv, load_interests
from .eval_runner import (
    EvalError,
    build_pool,
    parse_held_out,
    render_eval_report,
    run_recommend_evaluation,
    verify_frozen,
)
from .extract import EXTRACT_PROMPT_VERSION, run_extract
from .import_bib import (
    build_bib_from_refs,
    entry_to_record,
    enrich_missing_abstracts,
    format_bibtex,
    format_report,
    merge_records,
    parse_bibtex,
    read_reference_file,
)
from .ingest import PdfError, ingest_into_corpus, ingest_pdf
from .llm_client import LLMClient, LLMError, estimate_cost, summarize_calls
from .obsidian_adapter import (
    LITERATURE_DIR,
    write_dashboard,
    write_literature_note,
    write_recommendation_note,
    write_report_note,
)
from .recommend import (
    DECISIONS,
    REASON_TAGS,
    RECOMMEND_PROMPT_VERSION,
    DecisionError,
    apply_decision,
    empty_state,
    fetch_arxiv_candidates,
    load_pool,
    load_queue_state,
    make_citekey,
    paper_to_record,
    run_recommend,
    sync_decisions,
)
from .scholarly_api import HttpClient, HttpError
from .storage import atomic_write_text, canonical_dumps, load_corpus, read_jsonl, save_corpus, save_state, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gap-radar",
        description="LLM-assisted literature corpus, research gap and novelty analysis.",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="never call the LLM API: answer only from the replay cache "
        "(a cache miss aborts with an error). Also keeps scholarly lookups offline (cache only).",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="path to config.yaml (default: $GAP_RADAR_CONFIG or ./config.yaml)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p = sub.add_parser(
        "make-bib",
        help="build a .bib from a reference list (text file) and the PDFs in papers_inbox/",
    )
    p.add_argument("--refs", required=True, metavar="FILE", help="reference list, one '[n] ...' entry per line")
    p.add_argument("--pdf-dir", metavar="DIR", help="PDF folder (default: paths.papers_inbox)")
    p.add_argument("--out", default="data/private/refs_generated.bib", metavar="FILE")
    p.add_argument("--no-network", action="store_true", help="skip Crossref/OpenAlex/arXiv lookups")

    p = sub.add_parser("import-bib", help="import a .bib into the corpus (dedup + abstract enrichment)")
    p.add_argument("bib", metavar="FILE")
    p.add_argument("--dataset", metavar="NAME", help="dataset tag stored on new records (e.g. kcse_positive)")
    p.add_argument("--no-enrich", action="store_true", help="do not look up missing abstracts online")

    p = sub.add_parser("ingest", help="extract full text and sections from PDFs and attach them to corpus records")
    p.add_argument("--pdf-dir", metavar="DIR", help="PDF folder (default: paths.papers_inbox)")

    p = sub.add_parser(
        "extract",
        help="LLM structured extraction (fields from interests.yaml + limitations) with evidence verification",
    )
    p.add_argument("--citekey", action="append", metavar="KEY", help="only this record (repeatable)")
    p.add_argument("--dataset", metavar="NAME", help="only records with this dataset tag")
    p.add_argument("--limit", type=int, metavar="N", help="extract at most N records in this run")
    p.add_argument("--force", action="store_true", help="re-extract even if up to date")

    p = sub.add_parser("gap", help="limitation clusters + coverage holes -> grounded gap hypotheses (report)")
    p.add_argument("--dataset", metavar="NAME", help="only records with this dataset tag")
    p.add_argument("--context", metavar="FILE", help="research context (default: paths.context_path)")
    p.add_argument("--out", metavar="FILE", help="report path (default: <reports_dir>/gap_<date>.md)")

    p = sub.add_parser("novelty", help="compare an idea with the corpus: similar prior work and differences (report)")
    p.add_argument("--idea", metavar="TEXT", help="the idea, as text")
    p.add_argument("--idea-file", metavar="FILE", help="file with the idea (default: 'Ideas in progress' of the context)")
    p.add_argument("--dataset", metavar="NAME", help="only records with this dataset tag")
    p.add_argument("--context", metavar="FILE", help="research context used when no idea is given")
    p.add_argument("--top", type=int, default=8, metavar="N", help="papers to rank (default 8)")
    p.add_argument("--max-candidates", type=int, default=60, metavar="N", help="papers sent to the model (default 60)")
    p.add_argument("--out", metavar="FILE", help="report path (default: <reports_dir>/novelty_<date>.md)")

    p = sub.add_parser(
        "recommend",
        help="recommend ONE new paper (WIP=1: nothing happens while a recommendation awaits your decision)",
    )
    p.add_argument("--now", action="store_true", help="ignore the cooldown (a pending recommendation still blocks)")
    p.add_argument("--pool", metavar="FILE", help="evaluation mode: rank the candidates of this JSONL file; the real state is never read or written")
    p.add_argument("--context", metavar="FILE", help="research context (default: paths.context_path)")
    p.add_argument("--max-candidates", type=int, default=12, metavar="N", help="candidates sent to the model (default 12)")
    p.add_argument("--out", metavar="FILE", help="--pool only: where to write the ranking JSON")

    p = sub.add_parser("decide", help="decide on the pending recommendation")
    p.add_argument("id", metavar="ID", help="recommendation id (rec-YYYYMMDD-N) or paper id")
    p.add_argument("decision", choices=DECISIONS)
    p.add_argument("--reason", choices=REASON_TAGS, help="why (used as feedback for later recommendations)")

    sub.add_parser("sync-decisions", help="apply decisions you edited in recommendation notes (frontmatter)")

    p = sub.add_parser("export-notes", help="write literature notes and the dashboard into the Obsidian vault")
    p.add_argument("--dataset", metavar="NAME", help="only records with this dataset tag")

    p = sub.add_parser(
        "eval-recommend",
        help="Track 1 recommendation experiment: pre-registered held-out papers + Hard Negatives (one LLM call)",
    )
    p.add_argument("--hard-negatives", default="data/private/hard_negatives.jsonl", metavar="FILE")
    p.add_argument("--pre-registration", default="data/private/pre_registration.md", metavar="FILE",
                   help="must still match its .sha256 (the freeze)")
    p.add_argument("--context", default="data/sample/sample_my_context.md", metavar="FILE")

    p = sub.add_parser("usage", help="summarize LLM calls and tokens from the call log")
    p.add_argument("--date", metavar="YYYY-MM-DD", help="only this day")
    p.add_argument("--input-price", type=float, metavar="USD", help="USD per 1M input tokens (for a cost estimate)")
    p.add_argument("--output-price", type=float, metavar="USD", help="USD per 1M output tokens (thinking is billed as output)")
    return parser


def _http(config: Config, *, offline: bool) -> HttpClient:
    return HttpClient(
        cache_path=config.http_cache_path,
        contact_email=config.contact_email,
        min_interval=config.min_interval_seconds,
        max_retries=config.max_retries,
        offline=offline,
    )


def _say(message: str) -> None:
    print(message, flush=True)


def cmd_make_bib(args: argparse.Namespace, config: Config) -> int:
    pdf_dir = Path(args.pdf_dir) if args.pdf_dir else config.papers_inbox
    refs = read_reference_file(args.refs)
    if not refs:
        raise ConfigError(f"No '[n] reference' lines found in {args.refs}")
    pdfs = {}
    for path in sorted(pdf_dir.glob("*.pdf")):
        try:
            pdf = ingest_pdf(path)
        except PdfError as exc:
            _say(f"skip {path.name}: {exc}")
            continue
        pdfs[pdf.citekey] = pdf
    _say(f"{len(refs)} references, {len(pdfs)} PDFs")

    offline = args.no_network or args.replay
    http = None if args.no_network else _http(config, offline=args.replay)
    entries, report = build_bib_from_refs(refs, pdfs, http, progress=_say)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_bibtex(entries), encoding="utf-8")
    review = out.with_suffix(".review.md")
    review.write_text(format_report(report, len(refs), len(pdfs)), encoding="utf-8")
    _say(f"wrote {out} ({len(entries)} entries, offline={offline}) and {review}")
    return 0


def cmd_import_bib(args: argparse.Namespace, config: Config) -> int:
    entries = parse_bibtex(Path(args.bib).read_text(encoding="utf-8"))
    if not entries:
        raise ConfigError(f"No BibTeX entries found in {args.bib}")
    warnings: list[str] = []
    if not args.no_enrich:
        counts = enrich_missing_abstracts(entries, _http(config, offline=args.replay), warnings.append)
        _say("abstract enrichment: " + (", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "nothing to do"))
    records = [entry_to_record(e, dataset=args.dataset) for e in entries]
    merged, stats = merge_records(load_corpus(config.corpus_path), records)
    save_corpus(config.corpus_path, merged)
    missing = sum(1 for r in merged if r["abstract_missing"])
    _say(
        f"{len(entries)} entries: {stats.added} added, {stats.duplicates} duplicates "
        f"({stats.filled} filled). corpus={len(merged)} records, abstract_missing={missing}"
    )
    for w in warnings:
        _say(f"warning: {w}")
    return 0


def cmd_ingest(args: argparse.Namespace, config: Config) -> int:
    records = load_corpus(config.corpus_path)
    if not records:
        raise ConfigError("The corpus is empty: run import-bib first")
    pdf_dir = Path(args.pdf_dir) if args.pdf_dir else config.papers_inbox
    records, report = ingest_into_corpus(
        records, pdf_dir, config.fulltext_dir, base_dir=config.base_dir, progress=_say
    )
    save_corpus(config.corpus_path, records)
    _say(f"ingested {len(report.ingested)} PDFs; records without a PDF: {len(report.records_without_pdf)}")
    for name, key in report.title_matched:
        _say(f"matched by title: {name} -> {key}")
    for name in report.unmatched_pdfs:
        _say(f"warning: no corpus record for {name}")
    for name, why in report.failed:
        _say(f"warning: {name}: {why}")
    return 0


def cmd_extract(args: argparse.Namespace, config: Config) -> int:
    interests = load_interests(config.interests_path)
    records = load_corpus(config.corpus_path)
    if not records:
        raise ConfigError("The corpus is empty: run import-bib (and ingest) first")
    wanted = {k.lower() for k in args.citekey or []}

    def selected(record: dict) -> bool:
        if wanted and record["citekey"].lower() not in wanted:
            return False
        return not args.dataset or record.get("dataset") == args.dataset

    llm = LLMClient(config, replay=args.replay)
    prompt_version = f"{EXTRACT_PROMPT_VERSION}/{config.prompt_version}"
    done = 0

    def checkpoint(_record: dict) -> None:  # persist progress so an interrupted run loses nothing
        nonlocal done
        done += 1
        if done % 5 == 0:
            save_corpus(config.corpus_path, records)

    try:
        stats = run_extract(
            records, llm, interests,
            model=config.model, base_dir=config.base_dir, max_chars=config.fallback_chars,
            prompt_version=prompt_version, selected=selected, force=args.force, limit=args.limit,
            on_done=checkpoint, progress=_say,
        )
    finally:
        save_corpus(config.corpus_path, records)

    _say(
        f"extracted {stats.extracted}, already up to date {stats.skipped_done}, "
        f"no text {stats.skipped_no_text}, failed {len(stats.failed)}"
    )
    if stats.limitations_total or stats.values_checked:
        _say(
            f"verified: limitations {stats.limitations_verified}/{stats.limitations_total}, "
            f"mention-checked values {stats.values_verified}/{stats.values_checked}"
        )
    if stats.stopped_early:
        _say(f"stopped early: {stats.stopped_early}")
    return 1 if stats.failed or stats.stopped_early else 0


def _read_text(path: Path, what: str) -> str:
    if not path.is_file():
        raise ConfigError(f"{what} not found: {path}")
    return path.read_text(encoding="utf-8")


def _report_path(args: argparse.Namespace, config: Config, kind: str) -> Path:
    if args.out:
        return Path(args.out)
    return config.reports_dir / f"{kind}_{datetime.now().date().isoformat()}.md"


def cmd_gap(args: argparse.Namespace, config: Config) -> int:
    interests = load_interests(config.interests_path)
    records = eligible_records(load_corpus(config.corpus_path), args.dataset)
    if not records:
        raise ConfigError("no extracted records match: run extract first (check --dataset)")
    context = _read_text(Path(args.context) if args.context else config.context_path, "research context")
    llm = LLMClient(config, replay=args.replay)
    version = f"{GAP_PROMPT_VERSION}/{config.prompt_version}"
    result, limitations, coverage = run_gap(records, llm, interests, context=context, prompt_version=version)
    report = render_gap_report(
        result, limitations, coverage, records,
        date=datetime.now().date().isoformat(), model=config.model, dataset=args.dataset, prompt_version=version,
    )
    out = _report_path(args, config, "gap")
    atomic_write_text(out, report)
    _say(f"{len(result.hypotheses)} hypotheses, {len(result.clusters)} clusters -> {out}")
    _mirror_report(config, out, kind="gap-report", date=datetime.now().date().isoformat())
    for note in result.notes:
        _say(f"note: {note}")
    return 0


def cmd_novelty(args: argparse.Namespace, config: Config) -> int:
    records = eligible_records(load_corpus(config.corpus_path), args.dataset)
    if not records:
        raise ConfigError("no extracted records match: run extract first (check --dataset)")
    if args.idea:
        idea = args.idea
    elif args.idea_file:
        idea = _read_text(Path(args.idea_file), "idea file")
    else:
        context = _read_text(Path(args.context) if args.context else config.context_path, "research context")
        idea = idea_from_context(context)
        if not idea:
            raise ConfigError("no idea given: use --idea/--idea-file or add an '## Ideas in progress' section")
    llm = LLMClient(config, replay=args.replay)
    version = f"{NOVELTY_PROMPT_VERSION}/{config.prompt_version}"
    result, candidates = run_novelty(
        records, llm, idea=idea, top=args.top, max_candidates=args.max_candidates, prompt_version=version
    )
    report = render_novelty_report(
        result, candidates, idea,
        date=datetime.now().date().isoformat(), model=config.model, dataset=args.dataset, prompt_version=version,
    )
    out = _report_path(args, config, "novelty")
    atomic_write_text(out, report)
    _say(f"ranked {len(result.ranking)} papers (confidence: {result.assessment.get('confidence')}) -> {out}")
    _mirror_report(config, out, kind="novelty-report", date=datetime.now().date().isoformat())
    for note in result.notes:
        _say(f"note: {note}")
    return 0


def _vault_root(config: Config) -> Path:
    """The configured Obsidian vault, or a local folder with the same layout (notes are plain Markdown)."""
    return config.obsidian_vault or config.base_dir / "data/private/vault"


def _mirror_report(config: Config, out: Path, *, kind: str, date: str) -> None:
    if config.adapter_enabled("obsidian") and config.obsidian_vault:
        path, status = write_report_note(config.obsidian_vault, out.stem, out.read_text(encoding="utf-8"), kind=kind, date=date)
        _say(f"vault note {status}: {path}")


def cmd_recommend(args: argparse.Namespace, config: Config) -> int:
    interests = load_interests(config.interests_path)
    corpus = load_corpus(config.corpus_path)
    context = _read_text(Path(args.context) if args.context else config.context_path, "research context")
    now = datetime.now().replace(microsecond=0)
    llm = LLMClient(config, replay=args.replay)
    version = f"{RECOMMEND_PROMPT_VERSION}/{config.prompt_version}"

    if args.pool:  # evaluation: isolated, temporary state; nothing about the real queue is touched
        pool = load_pool(args.pool)
        outcome = run_recommend(
            state=empty_state(), corpus=corpus, interests=interests, context=context, llm=llm,
            fetch=lambda: pool, now=now, cooldown_days=config.cooldown_days, later_days=config.later_days,
            pool_mode=True, max_candidates=args.max_candidates, prompt_version=version,
        )
        out = Path(args.out) if args.out else config.reports_dir / f"pool_ranking_{now.date().isoformat()}.json"
        write_json(out, {"model": config.model, "prompt_version": version, "ranking": outcome.ranking, "notes": outcome.notes})
        _say(f"{outcome.message} -> {out}")
        for i, r in enumerate(outcome.ranking[:10], start=1):
            _say(f"  {i:>2}. [{r['score']}] {r['id']}")
        return 0

    http = HttpClient(
        cache_path=config.http_cache_path, contact_email=config.contact_email,
        min_interval=max(config.min_interval_seconds, 3.0), max_retries=config.max_retries, offline=args.replay,
    )

    def fetch() -> list[dict]:
        if not config.adapter_enabled("arxiv_recommend"):
            raise ConfigError("arXiv recommendations are off: set adapters.arxiv_recommend: true in config.yaml, or use --pool FILE")
        return fetch_arxiv_candidates(http, interests)

    state = load_queue_state(config.state_path)
    outcome = run_recommend(
        state=state, corpus=corpus, interests=interests, context=context, llm=llm, fetch=fetch, now=now,
        cooldown_days=config.cooldown_days, later_days=config.later_days, force_now=args.now,
        max_candidates=args.max_candidates, prompt_version=version,
    )
    _say(outcome.message)
    for note in outcome.notes:
        _say(f"note: {note}")
    if outcome.recommendation:
        path = write_recommendation_note(_vault_root(config), outcome.recommendation, date=now.date().isoformat())
        outcome.recommendation["note_path"] = str(path)
        save_state(config.state_path, state)
        _say(f"decision note: {path}\nsummary: {outcome.recommendation['summary']}")
    return 0


def _apply_added_paper(config: Config, paper: dict) -> str:
    """`add`: put the paper into the corpus (abstract only); the PDF stays your manual step."""
    corpus = load_corpus(config.corpus_path)
    citekey = make_citekey(paper, {r["citekey"] for r in corpus})
    merged, stats = merge_records(corpus, [paper_to_record(paper, citekey)])
    save_corpus(config.corpus_path, merged)
    if stats.duplicates:
        return f"{paper['title']!r} is already in the corpus"
    return (
        f"added to the corpus as {citekey}. If you can get the PDF legitimately, save it as "
        f"{config.papers_inbox / (citekey + '.pdf')} and run `gap-radar ingest` then `gap-radar extract`."
    )


def cmd_decide(args: argparse.Namespace, config: Config) -> int:
    state = load_queue_state(config.state_path)
    try:
        entry = apply_decision(
            state, args.id, args.decision, args.reason, datetime.now().replace(microsecond=0), later_days=config.later_days
        )
    except DecisionError as exc:
        raise ConfigError(str(exc)) from exc
    save_state(config.state_path, state)
    _say(f"recorded {args.decision} for {entry['paper_id']}")
    if args.decision == "add":
        _say(_apply_added_paper(config, entry["paper"]))
    return 0


def cmd_sync_decisions(args: argparse.Namespace, config: Config) -> int:
    state = load_queue_state(config.state_path)
    result = sync_decisions(state, _vault_root(config), datetime.now().replace(microsecond=0), later_days=config.later_days)
    save_state(config.state_path, state)
    for entry in result.applied:
        _say(f"applied {entry['decision']} for {entry['paper_id']}")
        if entry["decision"] == "add":
            _say(_apply_added_paper(config, entry["paper"]))
    _say(f"{len(result.applied)} decision(s) applied, {len(result.stale)} note(s) already decided")
    for warning in result.warnings:
        _say(f"warning: {warning}")
    return 0


def cmd_export_notes(args: argparse.Namespace, config: Config) -> int:
    interests = load_interests(config.interests_path)
    vault = _vault_root(config)
    counts: dict[str, int] = {}
    for record in load_corpus(config.corpus_path):
        if args.dataset and record.get("dataset") != args.dataset:
            continue
        path, status = write_literature_note(vault, record, interests)
        counts[status] = counts.get(status, 0) + 1
        if status.startswith("skipped"):
            _say(f"warning: {path.name} exists without gap-radar markers; left untouched")
    _, dash = write_dashboard(vault, interests)
    _say(f"literature notes in {vault / LITERATURE_DIR}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    _say(f"dashboard {dash}")
    return 0


def cmd_eval_recommend(args: argparse.Namespace, config: Config) -> int:
    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else config.base_dir / path

    pre_reg = resolve(args.pre_registration)
    sha = verify_frozen(pre_reg, pre_reg.with_suffix(".sha256"))
    held_out = parse_held_out(pre_reg.read_text(encoding="utf-8"))
    corpus = [r for r in load_corpus(config.corpus_path) if r.get("dataset") == "kcse_positive"]
    hard_negatives = read_jsonl(resolve(args.hard_negatives))
    if not hard_negatives:
        raise ConfigError(f"no hard negatives in {resolve(args.hard_negatives)}")
    context = _read_text(resolve(args.context), "research context")
    interests = load_interests(config.interests_path)
    now = datetime.now().replace(microsecond=0)
    date = now.date().isoformat()
    version = f"{RECOMMEND_PROMPT_VERSION}/{config.prompt_version}"

    pool, _, labels = build_pool(corpus, held_out, hard_negatives)  # validates before any LLM call
    pool_file = config.reports_dir / f"track1_pool_{date}.jsonl"
    atomic_write_text(pool_file, "".join(canonical_dumps(row) + "\n" for row in pool))
    _say(f"pool: {len(held_out)} held-out + {len(hard_negatives)} hard negatives -> {pool_file}")

    result = run_recommend_evaluation(
        corpus, interests, context, LLMClient(config, replay=args.replay), held_out, hard_negatives,
        now=now, prompt_version=version,
    )
    report = render_eval_report(result, date=date, model=config.model, prompt_version=version, pre_reg_sha=sha)
    out = config.reports_dir / f"track1_recommend_eval_{date}.md"
    atomic_write_text(out, report)
    write_json(out.with_suffix(".json"), {"metrics": result.metrics, "ranking": result.ranking, "labels": result.labels, "notes": result.notes})
    m = result.metrics
    _say(f"Top-{m['k']} hits: {m['hits_top_k']}/{m['k']} (chance ~{m['chance_hits_top_k']}); pairwise accuracy {m['pairwise_accuracy']}")
    for rank, r in enumerate(result.ranking, start=1):
        lab = labels[r["id"]]
        _say(f"  {rank:>2}. [{r['score']:>2}] label={lab['label']} {lab['name']}")
    _say(f"report -> {out}")
    return 0


def cmd_usage(args: argparse.Namespace, config: Config) -> int:
    totals = summarize_calls(config.call_log_path, date=args.date)
    for name, value in totals.items():
        _say(f"{name}: {value}")
    if totals["calls_without_usage"]:
        _say("note: some calls predate token logging, so token totals are incomplete")
    if args.input_price is not None and args.output_price is not None:
        cost = estimate_cost(totals, input_per_million=args.input_price, output_per_million=args.output_price)
        _say(f"estimated cost: ${cost:.4f} (from logged tokens only)")
    return 0


COMMANDS = {
    "eval-recommend": cmd_eval_recommend,
    "recommend": cmd_recommend,
    "decide": cmd_decide,
    "sync-decisions": cmd_sync_decisions,
    "export-notes": cmd_export_notes,
    "gap": cmd_gap,
    "novelty": cmd_novelty,
    "usage": cmd_usage,
    "make-bib": cmd_make_bib,
    "import-bib": cmd_import_bib,
    "ingest": cmd_ingest,
    "extract": cmd_extract,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    load_dotenv()
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return COMMANDS[args.command](args, load_config(args.config))
    except (ConfigError, HttpError, PdfError, LLMError, AnalysisError, EvalError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
