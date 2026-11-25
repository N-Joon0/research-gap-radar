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
from .scholarly_api import HttpClient, HttpError
from .storage import atomic_write_text, load_corpus, save_corpus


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
    for note in result.notes:
        _say(f"note: {note}")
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
    except (ConfigError, HttpError, PdfError, LLMError, AnalysisError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
