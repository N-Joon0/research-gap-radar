"""Command-line entry point (`gap-radar`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .config import Config, ConfigError, load_config, load_dotenv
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
from .llm_client import LLMError
from .scholarly_api import HttpClient, HttpError
from .storage import load_corpus, save_corpus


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


COMMANDS = {"make-bib": cmd_make_bib, "import-bib": cmd_import_bib, "ingest": cmd_ingest}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    load_dotenv()
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return COMMANDS[args.command](args, load_config(args.config))
    except (ConfigError, HttpError, PdfError, LLMError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
