# Research Gap Radar

A domain-independent CLI that turns a personal paper collection into a structured, evidence-checked
literature corpus, and uses it to propose **research gap hypotheses** and to judge the **novelty** of an
idea. It can write everything as plain Markdown notes into an Obsidian vault.

The LLM (Gemini) proposes; code verifies. Every quoted limitation is checked verbatim against the paper
text, every citation id is checked against the corpus, and extracted values can be checked against the
source. The domain (what to extract, which fields span the gap matrix) lives in `interests.yaml`, not in code.

```
Zotero .bib / PDFs ──import-bib/ingest──▶ corpus.jsonl ──extract──▶ fields + verified limitations
                                                                          │
                         ┌──────────── gap ◀──────────────────────────────┤
 my_context.md ──────────┤                                                │
                         └──────────── novelty ◀──────────────────────────┘
 arXiv / pool ──recommend (one paper, WIP=1)──▶ decide ──▶ corpus        export-notes ──▶ Obsidian vault
```

Zotero and Obsidian are connected through plain files only (a Better BibTeX `.bib` export in, Markdown notes
out); no Zotero or Obsidian API is used, so the core CLI also runs without either of them.

## Install

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Try it without an API key (`--replay`)

`data/sample/` holds a public sample (6 arXiv papers with extracted limitations, a small candidate pool, a
generalized research context) and the recorded model answers. No key and no network are needed:

```bash
gap-radar --config data/sample/config.sample.yaml --replay gap
gap-radar --config data/sample/config.sample.yaml --replay novelty
gap-radar --config data/sample/config.sample.yaml --replay recommend --pool data/sample/sample_pool.jsonl
```

Expected output (the date in the file names is the day you run it):

```
3 hypotheses, 3 clusters -> .../data/sample/out/reports/gap_YYYY-MM-DD.md
ranked 6 papers (confidence: high) -> .../data/sample/out/reports/novelty_YYYY-MM-DD.md
Ranked 6 pool candidates. -> .../data/sample/out/reports/pool_ranking_YYYY-MM-DD.json
   1. [8] doi:10.1109/tifs.2025.3618407
   ...
```

`gap` and `novelty` print only the report path: open the Markdown file to read the hypotheses, verified quotes
and rankings. Reports are written to `data/sample/out/reports/`. `--dataset sample` is optional here (the sample
corpus is a single dataset). In `--replay` mode the LLM is never called; a request that
is not in `data/sample/sample_cache.json` aborts with an error. Replay reproduces the **pipeline** (prompt
building, parsing, verification, report rendering), not the model: a live run may answer differently.

## Quick start with your own papers

```bash
cp config.example.yaml config.yaml        # paths, model, daily call limit
cp interests.example.yaml interests.yaml  # your domain: topics + extraction_fields
cp .env.example .env                      # set GEMINI_API_KEY (never committed)
# write my_context.md: your research direction and "## Ideas in progress" (never committed)
```

Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/apikey) and put it in `.env`. Check the
model name and your tier's daily quota in `config.yaml` (`llm.model`, `llm.daily_call_limit`) before a live run.

```bash
gap-radar import-bib refs.bib --dataset mine   # corpus + abstracts from Crossref/OpenAlex/arXiv
gap-radar ingest                               # PDFs in papers_inbox/<citekey>.pdf -> sections
gap-radar extract                              # fields + limitations with evidence checks
gap-radar gap --dataset mine
gap-radar novelty --dataset mine               # default idea: "Ideas in progress" of my_context.md
```

## Zotero and Obsidian workflow

1. **Zotero → CLI.** Export your collection from Zotero with the *Better BibTeX* plugin as `refs.bib` and run
   `gap-radar import-bib refs.bib`. Name the PDFs `<citekey>.pdf` (the citekey from the `.bib`) and put them in
   `papers_inbox/` (it can be a locally synced cloud-drive folder), then run `gap-radar ingest`.
2. **CLI → Obsidian.** Install the [Dataview](https://blacksmithgu.github.io/obsidian-dataview/) community
   plugin in your vault and turn off Restricted mode. In `config.yaml` set the vault path and enable the adapter:

   ```yaml
   paths:
     obsidian_vault: ~/vault
   adapters:
     obsidian: true
   ```

   Then run `gap-radar export-notes`. It writes one note per paper to `10_Literature/<citekey>.md` (fields as
   Dataview inline fields, limitations with their verification status) and `00_Dashboard.md` (a Dataview
   literature matrix whose columns follow `extraction_fields`). With the adapter enabled, `gap` and `novelty`
   also copy their reports to `reports/` in the vault, and `recommend` writes decision notes to `00_Inbox/`.
   If `obsidian_vault` is not set, `export-notes` writes the same layout to `data/private/vault/`.
3. **Your notes are safe.** Only the block between `<!-- gap-radar:start -->` and `<!-- gap-radar:end -->` is
   rewritten on re-export. Write your own notes below it (for example under `## My Thoughts`).

## Commands

| command | what it does |
|---|---|
| `import-bib` | import a `.bib` into the corpus (dedup, abstract enrichment) |
| `make-bib` | build a `.bib` from a plain reference list and the PDFs |
| `ingest` | extract full text and sections from PDFs (budgeted, heading-aware) |
| `extract` | schema-driven LLM extraction: fields from `interests.yaml` + limitations; each limitation carries a verbatim evidence sentence, checked in code; re-runs only when schema, model, prompt or input text changed |
| `gap` | cluster verified limitations + coverage holes over the `coverage_axis` fields, then 3–5 gap hypotheses with citekeys and verified quotes |
| `novelty` | rank the closest prior work for an idea; overlap, possible differentiators, confidence |
| `recommend` | recommend **one** new paper (WIP=1: nothing happens while one awaits your decision; `cooldown_days` between recommendations; `--now` skips the cooldown; `--pool FILE` ranks a candidate file offline in an isolated state) |
| `decide` | `gap-radar decide <id> add\|skip\|later [--reason TAG]`; decisions become few-shot feedback; `later` pauses a paper for `later_days` |
| `sync-decisions` | apply decisions you edited in the recommendation notes (frontmatter) |
| `export-notes` | write literature notes and a Dataview dashboard into the Obsidian vault; only the block between `<!-- gap-radar:start -->` and `<!-- gap-radar:end -->` is rewritten, your own notes are never touched |
| `usage` | summarize live calls and input/output/thinking tokens from the call log (`--input-price/--output-price` for a cost estimate) |
| `eval-recommend` | recommendation experiment (held-out papers + hard negatives, one LLM call); refuses to run if the pre-registration no longer matches its recorded SHA-256 |

Global flags: `--config PATH`, `--replay`.

## Privacy and reproducibility

- **Private by default.** `data/private/`, `.env`, `config.yaml`, `interests.yaml`, `my_context.md`, `*.pdf`,
  `papers_inbox/*` and the Obsidian vault are git-ignored. Only generalized sample data in `data/sample/` is
  committed, and nothing from a private corpus is sent anywhere except the paper text/abstracts you choose to
  analyze with the configured LLM.
- **Deterministic cache.** Every LLM answer is cached under the SHA-256 of the normalized prompt, system prompt,
  model, temperature, `prompt_version` and JSON mode. Corpora are serialized sorted by `citekey`, so the same
  inputs hit the same cache entries. Cache hits are free; a daily live-call limit guards the budget.
- **Evidence checks in code.** Limitation quotes must appear verbatim in the source text, hypotheses can only
  cite papers that exist in the corpus, and fields marked `verify: mention` must be found in the paper.
  Failures are kept and reported rather than silently dropped. The checks prove a quote exists, not that a
  hypothesis follows from it: hypotheses remain LLM-generated and need a human judgment.
- **Pre-registered evaluation.** `data/private/pre_registration.sha256` records the hash of the experiment
  design that was frozen before any experiment ran.

## Evaluation summary

A retrospective evaluation on the 35 references of my earlier Runtime APR paper (pre-registered, one rater, one
run each; details and caveats are in the technical report and `DECISION.md`):

| check | result |
|---|---|
| limitation quotes verified verbatim (after the section-truncation fix) | 134 / 138 (97.1%) |
| recommendation filter: held-out papers in the top 5 (14 hard negatives) | 5 / 5 |
| gap hypotheses matching a pre-registered gap (G1-G5) | tool 1/5, titles-only chatbots 4/5 |
| extraction cost | about 0.016 USD per paper |

The tool did not rediscover the paradigm-level gaps that a chatbot given only titles produced, but its
hypotheses carry verified quotes that can be checked, while the chatbot baseline made citation and
classification errors (for example, a benchmark treated as a repair tool).

## License

The code is released under the [MIT License](LICENSE). The sample data in `data/sample/` consists of
paper abstracts and short quotations kept to a minimum for demonstration; their copyright remains with the
original authors. PDF parsing uses [PyMuPDF](https://pymupdf.readthedocs.io/), which is licensed under AGPL-3.0.

## Tests

```bash
pytest
```

The tests use a fake LLM backend; no key or network is needed.
