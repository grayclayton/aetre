# Dataset provenance and terms

The file `openreview_heldout_backtest.json` is a synthetic fixture created to
exercise AETRE's parsers and algorithms. It is a replacement for a previously
committed processed research corpus. It is distributed under the same
AGPL-3.0-or-later terms as the source code. Do not infer empirical validation
from results produced with this fixture.

The other JSON files under `examples/datasets/` are also fictional fixtures.
Their identifiers use a `SYNTH-` prefix, their text identifies them as
fictional, and any example URLs use the reserved `.invalid` top-level domain.
The general `examples/proposals.json` file contains fictional proposals for CLI
demonstrations.

Previously bundled arXiv/SSRN-derived examples and mixed real-paper metadata
are intentionally excluded from the release snapshot.

Real OpenReview, PaperCopilot, NIH, USPTO, arXiv, SSRN, Papers with Code, or
other third-party records are not relicensed by this repository. Before
downloading, publishing, or redistributing such records, verify the source's
current terms, applicable paper licenses, privacy requirements, and conference
policies. Prefer publishing an ingestion script, frozen identifiers, hashes,
and aggregate metrics instead of republishing full text when rights are not
clear.

## Institutional queue demonstrations

The JSON arrays in `data/institutional_queues/` are fictional review, grant,
and patent scenarios. Each record carries `synthetic: true`, a provenance
statement, and a `SYNTH-` identifier. Names and organizations are fictional
placeholders. No conference, NIH, or USPTO record is represented. Numerical
scores, budgets, and outcomes are assigned scenario inputs.

Legacy keys such as `historical_decision`, `historical_funding_outcome`, and
`historical_pendency_months` remain for parser compatibility. They denote
fictional scenario values, not observed historical facts. Generated output
in `artifacts/institutional_queues/` is also synthetic.

## Toy gatekeeper tasks

`benchmarks/run_swebench_benchmark.py` constructs 15 handwritten toy tasks.
`artifacts/swebench_pr_corpus.json` and `artifacts/swebench_gate_report.json`
contain those tasks and demonstration results. They are not the official
SWE-bench dataset, actual upstream pull requests, or a leaderboard evaluation.
Repository names are illustrative labels and imply no affiliation or
endorsement. Issue identifiers use `SYNTH-ISSUE-`. Reported costs are assigned
simulation values, not production CI bills. The legacy filenames and CLI
entry points are retained for compatibility.

## Historical versions

These clarifications describe the current branch. Old tags, release assets,
registry packages, and external archives may contain earlier wording or
fixtures. They are not silently rewritten or relicensed by this update.

## Aggregate novelty reference

`crates/aetre-core/reference/novelty_reference_v1.json` is a separate historical
aggregate, not a synthetic demonstration dataset. Its embedded description
identifies 6,413 ICLR/NeurIPS abstracts as the scoring population. It stores
score quantiles and corpus metadata, not the source abstracts, author names,
individual review records, or paper identifiers. This reference is a ranking
baseline for a lexical heuristic; it does not validate novelty, scientific
quality, or downstream effectiveness. The original corpus provenance and
retrieval permissions were not independently verified in this cleanup.

`crates/aetre-mcp/fixtures/openreview_heldout_backtest.json` contains explicitly
labeled synthetic parser/backtest fixtures, separate from that aggregate.
