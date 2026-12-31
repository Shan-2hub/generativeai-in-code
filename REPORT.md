# Implementation and Evaluation Report

## Architecture

- `schema_gen.py` defines the release-note contract and generation entry point.
- `repair.py` validates model output and records rejected attempts as JSONL traces.
- `grounding.py` retrieves local corpus chunks and checks citations.
- `claim_review.py` extracts summary/change sentences, compares them with cited corpus
  chunks, assigns a status, evidence, deterministic heuristic confidence, severity, and
  recommended action, and writes the Excel review workbook.
- `run_pipeline.py` runs the offline, reproducible evaluation against saved real outputs.
- `codegen_selfcheck.py` validates generated source and runs it in a constrained Docker
  container. Code is never run directly on the host.

## Evaluation methodology

Every sentence in a note's `title`, `summary`, and `changes` is treated as one claim;
the `breaking` boolean is also reviewed as a claim when present. Review uses
each change's own citations (never citations borrowed from sibling claims); title,
summary, and breaking claims use note-level citations when provided. With no usable
citation it searches the corpus. It normalizes tokens, measures claim-term coverage and
evidence precision, and flags numeric or negation conflicts when at least two meaningful
terms overlap. Status thresholds and the high-impact severity vocabulary are implemented
in `claim_review.py`. Confidence is a reproducible heuristic score, **not** a calibrated
probability or independent human/NLI verdict. The raw hallucination rate counts
unsupported plus contradicted claims. A second, conservative rate also treats partially
supported claims as potentially hallucinated, since those claims may contain unsupported
details. The full claim-level evidence and reasons are in `outputs/claim_review.json`
and `outputs/claim_review.xlsx`.

The comparison is an observational run-to-run comparison of saved pre-grounding and
grounded outputs, not a controlled experiment or a causal estimate. The pre-grounding
notes already passed schema repair; the after set passed grounding/citation validation.
Both sets are reviewed against the same local corpus. Full source hashes are in
`outputs/before_after_analysis.json`.

## Actual saved-run results

| Metric | Before | After |
|---|---:|---:|
| Reviewed claims | 187 | 182 |
| Supported | 0 | 67 |
| Partially supported | 0 | 55 |
| Unsupported | 187 | 60 |
| Contradicted | 0 | 0 |
| Hallucinations (unsupported + contradicted) | 187 | 60 |
| Hallucination rate | 1.0 | 0.3297 |
| Potential hallucination rate (includes partially supported) | 1.0 | 0.6319 |

Absolute hallucination-rate change: **+0.6703** (before minus after);
67.0% relative reduction.
Conservative potential-hallucination rate change: **+0.3681**
(before minus after); 36.8 percentage-point decrease in claims that are partially supported, unsupported, or contradicted.

Input validation counts (note records):

| Check | Before | After |
|---|---:|---:|
| Notes | 30 | 30 |
| Invalid structure | 0 | 0 |
| Missing citations | 0 | 0 |
| Invalid citation document IDs | 0 | 0 |

These are actual classifications from the saved outputs and heuristic described above;
they should not be read as a generalizable model-quality benchmark.

## Reproducible inputs and outputs

Run `python run_pipeline.py` (after installing `requirements.txt`). It requires no API
key and makes no network calls. It reads:

- `outputs/repair_notes.json`
- `outputs/grounded_notes.json`
- `corpus/DOC-01.txt`
- `corpus/DOC-02.txt`
- `corpus/DOC-03.txt`
- `corpus/DOC-04.txt`
- `corpus/DOC-05.txt`
- `corpus/DOC-06.txt`
- `corpus/DOC-07.txt`
- `corpus/DOC-08.txt`
- `corpus/DOC-09.txt`
- `corpus/DOC-10.txt`
- `corpus/DOC-11.txt`
- `corpus/DOC-12.txt`
- `corpus/DOC-13.txt`
- `corpus/DOC-14.txt`
- `corpus/DOC-15.txt`
- `corpus/DOC-16.txt`
- `corpus/DOC-17.txt`
- `corpus/DOC-18.txt`
- `corpus/DOC-19.txt`
- `corpus/DOC-20.txt`
- `corpus/DOC-21.txt`
- `corpus/DOC-22.txt`

It deterministically writes `outputs/claim_review.json`,
`outputs/claim_review.xlsx`, `outputs/before_after_analysis.json`, and this report.
Run `python -m pytest -q` for integration and security-control tests. Live generation
still uses the separate scripts and requires `OPENAI_API_KEY`; Docker code execution
also requires Docker Desktop and the image built as documented in `README.md`.

## Repair traces

Each invocation of the repair loop appends a JSONL record to
`traces/repair_trace.jsonl`. A rejected attempt records the invalid output, exact
validation errors, repair prompt, next repaired output (when returned), retry number,
timestamp, and final result. Existing saved repair data is retained; the current saved
run has 30 schema-valid pre-grounding notes. If that run had
no rejected responses, it is not represented as a rejection example. The integration
tests write `traces/repair_test_fixture.jsonl`, which demonstrates a rejection followed
by successful repair using a deterministic mock client. Its metadata explicitly marks
it test-only, not model-generated evidence. The fixture is never included in benchmark
counts.

## Docker sandbox controls and tests

The runner uses no network, a read-only root filesystem and read-only source mount,
non-root UID, dropped Linux capabilities, `no-new-privileges`, CPU/memory/swap/PID/
file-size limits, a bounded writable `/tmp`, and a wall-clock timeout. Source size,
AST size/depth, imports, dangerous builtins, and unbounded `while` loops are checked
before execution. Output capture is capped; `--rm` and a temporary directory ensure
cleanup. Unit tests inspect these options and reject infinite-loop, oversized, deeply
nested, and forbidden-import payloads without executing them. Docker-dependent tests
run a harmless generated test when Docker and the sandbox image are available; tests
for timeouts and output floods use controlled process doubles.

## Limitations

Lexical overlap and a small explicit contradiction rule cannot reliably resolve
paraphrases, implied claims, temporal context, or subtle contradictions. Every claim
should be reviewed by a human before publication. Docker is defense in depth, not a
formal isolation boundary; run it with a rootless or dedicated daemon where practical.
The benchmark corpus and saved notes are synthetic/project-local and small.
