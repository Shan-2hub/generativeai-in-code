# Generative AI in Code — Grounded Release Notes

This project demonstrates schema-constrained release-note generation, repair,
retrieval grounding, citation checks, claim-level evidence review, and isolated
execution of generated Python tests.

## Requirements and installation

- Python 3.11 (3.10+ is supported by the project code)
- Docker Desktop for live generated-code execution
- An OpenAI API key only for live model generation and embeddings

In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env` or the process environment before live generation.
`OPENAI_MODEL` is optional and defaults to `gpt-4o-mini`. Keep `.env` private and
never commit it. The offline review and test path does not require an API key.

## One-command workflows

Run the full live workflow (generates notes, grounds them, reviews claims, runs
generated-code tests in Docker, and runs the integration suite):

```powershell
python run_all.py
```

This workflow makes API calls and requires the sandbox image built below. To
reproduce the saved-output evaluation without network access or Docker:

```powershell
python run_all.py --offline
```

`--offline` reads the existing `outputs/repair_notes.json`,
`outputs/grounded_notes.json`, and `corpus/` files, then writes the review,
comparison report, and test results. It fails explicitly if required inputs are
missing. For individual stages:

```powershell
python repair.py
python grounding.py
python run_pipeline.py
python -m pytest -q
```

## Expected artifacts

- `outputs/claim_review.xlsx`: claim details and summary statistics in separate
  worksheets; includes before and after runs.
- `outputs/claim_review.json`: all reviewed claims, evidence references, status,
  confidence, explanation, severity, and recommended action.
- `outputs/before_after_analysis.json`: counts, hallucination rates, input
  hashes, validation counts, and improvement deltas.
- `REPORT.md`: architecture, methodology, actual saved-run benchmark, security
  controls, reproducibility steps, and limitations.
- `traces/repair_trace.jsonl`: per-run repair trace records, including failed
  validation outputs, repair prompt, retry, repaired output, timestamp, and
  final outcome.
- `traces/codegen_trace.jsonl`: validation rejections, Docker executions,
  timeouts, output-limit failures, and cleanup errors.

The evaluator processes every sentence in `title`, `summary`, and `changes`, and
reviews the `breaking` flag when present. The workbook
includes an `Evaluation Stage` column so both sets remain identifiable. Status
and severity are deterministic lexical heuristics, not an independent LLM or
human judgement; confidence is explicitly uncalibrated. Always review claims
manually before publication. The raw hallucination rate is
`(unsupported + contradicted) / claims`; the conservative potential rate also
includes partially supported claims.

## Docker sandbox

Build the image from the project root:

```powershell
docker build -f Dockerfile.sandbox -t topic5-codegen-sandbox .
```

The runtime disables network access, uses a non-root UID, read-only root and
source filesystems, drops capabilities, sets `no-new-privileges`, limits
memory/swap, CPU, PIDs, file size, and wall time, and uses a small bounded
temporary filesystem. Generated code is syntax/AST-checked for size, nesting,
disallowed imports, dangerous builtins, and unbounded `while` loops before
execution. Captured output is capped. Containers are removed automatically;
the runner also explicitly removes a timed-out or output-flooding container.
Tests check the command's security flags and reject malicious payloads without
executing them. A Docker daemon is part of the trusted computing base; use a
rootless or dedicated daemon where possible.

## Reproducible evaluation

The evaluation is deterministic for fixed inputs and code. `REPORT.md` documents
the evidence-matching rules and identifies the comparison as observational: the
pre-grounding and grounded notes are separate saved runs, not a controlled
paired experiment. A lexical method can miss paraphrases or subtle
contradictions, so rates are evidence for this corpus/run only and must not be
generalized as a production model-quality guarantee.
