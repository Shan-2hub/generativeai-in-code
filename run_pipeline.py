"""Reproduce the local claim-review benchmark from saved pipeline outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from claim_review import load_corpus, review_notes, summarize, write_json, write_workbook


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"


def _read_notes(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required pipeline output is missing: {path}")
    notes = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(notes, list) or not notes or not all(isinstance(n, dict) for n in notes):
        raise ValueError(f"Expected a non-empty JSON list of note objects in {path}")
    return notes


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _stage_validation(notes: list[dict[str, Any]], chunks: dict[str, str], grounded: bool) -> dict[str, int]:
    required = {"title", "summary", "changes"}
    if not grounded:
        required |= {"audience", "breaking", "citations"}
    invalid_shape = 0
    missing_citations = 0
    invalid_citations = 0
    known_documents = {chunk_id.split("#", 1)[0] for chunk_id in chunks}

    for note in notes:
        if (
            not required.issubset(note)
            or not isinstance(note.get("title"), str)
            or not isinstance(note.get("summary"), str)
            or not isinstance(note.get("changes"), list)
            or (not grounded and (
                note.get("audience") not in {"developer", "end-user", "admin"}
                or not isinstance(note.get("breaking"), bool)
                or not isinstance(note.get("citations"), list)
            ))
        ):
            invalid_shape += 1
            continue
        raw_note_citations = note.get("citations", [])
        note_citations = raw_note_citations if isinstance(raw_note_citations, list) else []
        if grounded:
            note_citations = []
        change_citations = []
        for change in note.get("changes", []):
            if isinstance(change, dict):
                text = change.get("text")
                citation_ids = change.get("citation_ids", [])
                if (
                    not isinstance(text, str)
                    or not isinstance(citation_ids, list)
                    or not all(isinstance(item, str) for item in citation_ids)
                ):
                    invalid_shape += 1
                    continue
                change_citations.extend(citation_ids)
            elif not isinstance(change, str):
                invalid_shape += 1
        citations = [
            citation for citation in note_citations + change_citations
            if isinstance(citation, str)
        ]
        if not all(isinstance(item, str) for item in note_citations):
            invalid_shape += 1
        if not citations:
            missing_citations += 1
        if any(
            citation not in chunks
            if "#" in citation else citation not in known_documents
            for citation in citations
        ):
            invalid_citations += 1
    return {
        "notes": len(notes),
        "invalid_shape": invalid_shape,
        "missing_citations": missing_citations,
        "invalid_citations": invalid_citations,
    }


def _render_report(
    before_stats: dict[str, Any],
    after_stats: dict[str, Any],
    before_validation: dict[str, int],
    after_validation: dict[str, int],
    source_files: list[Path],
) -> str:
    absolute_improvement = round(
        before_stats["hallucination_rate"] - after_stats["hallucination_rate"], 4
    )
    potential_improvement = round(
        before_stats["potential_hallucination_rate"]
        - after_stats["potential_hallucination_rate"],
        4,
    )
    relative_improvement = (
        round(absolute_improvement / before_stats["hallucination_rate"], 4)
        if before_stats["hallucination_rate"] else None
    )
    improvement_text = (
        f"{relative_improvement:.1%} relative reduction"
        if relative_improvement is not None
        else "not defined because the before rate is zero"
    )
    potential_improvement_text = (
        f"{potential_improvement * 100:.1f} percentage-point decrease in claims that are "
        "partially supported, unsupported, or contradicted"
    )
    rows = "\n".join(
        f"| {label} | {before_stats[key]} | {after_stats[key]} |"
        for label, key in (
            ("Reviewed claims", "total_claims"),
            ("Supported", "supported"),
            ("Partially supported", "partially_supported"),
            ("Unsupported", "unsupported"),
            ("Contradicted", "contradicted"),
            ("Hallucinations (unsupported + contradicted)", "hallucination_count"),
            ("Hallucination rate", "hallucination_rate"),
            ("Potential hallucination rate (includes partially supported)", "potential_hallucination_rate"),
        )
    )
    files = "\n".join(f"- `{path.relative_to(ROOT).as_posix()}`" for path in source_files)
    return f"""# Implementation and Evaluation Report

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
{rows}

Absolute hallucination-rate change: **{absolute_improvement:+.4f}** (before minus after);
{improvement_text}.
Conservative potential-hallucination rate change: **{potential_improvement:+.4f}**
(before minus after); {potential_improvement_text}.

Input validation counts (note records):

| Check | Before | After |
|---|---:|---:|
| Notes | {before_validation["notes"]} | {after_validation["notes"]} |
| Invalid structure | {before_validation["invalid_shape"]} | {after_validation["invalid_shape"]} |
| Missing citations | {before_validation["missing_citations"]} | {after_validation["missing_citations"]} |
| Invalid citation document IDs | {before_validation["invalid_citations"]} | {after_validation["invalid_citations"]} |

These are actual classifications from the saved outputs and heuristic described above;
they should not be read as a generalizable model-quality benchmark.

## Reproducible inputs and outputs

Run `python run_pipeline.py` (after installing `requirements.txt`). It requires no API
key and makes no network calls. It reads:

{files}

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
run has {before_validation["notes"]} schema-valid pre-grounding notes. If that run had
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
"""


def run() -> dict[str, Any]:
    OUTPUTS.mkdir(exist_ok=True)
    chunks = load_corpus(ROOT / "corpus")
    before_path = OUTPUTS / "repair_notes.json"
    after_path = OUTPUTS / "grounded_notes.json"
    before_notes = _read_notes(before_path)
    after_notes = _read_notes(after_path)
    before_rows = review_notes(before_notes, chunks, "Before")
    after_rows = review_notes(after_notes, chunks, "After")
    rows = before_rows + after_rows
    if not rows:
        raise ValueError("No factual claims were extracted from the evaluation inputs.")

    before_stats = summarize(before_rows)
    after_stats = summarize(after_rows)
    before_validation = _stage_validation(before_notes, chunks, grounded=False)
    after_validation = _stage_validation(after_notes, chunks, grounded=True)
    corpus_paths = sorted((ROOT / "corpus").glob("*.txt"))
    analysis = {
        "method": "deterministic lexical evidence review; see REPORT.md for thresholds and limitations",
        "inputs": {
            "before": {
                "path": before_path.relative_to(ROOT).as_posix(),
                "sha256": _sha256(before_path),
                "notes": len(before_notes),
            },
            "after": {
                "path": after_path.relative_to(ROOT).as_posix(),
                "sha256": _sha256(after_path),
                "notes": len(after_notes),
            },
            "corpus_sha256": {
                path.name: _sha256(path) for path in corpus_paths
            },
        },
        "before": {**before_stats, "validation": before_validation},
        "after": {**after_stats, "validation": after_validation},
        "improvement": {
            "absolute_hallucination_rate_reduction": round(
                before_stats["hallucination_rate"] - after_stats["hallucination_rate"], 4
            ),
            "absolute_potential_hallucination_rate_reduction": round(
                before_stats["potential_hallucination_rate"]
                - after_stats["potential_hallucination_rate"],
                4,
            ),
            "relative_hallucination_rate_reduction": (
                round(
                    (before_stats["hallucination_rate"] - after_stats["hallucination_rate"])
                    / before_stats["hallucination_rate"],
                    4,
                )
                if before_stats["hallucination_rate"] else None
            ),
        },
        "claim_count": len(rows),
    }

    write_json(rows, OUTPUTS / "claim_review.json")
    write_workbook(rows, OUTPUTS / "claim_review.xlsx")
    (OUTPUTS / "before_after_analysis.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = _render_report(
        before_stats,
        after_stats,
        before_validation,
        after_validation,
        [before_path, after_path, *corpus_paths],
    )
    (ROOT / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({
        "reviewed_claims": len(rows),
        "before_hallucination_rate": before_stats["hallucination_rate"],
        "after_hallucination_rate": after_stats["hallucination_rate"],
        "workbook": str((OUTPUTS / "claim_review.xlsx").relative_to(ROOT)),
        "report": "REPORT.md",
    }, indent=2))
    return analysis


if __name__ == "__main__":
    run()
