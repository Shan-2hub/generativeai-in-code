"""Deterministic claim review against the project's local document corpus."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


STATUSES = (
    "Supported",
    "Partially Supported",
    "Unsupported",
    "Contradicted",
)
SEVERITIES = ("Low", "Medium", "High", "Critical")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "in", "into", "is", "it", "its", "may", "might", "must",
    "of", "on", "or", "our", "per", "should", "that", "the", "their",
    "them", "there", "these", "this", "those", "to", "was", "were",
    "will", "with", "would", "you",
}
HIGH_IMPACT_TERMS = {
    "account", "admin", "billing", "credential", "data", "delete",
    "encryption", "invoice", "payment", "permission", "private",
    "security", "token", "user",
}
CRITICAL_TERMS = {
    "credential", "expose", "leak", "payment", "private", "secret",
    "security", "unauthorized",
}
NEGATION_WORDS = {"cannot", "never", "no", "not", "without"}


def load_corpus(folder: str | Path = "corpus", chunk_size: int = 600) -> dict[str, str]:
    """Return stable chunk identifiers mapped to their source text."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {root}")

    chunks: dict[str, str] = {}
    for path in sorted(root.glob("*.txt")):
        content = path.read_text(encoding="utf-8")
        for offset in range(0, len(content), chunk_size):
            chunk_id = f"{path.stem}#{offset // chunk_size}"
            chunks[chunk_id] = content[offset:offset + chunk_size]
    if not chunks:
        raise ValueError(f"No .txt source documents found in {root}")
    return chunks


def _tokens(text: str) -> set[str]:
    tokens = set()
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if token in STOP_WORDS or len(token) < 2:
            continue
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("ing") and len(token) > 5:
            token = token[:-3]
        elif token.endswith("ed") and len(token) > 4:
            token = token[:-2]
        elif token.endswith("s") and len(token) > 3:
            token = token[:-1]
        tokens.add(token)
    return tokens


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]


def extract_claims(note: dict[str, Any]) -> list[str]:
    """Extract factual prose from release-note title, summary, changes, and breaking flag."""
    return [claim for claim, _citations in _claim_entries(note)]


def _citation_documents(
    citations: list[str], chunks: dict[str, str]
) -> tuple[list[str], list[str]]:
    valid_chunks = set(chunks)
    selected = []
    for citation in dict.fromkeys(citations):
        if citation in valid_chunks:
            selected.append(citation)
        else:
            document_id = citation.split("#", 1)[0]
            selected.extend(
                chunk_id for chunk_id in valid_chunks
                if chunk_id.startswith(document_id + "#")
            )
    return list(dict.fromkeys(citations)), list(dict.fromkeys(selected))


def _claim_entries(note: dict[str, Any]) -> list[tuple[str, list[str]]]:
    note_citations = [
        item for item in note.get("citations", [])
        if isinstance(item, str)
    ] if isinstance(note.get("citations", []), list) else []
    entries: list[tuple[str, list[str]]] = []

    title = note.get("title", "")
    if isinstance(title, str):
        entries.extend((claim, note_citations) for claim in _sentences(title))
    summary = note.get("summary", "")
    if isinstance(summary, str):
        entries.extend((claim, note_citations) for claim in _sentences(summary))
    for change in note.get("changes", []):
        if isinstance(change, dict):
            text = change.get("text", "")
            raw_citations = change.get("citation_ids", note_citations)
            citations = [
                item for item in raw_citations
                if isinstance(item, str)
            ] if isinstance(raw_citations, list) else []
        else:
            text = change
            citations = note_citations
        if isinstance(text, str):
            entries.extend((claim, citations) for claim in _sentences(text))

    breaking = note.get("breaking")
    if isinstance(breaking, bool):
        entries.append((
            "This release introduces breaking changes."
            if breaking else "This release contains no breaking changes.",
            note_citations,
        ))
    return entries


def _has_contradiction(claim: str, evidence: str, overlap: set[str]) -> bool:
    if len(overlap) < 2:
        return False
    claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", claim))
    evidence_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", evidence))
    if claim_numbers and evidence_numbers and claim_numbers.isdisjoint(evidence_numbers):
        return True
    claim_negated = bool(_tokens(claim) & NEGATION_WORDS)
    evidence_negated = bool(_tokens(evidence) & NEGATION_WORDS)
    return claim_negated != evidence_negated


def _severity(status: str, claim: str) -> str:
    if status == "Supported":
        return "None"
    if status == "Partially Supported":
        return "Low"
    words = _tokens(claim)
    if words & CRITICAL_TERMS:
        return "Critical"
    if status == "Contradicted" or words & HIGH_IMPACT_TERMS:
        return "High"
    return "Medium"


def _review_one(
    claim: str,
    citations: list[str],
    selected_ids: list[str],
    chunks: dict[str, str],
) -> dict[str, Any]:
    claim_tokens = _tokens(claim)
    candidate_ids = selected_ids or list(chunks)
    candidates = []
    for chunk_id in candidate_ids:
        evidence = chunks.get(chunk_id)
        if evidence is None:
            continue
        evidence_tokens = _tokens(evidence)
        overlap = claim_tokens & evidence_tokens
        coverage = len(overlap) / max(len(claim_tokens), 1)
        precision = len(overlap) / max(len(evidence_tokens), 1)
        candidates.append((coverage, precision, chunk_id, evidence, overlap))

    candidates.sort(key=lambda result: (result[0], result[1], result[2]), reverse=True)
    best = candidates[0] if candidates else (0.0, 0.0, "", "", set())
    coverage, precision, evidence_id, evidence, overlap = best
    if coverage == 0:
        evidence_id, evidence, overlap = "", "", set()

    if evidence and _has_contradiction(claim, evidence, overlap):
        status = "Contradicted"
        confidence = min(0.99, 0.70 + coverage * 0.25)
        explanation = (
            f"The cited evidence {evidence_id} shares material terms but conflicts "
            "with the claim's numeric or negation detail."
        )
    elif coverage >= 0.65 and precision >= 0.18:
        status = "Supported"
        confidence = min(0.99, 0.70 + coverage * 0.29)
        explanation = (
            f"The claim's material terms align with evidence {evidence_id} "
            f"(token coverage {coverage:.0%}); no contradiction rule matched."
        )
    elif coverage >= 0.25:
        status = "Partially Supported"
        confidence = min(0.95, 0.50 + coverage * 0.45)
        explanation = (
            f"Evidence {evidence_id} supports some, but not all, material terms "
            f"(token coverage {coverage:.0%})."
        )
    else:
        status = "Unsupported"
        confidence = 0.75 if coverage == 0 else max(0.55, 0.70 - coverage)
        explanation = (
            "No matching evidence was found in the cited documents or corpus."
            if not evidence or coverage == 0
            else f"Only {coverage:.0%} of material terms match evidence {evidence_id}; "
                 "the claim is not substantiated."
        )

    evidence_text = f"{evidence_id}: {evidence}" if evidence else ""
    evidence_refs = [evidence_id] if evidence_id else []
    citation_text = "; ".join(dict.fromkeys(citations))
    if evidence_id and evidence_id not in citations:
        citation_text = "; ".join(filter(None, (citation_text, evidence_id)))

    recommended_action = {
        "Supported": "Retain; keep the cited evidence.",
        "Partially Supported": "Narrow the claim to the supported detail or add evidence.",
        "Unsupported": "Remove the claim or provide a verifiable source.",
        "Contradicted": "Remove or correct the claim against the cited source.",
    }[status]
    return {
        "generated_claim": claim,
        "source_evidence": evidence_text,
        "evidence_references": evidence_refs,
        "citation": citation_text,
        "verification_status": status,
        "hallucination_severity": _severity(status, claim),
        "confidence_score": round(confidence, 3),
        "reviewer_explanation": explanation,
        "recommended_action": recommended_action,
        "evidence_coverage": round(coverage, 3),
    }


def review_notes(
    notes: list[dict[str, Any]],
    chunks: dict[str, str],
    stage: str,
) -> list[dict[str, Any]]:
    rows = []
    for note_index, note in enumerate(notes, 1):
        for claim_index, (claim, raw_citations) in enumerate(_claim_entries(note), 1):
            citations, selected_ids = _citation_documents(raw_citations, chunks)
            reviewed = _review_one(claim, citations, selected_ids, chunks)
            rows.append({
                "claim_id": f"{stage[:4].upper()}-N{note_index:02d}-C{claim_index:02d}",
                "evaluation_stage": stage,
                **reviewed,
            })
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(row["verification_status"] for row in rows)
    total = len(rows)
    unsupported = counts["Unsupported"]
    contradicted = counts["Contradicted"]
    partially_supported = counts["Partially Supported"]
    return {
        "total_claims": total,
        "supported": counts["Supported"],
        "partially_supported": partially_supported,
        "unsupported": unsupported,
        "contradicted": contradicted,
        "hallucination_count": unsupported + contradicted,
        "hallucination_rate": round((unsupported + contradicted) / total, 4) if total else 0.0,
        "potential_hallucination_count": unsupported + partially_supported + contradicted,
        "potential_hallucination_rate": (
            round((unsupported + partially_supported + contradicted) / total, 4)
            if total else 0.0
        ),
        "severity_weighted_rate": (
            round((0.5 * partially_supported + unsupported + 2 * contradicted) / total, 4)
            if total else 0.0
        ),
    }


def write_workbook(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    workbook = Workbook()
    summary = workbook.active
    summary.title = "Summary"
    summary.append(["Evaluation Stage", "Total Claims", "Supported", "Partially Supported",
                    "Unsupported", "Contradicted", "Hallucinations", "Hallucination Rate",
                    "Potential Hallucination Rate"])
    stages = list(dict.fromkeys(row["evaluation_stage"] for row in rows))
    for stage in stages:
        stage_rows = [row for row in rows if row["evaluation_stage"] == stage]
        stats = summarize(stage_rows)
        summary.append([
            stage, stats["total_claims"], stats["supported"], stats["partially_supported"],
            stats["unsupported"], stats["contradicted"], stats["hallucination_count"],
            stats["hallucination_rate"], stats["potential_hallucination_rate"],
        ])
    summary.append([])
    summary.append(["All reviewed claims", len(rows)])
    all_stats = summarize(rows)
    for label, key in (
        ("Supported", "supported"),
        ("Partially Supported", "partially_supported"),
        ("Unsupported", "unsupported"),
        ("Contradicted", "contradicted"),
        ("Hallucination Rate", "hallucination_rate"),
        ("Potential Hallucination Rate", "potential_hallucination_rate"),
    ):
        summary.append([label, all_stats[key]])

    details = workbook.create_sheet("Claim Review")
    columns = [
        ("Claim ID", "claim_id"),
        ("Evaluation Stage", "evaluation_stage"),
        ("Generated Claim", "generated_claim"),
        ("Source Evidence", "source_evidence"),
        ("Citation", "citation"),
        ("Verification Status", "verification_status"),
        ("Hallucination Severity", "hallucination_severity"),
        ("Confidence Score", "confidence_score"),
        ("Reviewer Explanation", "reviewer_explanation"),
        ("Recommended Action", "recommended_action"),
    ]
    details.append([column for column, _ in columns])
    for row in rows:
        details.append([row[key] for _, key in columns])

    for sheet in (summary, details):
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
        for column_cells in sheet.columns:
            width = min(72, max(14, max(len(str(cell.value or "")) for cell in column_cells) + 2))
            sheet.column_dimensions[get_column_letter(column_cells[0].column)].width = width
    workbook.save(output_path)


def write_json(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    Path(output_path).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
