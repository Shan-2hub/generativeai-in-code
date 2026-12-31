import json
import io
import shutil
import subprocess
from pathlib import Path

import pytest
from openpyxl import load_workbook
from pydantic import ValidationError

import codegen_selfcheck
import grounding
import run_pipeline
import schema_gen
from claim_review import load_corpus, review_notes, summarize, write_workbook
from repair import generate_valid
from schema_gen import ReleaseNote


ROOT = Path(__file__).resolve().parents[1]


class FakeResponse:
    def __init__(self, content):
        self.choices = [type("Choice", (), {
            "message": type("Message", (), {"content": content})()
        })()]


class FakeChatClient:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = 0
        self.chat = type("Chat", (), {
            "completions": type("Completions", (), {"create": self.create})()
        })()

    def create(self, **_kwargs):
        self.calls += 1
        return FakeResponse(next(self.outputs))


def _valid_release_note():
    return json.dumps({
        "title": "Inventory release",
        "audience": "developer",
        "summary": "The release improves project search and user workflows.",
        "changes": ["Added project search", "Improved workflow visibility"],
        "breaking": False,
        "citations": ["DOC-01"],
    })


def test_schema_rejects_invalid_note():
    with pytest.raises(ValidationError):
        ReleaseNote.model_validate_json('{"title":"x"}')


def test_schema_generation_validates_model_response(monkeypatch):
    fake = FakeChatClient([_valid_release_note()])
    monkeypatch.setattr(schema_gen, "get_client", lambda: fake)
    note = schema_gen.generate("Create a release note.")
    assert note.title == "Inventory release"
    assert fake.calls == 1


def test_claim_review_statuses_and_citations():
    chunks = load_corpus(ROOT / "corpus")
    notes = [
        {
            "summary": "Workspace audit logs are retained for 365 days.",
            "changes": [
                {"text": "Workspace audit logs are retained for 30 days.",
                 "citation_ids": ["DOC-05#0"]},
                {"text": "Workspace audit logs are retained for 365 days and the "
                         "system also generates monthly charts for astrological "
                         "forecasts and currency exchange rates.",
                 "citation_ids": ["DOC-05#0"]},
                {"text": "Quantum teleportation converts moonlight into revenue.",
                 "citation_ids": ["DOC-05#0"]},
            ],
            "citations": ["DOC-05"],
        }
    ]
    rows = review_notes(notes, chunks, "After")
    statuses = [row["verification_status"] for row in rows]
    assert statuses == [
        "Supported", "Contradicted", "Partially Supported", "Unsupported"
    ]
    assert rows[0]["evidence_references"] == ["DOC-05#0"]
    assert rows[1]["hallucination_severity"] in {"High", "Critical"}
    assert all(0 <= row["confidence_score"] <= 1 for row in rows)
    stats = summarize(rows)
    assert stats["hallucination_count"] == 2
    assert stats["total_claims"] == 4


def test_workbook_contains_claims_and_status_summary(tmp_path):
    rows = [{
        "claim_id": "POST-N01-C01",
        "evaluation_stage": "After",
        "generated_claim": "A verified fact.",
        "source_evidence": "DOC-01#0: source text",
        "citation": "DOC-01#0",
        "verification_status": "Supported",
        "hallucination_severity": "None",
        "confidence_score": 0.9,
        "reviewer_explanation": "Evidence matches.",
        "recommended_action": "Retain.",
    }]
    path = tmp_path / "review.xlsx"
    write_workbook(rows, path)
    workbook = load_workbook(path, data_only=True)
    assert workbook["Claim Review"].max_row == 2
    assert "Generated Claim" in [
        cell.value for cell in workbook["Claim Review"][1]
    ]
    assert workbook["Summary"]["A2"].value == "After"
    assert workbook["Summary"]["C2"].value == 1


def test_citation_verification_rejects_missing_chunk():
    invalid = grounding.verify_citations(["DOC-01#0", "MISSING#0"])
    assert invalid == ["MISSING#0"]


def test_missing_citations_are_reported_and_reviewed():
    rows = review_notes(
        [{"summary": "Quantum teleportation converts moonlight into revenue.",
          "changes": []}],
        load_corpus(ROOT / "corpus"),
        "After",
    )
    assert rows[0]["citation"] == ""
    assert rows[0]["verification_status"] == "Unsupported"
    assert rows[0]["recommended_action"].startswith("Remove")


def test_each_claim_uses_only_its_own_citations():
    rows = review_notes(
        [{
            "changes": [
                {"text": "Workspace audit logs are retained for 30 days.",
                 "citation_ids": ["DOC-04#0"]},
                {"text": "Workspace audit logs are retained for 365 days.",
                 "citation_ids": ["DOC-05#0"]},
            ]
        }],
        load_corpus(ROOT / "corpus"),
        "After",
    )
    assert rows[0]["verification_status"] == "Unsupported"
    assert rows[0]["evidence_references"] == []
    assert rows[1]["verification_status"] == "Supported"
    assert rows[1]["evidence_references"] == ["DOC-05#0"]


def test_grounding_validates_generated_citations(monkeypatch):
    valid_note = json.dumps({
        "title": "Project adjustment update",
        "summary": "Adjustment records now capture their responsible actor.",
        "changes": [
            {"text": "Adjustments require an authenticated user and reason.",
             "citation_ids": ["DOC-04#0"]},
            {"text": "Each adjustment creates an immutable ledger entry.",
             "citation_ids": ["DOC-04#0"]},
            {"text": "Entries include a timestamp and actor.",
             "citation_ids": ["DOC-04#0"]},
        ],
    })
    fake = FakeChatClient([valid_note])
    monkeypatch.setattr(grounding, "get_client", lambda: fake)
    note = grounding.generate_grounded_note(
        "Summarize stock adjustments.",
        [("DOC-04#0", grounding.CHUNKS["DOC-04#0"], 0.9)],
    )
    assert note.changes[0].citation_ids == ["DOC-04#0"]


def test_grounding_repairs_invented_citation(monkeypatch):
    valid_note = {
        "title": "Project adjustment update",
        "summary": "Adjustment records capture their responsible actor.",
        "changes": [
            {"text": "Adjustments require an authenticated user and reason.",
             "citation_ids": ["DOC-04#0"]},
            {"text": "Each adjustment creates an immutable ledger entry.",
             "citation_ids": ["DOC-04#0"]},
            {"text": "Entries include a timestamp and actor.",
             "citation_ids": ["DOC-04#0"]},
        ],
    }
    invented_note = json.loads(json.dumps(valid_note))
    invented_note["changes"][0]["citation_ids"] = ["MADE-UP#0"]
    fake = FakeChatClient([json.dumps(invented_note), json.dumps(valid_note)])
    monkeypatch.setattr(grounding, "get_client", lambda: fake)
    note = grounding.generate_grounded_note(
        "Summarize stock adjustments.",
        [("DOC-04#0", grounding.CHUNKS["DOC-04#0"], 0.9)],
    )
    assert note.changes[0].citation_ids == ["DOC-04#0"]
    assert fake.calls == 2


def test_repair_records_rejected_attempt_and_success(tmp_path):
    trace = tmp_path / "repair.jsonl"
    repaired_note = _valid_release_note()
    trace_metadata = {
        "test_only": True,
        "source": "deterministic mock client; not model-generated evidence",
    }
    result, attempts, events = generate_valid(
        "Create a release note.",
        chat_client=FakeChatClient(['{"title":"invalid"}', repaired_note]),
        trace_path=trace,
        trace_metadata=trace_metadata,
    )
    record = json.loads(trace.read_text(encoding="utf-8").splitlines()[0])
    assert result.title == "Inventory release"
    assert attempts == 2
    assert record["final_result"] == "success"
    event = record["repair_events"][0]
    assert event["raw_output"] == '{"title":"invalid"}'
    assert event["validation_errors"]
    assert event["repair_prompt"]
    assert event["repaired_output"] == repaired_note
    assert event["retry_number"] == 1
    assert event["timestamp"]
    assert event["final_result"] == "success"
    assert len(events) == 1
    assert record["trace_metadata"] == trace_metadata
    trace_directory = ROOT / "traces"
    trace_directory.mkdir(exist_ok=True)
    shutil.copyfile(trace, trace_directory / "repair_test_fixture.jsonl")


def test_repair_records_failed_attempts(tmp_path):
    trace = tmp_path / "failed-repair.jsonl"
    result, attempts, _ = generate_valid(
        "Create a release note.",
        chat_client=FakeChatClient(["{}", "{}", "{}"]),
        trace_path=trace,
    )
    record = json.loads(trace.read_text(encoding="utf-8").splitlines()[0])
    assert result is None
    assert attempts == 3
    assert record["final_result"] == "failed"
    assert len(record["repair_events"]) == 3
    assert record["repair_events"][-1]["repaired_output"] is None


def test_pipeline_is_deterministic_and_writes_real_workbook(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "corpus").mkdir(parents=True)
    (project / "outputs").mkdir()
    shutil.copytree(ROOT / "corpus", project / "corpus", dirs_exist_ok=True)
    for name in ("repair_notes.json", "grounded_notes.json"):
        shutil.copy2(ROOT / "outputs" / name, project / "outputs" / name)
    monkeypatch.setattr(run_pipeline, "ROOT", project)
    monkeypatch.setattr(run_pipeline, "OUTPUTS", project / "outputs")

    first = run_pipeline.run()
    analysis_path = project / "outputs" / "before_after_analysis.json"
    first_bytes = analysis_path.read_bytes()
    second = run_pipeline.run()
    assert first == second
    assert analysis_path.read_bytes() == first_bytes
    assert first["claim_count"] > 0
    workbook = load_workbook(project / "outputs" / "claim_review.xlsx", data_only=True)
    assert workbook["Claim Review"].max_row == first["claim_count"] + 1
    assert (project / "REPORT.md").is_file()


def test_generated_code_rejects_malicious_and_excessive_inputs(tmp_path):
    with pytest.raises(ValueError, match="while"):
        codegen_selfcheck.validate_generated_code("while True:\n    pass\n")
    with pytest.raises(ValueError, match="allowlist"):
        codegen_selfcheck.validate_generated_code("import os\n")
    with pytest.raises(ValueError, match="bytes"):
        codegen_selfcheck.validate_generated_code("x = 1\n" * 20_000)
    with pytest.raises(ValueError, match="AST nodes"):
        codegen_selfcheck.validate_generated_code("x = 0\n" * 3_000)
    deep = "x = " + "[" * 45 + "0" + "]" * 45
    with pytest.raises(ValueError, match="nesting"):
        codegen_selfcheck.validate_generated_code(deep)

    trace = tmp_path / "codegen.jsonl"
    passed, output = codegen_selfcheck.run_sandbox(
        "while True:\n    pass\n", trace_path=trace
    )
    record = json.loads(trace.read_text(encoding="utf-8").splitlines()[0])
    assert passed is False
    assert "rejected" in output
    assert record["status"] == "rejected_before_execution"


def test_sandbox_stops_output_flood_and_records_trace(tmp_path, monkeypatch):
    class FakeProcess:
        def __init__(self):
            self.stdout = io.BytesIO(b"x" * (codegen_selfcheck.MAX_OUTPUT_BYTES + 1000))
            self.returncode = 0

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(codegen_selfcheck.subprocess, "Popen", lambda *a, **k: FakeProcess())
    monkeypatch.setattr(codegen_selfcheck, "_cleanup_container", lambda _name: None)
    trace = tmp_path / "output-flood.jsonl"
    passed, output = codegen_selfcheck.run_sandbox(
        "def test_ok():\n    assert True\n", trace_path=trace
    )
    record = json.loads(trace.read_text(encoding="utf-8").splitlines()[0])
    assert not passed
    assert "truncated" in output
    assert record["status"] == "output_limit_exceeded"


def test_sandbox_timeout_terminates_and_records_trace(tmp_path, monkeypatch):
    class FakeProcess:
        def __init__(self):
            self.stdout = io.BytesIO(b"")
            self.returncode = None

        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("docker", timeout)
            self.returncode = -9
            return self.returncode

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(codegen_selfcheck.subprocess, "Popen", lambda *a, **k: FakeProcess())
    monkeypatch.setattr(codegen_selfcheck, "_cleanup_container", lambda _name: None)
    trace = tmp_path / "timeout.jsonl"
    passed, output = codegen_selfcheck.run_sandbox(
        "def test_ok():\n    assert True\n", trace_path=trace
    )
    record = json.loads(trace.read_text(encoding="utf-8").splitlines()[0])
    assert not passed
    assert "timed out" in output
    assert record["status"] == "timed_out"


def test_sandbox_command_has_resource_and_privilege_limits(tmp_path):
    command = codegen_selfcheck.build_sandbox_command(tmp_path / "source.py")
    options = set(command)
    assert "--network" in options and command[command.index("--network") + 1] == "none"
    assert "--read-only" in options
    assert "--user" in options and command[command.index("--user") + 1] == "10001:10001"
    assert "--memory" in options and "--cpus" in options
    assert "--pids-limit" in options and "--cap-drop" in options
    assert "--security-opt" in options and "--rm" in options


def test_code_executes_inside_docker_when_image_is_available(tmp_path):
    try:
        image = subprocess.run(
            ["docker", "image", "inspect", codegen_selfcheck.SANDBOX_IMAGE],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("Docker is not available.")
    if image.returncode != 0:
        pytest.skip("The project sandbox image is not built.")

    trace = tmp_path / "docker-run.jsonl"
    passed, output = codegen_selfcheck.run_sandbox(
        "def test_sandbox_math():\n    assert 2 + 2 == 4\n",
        trace_path=trace,
    )
    record = json.loads(trace.read_text(encoding="utf-8").splitlines()[0])
    assert passed, output
    assert record["status"] == "passed"
