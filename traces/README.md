# Execution traces

Live execution appends JSONL repair attempts to `repair_trace.jsonl` and sandbox
results to `codegen_trace.jsonl`. The claim-review and before/after result artifacts
are generated under `outputs/` by `python run_pipeline.py`.

`repair_test_fixture.jsonl` is a deterministic mocked test showing one rejected
schema response followed by a successful repair. Its metadata marks it as
test-only; it is not an actual model response or part of the evaluation benchmark.

The existing `task*_run_reported.json` files are summaries of developer-reported
local runs, not raw model output or complete stdout logs. Current claim-review
metrics and their methodology are documented in `REPORT.md` and
`outputs/before_after_analysis.json`.
