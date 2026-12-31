
import json
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

from pydantic import ValidationError
from schema_gen import ReleaseNote, MODEL, get_client

MAX_ATTEMPTS = 3
TOTAL_GENERATIONS = 30

OUTPUT = Path("outputs")
TRACES = Path("traces")
OUTPUT.mkdir(exist_ok=True)
TRACES.mkdir(exist_ok=True)


def _utc_timestamp():
    return datetime.now(timezone.utc).isoformat()


def _append_trace(path: Path, record: dict):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a", encoding="utf-8") as trace_file:
        trace_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_valid(
    context: str,
    chat_client=None,
    trace_path: Path | None = None,
    trace_metadata: dict | None = None,
):
    chat_client = chat_client or get_client()
    trace_path = Path(trace_path) if trace_path else TRACES / "repair_trace.jsonl"

    def save_trace(record):
        if trace_metadata:
            record["trace_metadata"] = trace_metadata
        _append_trace(trace_path, record)

    messages = [
        {
            "role": "system",
            "content": (
                "You must return ONLY valid JSON for this Pydantic schema. "
                "Follow every field, type, minimum and maximum constraint. "
                "Schema: " + json.dumps(ReleaseNote.model_json_schema())
            )
        },
        {"role": "user", "content": context}
    ]

    events = []

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = chat_client.chat.completions.create(
                model=MODEL,
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=messages
            )
        except Exception as error:
            for event in events:
                event["final_result"] = "generation_error"
            save_trace({
                "timestamp": _utc_timestamp(),
                "context": context,
                "retry_number": attempt,
                "repair_events": events,
                "final_result": "generation_error",
                "error": f"{type(error).__name__}: {error}",
            })
            raise

        raw = response.choices[0].message.content or ""

        try:
            note = ReleaseNote.model_validate_json(raw)
            for event in events:
                if event["repaired_output"] is None:
                    event["repaired_output"] = raw
                event["final_result"] = "success"
            save_trace({
                "timestamp": _utc_timestamp(),
                "context": context,
                "retry_number": attempt,
                "repair_events": events,
                "final_result": "success",
                "accepted_output": note.model_dump(),
            })

            return note, attempt, events

        except ValidationError as error:
            error_text = str(error)
            repair_prompt = (
                "Your previous output failed validation. "
                "Here is the exact validation error:\n"
                + error_text
                + "\nCorrect the output. Follow the schema exactly. "
                "Return the complete corrected JSON."
            )

            if events:
                events[-1]["repaired_output"] = raw
            events.append({
                "retry_number": attempt,
                "timestamp": _utc_timestamp(),
                "raw_output": raw,
                "validation_errors": error_text,
                "repair_prompt": repair_prompt,
                "repaired_output": None,
                "final_result": None,
            })

            messages.append({
                "role": "assistant",
                "content": raw
            })

            messages.append({
                "role": "user",
                "content": repair_prompt
            })

            print(
                f"Attempt {attempt} failed validation. "
                f"Repair feedback sent to model."
            )

    for event in events:
        event["final_result"] = "failed"
    save_trace({
        "timestamp": _utc_timestamp(),
        "context": context,
        "retry_number": MAX_ATTEMPTS,
        "repair_events": events,
        "final_result": "failed",
    })
    return None, MAX_ATTEMPTS, events


def save_progress(notes, traces, counts, failures):
    (OUTPUT / "repair_notes.json").write_text(
        json.dumps(notes, indent=2),
        encoding="utf-8"
    )

    (OUTPUT / "repair_attempt_distribution.json").write_text(
        json.dumps({
            "successful_generations": len(notes),
            "failed_generations": failures,
            "attempt_distribution": dict(counts),
            "maximum_attempts": MAX_ATTEMPTS
        }, indent=2),
        encoding="utf-8"
    )

    (TRACES / "repair_trace.json").write_text(
        json.dumps(traces, indent=2),
        encoding="utf-8"
    )


def main():
    notes = []
    traces = []
    counts = Counter()
    failures = 0

    for i in range(TOTAL_GENERATIONS):
        print(f"\nGeneration {i + 1}/{TOTAL_GENERATIONS}")

        context = (
            f"Create a product release note for fictional "
            f"inventory software feature {i + 1}. "
            "Include a title, audience, summary of 40 to 400 characters, "
            "at least two changes, a breaking boolean, and citations "
            "containing DOC-01. Return JSON only."
        )

        note, attempts, events = generate_valid(context)

        if note is not None:
            notes.append(note.model_dump())
            counts[attempts] += 1
            status = "SUCCESS"
        else:
            failures += 1
            status = "FAILED AFTER 3 ATTEMPTS"

        traces.append({
            "sample": i + 1,
            "status": status,
            "attempts": attempts,
            "repair_events": events,
            "accepted": note.model_dump() if note else None
        })

        save_progress(notes, traces, counts, failures)

        print(status)

    print("\n========== FINAL RESULTS ==========")
    print("Successful:", len(notes))
    print("Failed:", failures)
    print("Attempt distribution:", dict(counts))

    if failures:
        print("Some generations failed. Inspect traces/repair_trace.json")
    else:
        print("All 30 generations passed schema validation.")


if __name__ == "__main__":
    main()
