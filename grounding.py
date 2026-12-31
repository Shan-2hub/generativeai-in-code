
import os
import json
import pathlib
import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from schema_gen import get_client

load_dotenv()
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


class GroundedClaim(BaseModel):
    text: str = Field(min_length=10)
    citation_ids: list[str] = Field(min_length=1)


class GroundedNote(BaseModel):
    title: str
    summary: str
    changes: list[GroundedClaim] = Field(min_length=3, max_length=5)


def chunk_corpus(folder="corpus", size=600):
    chunks = {}

    for path in sorted(pathlib.Path(folder).glob("*.txt")):
        content = path.read_text(encoding="utf-8")

        for i in range(0, len(content), size):
            chunks[f"{path.stem}#{i // size}"] = content[i:i + size]

    if len(chunks) < 20:
        raise ValueError(f"Expected at least 20 chunks, found {len(chunks)}")

    return chunks


CHUNKS = chunk_corpus()
IDS = list(CHUNKS)
MATRIX = None


def embed(texts):
    response = get_client().embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return np.array([x.embedding for x in response.data])


def initialize():
    global MATRIX
    MATRIX = embed(list(CHUNKS.values()))


def retrieve(query, k=4):
    if MATRIX is None:
        initialize()

    query_vector = embed([query])[0]

    scores = (
        MATRIX @ query_vector
    ) / (
        np.linalg.norm(MATRIX, axis=1)
        * np.linalg.norm(query_vector)
        + 1e-12
    )

    indices = scores.argsort()[-k:][::-1]

    return [
        (IDS[i], CHUNKS[IDS[i]], float(scores[i]))
        for i in indices
    ]


def verify_citations(citations):
    return [c for c in citations if c not in CHUNKS]



def generate_grounded_note(query, hits):
    def unpack_hit(hit):
        if isinstance(hit, dict):
            return hit["id"], hit["text"]

        # Expected tuple format: (chunk_id, chunk_text, score)
        if isinstance(hit, (tuple, list)):
            if len(hit) >= 2:
                return str(hit[0]), str(hit[1])

        raise ValueError(f"Unexpected retrieval result format: {hit!r}")

    unpacked_hits = [unpack_hit(hit) for hit in hits]

    evidence = "\n\n".join(
        f"CITATION ID: {citation_id}\nCONTENT: {content}"
        for citation_id, content in unpacked_hits
    )

    allowed_ids = {citation_id for citation_id, _ in unpacked_hits}

    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise evidence-grounded assistant. "
                "Return only valid JSON matching the GroundedNote schema. "
                "Include a title, summary, and at least 3 changes. "
                "Each change must contain text and citation_ids. "
                "Use only citation IDs provided in the evidence. "
                "Never invent facts or citations."
            ),
        },
        {
            "role": "user",
            "content": (
                f"QUESTION:\n{query}\n\n"
                f"RETRIEVED EVIDENCE:\n{evidence}\n\n"
                "Generate at least 3 evidence-supported changes."
            ),
        },
    ]

    last_error = None

    for attempt in range(1, 4):
        response = get_client().chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.1,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content

        try:
            note = GroundedNote.model_validate_json(raw)

            for change in note.changes:
                if not change.citation_ids:
                    raise ValueError("A change has no citation IDs.")

                for citation_id in change.citation_ids:
                    if citation_id not in allowed_ids:
                        raise ValueError(
                            f"Invented or unretrieved citation: {citation_id}"
                        )

            return note

        except (ValidationError, ValueError) as exc:
            last_error = str(exc)

            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    "Your previous response failed validation. "
                    "Correct the complete JSON response. "
                    f"Exact validation error:\n{last_error}\n"
                    "Return at least 3 changes and use only supplied citations."
                ),
            })

    raise RuntimeError(
        f"Grounded note failed after 3 attempts. Last error: {last_error}"
    )


def main():
    pathlib.Path("outputs").mkdir(exist_ok=True)
    pathlib.Path("traces").mkdir(exist_ok=True)

    queries = [
        "How are user roles managed?",
        "What is the password policy?",
        "How are invoices handled?",
        "How are stock adjustments recorded?",
        "How long are audit logs retained?"
    ]

    evidence = []

    for query in queries:
        hits = retrieve(query)

        evidence.append({
            "query": query,
            "retrieved": [
                {"id": i, "text": t, "score": s}
                for i, t, s in hits
            ]
        })

    pathlib.Path("outputs/retrieval_evidence.json").write_text(
        json.dumps(evidence, indent=2),
        encoding="utf-8"
    )

    # Demonstrate hard rejection of an invented citation.
    invented = "MADE-UP#0"
    rejected = verify_citations([invented])

    pathlib.Path("outputs/invented_citation_rejection.json").write_text(
        json.dumps({
            "invented_citation": invented,
            "rejected": rejected,
            "valid": len(rejected) == 0
        }, indent=2),
        encoding="utf-8"
    )

    # Generate 30 grounded notes, each with at least 3 claims.
    notes = []
    traces = []

    for i in range(30):
        query = (
            f"Create a release note about inventory SaaS "
            f"feature {i + 1}, using only the supplied evidence."
        )

        hits = retrieve(query)
        note = generate_grounded_note(query, hits)

        notes.append(note.model_dump())

        traces.append({
            "sample": i + 1,
            "query": query,
            "retrieved_ids": [h[0] for h in hits],
            "accepted_note": note.model_dump(),
            "citation_check": "passed"
        })

        pathlib.Path("outputs/grounded_notes.json").write_text(
            json.dumps(notes, indent=2),
            encoding="utf-8"
        )

        pathlib.Path("traces/grounding_trace.json").write_text(
            json.dumps(traces, indent=2),
            encoding="utf-8"
        )

        print(f"Grounded note {i + 1}/30 completed")

    print("Grounding completed. All citations passed validation.")


if __name__ == "__main__":
    main()
