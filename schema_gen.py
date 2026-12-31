import json
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
client = None


def get_client():
    global client
    if client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is required for live generation. "
                "Set it in the environment or .env file."
            )
        client = OpenAI(api_key=api_key)
    return client


class ReleaseNote(BaseModel):
    title: str = Field(min_length=5, max_length=80)
    audience: Literal["developer", "end-user", "admin"]
    summary: str = Field(min_length=40, max_length=400)
    changes: list[str] = Field(min_length=2, max_length=8)
    breaking: bool
    citations: list[str] = Field(min_length=1)


def generate(context):
    response = get_client().chat.completions.create(
        model=MODEL,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "Return only JSON matching this schema: "
                + json.dumps(ReleaseNote.model_json_schema()),
            },
            {"role": "user", "content": context},
        ],
    )
    return ReleaseNote.model_validate_json(response.choices[0].message.content)


if __name__ == "__main__":
    Path("outputs").mkdir(exist_ok=True)
    notes = [
        generate(
            f"Create release note {index + 1} for fictional inventory software. "
            "Cite DOC-01 and DOC-02."
        ).model_dump()
        for index in range(20)
    ]
    Path("outputs/release_notes.json").write_text(
        json.dumps(notes, indent=2), encoding="utf-8"
    )
    print("20 schema-valid notes generated")
