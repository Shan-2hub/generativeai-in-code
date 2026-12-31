"""Run generation, grounding, claim review, sandbox checks, and tests."""

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Evaluate saved outputs and run local tests without API calls or Docker.",
    )
    args = parser.parse_args()

    commands = []
    if not args.offline:
        commands.extend([
            [sys.executable, "repair.py"],
            [sys.executable, "grounding.py"],
        ])
    commands.extend([
        [sys.executable, "run_pipeline.py"],
    ])
    if not args.offline:
        commands.append([sys.executable, "codegen_selfcheck.py"])
    commands.append([sys.executable, "-m", "pytest", "-q"])

    for command in commands:
        print("\n>>>", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
