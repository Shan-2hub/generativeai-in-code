"""Generate and execute small Python checks in a constrained Docker sandbox."""

import ast
import hashlib
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import textwrap
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from schema_gen import MODEL, get_client

load_dotenv()

SANDBOX_IMAGE = "topic5-codegen-sandbox"
MAX_SOURCE_BYTES = 64 * 1024
MAX_OUTPUT_BYTES = 16 * 1024
MAX_AST_NODES = 10_000
MAX_AST_DEPTH = 40
EXECUTION_TIMEOUT_SECONDS = 15
ALLOWED_IMPORTS = {
    "collections", "dataclasses", "decimal", "fractions", "functools",
    "itertools", "json", "math", "operator", "pytest", "re", "statistics",
    "string", "typing",
}
FORBIDDEN_NAMES = {
    "__builtins__", "__import__", "compile", "eval", "exec", "getattr",
    "globals", "input", "locals", "open", "setattr", "vars",
}


def generate(spec):
    response = get_client().chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Return only complete Python source code. "
                    "Include the requested function and pytest tests. "
                    "Do not use markdown fences. "
                    "Do not install packages or access the network."
                ),
            },
            {"role": "user", "content": spec},
        ],
    )
    code = response.choices[0].message.content or ""
    code = re.sub(r"^\s*```(?:python)?\s*", "", code)
    code = re.sub(r"\s*```\s*$", "", code)
    return code.strip() + "\n"


def validate_generated_code(code):
    if not isinstance(code, str):
        raise ValueError("Generated source must be text.")
    if len(code.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError(f"Generated source exceeds {MAX_SOURCE_BYTES} bytes.")
    try:
        tree = ast.parse(code)
    except (SyntaxError, RecursionError, MemoryError) as error:
        raise ValueError(f"Generated source is not safely parseable: {error}") from error

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise ValueError(f"Generated source exceeds {MAX_AST_NODES} AST nodes.")

    stack = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"Generated source exceeds AST nesting depth {MAX_AST_DEPTH}.")
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))

    for node in nodes:
        if isinstance(node, (ast.While, ast.AsyncFor)):
            raise ValueError("Unbounded while/async-for loops are not allowed.")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [alias.name.split(".", 1)[0] for alias in node.names]
            if isinstance(node, ast.ImportFrom):
                modules.append((node.module or "").split(".", 1)[0])
            relative_import = isinstance(node, ast.ImportFrom) and node.level > 0
            if relative_import or any(module not in ALLOWED_IMPORTS for module in modules):
                raise ValueError("Generated source imports a module outside the allowlist.")
        if isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                raise ValueError(f"Generated source uses a forbidden name: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Generated source uses a private or dunder attribute.")
    return tree


def _utc_timestamp():
    return datetime.now(timezone.utc).isoformat()


def _append_trace(record, trace_path=None):
    path = Path(trace_path) if trace_path else Path("traces/codegen_trace.jsonl")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a", encoding="utf-8") as trace_file:
        trace_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _trace_code(code):
    raw = code.encode("utf-8", errors="replace")
    if len(raw) > MAX_SOURCE_BYTES:
        return {
            "code_preview": raw[:1000].decode("utf-8", errors="replace"),
            "code_sha256": hashlib.sha256(raw).hexdigest(),
            "code_bytes": len(raw),
        }
    return {"code": code, "code_sha256": hashlib.sha256(raw).hexdigest()}


def build_sandbox_command(source_file, timeout_seconds=10, container_name=None):
    mount = (
        f"type=bind,source={Path(source_file).resolve()},"
        "target=/work/test_generated.py,readonly"
    )
    return [
        "docker", "run", "--rm", "--init",
        "--name", container_name or "genai-sandbox-review",
        "--network", "none",
        "--read-only",
        "--memory", "256m",
        "--memory-swap", "256m",
        "--cpus", "0.5",
        "--pids-limit", "32",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "--user", "10001:10001",
        "--ulimit", "cpu=10:10",
        "--ulimit", "fsize=1048576:1048576",
        "--ulimit", "nofile=64:64",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=16m,noexec",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
        "--mount", mount,
        "-w", "/work",
        SANDBOX_IMAGE,
        "timeout", "--signal=KILL", f"{timeout_seconds}s",
        "python", "-m", "pytest", "-q",
        "-p", "no:cacheprovider", "/work/test_generated.py",
    ]


def _capture_bounded(process, limit):
    captured = bytearray()
    exceeded = threading.Event()

    def reader():
        while True:
            chunk = process.stdout.read(4096)
            if not chunk:
                return
            remaining = limit - len(captured)
            if len(chunk) > remaining:
                captured.extend(chunk[:max(remaining, 0)])
                exceeded.set()
                try:
                    process.kill()
                except OSError:
                    pass
                return
            captured.extend(chunk)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    return captured, exceeded, thread


def _cleanup_container(container_name):
    try:
        result = subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"Unable to confirm sandbox cleanup: {error}") from error
    if result.returncode == 0:
        return
    message = (result.stdout + result.stderr).lower()
    if "no such container" in message or "no such object" in message:
        return
    raise RuntimeError(
        "Unable to confirm sandbox cleanup: "
        + (result.stdout + result.stderr).strip()
    )


def run_sandbox(code, timeout=EXECUTION_TIMEOUT_SECONDS, trace_path=None):
    started = _utc_timestamp()
    try:
        validate_generated_code(code)
    except ValueError as error:
        _append_trace({
            "timestamp": started,
            "status": "rejected_before_execution",
            "error": str(error),
            **_trace_code(code if isinstance(code, str) else repr(code)),
        }, trace_path)
        return False, f"Generated code rejected: {error}"

    with tempfile.TemporaryDirectory(prefix="genai-sandbox-") as directory:
        source_file = Path(directory) / "test_generated.py"
        source_file.write_text(textwrap.dedent(code), encoding="utf-8")
        container_name = "genai-sandbox-" + uuid.uuid4().hex
        command = build_sandbox_command(
            source_file,
            timeout_seconds=max(1, int(timeout) - 2),
            container_name=container_name,
        )
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        except OSError as error:
            output = f"Unable to start Docker sandbox: {error}"
            _append_trace({
                "timestamp": started,
                "status": "launch_failed",
                "error": output,
                **_trace_code(code),
            }, trace_path)
            return False, output

        captured, exceeded, reader_thread = _capture_bounded(process, MAX_OUTPUT_BYTES)
        timed_out = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            process.wait()
        reader_thread.join(timeout=3)
        if exceeded.is_set() or timed_out or process.returncode == 137:
            try:
                _cleanup_container(container_name)
            except RuntimeError as error:
                _append_trace({
                    "timestamp": started,
                    "status": "cleanup_failed",
                    "error": str(error),
                    **_trace_code(code),
                }, trace_path)
                return False, f"{error}\n{captured.decode('utf-8', errors='replace')}"
        if process.returncode == 124:
            timed_out = True
        if process.stdout:
            process.stdout.close()

        output = captured.decode("utf-8", errors="replace")
        if exceeded.is_set():
            status = "output_limit_exceeded"
            output += "\n[output truncated at configured limit]"
        elif timed_out:
            status = "timed_out"
            output += "\n[execution timed out and container was terminated]"
        else:
            status = "passed" if process.returncode == 0 else "failed"

        _append_trace({
            "timestamp": started,
            "status": status,
            "exit_code": process.returncode,
            "timeout_seconds": timeout,
            "output_limit_bytes": MAX_OUTPUT_BYTES,
            "output": output,
            **_trace_code(code),
        }, trace_path)
        return status == "passed", output


def main():
    specs = [
        "Implement slugify(text): lowercase, replace whitespace "
        "with hyphens, remove punctuation, and avoid leading or "
        "trailing hyphens. Include pytest tests.",
        "Implement clamp(value, low, high), returning value "
        "restricted to the inclusive range low to high. "
        "Include pytest tests.",
        "Implement is_even(n), returning True for even integers "
        "and False for odd integers. Reject non-integer inputs "
        "with TypeError. Include pytest tests.",
    ]

    results = []
    Path("outputs").mkdir(exist_ok=True)
    Path("traces").mkdir(exist_ok=True)

    try:
        check = subprocess.run(
            ["docker", "image", "inspect", SANDBOX_IMAGE, "--format", "{{.Id}}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        _append_trace({
            "timestamp": _utc_timestamp(),
            "status": "preflight_failed",
            "error": f"{type(error).__name__}: {error}",
        })
        raise RuntimeError(f"Docker sandbox preflight failed: {error}") from error

    if check.returncode != 0:
        error = (
            "Sandbox image is missing. Build it first using: "
            "docker build -f Dockerfile.sandbox -t topic5-codegen-sandbox ."
        )
        _append_trace({
            "timestamp": _utc_timestamp(),
            "status": "preflight_failed",
            "error": error,
            "docker_output": (check.stdout + check.stderr)[:MAX_OUTPUT_BYTES],
        })
        raise RuntimeError(error)

    print("Using sandbox image:", check.stdout.strip())
    for index, spec in enumerate(specs, 1):
        print(f"\nGenerating sample {index}/{len(specs)}...")
        code = ""
        try:
            code = generate(spec)
            passed, output = run_sandbox(code)
        except Exception as error:
            passed = False
            output = f"Generation or sandbox error: {type(error).__name__}: {error}"
            _append_trace({
                "timestamp": _utc_timestamp(),
                "status": "generation_or_runner_failed",
                "sample": index,
                "spec": spec,
                "error": output,
                **_trace_code(code),
            })

        results.append({
            "sample": index,
            "spec": spec,
            "code": code,
            "passed": passed,
            "output": output,
        })
        print(f"Sample {index}: {'PASS' if passed else 'FAIL'}")
        print(output if output else "(No test output)")

    output_json = json.dumps(results, indent=2, ensure_ascii=False)
    Path("outputs/codegen_samples.json").write_text(output_json, encoding="utf-8")
    Path("traces/codegen_trace.json").write_text(output_json, encoding="utf-8")
    passed_count = sum(item["passed"] for item in results)
    print("\n========== CODE GENERATION SUMMARY ==========")
    print(f"Total samples: {len(results)}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {len(results) - passed_count}")
    print("Detailed results: outputs/codegen_samples.json")
    print("Execution trace: traces/codegen_trace.jsonl")


if __name__ == "__main__":
    main()
