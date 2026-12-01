#!/usr/bin/env python3
"""Score a batch in a separate, resource-limited CPU process."""
import ast
import contextlib
import io
import json
from pathlib import Path
import resource
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))
from puma_scoring import _extract_code, _numbers_equal, _to_number, _safe_exec_no_timer, _time_limit


def score_one(row, timeout):
    code = row["completion"]
    syntax_valid = False
    numeric = None
    correct = False
    error = None
    try:
        with _time_limit(timeout), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            code = _extract_code(code)
            try:
                ast.parse(code)
                syntax_valid = True
            except (SyntaxError, ValueError):
                pass
            namespace = _safe_exec_no_timer(code)
            function = namespace.get("simple_math_problem")
            if not callable(function):
                status = "missing_function"
            else:
                numeric = _to_number(function())
                correct = bool(_numbers_equal(numeric, _to_number(row["answer"])))
                status = "correct" if correct else ("wrong_number" if numeric is not None else "non_numeric")
    except BaseException as exc:
        status = type(exc).__name__
        error = str(exc)[:200]
    # Compare the actual integer above, then bound its diagnostic representation.
    # Repeated squaring in generated programs can produce thousands of digits:
    # Python 3.11 rejects their conversion to JSON and used to abort the batch.
    # A non-null summary preserves the numeric-program metric without changing
    # correctness or disabling Python's conversion limit.
    if isinstance(numeric, int) and numeric.bit_length() > 2000:
        numeric = {"type": "large_integer", "sign": 1 if numeric > 0 else -1,
                   "bit_length": numeric.bit_length()}
    return {"row_id": row["row_id"], "correct": correct, "status": status,
            "predicted_number": numeric, "code": code,
            "syntax_valid_after_extraction": syntax_valid, "error": error}


def main():
    request = json.load(sys.stdin)
    # No CUDA imports, no access to the GPU process's memory. Restricted execution
    # is the existing PUMA policy; this is not advertised as a security sandbox.
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024 ** 3, 2 * 1024 ** 3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    cpu_seconds = int(len(request["rows"]) * request["timeout"]) + 10
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    results = [score_one(row, request["timeout"]) for row in request["rows"]]
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
