"""Isolated zero-dependency subprocess judge for untrusted Python code.

Every candidate invocation runs in a fresh child process (``python -s -``,
never ``-I`` so ``PYTHONHASHSEED=0`` stays enforced) with sanitized env,
kernel CPU/AS limits, and its own session so timeouts kill child trees.
Exit codes: 0 PASS | 1 FAIL | 3 CRASH | 124 TIMEOUT | 137 OOM.
``PASS`` means clean bounded execution only -- never spec verification.
"""

from __future__ import annotations

import ast
import json
import os
import secrets
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

try:
    import resource

    _HAS_RESOURCE = True
except ImportError:  # pragma: no cover - non-POSIX dev hosts
    resource = None  # type: ignore[assignment]
    _HAS_RESOURCE = False

__all__ = [
    "EXIT_PASS",
    "EXIT_FAIL",
    "EXIT_CRASH",
    "EXIT_TIMEOUT",
    "EXIT_OOM",
    "JudgeError",
    "JudgeResult",
    "run_call",
    "check_liveness",
    "run_planted_bugs",
]

EXIT_PASS: Final[int] = 0
EXIT_FAIL: Final[int] = 1
EXIT_CRASH: Final[int] = 3
EXIT_TIMEOUT: Final[int] = 124
EXIT_OOM: Final[int] = 137

_CHILD_ENV: Final[dict[str, str]] = {
    "PYTHONHASHSEED": "0",
    "TZ": "UTC",
    "LC_ALL": "C.UTF-8",
    "PATH": "/usr/bin:/bin",
    "HOME": "/tmp",
    "TMPDIR": "/tmp",
    "PYTHONDONTWRITEBYTECODE": "1",
}

_CHILD_TEMPLATE: Final[str] = """\
import ast, io, json, os, sys
_orig_stdout = sys.stdout
_sink = io.StringIO()
_fn_name = {fn_name!r}
_args = ast.literal_eval({args_repr!r})
_kwargs = ast.literal_eval({kwargs_repr!r})
_src = {src!r}
_max_repr = {max_repr!r}
_marker = {marker!r}
def _emit(code, payload):
    _orig_stdout.write("\\n" + _marker + json.dumps(payload) + "\\n")
    _orig_stdout.flush()
    os._exit(code)
sys.stdout = _sink
try:
    _ns = {{}}
    exec(compile(_src, "<candidate>", "exec"), _ns)
    _fn = _ns.get(_fn_name)
    if not callable(_fn):
        _emit({exit_crash}, {{"error": f"missing callable {{_fn_name!r}}"}})
    _res = _fn(*_args, **_kwargs)
    _rep = repr(_res)
    if len(_rep) > _max_repr:
        _emit({exit_fail}, {{"error": f"repr_too_large:{{len(_rep)}}"}})
    _emit({exit_pass}, {{"value_repr": _rep}})
except MemoryError:
    _emit({exit_oom}, {{"error": "MemoryError"}})
except BaseException as _exc:
    _emit({exit_fail}, {{"error": f"{{type(_exc).__name__}}: {{_exc}}"[:300]}})
"""


class JudgeError(Exception):
    """Raised when judge inputs themselves are invalid."""


@dataclass(frozen=True)
class JudgeResult:
    """Immutable outcome of one isolated candidate invocation."""

    status: str
    exit_code: int
    value_repr: str | None
    error: str | None
    timed_out: bool = False
    oom: bool = False


def _encode_literal(obj: object, name: str) -> str:
    rep = repr(obj)
    try:
        decoded = ast.literal_eval(rep)
    except (ValueError, SyntaxError) as exc:
        raise JudgeError(f"{name} is not a safe literal: {exc}") from exc
    if decoded != obj or type(decoded) is not type(obj):
        raise JudgeError(f"{name} did not round-trip as a literal")
    return rep


def _make_preexec(cpu_limit_s: int, mem_limit_bytes: int) -> Callable[[], None] | None:
    if not _HAS_RESOURCE:
        return None

    def _apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s))
        resource.setrlimit(resource.RLIMIT_AS, (mem_limit_bytes, mem_limit_bytes))

    return _apply


def _parse_frame(stdout: str, marker: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith(marker):
            try:
                data = json.loads(line[len(marker):])
            except json.JSONDecodeError:
                return None
            return data if isinstance(data, dict) else None
    return None


def run_call(
    candidate_src: str,
    fn_name: str,
    args: Sequence[object] = (),
    kwargs: Mapping[str, object] | None = None,
    *,
    timeout_s: float = 2.0,
    cpu_limit_s: int = 2,
    mem_limit_mb: int = 350,
    max_repr_chars: int = 4096,
) -> JudgeResult:
    """Execute ``fn_name(*args, **kwargs)`` in a fresh isolated child."""
    if not isinstance(candidate_src, str):
        raise JudgeError("candidate_src must be a str")
    if not isinstance(fn_name, str) or not fn_name:
        raise JudgeError("fn_name must be a non-empty str")
    args_repr = _encode_literal(tuple(args), "args")
    kwargs_repr = _encode_literal(dict(kwargs or {}), "kwargs")
    marker = f"__NULL_JUDGE_{secrets.token_hex(12)}__:"
    program = _CHILD_TEMPLATE.format(
        fn_name=fn_name,
        args_repr=args_repr,
        kwargs_repr=kwargs_repr,
        src=candidate_src,
        max_repr=max_repr_chars,
        marker=marker,
        exit_pass=EXIT_PASS,
        exit_fail=EXIT_FAIL,
        exit_crash=EXIT_CRASH,
        exit_oom=EXIT_OOM,
    )
    proc = subprocess.Popen(
        [sys.executable, "-s", "-"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(_CHILD_ENV),
        start_new_session=True,
        preexec_fn=_make_preexec(cpu_limit_s, mem_limit_mb * 1024 * 1024),
    )
    try:
        stdout, _ = proc.communicate(input=program, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return JudgeResult("TIMEOUT", EXIT_TIMEOUT, None, "timeout", timed_out=True)

    rc = proc.returncode
    frame = _parse_frame(stdout, marker)
    if rc == EXIT_PASS and frame is not None and isinstance(frame.get("value_repr"), str):
        return JudgeResult("PASS", EXIT_PASS, frame["value_repr"], None)
    if rc == EXIT_OOM or (hasattr(signal, "SIGKILL") and rc == -signal.SIGKILL):
        err = str(frame.get("error")) if frame else "OOM"
        return JudgeResult("OOM", EXIT_OOM, None, err, oom=True)
    if hasattr(signal, "SIGXCPU") and rc == -signal.SIGXCPU:
        return JudgeResult("TIMEOUT", EXIT_TIMEOUT, None, "cpu_limit", timed_out=True)
    if rc == EXIT_FAIL and frame is not None:
        return JudgeResult("FAIL", EXIT_FAIL, None, str(frame.get("error", "fail")))
    err = str(frame.get("error")) if frame else "missing_result_frame"
    return JudgeResult("CRASH", EXIT_CRASH, None, err)


def check_liveness(
    candidate_src: str,
    fn_name: str,
    witness_args: Sequence[object],
    witness_kwargs: Mapping[str, object] | None = None,
    *,
    timeout_s: float = 2.0,
) -> JudgeResult:
    """Anti-cheat probe: a valid witness must execute and not return None."""
    result = run_call(
        candidate_src, fn_name, witness_args, witness_kwargs, timeout_s=timeout_s
    )
    if result.status == "PASS" and result.value_repr == "None":
        return JudgeResult("FAIL", EXIT_FAIL, "None", "liveness_returned_none")
    return result


def run_planted_bugs(
    test_check: Callable[[str], bool],
    broken_candidates: Sequence[str],
) -> bool:
    """G2 gate: True iff ``test_check`` rejects every planted-bug candidate."""
    if not callable(test_check):
        raise JudgeError("test_check must be callable")
    if not broken_candidates:
        raise JudgeError("broken_candidates must be non-empty")
    return all(not test_check(src) for src in broken_candidates)
