"""Deterministic hostile-child tests for nullcore.orch.judge."""

from __future__ import annotations

import time
import unittest

from nullcore.orch.judge import (
    EXIT_CRASH,
    EXIT_FAIL,
    EXIT_OOM,
    EXIT_PASS,
    EXIT_TIMEOUT,
    JudgeError,
    check_liveness,
    run_call,
    run_planted_bugs,
)


class TestJudge(unittest.TestCase):
    """Isolation, anti-spoof IPC, limits, determinism, liveness, and G2."""

    def test_happy_pass_returns_repr(self) -> None:
        res = run_call("def add(a, b): return a + b", "add", (2, 3))
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.exit_code, EXIT_PASS)
        self.assertEqual(res.value_repr, "5")
        self.assertIsNone(res.error)

    def test_kwargs_and_nested_literals(self) -> None:
        src = "def pack(a, *, b): return {'a': a, 'b': b, 'ok': True}"
        res = run_call(src, "pack", ([1, 2],), {"b": b"xy"})
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.value_repr, "{'a': [1, 2], 'b': b'xy', 'ok': True}")

    def test_syntax_error_and_missing_fn_fail_cleanly(self) -> None:
        bad = run_call("def broken(:", "broken")
        self.assertEqual(bad.status, "FAIL")
        self.assertEqual(bad.exit_code, EXIT_FAIL)
        missing = run_call("x = 1", "nope")
        self.assertEqual(missing.status, "CRASH")
        self.assertEqual(missing.exit_code, EXIT_CRASH)

    def test_candidate_exception_returns_fail(self) -> None:
        res = run_call("def boom(): raise ValueError('bad')", "boom")
        self.assertEqual(res.status, "FAIL")
        self.assertIn("ValueError", res.error or "")

    def test_early_sys_exit_zero_cannot_spoof_pass(self) -> None:
        res = run_call("import sys\ndef f(): sys.exit(0)", "f")
        self.assertNotEqual(res.status, "PASS")
        self.assertEqual(res.status, "FAIL")

    def test_os_exit_zero_cannot_spoof_pass(self) -> None:
        res = run_call("import os\ndef f(): os._exit(0)", "f")
        self.assertEqual(res.status, "CRASH")
        self.assertEqual(res.exit_code, EXIT_CRASH)
        self.assertEqual(res.error, "missing_result_frame")

    def test_stdout_spoof_cannot_fake_pass(self) -> None:
        src = 'def f():\n    print(\'{"value_repr": "999"}\')\n    raise RuntimeError("x")\n'
        res = run_call(src, "f")
        self.assertEqual(res.status, "FAIL")
        self.assertIsNone(res.value_repr)

    def test_infinite_loop_times_out_with_124(self) -> None:
        res = run_call("def spin():\n    while True: pass\n", "spin", timeout_s=0.5, cpu_limit_s=5)
        self.assertEqual(res.status, "TIMEOUT")
        self.assertEqual(res.exit_code, EXIT_TIMEOUT)
        self.assertTrue(res.timed_out)

    def test_child_process_sleep_killed_by_killpg(self) -> None:
        start = time.monotonic()
        res = run_call("import os\ndef f(): os.system('sleep 30')", "f", timeout_s=0.5, cpu_limit_s=5)
        elapsed = time.monotonic() - start
        self.assertEqual(res.status, "TIMEOUT")
        self.assertEqual(res.exit_code, EXIT_TIMEOUT)
        self.assertLess(elapsed, 5.0)

    def test_memory_bomb_returns_oom_137(self) -> None:
        res = run_call("def bomb(): return 'a' * (10**9)", "bomb", mem_limit_mb=350, timeout_s=2.0)
        self.assertEqual(res.status, "OOM")
        self.assertEqual(res.exit_code, EXIT_OOM)
        self.assertTrue(res.oom)

    def test_hashseed_deterministic_across_runs(self) -> None:
        src = "def h(): return hash('null-kitchen')"
        r1 = run_call(src, "h")
        r2 = run_call(src, "h")
        self.assertEqual(r1.status, "PASS")
        self.assertEqual(r1.value_repr, r2.value_repr)

    def test_repr_too_large_rejected(self) -> None:
        res = run_call("def big(): return 'x' * 1000", "big", max_repr_chars=100)
        self.assertEqual(res.status, "FAIL")
        self.assertIn("repr_too_large", res.error or "")

    def test_check_liveness_rejects_reject_all_and_none(self) -> None:
        reject_all = "def f(x): raise ValueError('nope')"
        returns_none = "def f(x): return None"
        valid = "def f(x): return x + 1"
        self.assertEqual(check_liveness(reject_all, "f", (1,)).status, "FAIL")
        r_none = check_liveness(returns_none, "f", (1,))
        self.assertEqual(r_none.status, "FAIL")
        self.assertEqual(r_none.error, "liveness_returned_none")
        self.assertEqual(check_liveness(valid, "f", (1,)).status, "PASS")

    def test_run_planted_bugs_g2_gate(self) -> None:
        broken = [
            "def add(a, b): return a - b",
            "def add(a, b): return a + b + 1",
            "def add(a, b): return 0",
        ]
        tautology = lambda src: True
        real_check = lambda src: run_call(src, "add", (2, 3)).value_repr == "5"
        self.assertFalse(run_planted_bugs(tautology, broken))
        self.assertTrue(run_planted_bugs(real_check, broken))

    def test_non_literal_args_rejected(self) -> None:
        with self.assertRaises(JudgeError):
            run_call("def f(x): return x", "f", (object(),))


if __name__ == "__main__":
    unittest.main()
