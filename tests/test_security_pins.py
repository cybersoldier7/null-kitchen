"""Regression pins for Bug A1, Bug A2, separator collisions, and migration."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest

from nullcore.orch.cache_key import CacheKeyError, make_cache_key
from nullcore.orch.cache_matrix import CacheStatus, CacheTier
from nullcore.orch.capture import (
    CallCapture,
    CaptureConflictError,
    NullReplayReader,
)
from nullcore.orch.config_bundle import ConfigBundle, ConfigBundleError
from nullcore.orch.director import OrchDirector
from nullcore.orch.idempotency import (
    IdempotencyKeyError,
    make_bound_idempotency_key,
    make_idempotency_key,
)
from nullcore.orch.lease import LeaseManager
from nullcore.orch.state_machine import OrchState


class FakeClock:
    """Deterministic injectable monotonic millisecond clock."""

    def __init__(self, now_ms: int = 0) -> None:
        self._now_ms = now_ms

    def __call__(self) -> int:
        return self._now_ms


class CountingExecutor:
    """Callable that counts invocations and returns fixed bytes."""

    def __init__(self, response: bytes) -> None:
        self._response = response
        self.calls = 0

    def __call__(self, request: bytes) -> bytes:
        self.calls += 1
        return self._response


class TestSecurityPins(unittest.TestCase):
    """Permanent regression pins for Bugs A1, A2, and key separators."""

    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self._db_path = f"{self._temp_dir.name}/security_pins.sqlite3"
        self._clock = FakeClock()
        self._conn = sqlite3.connect(self._db_path)

    def tearDown(self) -> None:
        self._conn.close()
        self._temp_dir.cleanup()

    def test_config_bundle_rejects_separators(self) -> None:
        cases = [
            ("model_id", "m\x1fx", "prompt", ("t",)),
            ("model_id", "m\x1ex", "prompt", ("t",)),
            ("prompt_template", "m", "p\x1fx", ("t",)),
            ("prompt_template", "m", "p\x1ex", ("t",)),
            ("toolset", "m", "p", ("a\x1fb",)),
            ("toolset", "m", "p", ("a\x1eb",)),
        ]
        for field_name, model_id, prompt, toolset in cases:
            with self.subTest(field=field_name, model_id=model_id, prompt=prompt):
                with self.assertRaises(ConfigBundleError):
                    ConfigBundle(
                        model_id=model_id,
                        prompt_template=prompt,
                        toolset=toolset,
                        params={},
                    )

    def test_idempotency_key_rejects_separator(self) -> None:
        for args in [
            ("t\x1fa", "S1", "seat", 0),
            ("t", "S1\x1fb", "seat", 0),
            ("t", "S1", "seat\x1fc", 0),
        ]:
            with self.subTest(args=args):
                with self.assertRaises(IdempotencyKeyError):
                    make_idempotency_key(*args)

    def test_bound_idempotency_key_binds_config_and_request(self) -> None:
        base = make_bound_idempotency_key("t", "S1", "seat", 0, "cfg-1", b"req-1")
        same = make_bound_idempotency_key("t", "S1", "seat", 0, "cfg-1", b"req-1")
        diff_cfg = make_bound_idempotency_key(
            "t", "S1", "seat", 0, "cfg-2", b"req-1"
        )
        diff_req = make_bound_idempotency_key(
            "t", "S1", "seat", 0, "cfg-1", b"req-2"
        )
        self.assertEqual(base, same)
        self.assertNotEqual(base, diff_cfg)
        self.assertNotEqual(base, diff_req)
        with self.assertRaises(IdempotencyKeyError):
            make_bound_idempotency_key("t", "S1", "seat", 0, "cfg\x1f1", b"req-1")
        with self.assertRaises(IdempotencyKeyError):
            make_bound_idempotency_key(
                "t", "S1", "seat", 0, "cfg-1", "not-bytes"  # type: ignore[arg-type]
            )

    def test_cache_key_rejects_separator(self) -> None:
        for args in [
            ("cfg\x1f1", "t", "S1", "seat", 0),
            ("cfg-1", "t\x1fa", "S1", "seat", 0),
            ("cfg-1", "t", "S1\x1fb", "seat", 0),
            ("cfg-1", "t", "S1", "seat\x1fc", 0),
        ]:
            with self.subTest(args=args):
                with self.assertRaises(CacheKeyError):
                    make_cache_key(*args)

    def _seed_director_attempt(
        self, director: OrchDirector, executor: CountingExecutor
    ) -> None:
        resp, replayed = director.run_attempt(
            "task-pin",
            "S1",
            "seat-alpha",
            0,
            OrchState.PROVISIONAL,
            {},
            CacheTier.T2,
            CacheStatus.PROVISIONAL,
            False,
            "cfg-1",
            b"req-1",
            executor,
        )
        self.assertEqual((resp, replayed), (b"ok-1", False))
        self.assertEqual(executor.calls, 1)
        resp2, replayed2 = director.run_attempt(
            "task-pin",
            "S1",
            "seat-alpha",
            0,
            OrchState.PROVISIONAL,
            {},
            CacheTier.T2,
            CacheStatus.PROVISIONAL,
            False,
            "cfg-1",
            b"req-1",
            executor,
        )
        self.assertEqual((resp2, replayed2), (b"ok-1", True))
        self.assertEqual(executor.calls, 1)

    def test_director_replay_rejects_mismatched_request_bytes_and_releases_lease(
        self,
    ) -> None:
        director = OrchDirector(self._conn, self._clock)
        executor = CountingExecutor(b"ok-1")
        self._seed_director_attempt(director, executor)
        with self.assertRaises(CaptureConflictError):
            director.run_attempt(
                "task-pin",
                "S1",
                "seat-alpha",
                0,
                OrchState.PROVISIONAL,
                {},
                CacheTier.T2,
                CacheStatus.PROVISIONAL,
                False,
                "cfg-1",
                b"req-DIFFERENT",
                executor,
            )
        self.assertEqual(executor.calls, 1)
        token = make_idempotency_key("task-pin", "S1", "seat-alpha", 0)
        self.assertTrue(
            LeaseManager(self._conn, self._clock).acquire(
                token, "seat-other", 1_000
            )
        )

    def test_director_replay_rejects_mismatched_config_hash_and_releases_lease(
        self,
    ) -> None:
        director = OrchDirector(self._conn, self._clock)
        executor = CountingExecutor(b"ok-1")
        self._seed_director_attempt(director, executor)
        with self.assertRaises(CaptureConflictError):
            director.run_attempt(
                "task-pin",
                "S1",
                "seat-alpha",
                0,
                OrchState.PROVISIONAL,
                {},
                CacheTier.T2,
                CacheStatus.PROVISIONAL,
                False,
                "cfg-DIFFERENT",
                b"req-1",
                executor,
            )
        self.assertEqual(executor.calls, 1)
        token = make_idempotency_key("task-pin", "S1", "seat-alpha", 0)
        self.assertTrue(
            LeaseManager(self._conn, self._clock).acquire(
                token, "seat-other", 1_000
            )
        )

    def test_capture_migrates_legacy_table_without_config_hash(self) -> None:
        self._conn.execute(
            "CREATE TABLE calls ("
            "idempotency_key TEXT PRIMARY KEY, "
            "task_id TEXT NOT NULL, stage TEXT NOT NULL, seat TEXT NOT NULL, "
            "attempt INTEGER NOT NULL, request_bytes BLOB NOT NULL, "
            "response_bytes BLOB NOT NULL, created_at_ms INTEGER NOT NULL)"
        )
        idem_key = make_idempotency_key("legacy", "S1", "seat-a", 0)
        self._conn.execute(
            "INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (idem_key, "legacy", "S1", "seat-a", 0, b"old-req", b"old-resp", 0),
        )
        CallCapture(self._conn)
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(calls)").fetchall()
        }
        self.assertIn("config_hash", cols)
        reader = NullReplayReader(self._conn)
        self.assertEqual(
            reader.replay_checked(idem_key, b"old-req", "cfg-any"), b"old-resp"
        )
        with self.assertRaises(CaptureConflictError):
            reader.replay_checked(idem_key, b"tampered", "cfg-any")


if __name__ == "__main__":
    unittest.main()
