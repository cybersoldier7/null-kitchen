"""Exhaustive finite-logic truth-table and L5 receipt-chain proofs."""

from __future__ import annotations

import itertools
import sqlite3
import tempfile
import unittest

from nullcore.orch.bridge import TRANSPORT_STAGE, OrchBridge
from nullcore.orch.cache_matrix import (
    WRITE_MATRIX,
    CacheStatus,
    CacheTier,
    MatrixViolationError,
    can_write,
    verify_credential,
    verify_terminal_receipts,
)
from nullcore.orch.director import OrchDirector
from nullcore.orch.state_machine import (
    LEGAL_TRANSITIONS,
    OrchState,
    can_transition,
)
from nullcore.orch.task_envelope import StageVector, TaskEnvelope


class TestTruthTablesAndL5(unittest.TestCase):
    """Complete finite-logic proof coverage for Wave A (L5)."""

    def test_all_486_credential_combinations(self) -> None:
        stage_vals = ("PASSED", "FAILED", "MISSING")
        count = 0
        for state, claimed, s5, s6, s7 in itertools.product(
            OrchState, CacheStatus, stage_vals, stage_vals, stage_vals
        ):
            count += 1
            vec: dict[str, str] = {}
            if s5 != "MISSING":
                vec["S5"] = s5
            if s6 != "MISSING":
                vec["S6"] = s6
            if s7 != "MISSING":
                vec["S7"] = s7
            expected_ok = (
                state not in (OrchState.RECALLED, OrchState.UPGRADE_FAILED)
                and (
                    (
                        claimed is CacheStatus.TERMINAL_VERIFIED
                        and state is OrchState.VERIFIED
                        and s5 == "PASSED"
                        and s6 == "PASSED"
                        and s7 == "PASSED"
                    )
                    or (
                        claimed is CacheStatus.PROVISIONAL
                        and state
                        in (
                            OrchState.PROVISIONAL,
                            OrchState.GATING_ASYNC,
                            OrchState.VERIFIED,
                        )
                    )
                    or claimed is CacheStatus.DEGRADED
                )
            )
            with self.subTest(state=state, claimed=claimed, s5=s5, s6=s6, s7=s7):
                if expected_ok:
                    self.assertIs(verify_credential(state, vec, claimed), claimed)
                else:
                    with self.assertRaises(MatrixViolationError):
                        verify_credential(state, vec, claimed)
        self.assertEqual(count, 486)

    def test_all_12_write_matrix_cells(self) -> None:
        expected = {
            CacheStatus.TERMINAL_VERIFIED: {
                CacheTier.T0,
                CacheTier.T1,
                CacheTier.T2,
                CacheTier.T3,
            },
            CacheStatus.PROVISIONAL: {CacheTier.T2},
            CacheStatus.DEGRADED: {CacheTier.T0},
        }
        self.assertEqual({k: set(v) for k, v in WRITE_MATRIX.items()}, expected)
        for status, tier in itertools.product(CacheStatus, CacheTier):
            with self.subTest(status=status, tier=tier):
                self.assertIs(can_write(status, tier), tier in expected[status])

    def test_all_36_state_transitions_and_no_self_loops(self) -> None:
        expected_pairs = {
            (OrchState.DRAFTING, OrchState.PROVISIONAL),
            (OrchState.PROVISIONAL, OrchState.GATING_ASYNC),
            (OrchState.GATING_ASYNC, OrchState.VERIFIED),
            (OrchState.GATING_ASYNC, OrchState.RECALLED),
            (OrchState.GATING_ASYNC, OrchState.UPGRADE_FAILED),
            (OrchState.UPGRADE_FAILED, OrchState.RECALLED),
        }
        for src, dst in itertools.product(OrchState, OrchState):
            with self.subTest(src=src, dst=dst):
                self.assertIs(can_transition(src, dst), (src, dst) in expected_pairs)
                if src is dst:
                    self.assertFalse(can_transition(src, dst))
        actual_pairs = {
            (src, dst)
            for src, dsts in LEGAL_TRANSITIONS.items()
            for dst in dsts
        }
        self.assertEqual(actual_pairs, expected_pairs)

    def test_transport_only_never_satisfies_terminal_verified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            conn = sqlite3.connect(f"{tmp}/l5.sqlite3")
            try:
                director = OrchDirector(conn, lambda: 0)
                bridge = OrchBridge(director, {"seat-a": lambda req: b"FAIL"})
                env = TaskEnvelope(
                    task_id="t-l5",
                    stage="S1",
                    seat="seat-a",
                    attempt=0,
                    config_hash="cfg-l5",
                    request_bytes=b"req",
                    lifecycle_state=OrchState.PROVISIONAL,
                    stage_vector={},
                    tier=CacheTier.T2,
                    status=CacheStatus.PROVISIONAL,
                    degraded_flag=False,
                )
                vec = StageVector()
                bridge.submit(env, vec)
                snap = dict(vec.snapshot())
                self.assertEqual(snap, {TRANSPORT_STAGE: "PASSED"})
                self.assertNotIn("S6", snap)
                with self.assertRaises(MatrixViolationError):
                    verify_credential(
                        OrchState.VERIFIED, snap, CacheStatus.TERMINAL_VERIFIED
                    )
                with self.assertRaises(MatrixViolationError):
                    verify_credential(
                        OrchState.VERIFIED,
                        {"S5": "PASSED", TRANSPORT_STAGE: "PASSED", "S7": "PASSED"},
                        CacheStatus.TERMINAL_VERIFIED,
                    )
            finally:
                conn.close()

    def test_receipt_chain_required_and_forgery_rejected(self) -> None:
        full_vec = {"S5": "PASSED", "S6": "PASSED", "S7": "PASSED"}
        known = {"judge-123", "boundary-456"}
        self.assertIs(
            verify_terminal_receipts(
                OrchState.VERIFIED,
                full_vec,
                CacheStatus.TERMINAL_VERIFIED,
                judge_receipt="judge-123",
                boundary_receipt="boundary-456",
                known_receipts=known,
            ),
            CacheStatus.TERMINAL_VERIFIED,
        )
        bad_cases = [
            (None, "boundary-456"),
            ("judge-123", None),
            ("   ", "boundary-456"),
            ("forged-999", "boundary-456"),
            ("judge-123", "forged-999"),
        ]
        for jr, br in bad_cases:
            with self.subTest(judge_receipt=jr, boundary_receipt=br):
                with self.assertRaises(MatrixViolationError):
                    verify_terminal_receipts(
                        OrchState.VERIFIED,
                        full_vec,
                        CacheStatus.TERMINAL_VERIFIED,
                        judge_receipt=jr,
                        boundary_receipt=br,
                        known_receipts=known,
                    )

    def test_verify_credential_rejects_non_enum_claimed_status(self) -> None:
        with self.assertRaises(MatrixViolationError):
            verify_credential(OrchState.VERIFIED, {}, "TERMINAL_VERIFIED")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
