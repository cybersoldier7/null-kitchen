"""Framework-free bridge from task envelopes to the ORCH director.

Records transport completion under ``TRANSPORT_STAGE`` (``"TRANSPORT"``),
never ``"S6"``, so transport success can never satisfy verification gates.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final

from nullcore.orch.director import OrchDirector
from nullcore.orch.task_envelope import StageVector, TaskEnvelope

__all__ = ["BridgeError", "TRANSPORT_STAGE", "OrchBridge"]

TRANSPORT_STAGE: Final[str] = "TRANSPORT"


class BridgeError(Exception):
    """Raised when bridge inputs or the executor registry are invalid."""


class OrchBridge:
    """Route validated task envelopes to the director's fixed lifecycle."""

    def __init__(
        self,
        director: OrchDirector,
        executors: Mapping[str, Callable[[bytes], bytes]],
    ) -> None:
        if not isinstance(director, OrchDirector):
            raise BridgeError(
                "director must be an OrchDirector, "
                f"got {type(director).__name__}"
            )
        if not isinstance(executors, Mapping):
            raise BridgeError(
                f"executors must be a Mapping, got {type(executors).__name__}"
            )
        registry: dict[str, Callable[[bytes], bytes]] = {}
        for seat, executor in executors.items():
            if not isinstance(seat, str) or not seat:
                raise BridgeError(
                    "executor keys must be non-empty str seat names, "
                    f"got {seat!r}"
                )
            if not callable(executor):
                raise BridgeError(
                    f"executor for seat {seat!r} must be callable, "
                    f"got {type(executor).__name__}"
                )
            registry[seat] = executor
        self._director = director
        self._executors: Mapping[str, Callable[[bytes], bytes]] = (
            MappingProxyType(registry)
        )

    def seats(self) -> tuple[str, ...]:
        """Return the registered seat names as a sorted tuple."""
        return tuple(sorted(self._executors))

    def submit(
        self, envelope: TaskEnvelope, vector: StageVector
    ) -> tuple[bytes, bool]:
        """Run one envelope through the director and record TRANSPORT."""
        if not isinstance(envelope, TaskEnvelope):
            raise BridgeError(
                "envelope must be a TaskEnvelope, "
                f"got {type(envelope).__name__}"
            )
        if not isinstance(vector, StageVector):
            raise BridgeError(
                f"vector must be a StageVector, got {type(vector).__name__}"
            )
        executor = self._executors.get(envelope.seat)
        if executor is None:
            raise BridgeError(
                f"no executor registered for seat {envelope.seat!r}"
            )
        try:
            response, from_replay = self._director.run_attempt(
                envelope.task_id,
                envelope.stage,
                envelope.seat,
                envelope.attempt,
                envelope.lifecycle_state,
                envelope.stage_vector,
                envelope.tier,
                envelope.status,
                envelope.degraded_flag,
                envelope.config_hash,
                envelope.request_bytes,
                executor,
            )
        except Exception as exc:
            vector.record(TRANSPORT_STAGE, False, type(exc).__name__)
            raise
        vector.record(
            TRANSPORT_STAGE, True, "replay" if from_replay else "executed"
        )
        return response, from_replay
