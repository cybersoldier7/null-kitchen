from __future__ import annotations

import hashlib
from typing import Final

__all__ = [
    "IdempotencyKeyError",
    "make_idempotency_key",
    "make_bound_idempotency_key",
]


class IdempotencyKeyError(Exception):
    pass


_FIELD_SEPARATOR: Final[str] = "\x1f"


def _require_non_empty_str(value: object, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise IdempotencyKeyError(f"{name} must be a non-empty str")
    if _FIELD_SEPARATOR in value:
        raise IdempotencyKeyError(
            f"{name} must not contain canonical separator \\x1f"
        )


def _require_non_negative_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise IdempotencyKeyError(f"{name} must be an int >= 0")


def make_idempotency_key(
    task_id: str, stage: str, seat: str, attempt: int
) -> str:
    _require_non_empty_str(task_id, "task_id")
    _require_non_empty_str(stage, "stage")
    _require_non_empty_str(seat, "seat")
    _require_non_negative_int(attempt, "attempt")
    payload = (
        task_id
        + _FIELD_SEPARATOR
        + stage
        + _FIELD_SEPARATOR
        + seat
        + _FIELD_SEPARATOR
        + str(attempt)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_bound_idempotency_key(
    task_id: str,
    stage: str,
    seat: str,
    attempt: int,
    config_hash: str,
    request_bytes: bytes,
) -> str:
    """Bind config_hash and sha256(request_bytes) into replay identity."""
    base_key = make_idempotency_key(task_id, stage, seat, attempt)
    _require_non_empty_str(config_hash, "config_hash")
    if not isinstance(request_bytes, bytes):
        raise IdempotencyKeyError("request_bytes must be bytes")
    request_digest = hashlib.sha256(request_bytes).hexdigest()
    payload = (
        base_key
        + _FIELD_SEPARATOR
        + config_hash
        + _FIELD_SEPARATOR
        + request_digest
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
