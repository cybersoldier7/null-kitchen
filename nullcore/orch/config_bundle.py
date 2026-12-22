"""Config bundle provenance for the NULL Orchestrator Core.

A :class:`ConfigBundle` is the immutable, fully validated description
of one model configuration: the ``model_id``, the ``prompt_template``,
the semantically ordered ``toolset``, and the scalar ``params``
mapping.  Its :attr:`ConfigBundle.config_hash` is the SHA-256 hex
digest of :func:`ConfigBundle.canonical_bytes` -- a deterministic
preimage that binds every field -- and that hash is what
:func:`nullcore.orch.cache_key.make_cache_key` folds into every cache
key, so cache identity is config-bound by construction: any drift in
the bundle yields a different ``config_hash`` and therefore a
different cache key for otherwise identical task fields.

The canonical preimage is documented on
:func:`ConfigBundle.canonical_bytes`: ``model_id``, the ASCII unit
separator ``0x1f``, ``prompt_template``, ``0x1f``, the ``toolset``
elements joined by the ASCII record separator ``0x1e``, ``0x1f``, and
the compact JSON encoding of ``params`` with sorted keys and
``ensure_ascii=False``.  Separator characters ``0x1f`` and ``0x1e``
are rejected in ``model_id``, ``prompt_template``, and ``toolset``
elements so distinct bundles can never collide on identical canonical
bytes.  Params insertion order therefore never affects the bytes,
while toolset order always does -- tool order is semantic.  The
module is pure: no I/O, no clock, no network, and no module-level
state beyond immutable naming constants.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final

from nullcore.orch.cache_key import make_cache_key

__all__ = ["ConfigBundleError", "ConfigBundle"]

_FIELD_SEPARATOR: Final[str] = "\x1f"
_TOOL_SEPARATOR: Final[str] = "\x1e"
_PARAM_VALUE_TYPES: Final[tuple[type, ...]] = (str, int, float, bool)


class ConfigBundleError(Exception):
    """Raised when a config bundle input or operation is invalid."""


def _require_non_empty_str(value: object, name: str) -> None:
    """Raise ConfigBundleError unless value is a non-empty str."""
    if not isinstance(value, str):
        raise ConfigBundleError(
            f"{name} must be a str, got {type(value).__name__}"
        )
    if not value:
        raise ConfigBundleError(f"{name} must be a non-empty str")


def _reject_separators(value: str, name: str) -> None:
    """Raise ConfigBundleError if value contains canonical separators."""
    if _FIELD_SEPARATOR in value or _TOOL_SEPARATOR in value:
        raise ConfigBundleError(
            f"{name} must not contain canonical separator bytes (\\x1f or \\x1e)"
        )


def _require_param_key(key: object) -> None:
    """Raise ConfigBundleError unless key is a non-empty str."""
    if not isinstance(key, str):
        raise ConfigBundleError(
            f"params keys must be a str, got {type(key).__name__}"
        )
    if not key:
        raise ConfigBundleError("params keys must be a non-empty str")


def _require_param_value(key: str, value: object) -> None:
    """Raise ConfigBundleError naming the key unless value is scalar.

    ``None``, ``list``, ``dict``, and every type outside
    ``(str, int, float, bool)`` are rejected.
    """
    if not isinstance(value, _PARAM_VALUE_TYPES):
        raise ConfigBundleError(
            f"params[{key!r}] value must be str, int, float, or bool, "
            f"got {type(value).__name__}"
        )


@dataclass(frozen=True)
class ConfigBundle:
    """Immutable, fully validated description of one model configuration."""

    model_id: str
    prompt_template: str
    toolset: tuple[str, ...]
    params: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate every field, then freeze the mutable-shaped ones."""
        _require_non_empty_str(self.model_id, "model_id")
        _reject_separators(self.model_id, "model_id")
        if not isinstance(self.prompt_template, str):
            raise ConfigBundleError(
                f"prompt_template must be a str, "
                f"got {type(self.prompt_template).__name__}"
            )
        _reject_separators(self.prompt_template, "prompt_template")
        if not isinstance(self.toolset, tuple):
            raise ConfigBundleError(
                f"toolset must be a tuple, got {type(self.toolset).__name__}"
            )
        for index, tool in enumerate(self.toolset):
            if not isinstance(tool, str) or not tool:
                raise ConfigBundleError(
                    f"toolset[{index}] must be a non-empty str, got {tool!r}"
                )
            _reject_separators(tool, f"toolset[{index}]")
        if not isinstance(self.params, Mapping):
            raise ConfigBundleError(
                f"params must be a Mapping, got {type(self.params).__name__}"
            )
        for key, value in self.params.items():
            _require_param_key(key)
            _require_param_value(key, value)
        object.__setattr__(self, "toolset", tuple(self.toolset))
        object.__setattr__(
            self, "params", MappingProxyType(dict(self.params))
        )

    def canonical_bytes(self) -> bytes:
        """Return the deterministic hash preimage of this bundle."""
        payload = (
            self.model_id
            + _FIELD_SEPARATOR
            + self.prompt_template
            + _FIELD_SEPARATOR
            + _TOOL_SEPARATOR.join(self.toolset)
            + _FIELD_SEPARATOR
            + json.dumps(
                dict(self.params),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        )
        return payload.encode("utf-8")

    @property
    def config_hash(self) -> str:
        """Return the SHA-256 hex digest of :func:`canonical_bytes`."""
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def with_param(self, name: str, value) -> ConfigBundle:
        """Return a validated copy of this bundle with ``params[name]``."""
        _require_param_key(name)
        return replace(self, params={**self.params, name: value})

    def cache_key_for(
        self, task_id: str, stage: str, seat: str, attempt: int
    ) -> str:
        """Return the config-bound cache key for one task-stage attempt."""
        return make_cache_key(
            self.config_hash, task_id, stage, seat, attempt
        )

    def describe(self) -> Mapping[str, object]:
        """Return an immutable snapshot of the whole bundle."""
        return MappingProxyType(
            {
                "model_id": self.model_id,
                "prompt_template": self.prompt_template,
                "toolset": self.toolset,
                "params": MappingProxyType(dict(self.params)),
            }
        )
