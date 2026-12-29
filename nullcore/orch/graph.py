"""Deterministic AST dependency and call-edge graph (RIG-lite).

Builds a canonical, sorted JSON graph of Python modules: exported names,
resolved ``imports`` edges (including relative imports), and direct AST
``calls`` edges.  Note: dynamic dispatch (``getattr``, string lookups,
monkeypatching) is intentionally outside AST scope -- this module never
claims to capture runtime-only edges.  Pure stdlib, read-only safe.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

__all__ = [
    "GraphError",
    "Edge",
    "Component",
    "RepoGraph",
    "build_graph",
    "build_graph_from_dir",
    "check_drift",
    "neighborhood",
    "check_call_shape",
]

_SKIP_DIRS: Final[frozenset[str]] = frozenset(
    {"__pycache__", ".git", ".venv", "venv", "node_modules"}
)


class GraphError(Exception):
    """Raised when graph inputs are invalid or a source file fails to parse."""


@dataclass(frozen=True)
class Edge:
    """One directed typed edge between modules or symbols."""

    kind: str
    src: str
    dst: str


@dataclass(frozen=True)
class Component:
    """One parsed Python module summary."""

    name: str
    exports: tuple[str, ...]
    imports: tuple[str, ...]
    calls: tuple[str, ...]


@dataclass(frozen=True)
class RepoGraph:
    """Canonical immutable repository graph."""

    components: tuple[Component, ...]
    edges: tuple[Edge, ...]

    def import_edges(self) -> tuple[tuple[str, str], ...]:
        """Return sorted ``(src, dst)`` pairs for all ``imports`` edges."""
        return tuple(
            sorted((e.src, e.dst) for e in self.edges if e.kind == "imports")
        )

    def to_json(self) -> str:
        """Return deterministic compact UTF-8 JSON."""
        data = {
            "components": [
                {
                    "name": c.name,
                    "exports": list(c.exports),
                    "imports": list(c.imports),
                    "calls": list(c.calls),
                }
                for c in self.components
            ],
            "edges": [
                {"kind": e.kind, "src": e.src, "dst": e.dst} for e in self.edges
            ],
        }
        return json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )

    @property
    def graph_hash(self) -> str:
        """SHA-256 hex digest of :meth:`to_json`."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


def _dotted_call(node: ast.expr) -> str | None:
    parts: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _resolve_import_from(module_name: str, node: ast.ImportFrom, is_pkg: bool) -> str | None:
    if node.level == 0:
        return node.module
    parts = module_name.split(".")
    trim = node.level - 1 if is_pkg else node.level
    base = parts[:-trim] if trim > 0 and trim <= len(parts) else (parts if trim == 0 else [])
    if node.module:
        base.append(node.module)
    return ".".join(base) if base else None


def _extract_exports(tree: ast.Module) -> tuple[str, ...]:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    try:
                        val = ast.literal_eval(stmt.value)
                    except (ValueError, SyntaxError):
                        break
                    if isinstance(val, (list, tuple)) and all(
                        isinstance(x, str) for x in val
                    ):
                        return tuple(sorted(set(val)))
    names: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not stmt.name.startswith("_"):
                names.add(stmt.name)
    return tuple(sorted(names))


def _parse_module(module_name: str, src: str) -> Component:
    is_pkg = module_name.endswith(".__init__")
    clean_name = module_name[:-9] if is_pkg else module_name
    try:
        tree = ast.parse(src, filename=clean_name)
    except SyntaxError as exc:
        raise GraphError(f"syntax error in {clean_name}: {exc}") from exc
    imports: set[str] = set()
    calls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_import_from(clean_name, node, is_pkg)
            if resolved:
                imports.add(resolved)
        elif isinstance(node, ast.Call):
            callee = _dotted_call(node.func)
            if callee:
                calls.add(callee)
    return Component(
        name=clean_name,
        exports=_extract_exports(tree),
        imports=tuple(sorted(imports)),
        calls=tuple(sorted(calls)),
    )


def build_graph(sources: Mapping[str, str]) -> RepoGraph:
    """Build a canonical :class:`RepoGraph` from ``{module_name: source}``."""
    if not isinstance(sources, Mapping):
        raise GraphError("sources must be a Mapping")
    components: list[Component] = []
    for name in sorted(sources):
        src = sources[name]
        if not isinstance(name, str) or not name:
            raise GraphError("module names must be non-empty str")
        if not isinstance(src, str):
            raise GraphError(f"source for {name!r} must be a str")
        components.append(_parse_module(name, src))
    components.sort(key=lambda c: c.name)
    edges: set[Edge] = set()
    for comp in components:
        for dst in comp.imports:
            edges.add(Edge("imports", comp.name, dst))
        for dst in comp.calls:
            edges.add(Edge("calls", comp.name, dst))
    sorted_edges = tuple(sorted(edges, key=lambda e: (e.kind, e.src, e.dst)))
    return RepoGraph(components=tuple(components), edges=sorted_edges)


def build_graph_from_dir(root: str | Path) -> RepoGraph:
    """Walk ``root`` read-only and build a canonical :class:`RepoGraph`."""
    base = Path(root)
    if not base.is_dir():
        raise GraphError(f"directory does not exist: {root!r}")
    sources: dict[str, str] = {}
    for path in sorted(base.rglob("*.py")):
        rel = path.relative_to(base)
        if any(part in _SKIP_DIRS or part.startswith(".") for part in rel.parts[:-1]):
            continue
        if rel.name.startswith("."):
            continue
        parts = list(rel.with_suffix("").parts)
        mod_name = ".".join(parts)
        sources[mod_name] = path.read_text(encoding="utf-8")
    return build_graph(sources)


def check_drift(
    graph: RepoGraph,
    allowed_import_edges: Iterable[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    """Return sorted unexpected ``(src, dst)`` import edges not in allowlist."""
    allowed = set(allowed_import_edges)
    unexpected = {pair for pair in graph.import_edges() if pair not in allowed}
    return tuple(sorted(unexpected))


def neighborhood(
    graph: RepoGraph,
    target: str,
    *,
    max_nodes: int = 15,
) -> tuple[Edge, ...]:
    """Return up to ``max_nodes`` deterministic 1-hop edges touching ``target``."""
    if not isinstance(target, str) or not target:
        raise GraphError("target must be a non-empty str")
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 0:
        raise GraphError("max_nodes must be an int >= 0")
    hits = [e for e in graph.edges if e.src == target or e.dst == target]
    return tuple(hits[:max_nodes])


def check_call_shape(
    fn: object,
    args: Sequence[object] = (),
    kwargs: Mapping[str, object] | None = None,
) -> tuple[bool, str]:
    """Seam S3 helper: validate call shape via ``inspect.signature.bind``."""
    if not callable(fn):
        return False, f"not callable: {type(fn).__name__}"
    try:
        inspect.signature(fn).bind(*args, **(kwargs or {}))
    except TypeError as exc:
        return False, str(exc)
    return True, ""
