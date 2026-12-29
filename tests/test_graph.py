"""Deterministic tests for nullcore.orch.graph."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nullcore.orch.graph import (
    Edge,
    GraphError,
    build_graph,
    build_graph_from_dir,
    check_call_shape,
    check_drift,
    neighborhood,
)


class TestGraph(unittest.TestCase):
    """AST extraction, determinism, drift gating, neighborhood, and Seam S3."""

    def test_imports_and_calls_extracted_sorted(self) -> None:
        g = build_graph(
            {
                "pkg.b": "def run(): return 1\n",
                "pkg.a": (
                    "import json\n"
                    "from pkg.b import run\n"
                    "def main():\n"
                    "    run()\n"
                    "    return json.dumps({})\n"
                ),
            }
        )
        self.assertEqual([c.name for c in g.components], ["pkg.a", "pkg.b"])
        self.assertIn(Edge("imports", "pkg.a", "json"), g.edges)
        self.assertIn(Edge("imports", "pkg.a", "pkg.b"), g.edges)
        self.assertIn(Edge("calls", "pkg.a", "json.dumps"), g.edges)
        self.assertIn(Edge("calls", "pkg.a", "run"), g.edges)

    def test_relative_imports_resolved(self) -> None:
        g = build_graph(
            {
                "nullcore.orch.director": "from . import cache_key\nfrom .lease import LeaseManager\n",
                "nullcore.orch.__init__": "from . import director\n",
                "nullcore.orch.sub.leaf": "from ..shared import helper\n",
            }
        )
        edges = set(g.import_edges())
        self.assertIn(("nullcore.orch.director", "nullcore.orch"), edges)
        self.assertIn(("nullcore.orch.director", "nullcore.orch.lease"), edges)
        self.assertIn(("nullcore.orch", "nullcore.orch"), edges)
        self.assertIn(("nullcore.orch.sub.leaf", "nullcore.orch.shared"), edges)

    def test_exports_respect_dunder_all_and_skip_private(self) -> None:
        g = build_graph(
            {
                "m1": "__all__ = ['Beta', 'Alpha']\ndef Alpha(): pass\ndef Extra(): pass\n",
                "m2": "def _hidden(): pass\ndef public_fn(): pass\nclass Pub: pass\n",
            }
        )
        by_name = {c.name: c for c in g.components}
        self.assertEqual(by_name["m1"].exports, ("Alpha", "Beta"))
        self.assertEqual(by_name["m2"].exports, ("Pub", "public_fn"))

    def test_graph_determinism_and_hash_stability(self) -> None:
        g1 = build_graph({"a": "import os\n", "b": "import sys\n"})
        g2 = build_graph({"b": "import sys\n", "a": "import os\n"})
        self.assertEqual(g1.to_json(), g2.to_json())
        self.assertEqual(g1.graph_hash, g2.graph_hash)

    def test_graph_hash_changes_on_new_edge(self) -> None:
        g1 = build_graph({"a": "import os\n"})
        g2 = build_graph({"a": "import os\nimport sys\n"})
        self.assertNotEqual(g1.graph_hash, g2.graph_hash)

    def test_syntax_error_raises_graph_error(self) -> None:
        with self.assertRaises(GraphError):
            build_graph({"bad": "def broken(:\n"})

    def test_check_drift_detects_only_new_import_edges(self) -> None:
        g = build_graph({"a": "import os\nimport sqlite3\n"})
        self.assertEqual(check_drift(g, [("a", "os"), ("a", "sqlite3")]), ())
        self.assertEqual(check_drift(g, [("a", "os")]), (("a", "sqlite3"),))

    def test_neighborhood_returns_one_hop_and_respects_cap(self) -> None:
        g = build_graph(
            {
                "a": "import b\nimport c\nimport d\n",
                "b": "import x\n",
                "z": "import a\n",
            }
        )
        all_hits = neighborhood(g, "a", max_nodes=10)
        self.assertIn(Edge("imports", "a", "b"), all_hits)
        self.assertIn(Edge("imports", "z", "a"), all_hits)
        self.assertNotIn(Edge("imports", "b", "x"), all_hits)
        self.assertEqual(len(neighborhood(g, "a", max_nodes=2)), 2)

    def test_check_call_shape_accepts_valid_and_rejects_mismatch(self) -> None:
        def target(a: int, b: str, *, flag: bool = False) -> str:
            return f"{a}:{b}:{flag}"

        self.assertEqual(check_call_shape(target, (1, "x"), {"flag": True}), (True, ""))
        ok, err = check_call_shape(target, (1,), {"wrong": True})
        self.assertFalse(ok)
        self.assertTrue(err)
        ok2, err2 = check_call_shape("not-callable")
        self.assertFalse(ok2)
        self.assertIn("not callable", err2)

    def test_build_graph_from_dir_skips_hidden_and_pycache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mod.py").write_text("import json\n", encoding="utf-8")
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "junk.py").write_text("def (: bad", encoding="utf-8")
            (root / ".hidden").mkdir()
            (root / ".hidden" / "secret.py").write_text("import os\n", encoding="utf-8")
            g = build_graph_from_dir(root)
            self.assertEqual([c.name for c in g.components], ["mod"])

    def test_self_graph_parses_nullcore_orch(self) -> None:
        orch_dir = Path(__file__).resolve().parent.parent / "nullcore" / "orch"
        g = build_graph_from_dir(orch_dir)
        names = {c.name for c in g.components}
        self.assertIn("judge", names)
        self.assertIn("graph", names)
        self.assertIn("director", names)
        self.assertEqual(len(g.graph_hash), 64)

    def test_invalid_inputs_raise_graph_error(self) -> None:
        with self.assertRaises(GraphError):
            build_graph("not-a-mapping")  # type: ignore[arg-type]
        with self.assertRaises(GraphError):
            build_graph({"": "x = 1\n"})
        with self.assertRaises(GraphError):
            build_graph_from_dir("/no/such/null/dir")
        g = build_graph({"a": "x = 1\n"})
        with self.assertRaises(GraphError):
            neighborhood(g, "a", max_nodes=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
