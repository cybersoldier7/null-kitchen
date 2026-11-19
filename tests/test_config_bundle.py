"""Deterministic unit tests for the M5 config bundle provenance.

Every test constructs :class:`~nullcore.orch.config_bundle.ConfigBundle`
value objects directly and compares hashes, preimages, and snapshots:
no clock, no files, no network, no database.  The suite pins the
provenance contract end to end -- equal bundles hash equally, every
field drift (model_id, prompt_template, toolset content, toolset
ORDER, params key, params value, and params value TYPE such as 1 vs
True vs "1") changes the hash, params insertion order never does, the
canonical preimage is exactly the documented byte string, the frozen
bundle and its read-only params reject mutation, ``with_param`` builds
validated copies and rejects invalid names and values, ``cache_key_for``
equals ``make_cache_key(bundle.config_hash, ...)`` for the same
identity and drifts with the config, invalid constructions name the
offending field or key, ``describe`` hands out a complete immutable
snapshot, and the hash is a 64-character hex string.
"""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

from nullcore.orch.cache_key import make_cache_key
from nullcore.orch.config_bundle import ConfigBundle, ConfigBundleError

# The exact JSON fragment the canonical preimage must embed for the
# default params below: sorted keys, compact separators, JSON-typed
# scalars (false, not False).
DEFAULT_PARAMS_JSON = '{"max_tokens":4096,"strict":false,"temperature":0.7}'


def make_bundle(**overrides) -> ConfigBundle:
    """Return a fully valid default bundle with overrides."""
    fields = {
        "model_id": "glm-5.3",
        "prompt_template": "Answer concisely.",
        "toolset": ("read", "write"),
        "params": {"temperature": 0.7, "max_tokens": 4096, "strict": False},
    }
    fields.update(overrides)
    return ConfigBundle(**fields)


class TestConfigBundle(unittest.TestCase):
    """Hash equality, drift sensitivity, freezing, and derivation."""

    def test_identical_fields_produce_identical_hash(self) -> None:
        first = make_bundle()
        second = make_bundle()
        self.assertIsNot(first, second)
        self.assertEqual(first.config_hash, second.config_hash)
        self.assertEqual(first.canonical_bytes(), second.canonical_bytes())

    def test_canonical_bytes_is_bytes_and_stable(self) -> None:
        bundle = make_bundle()
        preimage = bundle.canonical_bytes()
        self.assertIsInstance(preimage, bytes)
        self.assertEqual(preimage, bundle.canonical_bytes())
        self.assertEqual(preimage, make_bundle().canonical_bytes())

    def test_canonical_bytes_is_the_documented_preimage(self) -> None:
        bundle = make_bundle()
        expected = (
            "glm-5.3"
            + "\x1f"
            + "Answer concisely."
            + "\x1f"
            + "read"
            + "\x1e"
            + "write"
            + "\x1f"
            + DEFAULT_PARAMS_JSON
        ).encode("utf-8")
        self.assertEqual(bundle.canonical_bytes(), expected)

    def test_canonical_bytes_is_utf8_not_ascii_escaped(self) -> None:
        label = "h" + chr(233) + "llo"
        bundle = make_bundle(params={"label": label})
        preimage = bundle.canonical_bytes()
        self.assertIn(label.encode("utf-8"), preimage)
        self.assertNotIn(b"\\u00e9", preimage)

    def test_model_id_drift_changes_hash(self) -> None:
        base = make_bundle()
        drifted = make_bundle(model_id="glm-5.4")
        self.assertNotEqual(base.config_hash, drifted.config_hash)

    def test_prompt_template_drift_changes_hash(self) -> None:
        base = make_bundle()
        drifted = make_bundle(prompt_template="Answer at length.")
        self.assertNotEqual(base.config_hash, drifted.config_hash)

    def test_toolset_content_drift_changes_hash(self) -> None:
        base = make_bundle()
        drifted = make_bundle(toolset=("read", "erase"))
        self.assertNotEqual(base.config_hash, drifted.config_hash)

    def test_toolset_order_drift_changes_hash(self) -> None:
        base = make_bundle()
        reordered = make_bundle(toolset=("write", "read"))
        self.assertNotEqual(base.config_hash, reordered.config_hash)
        # The empty toolset is a different, still-valid configuration.
        empty = make_bundle(toolset=())
        self.assertNotEqual(base.config_hash, empty.config_hash)

    def test_params_value_drift_changes_hash(self) -> None:
        base = make_bundle()
        drifted = make_bundle(
            params={"temperature": 0.9, "max_tokens": 4096, "strict": False}
        )
        self.assertNotEqual(base.config_hash, drifted.config_hash)

    def test_params_key_drift_changes_hash(self) -> None:
        base = make_bundle()
        drifted = make_bundle(
            params={"temperature": 0.7, "max_output": 4096, "strict": False}
        )
        self.assertNotEqual(base.config_hash, drifted.config_hash)

    def test_params_value_type_drift_changes_hash(self) -> None:
        as_int = make_bundle(params={"x": 1})
        as_bool = make_bundle(params={"x": True})
        as_str = make_bundle(params={"x": "1"})
        hashes = {as_int.config_hash, as_bool.config_hash, as_str.config_hash}
        self.assertEqual(len(hashes), 3)
        self.assertNotEqual(as_int.canonical_bytes(), as_bool.canonical_bytes())
        self.assertNotEqual(as_bool.canonical_bytes(), as_str.canonical_bytes())
        self.assertNotEqual(as_int.canonical_bytes(), as_str.canonical_bytes())

    def test_params_insertion_order_does_not_change_hash(self) -> None:
        forward = make_bundle(params={"alpha": 1, "beta": 2, "gamma": 3})
        backward = make_bundle(params={"gamma": 3, "beta": 2, "alpha": 1})
        self.assertNotEqual(
            list(forward.params.items()), list(backward.params.items())
        )
        self.assertEqual(forward.config_hash, backward.config_hash)
        self.assertEqual(forward.canonical_bytes(), backward.canonical_bytes())

    def test_bundle_is_frozen(self) -> None:
        bundle = make_bundle()
        with self.assertRaises(FrozenInstanceError):
            bundle.model_id = "glm-5.4"
        with self.assertRaises(FrozenInstanceError):
            bundle.toolset = ("read",)

    def test_params_mapping_is_immutable(self) -> None:
        bundle = make_bundle()
        with self.assertRaises(TypeError):
            bundle.params["temperature"] = 0.9
        with self.assertRaises(TypeError):
            bundle.params["extra"] = 1
        self.assertEqual(bundle.params["temperature"], 0.7)
        self.assertEqual(len(bundle.params), 3)

    def test_with_param_returns_validated_copy(self) -> None:
        bundle = make_bundle()
        original_hash = bundle.config_hash
        updated = bundle.with_param("temperature", 0.2)
        self.assertIsNot(updated, bundle)
        self.assertEqual(updated.params["temperature"], 0.2)
        self.assertNotIn("beam_width", bundle.params)
        widened = bundle.with_param("beam_width", 8)
        self.assertEqual(widened.params["beam_width"], 8)
        self.assertEqual(len(widened.params), 4)
        # The original bundle is untouched by both copies.
        self.assertEqual(bundle.config_hash, original_hash)
        self.assertEqual(bundle.params["temperature"], 0.7)
        self.assertEqual(len(bundle.params), 3)
        # The copy carries its own hash and key binding.
        self.assertNotEqual(updated.config_hash, bundle.config_hash)
        self.assertEqual(
            updated.cache_key_for("task", "S1", "seat", 0),
            make_cache_key(updated.config_hash, "task", "S1", "seat", 0),
        )

    def test_with_param_rejects_invalid_name_and_value(self) -> None:
        bundle = make_bundle()
        for bad_name in ("", 5, None):
            with self.subTest(bad_name=bad_name):
                with self.assertRaises(ConfigBundleError):
                    bundle.with_param(bad_name, 1)
        for bad_value in (None, [1], {"k": 1}, object()):
            with self.subTest(bad_value=bad_value):
                with self.assertRaises(ConfigBundleError) as caught:
                    bundle.with_param("temperature", bad_value)
                self.assertIn("temperature", str(caught.exception))

    def test_cache_key_for_equals_make_cache_key_and_drifts(self) -> None:
        bundle = make_bundle()
        identity = ("task-m5", "S1", "seat-alpha", 0)
        self.assertEqual(
            bundle.cache_key_for(*identity),
            make_cache_key(bundle.config_hash, *identity),
        )
        drifted = bundle.with_param("temperature", 0.9)
        self.assertNotEqual(
            bundle.cache_key_for(*identity),
            drifted.cache_key_for(*identity),
        )
        self.assertEqual(
            drifted.cache_key_for(*identity),
            make_cache_key(drifted.config_hash, *identity),
        )
        # A different identity on the same bundle also lands elsewhere.
        self.assertNotEqual(
            bundle.cache_key_for(*identity),
            bundle.cache_key_for("task-m5", "S1", "seat-alpha", 1),
        )

    def test_invalid_constructions_name_the_field(self) -> None:
        cases = [
            ("model_id", {"model_id": ""}),
            ("model_id", {"model_id": 5}),
            ("prompt_template", {"prompt_template": None}),
            ("toolset", {"toolset": ["read", "write"]}),
            ("toolset", {"toolset": ("read", "")}),
            ("toolset", {"toolset": ("read", 7)}),
            ("params", {"params": [("temperature", 0.7)]}),
            ("temperature", {"params": {"temperature": None}}),
            ("temperature", {"params": {"temperature": [0.7]}}),
            ("temperature", {"params": {"temperature": {"lo": 0.1}}}),
            ("params", {"params": {"": 1}}),
            ("params", {"params": {5: 1}}),
        ]
        for expected_name, overrides in cases:
            with self.subTest(expected_name=expected_name, **overrides):
                with self.assertRaises(ConfigBundleError) as caught:
                    make_bundle(**overrides)
                self.assertIn(expected_name, str(caught.exception))

    def test_prompt_template_may_be_any_str(self) -> None:
        empty = make_bundle(prompt_template="")
        self.assertEqual(empty.prompt_template, "")
        self.assertIsInstance(empty.canonical_bytes(), bytes)

    def test_params_input_dict_mutation_cannot_drift_bundle(self) -> None:
        source = {"temperature": 0.7}
        bundle = make_bundle(params=source)
        source["temperature"] = 0.99
        source["extra"] = "injected"
        self.assertEqual(bundle.params["temperature"], 0.7)
        self.assertEqual(len(bundle.params), 1)
        self.assertEqual(
            bundle.config_hash,
            make_bundle(params={"temperature": 0.7}).config_hash,
        )

    def test_describe_snapshot_is_immutable_and_complete(self) -> None:
        bundle = make_bundle()
        snapshot = bundle.describe()
        self.assertEqual(
            set(snapshot),
            {"model_id", "prompt_template", "toolset", "params"},
        )
        self.assertEqual(snapshot["model_id"], "glm-5.3")
        self.assertEqual(snapshot["prompt_template"], "Answer concisely.")
        self.assertEqual(snapshot["toolset"], ("read", "write"))
        self.assertEqual(
            dict(snapshot["params"]),
            {"temperature": 0.7, "max_tokens": 4096, "strict": False},
        )
        with self.assertRaises(TypeError):
            snapshot["model_id"] = "glm-5.4"
        with self.assertRaises(TypeError):
            snapshot["params"]["temperature"] = 0.9
        # Every describe() call hands out a fresh, equal snapshot.
        self.assertEqual(dict(bundle.describe()), dict(snapshot))

    def test_config_hash_is_64_hex_chars(self) -> None:
        for bundle in (
            make_bundle(),
            make_bundle(params={}),
            make_bundle(toolset=()),
        ):
            with self.subTest(bundle=bundle):
                digest = bundle.config_hash
                self.assertIsInstance(digest, str)
                self.assertEqual(len(digest), 64)
                self.assertRegex(digest, "^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
