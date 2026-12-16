"""serve/test_load_options.py - the per-request load parameters (serve/load_options.py): the strict validation of a
request's "load-options", the sticky merge of the desired set, the engine environment they export, the semantic
compare that decides a reload, and the hy4 vision/PP conflict - pure functions, no server, no GPU.

    python -m unittest serve.test_load_options -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import load_options as LO  # noqa: E402


class Parse(unittest.TestCase):
    def test_no_load_options_is_none(self):
        self.assertIsNone(LO.parse({}))
        self.assertIsNone(LO.parse({"model": "glm-5.3-flash", "messages": []}))
        self.assertIsNone(LO.parse(None))                    # (no body at all: nothing asked)

    def test_valid_options(self):
        self.assertEqual(LO.parse({"load-options": {"vision": True}}), {"vision": True})
        self.assertEqual(LO.parse({"load-options": {"HY4_PP": False}}), {"HY4_PP": False})
        self.assertEqual(LO.parse({"load-options": {"vision": False, "HY4_PP": True}}),
                         {"vision": False, "HY4_PP": True})
        self.assertEqual(LO.parse({"load-options": {}}), {})     # (present, empty: no key asked, but not None)

    def test_not_an_object_is_a_value_error(self):
        for opts in (None, [], "vision", 1, True):
            with self.subTest(opts=opts):
                with self.assertRaises(ValueError) as cm:
                    LO.parse({"load-options": opts})
                self.assertIn("load-options", str(cm.exception))

    def test_unknown_key_is_rejected_and_named(self):
        with self.assertRaises(ValueError) as cm:
            LO.parse({"load-options": {"temperature": True}})
        self.assertIn("temperature", str(cm.exception))

    def test_values_must_be_json_booleans(self):
        for key, value in (("vision", "true"), ("vision", 1), ("vision", 0), ("vision", None),
                           ("HY4_PP", "1"), ("HY4_PP", 1), ("HY4_PP", None), ("HY4_PP", [])):
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError) as cm:
                    LO.parse({"load-options": {key: value}})
                message = str(cm.exception)
                self.assertIn(key, message)
                self.assertIn(repr(value), message)          # (the offending value is named too)

    def test_other_body_keys_do_not_leak_in(self):
        body = {"load-options": {"vision": True}, "model": "hy4-flash", "HY4_PP": True}
        self.assertEqual(LO.parse(body), {"vision": True})

    def test_lora_accepts_booleans_and_paths(self):
        for value in (True, False, "adapters/fix.gguf", ""):
            with self.subTest(value=value):
                self.assertEqual(LO.parse({"load-options": {"lora": value}}), {"lora": value})

    def test_lora_rejects_non_boolean_non_string_values(self):
        for value in (1, 0, None, ["a.gguf"]):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as cm:
                    LO.parse({"load-options": {"lora": value}})
                self.assertIn("lora", str(cm.exception))

    def test_lora_alone_does_not_force_a_full_reload(self):
        self.assertFalse(LO.needs_reload({"lora": "adapters/fix.gguf"}, {"lora": None}))
        self.assertFalse(LO.needs_reload({"lora": False}, {"lora": "adapters/fix.gguf"}))
        self.assertTrue(LO.needs_reload({"vision": True, "lora": "adapters/fix.gguf"}, {"vision": False}))

    def test_vision_device_accepts_cpu_and_gpu_only(self):
        for value in ("cpu", "gpu"):
            with self.subTest(value=value):
                self.assertEqual(LO.parse({"load-options": {"vision-device": value}}), {"vision-device": value})
        for value in ("auto", "GPU", "", True, False, 1, 0, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as cm:
                    LO.parse({"load-options": {"vision-device": value}})
                self.assertIn("vision-device", str(cm.exception))
                self.assertIn(repr(value), str(cm.exception))

    def test_ctx_size_accepts_positive_json_integers(self):
        for value in (4096, 32768, 131072):
            with self.subTest(value=value):
                self.assertEqual(LO.parse({"load-options": {"ctx-size": value}}), {"ctx-size": value})
        for value in (True, False, "32768", 32768.0, 0, -4096, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as cm:
                    LO.parse({"load-options": {"ctx-size": value}})
                self.assertIn("ctx-size", str(cm.exception))
                self.assertIn(repr(value), str(cm.exception))

    def test_vision_max_tokens_accepts_positive_json_integers(self):
        for value in (1024, 2048, 4096):
            with self.subTest(value=value):
                self.assertEqual(LO.parse({"load-options": {"vision-max-tokens": value}}),
                                 {"vision-max-tokens": value})
        for value in (True, False, "2048", 2048.0, 0, -1024, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as cm:
                    LO.parse({"load-options": {"vision-max-tokens": value}})
                self.assertIn("vision-max-tokens", str(cm.exception))
                self.assertIn(repr(value), str(cm.exception))


class Merge(unittest.TestCase):
    def test_none_friendly(self):
        self.assertEqual(LO.merge(None, None), {})
        self.assertEqual(LO.merge(None, {"HY4_PP": True}), {"HY4_PP": True})
        self.assertEqual(LO.merge({"vision": True}, None), {"vision": True})

    def test_sticky_over_write(self):
        self.assertEqual(LO.merge({"vision": True, "HY4_PP": False}, {"HY4_PP": True}),
                         {"vision": True, "HY4_PP": True})
        self.assertEqual(LO.merge({"vision": True}, {"vision": False}), {"vision": False})

    def test_inputs_are_not_mutated(self):
        stored, incoming = {"vision": True}, {"HY4_PP": True}
        merged = LO.merge(stored, incoming)
        self.assertEqual(stored, {"vision": True})
        self.assertEqual(incoming, {"HY4_PP": True})
        self.assertEqual(merged, {"vision": True, "HY4_PP": True})
        self.assertIsNot(merged, stored)
        merged["vision"] = False                             # (the result is a copy)
        self.assertEqual(stored, {"vision": True})


class Export(unittest.TestCase):
    def test_hy4_pp_to_env(self):
        self.assertEqual(LO.export_env({"HY4_PP": True}), {"HY4_PP": "1"})
        self.assertEqual(LO.export_env({"HY4_PP": False}), {"HY4_PP": "0"})

    def test_vision_to_env(self):
        self.assertEqual(LO.export_env({"vision": True}), {"HY4_VISION": "1"})
        self.assertEqual(LO.export_env({"vision": False}), {"HY4_VISION": "0"})

    def test_nothing_gives_no_env(self):
        self.assertEqual(LO.export_env(None), {})
        self.assertEqual(LO.export_env({}), {})
        self.assertEqual(LO.export_env({"vision": True, "HY4_PP": True}), {"HY4_VISION": "1", "HY4_PP": "1"})

    def test_vision_device_to_qwen4_env(self):
        self.assertEqual(LO.export_env({"vision-device": "gpu"}), {"MAYA_Q4_VISION_GPU": "on"})
        self.assertEqual(LO.export_env({"vision-device": "cpu"}), {"MAYA_Q4_VISION_GPU": "off"})
        self.assertEqual(LO.export_env({"ctx-size": 32768}), {})
        self.assertEqual(LO.export_env({"vision-max-tokens": 2048}), {"MAYA_GLM_VISION_MAX_TOKENS": "2048"})


class Compare(unittest.TestCase):
    def test_nothing_desired_is_no_reload(self):
        self.assertFalse(LO.needs_reload(None, {}))
        self.assertFalse(LO.needs_reload({}, {"vision": True, "HY4_PP": "1"}))

    def test_vision_unset_equals_false(self):
        # desired false against an unset/False/no-vision loaded state: nothing to do
        for loaded in ({}, {"vision": None}, {"vision": False}):
            with self.subTest(loaded=loaded):
                self.assertFalse(LO.needs_reload({"vision": False}, loaded))
        # desired true needs the loaded state to be true
        self.assertFalse(LO.needs_reload({"vision": True}, {"vision": True}))
        for loaded in ({}, {"vision": None}, {"vision": False}):
            with self.subTest(loaded=loaded):
                self.assertTrue(LO.needs_reload({"vision": True}, loaded))

    def test_vision_loaded_true_diverges_from_desired_false(self):
        self.assertTrue(LO.needs_reload({"vision": False}, {"vision": True}))

    def test_hy4_pp_unset_equals_false(self):
        # desired false against an unset/"0" loaded state: nothing to do
        for loaded in ({}, {"HY4_PP": None}, {"HY4_PP": "0"}, {"HY4_PP": False}):
            with self.subTest(loaded=loaded):
                self.assertFalse(LO.needs_reload({"HY4_PP": False}, loaded))
        # desired true needs the loaded state to say on
        self.assertFalse(LO.needs_reload({"HY4_PP": True}, {"HY4_PP": "1"}))
        for loaded in ({}, {"HY4_PP": None}, {"HY4_PP": "0"}):
            with self.subTest(loaded=loaded):
                self.assertTrue(LO.needs_reload({"HY4_PP": True}, loaded))

    def test_hy4_pp_loaded_on_diverges_from_desired_false(self):
        self.assertTrue(LO.needs_reload({"HY4_PP": False}, {"HY4_PP": "1"}))

    def test_a_key_absent_from_desired_is_not_enforced(self):
        # only "vision" was asked: a PP difference is not the reload's business
        self.assertFalse(LO.needs_reload({"vision": True}, {"vision": True, "HY4_PP": "1"}))
        self.assertFalse(LO.needs_reload({"HY4_PP": True}, {"HY4_PP": "1", "vision": True}))

    def test_vision_device_and_ctx_size_force_reload_when_divergent(self):
        self.assertTrue(LO.needs_reload({"vision-device": "gpu"}, {"vision-device": "cpu"}))
        self.assertTrue(LO.needs_reload({"vision-device": "gpu"}, {}))
        self.assertTrue(LO.needs_reload({"vision-device": "gpu"}, {"vision-device": "gpu"}))  # not strict yet
        self.assertFalse(LO.needs_reload({"vision-device": "gpu"},
                                         {"vision-device": "gpu", "vision-device-strict": True}))
        self.assertFalse(LO.needs_reload({"vision-device": "cpu"}, {}))
        # with vision switched off no VRAM is reserved: repeating the pair is a no-op, but enabling it needs strict
        self.assertFalse(LO.needs_reload({"vision": False, "vision-device": "gpu"},
                                         {"vision": False, "vision-device": "gpu", "vision-device-strict": False}))
        self.assertTrue(LO.needs_reload({"vision": True, "vision-device": "gpu"},
                                        {"vision": False, "vision-device": "gpu", "vision-device-strict": False}))

        self.assertTrue(LO.needs_reload({"ctx-size": 32768}, {"ctx-size": 131072}))
        self.assertTrue(LO.needs_reload({"ctx-size": 32768}, {}))
        self.assertFalse(LO.needs_reload({"ctx-size": 32768}, {"ctx-size": 32768}))
        self.assertFalse(LO.needs_reload({"vision": True}, {"vision": True, "ctx-size": 32768}))

    def test_vision_max_tokens_forces_reload_when_divergent(self):
        self.assertTrue(LO.needs_reload({"vision-max-tokens": 2048}, {}))
        self.assertTrue(LO.needs_reload({"vision-max-tokens": 2048}, {"vision-max-tokens": 4096}))
        self.assertFalse(LO.needs_reload({"vision-max-tokens": 2048}, {"vision-max-tokens": 2048}))
        self.assertFalse(LO.needs_reload({"vision": True}, {"vision": True, "vision-max-tokens": 4096}))

    def test_both_keys_no_op_and_divergence(self):
        self.assertFalse(LO.needs_reload({"vision": True, "HY4_PP": False},
                                         {"vision": True, "HY4_PP": "0"}))
        self.assertTrue(LO.needs_reload({"vision": True, "HY4_PP": False},
                                        {"vision": True, "HY4_PP": "1"}))
        self.assertTrue(LO.needs_reload({"vision": True, "HY4_PP": True},
                                        {"vision": False, "HY4_PP": "1"}))


class Family(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(LO.KEYS, ("vision", "HY4_PP", "lora", "vision-device", "ctx-size", "vision-max-tokens"))
        self.assertEqual(LO.HY4_FAMILY, "hy4")

    def test_vision_capability(self):
        self.assertFalse(LO.vision_capability(False, False))
        self.assertTrue(LO.vision_capability(True, False))       # (a server-side mmproj encoder)
        self.assertTrue(LO.vision_capability(False, True))       # (the engine's own tower)
        self.assertTrue(LO.vision_capability(True, True))

    def test_conflict_needs_hy4_and_both_true(self):
        message = LO.conflict(True, {"vision": True, "HY4_PP": True})
        self.assertIsInstance(message, str)
        self.assertIn("vision", message)
        self.assertIn("HY4_PP", message)
        # neither alone, not on a non-hy4 model, not on a false value: no conflict
        self.assertIsNone(LO.conflict(True, {"vision": True}))
        self.assertIsNone(LO.conflict(True, {"HY4_PP": True}))
        self.assertIsNone(LO.conflict(True, {"vision": False, "HY4_PP": True}))
        self.assertIsNone(LO.conflict(True, {"vision": True, "HY4_PP": False}))
        self.assertIsNone(LO.conflict(False, {"vision": True, "HY4_PP": True}))
        self.assertIsNone(LO.conflict(True, None))
        self.assertIsNone(LO.conflict(False, None))
