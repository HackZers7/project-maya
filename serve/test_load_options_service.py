"""serve/test_load_options_service.py - the Service's side of "load-options" (serve/load_options.py's vocabulary,
serve/server.py's state and reload): the desired set the running model is remembered with and converged to, the
synchronous reload that puts HY4_PP into the engine's spawn environment and flips vision the family's own way, the
two 400-shaped refusals before any teardown, the rollback of both the engine and the desired set when a reload fails,
and the per-model memory a swap away and back keeps - against the mock engine, no GPU.

    python -m unittest serve.test_load_options_service -v
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import load_options as LO  # noqa: E402
from serve import models as M, server as SV  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402
from serve.test_models import ds4_cfg, glm_cfg, hy4_cfg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class SpawnEngine(MockEngine):
    """The mock engine that remembers the environment it was spawned with (StrataEngine's spawn tuple): what a
    load-options reload has to show for HY4_PP, and - restarted - what a rollback goes back to."""

    def __init__(self, tokenizer, script, env=None, args=None):
        super().__init__(tokenizer, script, max_context=32768)
        self.spawn = ("maya", ["--serve", *(args or [])], None, None, dict(env or {}))   # as StrataEngine's spawn
        self.restarts = 0
        self.commands = []
        self.command_error = None

    def alive(self) -> bool:
        return True

    def close(self):
        pass                                            # (the teardown's QUIT: nothing to end in the mock)

    def restart(self):
        self.restarts += 1

    def command(self, line: str, expect: str, timeout: float = 60.0) -> str:
        self.commands.append(line)
        if self.command_error is not None:
            raise ValueError(self.command_error)
        return "LORA OK off" if line == "LORA OFF" else "LORA OK rank=4 scale=2"

    def set_lora(self, path) -> str:
        return self.command("LORA " + (str(path) if path is not None else "OFF"), expect="LORA OK")


class Harness(unittest.TestCase):
    """A Service on the mock engine, its config beside another model's; the swap's two factories patched so the
    reload's inputs and outputs are visible: maya_parts sees the config the load builds (the overridden one) and makes
    the engine environment from it (the real child_env), maya_engine records the environment it is asked to spawn with
    and returns another SpawnEngine - or raises `self.spawn_error` when a test sets it.  A test can also hold the next
    spawn at `self.spawn_gate`, to overlap two options requests while the first reload is in flight."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(SpawnEngine(tok, "\n\nhello"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.cfg, self.other = glm_cfg(self.d), ds4_cfg(self.d)
        self.svc.config_path = str(self.cfg)
        self.svc.start_args = argparse.Namespace(engine="maya", fit_max_tokens=False, idle_unload=None, api_key="",
                                                 mcp_config=None)
        self.parts_of = []        # the config every maya_parts call was given (the load's, options applied)
        self.spawned = []         # (the config, its engine environment) of every maya_engine call
        self.spawn_error = None  # a test sets an exception: the next spawn raises it
        self.spawn_gate = None   # a test sets an event: the next spawn waits there
        self.spawn_started = threading.Event()

        def parts(a, cfg, config):
            self.parts_of.append(cfg)
            return SimpleNamespace(tok=self.svc.tok, template=self.svc.template, cfg=cfg, sampling_defaults={},
                                   start_unloaded=False, mixed=None,
                                   make_vision=lambda eng: object() if cfg.get("vision") else None,
                                   engine_env=SV.child_env(cfg), config_path=str(Path(config).resolve()),
                                   shared={}, shared_path=str(config) + ".shared",
                                   savings=SV.savings.Ledger(SV.savings.ledger_path(config), config.name,
                                                             cfg.get("model_name") or "", ""))

        def engine(cfg, parts, defer=False):
            self.spawned.append((cfg, dict(parts.engine_env)))
            gate, self.spawn_gate = self.spawn_gate, None
            if gate is not None:
                self.spawn_started.set()
                gate.wait(timeout=10)
            if self.spawn_error is not None:
                raise self.spawn_error
            return SpawnEngine(self.svc.tok, "\n\nreloaded", env=parts.engine_env, args=cfg.get("args"))

        for attr, fn in (("maya_parts", parts), ("maya_engine", engine)):
            patcher = mock.patch.object(SV, attr, side_effect=fn)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.gpus = mock.patch.object(M, "machine_gpus", return_value=[])
        self.gpus.start()
        self.addCleanup(self.gpus.stop)


class Converge(Harness):
    def test_no_options_leaves_everything_alone(self):
        old = self.svc.engine
        self.assertEqual(self.svc.load_options_apply(None), {})
        self.assertIs(self.svc.engine, old)
        self.assertEqual((self.spawned, self.svc._load_options, self.svc._load_options_map), ([], {}, {}))

    def test_a_no_op_records_the_set_without_a_respawn(self):
        """HY4_PP false against an engine spawned with no HY4_PP at all: unset means off, nothing to reload."""
        old = self.svc.engine
        self.assertEqual(self.svc.load_options_apply({"HY4_PP": False}), {"HY4_PP": False})
        self.assertIs(self.svc.engine, old)
        self.assertEqual(self.spawned, [])
        self.assertEqual((self.svc._load_options, self.svc._load_options_map), ({"HY4_PP": False},
                                                                                {self.cfg.name: {"HY4_PP": False}}))

    def test_a_reload_spawns_the_engine_with_the_options(self):
        """HY4_PP true: the same config, its engine environment carrying HY4_PP=1 - and once that engine runs, the
        same request again is a no-op (the loaded state is the one it asked for)."""
        old = self.svc.engine
        self.assertEqual(self.svc.load_options_apply({"HY4_PP": True}), {"HY4_PP": True})
        self.assertIsNot(self.svc.engine, old)
        self.assertEqual(len(self.spawned), 1)
        self.assertEqual(self.spawned[0][1].get("HY4_PP"), "1")        # (what StrataEngine is spawned with)
        self.assertEqual(self.parts_of[0]["env"].get("HY4_PP"), "1")   # (the config child_env exports it from)
        self.assertEqual((self.svc._load_options, self.svc._load_options_map),
                         ({"HY4_PP": True}, {self.cfg.name: {"HY4_PP": True}}))
        self.svc.load_options_apply({"HY4_PP": True})
        self.assertEqual(len(self.spawned), 1)                         # (no second reload: it already runs so)

    def test_a_second_options_request_waits_for_the_in_flight_reload(self):
        """Two overlapping asks for the same set: the first reload holds every FIFO place with its spawn blocked;
        the second must wait for it without a place of its own, then see the converged state and do no second reload."""
        gate = threading.Event()
        self.spawn_gate = gate
        results = {}

        def apply(key):
            try:
                results[key] = self.svc.load_options_apply({"HY4_PP": True})
            except Exception as e:  # noqa: BLE001 - the thread's answer is asserted on the main thread
                results[key] = e

        first = threading.Thread(target=apply, args=("first",), daemon=True)
        first.start()
        self.assertTrue(self.spawn_started.wait(5), "the first reload did not reach the spawn")
        second = threading.Thread(target=apply, args=("second",), daemon=True)
        second.start()
        time.sleep(0.2)
        self.assertNotIn("second", results, "the second request did not wait for the reload in flight")
        gate.set()
        first.join(timeout=10)
        second.join(timeout=10)
        self.assertFalse(first.is_alive() or second.is_alive(), "a request hung on the in-flight reload")
        self.assertEqual(results, {"first": {"HY4_PP": True}, "second": {"HY4_PP": True}})
        self.assertEqual(len(self.spawned), 1)
        self.assertEqual(self.svc._load_options, {"HY4_PP": True})

    def test_turning_hy4_pp_back_off_reloads_with_the_env_saying_so(self):
        """The rollback is an explicit false: the engine is spawned with HY4_PP=0 in its environment (which the engine
        itself reports as PP off), and that is the loaded state afterwards."""
        self.svc.load_options_apply({"HY4_PP": True})
        self.svc.load_options_apply({"HY4_PP": False})
        self.assertEqual(len(self.spawned), 2)
        self.assertEqual(self.spawned[-1][1].get("HY4_PP"), "0")
        self.assertEqual(self.svc.load_options_loaded()["HY4_PP"], "0")
        self.assertEqual(self.svc._load_options, {"HY4_PP": False})

    def test_vision_flips_by_the_family_mechanism(self):
        """A GLM config keeps its encoder as "vision"/"vision_off": on moves it back to "vision", off moves it to
        "vision_off" - no --vision flag and no engine environment change here."""
        self.svc.load_options_apply({"vision": True})
        self.assertIn("vision", self.parts_of[-1])
        self.assertNotIn("vision_off", self.parts_of[-1])
        self.assertIsNotNone(self.svc.vision)
        self.assertIsNone(self.spawned[-1][1].get("HY4_PP"))
        self.svc.load_options_apply({"vision": False})
        self.assertNotIn("vision", self.parts_of[-1])
        self.assertIn("vision_off", self.parts_of[-1])
        self.assertIsNone(self.svc.vision)
        self.assertEqual(len(self.spawned), 2)

    def test_the_merge_is_sticky(self):
        """A later request names one key: the earlier one stays (rolling back is an explicit opposite boolean)."""
        self.svc.load_options_apply({"vision": True})
        self.svc.load_options_apply({"HY4_PP": True})
        self.assertEqual(self.svc._load_options, {"vision": True, "HY4_PP": True})
        self.assertIn("vision", self.parts_of[-1])
        self.assertEqual(self.spawned[-1][1].get("HY4_PP"), "1")

    def test_a_conflict_is_a_value_error_before_any_teardown(self):
        """An hy4 model cannot have vision and HY4_PP at once: the request's own error, the engine untouched."""
        hy4 = hy4_cfg(self.d)
        self.svc.config_path = str(hy4)
        old = self.svc.engine
        with self.assertRaises(ValueError) as cm:
            self.svc.load_options_apply({"vision": True, "HY4_PP": True})
        message = str(cm.exception)
        self.assertIn("vision", message)
        self.assertIn("HY4_PP", message)
        self.assertIs(self.svc.engine, old)
        self.assertEqual((self.spawned, self.svc._load_options_map), ([], {}))

    def test_vision_without_capability_is_a_value_error(self):
        """DeepSeek-V4.1 set up without its tower and with --vision off: asking for pictures is a 400, not a silent
        text-only reload."""
        self.svc.config_path = str(self.other)                         # (its setup left the tower out)
        old = self.svc.engine
        with self.assertRaises(ValueError) as cm:
            self.svc.load_options_apply({"vision": True})
        self.assertIn("vision", str(cm.exception))
        self.assertIs(self.svc.engine, old)
        self.assertEqual((self.spawned, self.svc._load_options_map), ([], {}))

    def test_a_failed_reload_puts_the_engine_and_the_desired_set_back(self):
        """HY4_PP on, then a reload back off that does not start: the engine that ran is restarted (its own spawn)
        and the desired set is the one it runs with again - the error goes on to the request as a 503."""
        self.svc.load_options_apply({"HY4_PP": True})
        running = self.svc.engine
        self.spawn_error = RuntimeError("the engine did not start")
        with self.assertRaises(SV.JobError) as cm:
            self.svc.load_options_apply({"HY4_PP": False})
        self.assertEqual(cm.exception.status, 503)
        self.assertIn("did not start", str(cm.exception))
        self.assertIs(self.svc.engine, running)
        self.assertEqual(running.restarts, 1)                          # (the engine that ran is back)
        self.assertEqual((self.svc._load_options, self.svc._load_options_map),
                         ({"HY4_PP": True}, {self.cfg.name: {"HY4_PP": True}}))   # (and the desired set)

    def test_remembered_options_survive_a_swap_away_and_back(self):
        """The options a model was loaded with are remembered per model: switching away starts the other model with
        its own (none), switching back spawns the first with HY4_PP=1 - and converges nothing further."""
        self.svc.load_options_apply({"HY4_PP": True})
        self.svc.swap_now(self.other.name)
        self.assertEqual(self.svc._load_options, {})                   # (the other model's own set: none)
        self.assertIsNone(self.spawned[-1][1].get("HY4_PP"))
        self.svc.swap_now(self.cfg.name)
        self.assertEqual(self.svc._load_options, {"HY4_PP": True})
        self.assertEqual(self.spawned[-1][1].get("HY4_PP"), "1")
        self.assertEqual(self.parts_of[-1]["env"].get("HY4_PP"), "1")
        calls = len(self.spawned)
        self.svc.load_options_apply({"HY4_PP": True})
        self.assertEqual(len(self.spawned), calls)                     # (no extra reload to converge)

    def test_options_set_for_another_model_apply_at_swap_time(self):
        """A request's options for a model that is not running (Ticket 3's different-model case): remembered without
        touching the engine, and the switch to it spawns with them."""
        old = self.svc.engine
        self.assertEqual(self.svc.load_options_set(self.other.name, {"HY4_PP": True}), {"HY4_PP": True})
        self.assertIs(self.svc.engine, old)
        self.assertEqual(self.spawned, [])
        self.svc.swap_now(self.other.name)
        self.assertEqual(self.spawned[-1][1].get("HY4_PP"), "1")
        self.assertEqual(self.svc._load_options, {"HY4_PP": True})

    def test_options_set_refuses_what_the_model_cannot_do(self):
        """The different-model path gets the same two checks: a model without a tower is the request's 400 here,
        before any switch - and nothing is remembered for it."""
        with self.assertRaises(ValueError):
            self.svc.load_options_set(self.other.name, {"vision": True})
        self.assertEqual(self.svc._load_options_map, {})
        self.assertEqual(self.spawned, [])


class Rollback(Harness):
    def test_failed_vision_reload_rebuilds_the_old_vision_from_the_remembered_set(self):
        """Vision on disk, then a working state with it off: a reload back on that fails must put the old text-only
        engine back with vision off - not re-enable the encoder the on-disk config would have spawned."""
        self.svc.load_options_apply({"vision": True})
        self.assertIsNotNone(self.svc.vision)
        self.svc.load_options_apply({"vision": False})
        self.assertIsNone(self.svc.vision)
        running = self.svc.engine
        self.spawn_error = RuntimeError("the engine did not start")
        with self.assertRaises(SV.JobError) as cm:
            self.svc.load_options_apply({"vision": True})
        self.assertEqual(cm.exception.status, 503)
        self.assertIs(self.svc.engine, running)
        self.assertEqual(self.svc._load_options, {"vision": False})
        self.assertIsNone(self.svc.vision)
        self.assertFalse(self.svc.load_options_loaded()["vision"])

    def test_failed_vision_off_reload_rebuilds_the_old_vision_from_the_remembered_set(self):
        """Vision_off on disk, then a working state with vision on: a reload back off that fails must put the old
        visual engine back with its encoder - not drop it because the on-disk config says vision_off."""
        cfg = json.loads(self.cfg.read_text())
        cfg["vision_off"] = cfg.pop("vision")
        self.cfg.write_text(json.dumps(cfg))
        self.svc.load_options_apply({"vision": False})                  # (matches the on-disk default: no reload)
        self.svc.load_options_apply({"vision": True})
        self.assertIsNotNone(self.svc.vision)
        running = self.svc.engine
        self.spawn_error = RuntimeError("the engine did not start")
        with self.assertRaises(SV.JobError):
            self.svc.load_options_apply({"vision": False})
        self.assertIs(self.svc.engine, running)
        self.assertEqual(self.svc._load_options, {"vision": True})
        self.assertIsNotNone(self.svc.vision)
        self.assertTrue(self.svc.load_options_loaded()["vision"])


def qwen4_cfg(d: Path, name="maya-qwen4-maya-xs.json", models_dir: Path | None = None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    weights = models_dir or d
    cfg = {"exe": "/b/maya-qwen4moe", "args": ["--gguf", str(weights / "Qwen4" / "model.gguf")],
           "model_name": "qwen4-35b-a3b", "backend": "cpu", "vision": {"mmproj": "/v/mmproj.gguf"},
           "installer": {"family": "qwen4moe", "models_dir": str(weights), "written": "2026-12-13 10:00"}}
    p = d / name
    p.write_text(json.dumps(cfg, indent=1))
    return p


class LoraHotSwap(Harness):
    """A Qwen4 model: changing only `lora` sends the engine's LORA control line under the FIFO instead of respawning."""

    def setUp(self):
        super().setUp()
        self.models = self.d / "models"
        self.qcfg = qwen4_cfg(self.d / "configs", models_dir=self.models)
        self.svc.config_path = str(self.qcfg)
        self.svc.engine.info = {}
        self.adapters = self.models / "LPFchan"
        self.adapters.mkdir(parents=True)
        self.a = self.adapters / "a.gguf"
        self.b = self.adapters / "b.gguf"
        self.a.write_bytes(b"adapter a")
        self.b.write_bytes(b"adapter b")

    def test_hot_swap_and_unload_without_a_respawn(self):
        old = self.svc.engine
        self.assertEqual(self.svc.load_options_apply({"lora": str(self.a)}), {"lora": str(self.a)})
        self.assertIs(self.svc.engine, old)
        self.assertEqual(self.spawned, [])
        self.assertEqual(old.commands, [f"LORA {self.a}"])
        self.assertEqual(old.info.get("lora"), 1)

        # the same file again is a no-op
        self.svc.load_options_apply({"lora": str(self.a)})
        self.assertEqual(old.commands, [f"LORA {self.a}"])

        self.svc.load_options_apply({"lora": str(self.b)})
        self.assertEqual(old.commands, [f"LORA {self.a}", f"LORA {self.b}"])

        self.assertEqual(self.svc.load_options_apply({"lora": ""}), {"lora": ""})
        self.assertEqual(old.commands, [f"LORA {self.a}", f"LORA {self.b}", "LORA OFF"])
        self.assertIsNone(old.info.get("lora"))
        self.assertEqual(self.spawned, [])

    def test_paths_outside_the_models_folders_are_refused(self):
        outside = self.d / "outside.gguf"
        outside.write_bytes(b"adapter")
        link = self.adapters / "escape.gguf"
        link.symlink_to(outside)
        for bad in (str(outside), "../outside.gguf", str(link), str(self.adapters / "missing.gguf"),
                    str(self.a) + ".txt", "~maya_no_such_user/adapter.gguf"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.svc.load_options_apply({"lora": bad})
        self.assertEqual(self.svc.engine.commands, [])
        self.assertEqual(self.svc._load_options, {})

    def test_a_path_relative_to_the_models_folder_resolves(self):
        self.assertEqual(self.svc.load_options_apply({"lora": "LPFchan/a.gguf"}), {"lora": "LPFchan/a.gguf"})
        self.assertEqual(self.svc.engine.commands, [f"LORA {self.a}"])

    def test_maya_models_dirs_extends_the_allowed_folders(self):
        mount = self.d / "mount" / "models"
        extra = mount / "LPFchan" / "Qwen4-35B-A3B-Multilingual-Fix-LoRA"
        extra.mkdir(parents=True)
        adapter = extra / "fix.gguf"
        adapter.write_bytes(b"adapter")
        with mock.patch.dict("os.environ", {"MAYA_MODELS_DIRS": str(mount)}):
            for rel in ("LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA/fix.gguf",
                        "models/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA/fix.gguf"):
                self.assertEqual(
                    self.svc.load_options_apply({"lora": rel}), {"lora": rel})
            self.assertEqual(self.svc.engine.commands, [f"LORA {adapter}"])
            outside = self.d / "outside.gguf"
            outside.write_bytes(b"adapter")
            with self.assertRaises(ValueError):
                self.svc.load_options_apply({"lora": str(outside)})

    def test_lora_false_leaves_the_loaded_adapter_in_the_slot(self):
        self.svc.load_options_apply({"lora": str(self.a)})
        self.assertEqual(self.svc.load_options_apply({"lora": False}), {"lora": False})
        self.assertEqual(self.svc.engine.commands, [f"LORA {self.a}"])
        self.assertEqual(self.svc.engine.info.get("lora"), 1)

    def test_lora_true_for_another_model_checks_the_targets_adapter_not_the_running_slot(self):
        other_qwen = qwen4_cfg(self.d / "configs", name="maya-qwen4-other.json", models_dir=self.models)
        self.svc.load_options_apply({"lora": str(self.a)})       # the running model has a slot adapter; its cfg has none
        with self.assertRaises(ValueError):
            self.svc.load_options_set(other_qwen.name, {"lora": True})
        data = json.loads(other_qwen.read_text())
        data["lora"] = {"file": str(self.a), "default": False}
        other_qwen.write_text(json.dumps(data))
        self.assertEqual(self.svc.load_options_set(other_qwen.name, {"lora": True}), {"lora": True})

    def test_non_qwen4_model_refuses_lora_options(self):
        self.svc.config_path = str(self.cfg)           # the GLM fixture
        with self.assertRaises(ValueError) as cm:
            self.svc.load_options_apply({"lora": str(self.a)})
        self.assertIn("lora", str(cm.exception))
        self.assertEqual(self.svc.engine.commands, [])
        self.assertEqual(self.svc._load_options_map, {})

    def test_a_failed_swap_keeps_the_previous_adapter_and_options(self):
        self.svc.load_options_apply({"lora": str(self.a)})
        self.svc.engine.command_error = "lora: the table does not fit"
        with self.assertRaises(SV.JobError) as cm:
            self.svc.load_options_apply({"lora": str(self.b)})
        self.assertEqual(cm.exception.status, 422)
        self.assertEqual(self.svc.engine.commands, [f"LORA {self.a}", f"LORA {self.b}"])
        self.assertEqual(self.svc._load_options, {"lora": str(self.a)})
        self.assertEqual(self.svc.engine.info.get("lora"), 1)

    def test_a_reload_for_another_option_spawns_with_the_requested_adapter(self):
        self.svc.load_options_apply({"HY4_PP": True, "lora": str(self.a)})
        self.assertEqual(len(self.spawned), 1)
        args = self.spawned[0][0]["args"]
        self.assertIn("--lora", args)
        self.assertEqual(args[args.index("--lora") + 1], str(self.a))
        self.assertEqual(args[args.index("--lora-default") + 1], "off")
        self.assertEqual(self.svc.engine.commands, [])

    def test_an_unloaded_engine_spawns_with_the_adapter_instead_of_a_pipe_command(self):
        self.svc.engine.alive = lambda: False
        self.svc.load_options_apply({"lora": str(self.a)})
        self.assertEqual(self.svc.engine.commands, [])
        self.assertEqual(len(self.spawned), 1)
        args = self.spawned[0][0]["args"]
        self.assertEqual(args[args.index("--lora") + 1], str(self.a))


class VisionAndContext(Harness):
    def setUp(self):
        super().setUp()
        self.qcfg = qwen4_cfg(self.d / "configs")
        data = json.loads(self.qcfg.read_text())
        data["backend"] = "cuda"
        data["args"] += ["--mmproj", "/v/mmproj.gguf", "--ctx", "131072"]
        self.qcfg.write_text(json.dumps(data, indent=1))
        self.svc.config_path = str(self.qcfg)
        self.svc.engine.max_context = 131072
        self.svc.engine.info = {"vision": "mmproj", "vision_on": "cpu"}

    def test_gpu_and_ctx_size_respawn_with_strict_flags_without_touching_disk(self):
        before = self.qcfg.read_text()
        desired = self.svc.load_options_apply({"vision-device": "gpu", "ctx-size": 32768})
        self.assertEqual(desired, {"vision-device": "gpu", "ctx-size": 32768})
        self.assertEqual(len(self.spawned), 1)
        args = self.spawned[0][0]["args"]
        self.assertEqual(M.flag(args, "--vision-gpu"), "on")
        self.assertEqual(M.flag(args, "--vision-gpu-strict"), "on")
        self.assertEqual(M.flag(args, "--max-context"), "32768")
        self.assertNotIn("--ctx", args)
        self.assertEqual(self.spawned[0][1].get("MAYA_Q4_VISION_GPU"), "on")
        self.assertEqual(self.qcfg.read_text(), before)            # in-memory only

        # once loaded, the same request is a no-op
        self.svc.load_options_apply({"vision-device": "gpu", "ctx-size": 32768})
        self.assertEqual(len(self.spawned), 1)

        # switching back to cpu and a smaller context respawns without strict reservation
        self.svc.load_options_apply({"vision-device": "cpu", "ctx-size": 8192})
        self.assertEqual(len(self.spawned), 2)
        args = self.spawned[1][0]["args"]
        self.assertEqual(M.flag(args, "--vision-gpu"), "off")
        self.assertNotEqual(M.flag(args, "--vision-gpu-strict"), "on")
        self.assertEqual(M.flag(args, "--max-context"), "8192")

    def test_vision_false_keeps_the_remembered_device_without_reserving_vram(self):
        self.svc.load_options_apply({"vision": False, "vision-device": "gpu", "ctx-size": 16384})
        args = self.spawned[-1][0]["args"]
        self.assertEqual(M.flag(args, "--max-context"), "16384")
        self.assertNotEqual(M.flag(args, "--vision-gpu-strict"), "on")
        self.assertEqual(self.svc._load_options["vision-device"], "gpu")

    def test_ctx_size_bounds_are_checked_before_teardown(self):
        old = self.svc.engine
        for bad in (1024, 1):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as cm:
                self.svc.load_options_apply({"ctx-size": bad})
            self.assertIn("ctx-size", str(cm.exception))
        self.assertIs(self.svc.engine, old)
        self.assertEqual((self.spawned, self.svc._load_options_map), ([], {}))

    def test_gpu_device_requires_cuda_backend_and_mmproj(self):
        # a family with neither Qwen4's in-engine tower nor GLM's external encoder
        self.svc.config_path = str(self.other)
        with self.assertRaises(ValueError):
            self.svc.load_options_apply({"vision-device": "gpu"})
        # CPU-only Qwen4 build/config
        cpu_q = qwen4_cfg(self.d / "cpu", name="maya-qwen4-cpu.json")
        self.svc.config_path = str(cpu_q)
        with self.assertRaises(ValueError):
            self.svc.load_options_apply({"vision-device": "gpu"})
        # CUDA Qwen4 without --mmproj
        data = json.loads(cpu_q.read_text())
        data["backend"] = "cuda"
        cpu_q.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.svc.load_options_apply({"vision-device": "gpu"})
        # CUDA Qwen4 with --repeatable (the engine keeps the CPU tower under --repeatable)
        data["args"] += ["--mmproj", "/v/mmproj.gguf", "--repeatable"]
        cpu_q.write_text(json.dumps(data))
        with self.assertRaises(ValueError) as cm:
            self.svc.load_options_apply({"vision-device": "gpu"})
        self.assertIn("repeatable", str(cm.exception))
        self.assertEqual((self.spawned, self.svc._load_options_map), ([], {}))

    def test_unsupported_family_refuses_ctx_size(self):
        self.svc.config_path = str(self.other)
        with self.assertRaises(ValueError) as cm:
            self.svc.load_options_apply({"ctx-size": 8192})
        self.assertIn("ctx-size", str(cm.exception))
        self.assertEqual((self.spawned, self.svc._load_options_map), ([], {}))

    def test_a_failed_strict_reload_rolls_back_to_the_previous_engine_and_options(self):
        running = self.svc.engine
        self.spawn_error = RuntimeError("too little free VRAM")
        with self.assertRaises(SV.JobError) as cm:
            self.svc.load_options_apply({"vision-device": "gpu", "ctx-size": 65536})
        self.assertEqual(cm.exception.status, 503)
        self.assertIs(self.svc.engine, running)
        self.assertEqual(running.restarts, 1)
        self.assertEqual(self.svc._load_options, {})


class GlmVision(Harness):
    def setUp(self):
        super().setUp()
        data = json.loads(self.cfg.read_text())
        data["backend"] = "cuda"
        data["vision"].update({"exe": "/b/maya-vision", "model": "/v/vocab.gguf", "gpu": False})
        self.cfg.write_text(json.dumps(data, indent=1))

    def test_gpu_device_respawns_with_resident_strict_encoder_and_cap(self):
        before = self.cfg.read_text()
        desired = self.svc.load_options_apply({"vision-device": "gpu", "vision-max-tokens": 2048})
        self.assertEqual(desired, {"vision-device": "gpu", "vision-max-tokens": 2048})
        self.assertEqual(len(self.spawned), 1)
        vcfg = self.spawned[0][0]["vision"]
        self.assertIs(vcfg["gpu"], True)
        self.assertIs(vcfg["resident"], True)
        self.assertIs(vcfg["strict"], True)
        self.assertEqual(vcfg["max_tokens"], 2048)
        self.assertEqual(self.cfg.read_text(), before)               # in-memory only

        # once loaded with a matching encoder, the same request is a no-op
        self.svc.vision = SV.Vision(vcfg, start=False)
        self.svc.load_options_apply({"vision-device": "gpu", "vision-max-tokens": 2048})
        self.assertEqual(len(self.spawned), 1)

        # switching back to cpu drops the strict reservation and the GPU flag, keeping the cap
        self.svc.load_options_apply({"vision-device": "cpu"})
        self.assertEqual(len(self.spawned), 2)
        vcfg = self.spawned[1][0]["vision"]
        self.assertIs(vcfg["gpu"], False)
        self.assertNotIn("strict", vcfg)
        self.assertNotIn("resident", vcfg)
        self.assertEqual(vcfg["max_tokens"], 2048)

    def test_vision_false_remembers_device_and_cap_without_strict_mode(self):
        opts = {"vision-device": "gpu", "vision-max-tokens": 1024, "vision": False}
        self.svc.load_options_apply(opts)
        cfg = self.spawned[-1][0]
        self.assertNotIn("vision", cfg)
        self.assertIs(cfg["vision_off"]["gpu"], True)
        self.assertNotIn("strict", cfg["vision_off"])
        self.assertEqual(cfg["vision_off"]["max_tokens"], 1024)
        self.assertEqual(self.svc._load_options["vision-device"], "gpu")

        # the same request again matches the loaded state: no second text-only reload
        self.svc.load_options_apply(opts)
        self.assertEqual(len(self.spawned), 1)

        self.svc.load_options_apply({"vision": True})
        vcfg = self.spawned[-1][0]["vision"]
        self.assertIs(vcfg["gpu"], True)
        self.assertIs(vcfg["strict"], True)
        self.assertEqual(vcfg["max_tokens"], 1024)

    def test_gpu_device_preserves_a_pinned_card(self):
        data = json.loads(self.cfg.read_text())
        data["vision"]["gpu"] = 1
        self.cfg.write_text(json.dumps(data, indent=1))
        self.svc.load_options_apply({"vision-device": "gpu"})
        vcfg = self.spawned[-1][0]["vision"]
        self.assertIsNot(type(vcfg["gpu"]), bool)
        self.assertEqual(vcfg["gpu"], 1)
        self.assertIs(vcfg["resident"], True)
        self.assertIs(vcfg["strict"], True)

    def test_glm_device_and_cap_validation_before_teardown(self):
        old = self.svc.engine
        # Qwen4 does not take vision-max-tokens
        self.svc.config_path = str(qwen4_cfg(self.d / "configs"))
        with self.assertRaises(ValueError) as cm:
            self.svc.load_options_apply({"vision-max-tokens": 2048})
        self.assertIn("vision-max-tokens", str(cm.exception))
        # GLM without an encoder, or without CUDA
        for mutate, needle in (
                (lambda d: d.pop("vision"), "encoder"),
                (lambda d: d.update(backend="cpu"), "CUDA")):
            data = json.loads(self.cfg.read_text())
            mutate(data)
            bad = self.d / "bad.json"
            bad.write_text(json.dumps(data))
            self.svc.config_path = str(bad)
            with self.subTest(needle=needle), self.assertRaises(ValueError) as cm:
                self.svc.load_options_apply({"vision-device": "gpu"})
            self.assertIn(needle, str(cm.exception))
        self.assertIs(self.svc.engine, old)
        self.assertEqual((self.spawned, self.svc._load_options_map), ([], {}))

    def test_a_failed_strict_encoder_start_rolls_back_with_503(self):
        running = self.svc.engine
        self.spawn_error = RuntimeError("the vision encoder did not start")
        with self.assertRaises(SV.JobError) as cm:
            self.svc.load_options_apply({"vision-device": "gpu", "vision-max-tokens": 4096})
        self.assertEqual(cm.exception.status, 503)
        self.assertIs(self.svc.engine, running)
        self.assertEqual(self.svc._load_options, {})

    def test_ctx_size_respawns_with_max_context_in_memory_only(self):
        before = self.cfg.read_text()
        self.svc.engine.max_context = 131072
        desired = self.svc.load_options_apply({"ctx-size": 65536})
        self.assertEqual(desired, {"ctx-size": 65536})
        self.assertEqual(len(self.spawned), 1)
        self.assertEqual(M.flag(self.spawned[0][0]["args"], "--max-context"), "65536")
        self.assertEqual(self.cfg.read_text(), before)               # in-memory only

        # once loaded with that context (READY reports it), the same request is a no-op
        self.svc.engine.max_context = 65536
        self.svc.load_options_apply({"ctx-size": 65536})
        self.assertEqual(len(self.spawned), 1)

        # a smaller context beside resident GPU vision keeps both overrides sticky
        self.svc.load_options_apply({"ctx-size": 32768, "vision-device": "gpu", "vision-max-tokens": 2048})
        self.assertEqual(len(self.spawned), 2)
        cfg = self.spawned[1][0]
        self.assertEqual(M.flag(cfg["args"], "--max-context"), "32768")
        self.assertIs(cfg["vision"]["strict"], True)

        # omitting ctx-size leaves it unchanged while another key reloads
        self.svc.load_options_apply({"vision-max-tokens": 1024})
        self.assertEqual(len(self.spawned), 3)
        cfg = self.spawned[2][0]
        self.assertEqual(M.flag(cfg["args"], "--max-context"), "32768")
        self.assertEqual(cfg["vision"]["max_tokens"], 1024)

    def test_ctx_size_bounds_are_checked_before_teardown(self):
        old = self.svc.engine
        self.svc.trained_context = 1048576
        for bad in (512, 1048577):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as cm:
                self.svc.load_options_apply({"ctx-size": bad})
            self.assertIn("ctx-size", str(cm.exception))
        self.assertIs(self.svc.engine, old)
        self.assertEqual((self.spawned, self.svc._load_options_map), ([], {}))

        # the native 1M ceiling itself is accepted
        self.svc.load_options_apply({"ctx-size": 1048576})
        self.assertEqual(len(self.spawned), 1)

    def test_a_failed_ctx_size_reload_rolls_back_with_503(self):
        running = self.svc.engine
        self.spawn_error = RuntimeError("too little free VRAM")
        with self.assertRaises(SV.JobError) as cm:
            self.svc.load_options_apply({"ctx-size": 262144, "vision-device": "gpu"})
        self.assertEqual(cm.exception.status, 503)
        self.assertIs(self.svc.engine, running)
        self.assertEqual(running.restarts, 1)
        self.assertEqual(self.svc._load_options, {})


class Loaded(Harness):
    def test_the_loaded_state_reads_the_engine_spawn_and_the_tower(self):
        """The compare's "loaded" side: vision from the Service's encoder or the engine's own tower (INFO vision=off
        is none), HY4_PP from the environment the engine was spawned with."""
        self.assertEqual(self.svc.load_options_loaded(),
                         {"vision": False, "HY4_PP": None, "lora": None,
                          "vision-device": "cpu", "vision-device-strict": False, "ctx-size": 32768,
                          "vision-max-tokens": None})
        self.svc.engine.spawn = ("maya", ["--serve"], None, None, {"HY4_PP": "1"})
        self.assertEqual(self.svc.load_options_loaded()["HY4_PP"], "1")
        self.svc.engine.info = {"vision": "hy4"}
        self.assertTrue(self.svc.load_options_loaded()["vision"])
        self.svc.engine.info = {"vision": "off"}
        self.assertFalse(self.svc.load_options_loaded()["vision"])
        self.svc.vision = object()
        self.assertTrue(self.svc.load_options_loaded()["vision"])       # (the server-side encoder counts too)

    def test_the_config_a_load_spawns_carries_the_options(self):
        """The overridden config: HY4_PP in its env (child_env exports it both names' spellings as they are), vision
        flipped by the family's own switch - the input config is not changed."""
        cfg = M.read(self.cfg)
        out = self.svc.load_options_cfg(cfg, {"HY4_PP": True, "vision": False})
        self.assertEqual(out["env"]["HY4_PP"], "1")
        self.assertEqual(out["env"]["HY4_VISION"], "0")               # (maya-hy4 reads it as --vision's default)
        self.assertNotIn("vision", out)
        self.assertIn("vision_off", out)
        self.assertEqual(cfg, M.read(self.cfg))                       # (the config on disk as it was)
        self.assertNotIn("HY4_PP", cfg.get("env") or {})


if __name__ == "__main__":
    unittest.main()
