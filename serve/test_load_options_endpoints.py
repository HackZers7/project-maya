"""serve/test_load_options_endpoints.py - the request field "load-options" at the HTTP seam: the three accepting
routes validate it before any action, converge the running model synchronously, and leave the other routes untouched.
Against the mock engine and the two-config fixture, no GPU.

    python -m unittest serve.test_load_options_endpoints -v
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import model_api, server as SV  # noqa: E402
from serve.test_load_options_service import SpawnEngine, qwen4_cfg  # noqa: E402
from serve.test_models import Served, glm_cfg, hy4_cfg  # noqa: E402


class Endpoints(Served):
    """The real HTTP server over the fixture's config and its installed alternative.  The engine is the service
    test's SpawnEngine (it remembers the environment it was started with), and the two swap factories record every
    load the endpoint triggers - so a synchronous reload is visible in the request's own answer, not later."""

    def setUp(self):
        super().setUp()
        self.svc.model_management = True
        self.svc.start_args = argparse.Namespace(engine="maya", fit_max_tokens=False, idle_unload=None,
                                                  api_key="", mcp_config=None)
        self.engine = SpawnEngine(self.svc.tok, "\n\nhello")
        self.svc.engine = self.engine
        self.run_name = model_api.public_name(self.cfg)
        self.other_name = model_api.public_name(self.other)
        self.spawned = []
        self.spawn_failure = None

        def parts(a, cfg, config):
            return SimpleNamespace(tok=self.svc.tok, template=self.svc.template, cfg=cfg, sampling_defaults={},
                                   start_unloaded=False, mixed=None,
                                   make_vision=lambda eng: None,   # the mock answers text: no encoder to drive
                                   engine_env=SV.child_env(cfg), config_path=str(Path(config).resolve()),
                                   shared={}, shared_path=str(config) + ".shared",
                                   savings=SV.savings.Ledger(SV.savings.ledger_path(config), config.name,
                                                             cfg.get("model_name") or "", ""))

        def engine(cfg, parts, defer=False):
            self.spawned.append((cfg, dict(parts.engine_env)))
            if self.spawn_failure is not None:
                raise self.spawn_failure
            return SpawnEngine(self.svc.tok, "\n\nreloaded", env=parts.engine_env, args=cfg.get("args"))

        for attr, fn in (("maya_parts", parts), ("maya_engine", engine)):
            patcher = mock.patch.object(SV, attr, side_effect=fn)
            patcher.start()
            self.addCleanup(patcher.stop)


class ModelsLoad(Endpoints):
    def test_invalid_options_are_a_400_before_anything_changes(self):
        for bad in ({"bogus": True}, {"HY4_PP": 1}, 7):
            with self.subTest(bad=bad):
                old = self.svc.engine
                s, b = self.req("POST", "/models/load", {"load-options": bad})
                self.assertEqual(s, 400, b)
                self.assertIn("load-options", json.dumps(b))
                self.assertIs(self.svc.engine, old)
                self.assertEqual(self.spawned, [])

    def test_a_matching_request_records_the_set_without_a_respawn(self):
        old = self.svc.engine
        s, b = self.req("POST", "/models/load", {"load-options": {"HY4_PP": False}})
        self.assertEqual((s, b["status"]["value"]), (200, "loaded"), b)
        self.assertIs(self.svc.engine, old)
        self.assertEqual(self.spawned, [])
        self.assertEqual(self.svc._load_options, {"HY4_PP": False})

    def test_the_running_model_reloads_before_the_answer(self):
        old = self.svc.engine
        s, b = self.req("POST", "/models/load", {"load-options": {"HY4_PP": True}})
        self.assertEqual((s, b["status"]["value"]), (200, "loaded"), b)
        self.assertIsNot(self.svc.engine, old)
        self.assertEqual(len(self.spawned), 1)                  # (already loaded when the client got the answer)
        self.assertEqual(self.spawned[0][1].get("HY4_PP"), "1")
        self.assertEqual(self.svc._load_options, {"HY4_PP": True})

    def test_another_model_swaps_with_its_options_in_the_same_answer(self):
        s, b = self.req("POST", "/models/load", {"model": self.other_name, "load-options": {"HY4_PP": True}})
        self.assertEqual((s, b["status"]["value"]), (200, "loaded"), b)
        self.assertEqual(len(self.spawned), 1)
        self.assertEqual(self.spawned[0][1].get("HY4_PP"), "1")
        self.assertEqual(Path(self.svc.config_path).name, self.other.name)
        self.assertEqual(self.svc._load_options_map[self.other.name], {"HY4_PP": True})

    def test_a_failed_swap_restores_the_targets_remembered_options(self):
        """A remembered set for the other model stays the pre-request one when its spawn fails: the model that ran
        keeps serving, and a later switch to the target must still use the set it had before the failed 503."""
        self.svc.load_options_set(self.other.name, {"HY4_PP": False})
        before = dict(self.svc._load_options_map)
        self.spawn_failure = RuntimeError("the engine did not start")
        s, b = self.req("POST", "/models/load", {"model": self.other_name, "load-options": {"HY4_PP": True}})
        self.assertEqual(s, 503, b)
        self.assertIs(self.svc.engine, self.engine)
        self.assertEqual(Path(self.svc.config_path).name, self.cfg.name)
        self.assertEqual(self.svc._load_options_map, before)

    def test_a_refused_swap_restores_the_targets_remembered_options(self):
        """The 409 branch too: a swap refused before it starts leaves no half-remembered options on the target."""
        self.svc.load_options_set(self.other.name, {"HY4_PP": False})
        before = dict(self.svc._load_options_map)
        with mock.patch.object(self.svc, "swap_now", side_effect=ValueError("the other model is busy")):
            s, b = self.req("POST", "/models/load", {"model": self.other_name, "load-options": {"HY4_PP": True}})
        self.assertEqual(s, 409, b)
        self.assertEqual(self.svc._load_options_map, before)
        self.assertEqual(self.spawned, [])

    def test_a_no_op_waits_for_engine_readiness_before_answering(self):
        """A load-options request starts from an engine that has not reported READY: the answer waits for the start
        and only then says loaded, just as a field-less load does (the no-op itself spawns nothing)."""
        ready = mock.patch.object(self.svc, "engine_ready", return_value=False)
        started = []
        ensure = mock.patch.object(self.svc, "ensure_engine",
                                   side_effect=lambda: started.append(True))
        with ready, ensure:
            s, b = self.req("POST", "/models/load", {"load-options": {"HY4_PP": False}})
        self.assertEqual((s, b["status"]["value"]), (200, "loaded"), b)
        self.assertEqual(started, [True])
        self.assertEqual(self.spawned, [])

    def test_a_no_op_with_no_free_fifo_place_is_a_503(self):
        """Waiting for readiness takes a FIFO place: with none free the options load reports 503, not loaded."""
        with mock.patch.object(self.svc, "engine_ready", return_value=False), \
             mock.patch.object(self.svc.fifo, "acquire", return_value=False):
            s, b = self.req("POST", "/models/load", {"load-options": {"HY4_PP": False}})
        self.assertEqual(s, 503, b)
        self.assertIn("no free place", b["error"]["message"])

    def test_a_no_op_whose_engine_does_not_start_is_a_503(self):
        with mock.patch.object(self.svc, "engine_ready", return_value=False), \
             mock.patch.object(self.svc, "ensure_engine", side_effect=RuntimeError("the engine did not start")):
            s, b = self.req("POST", "/models/load", {"load-options": {"HY4_PP": False}})
        self.assertEqual(s, 503, b)
        self.assertIn("did not start", b["error"]["message"])

    def test_a_failed_reload_is_a_5xx_with_the_old_state_back(self):
        self.spawn_failure = RuntimeError("the engine did not start")
        s, b = self.req("POST", "/models/load", {"load-options": {"HY4_PP": True}})
        self.assertEqual(s, 503, b)
        self.assertEqual(b["error"]["type"], "server_error")
        self.assertIn("did not start", b["error"]["message"])
        self.assertEqual(self.svc._load_options_map, {})
        self.assertEqual(self.engine.restarts, 1)


class ModelsUnload(Endpoints):
    def test_the_field_is_ignored_even_when_malformed(self):
        """/models/unload never accepted load-options: a bad key, a bad value or a non-object stay ignored."""
        for options in ({"bogus": True}, {"HY4_PP": 1}, 7):
            with self.subTest(options=options):
                s, b = self.req("POST", "/models/unload", {"load-options": options})
                self.assertEqual((s, b["status"]["value"]), (200, "unloaded"), b)
        self.assertEqual((self.spawned, self.svc._load_options_map), ([], {}))
        self.assertIs(self.svc.engine, self.engine)


class ChatCompletions(Endpoints):
    MESSAGES = [{"role": "user", "content": "hi"}]

    def post(self, **extra):
        return self.req("POST", "/v1/chat/completions", {"messages": self.MESSAGES, **extra})

    def test_bad_options_are_a_400_without_a_reload(self):
        for bad in ({"bogus": True}, {"HY4_PP": "true"}, []):
            with self.subTest(bad=bad):
                s, b = self.post(**{"load-options": bad})
                self.assertEqual(s, 400, b)
                self.assertIn("load-options", json.dumps(b))
        self.assertEqual(self.spawned, [])

    def test_no_options_does_not_change_the_answer_or_the_engine(self):
        old = self.svc.engine
        s, plain = self.post()
        self.assertEqual(s, 200, plain)
        self.assertIs(self.svc.engine, old)
        s, b = self.post()
        self.assertEqual(s, 200, b)
        self.assertEqual((b["choices"], b["usage"]), (plain["choices"], plain["usage"]))
        self.assertEqual((self.spawned, self.svc._load_options_map), ([], {}))

    def test_a_divergent_request_reloads_before_it_runs(self):
        old = self.svc.engine
        s, b = self.post(**{"load-options": {"HY4_PP": True}})
        self.assertEqual(s, 200, b)
        self.assertIsNot(self.svc.engine, old)
        self.assertEqual(len(self.spawned), 1)
        self.assertEqual(self.spawned[0][1].get("HY4_PP"), "1")
        self.assertEqual(self.svc._load_options, {"HY4_PP": True})
        self.assertEqual(self.post(**{"load-options": {"HY4_PP": True}})[0], 200)
        self.assertEqual(len(self.spawned), 1)                  # (the second ask is a no-op)

    def test_the_field_is_popped_before_translation(self):
        seen = []
        real = SV.openai_to_messages

        def spy(req, **kw):
            seen.append(dict(req))
            return real(req, **kw)

        with mock.patch.object(SV, "openai_to_messages", side_effect=spy):
            s, b = self.post(**{"load-options": {"HY4_PP": True}})
        self.assertEqual(s, 200, b)
        self.assertTrue(seen)
        self.assertTrue(all("load-options" not in req for req in seen))
        self.assertNotIn("load-options", json.dumps(b))

    def test_convergence_precedes_the_requests_fifo_place(self):
        """A held FIFO place must not deadlock the reload (which needs every place itself)."""
        self.assertTrue(self.svc.fifo.acquire(blocking=False))
        out = {}

        def call():
            out["answer"] = self.post(**{"load-options": {"HY4_PP": True}})

        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        time.sleep(0.2)
        self.svc.fifo.release()
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive(), "the reload waited on a FIFO place the request already held")
        self.assertEqual(out["answer"][0], 200, out.get("answer"))
        self.assertEqual(len(self.spawned), 1)

    def test_conflicting_options_are_a_400_before_teardown(self):
        self.svc.config_path = str(hy4_cfg(self.d))
        old = self.svc.engine
        s, b = self.post(**{"load-options": {"vision": True, "HY4_PP": True}})
        self.assertEqual(s, 400, b)
        self.assertIn("vision", json.dumps(b))
        self.assertIn("HY4_PP", json.dumps(b))
        self.assertIs(self.svc.engine, old)
        self.assertEqual(self.spawned, [])

    def test_vision_for_a_model_without_a_tower_is_a_400(self):
        self.svc.config_path = str(self.other)
        old = self.svc.engine
        s, b = self.post(**{"load-options": {"vision": True}})
        self.assertEqual(s, 400, b)
        self.assertIn("vision", json.dumps(b))
        self.assertIs(self.svc.engine, old)
        self.assertEqual(self.spawned, [])


class Qwen4VisionAndContext(Endpoints):
    MESSAGES = [{"role": "user", "content": "hi"}]

    def setUp(self):
        super().setUp()
        self.qcfg = qwen4_cfg(self.d / "configs", models_dir=self.d / "models")
        data = json.loads(self.qcfg.read_text())
        data["backend"] = "cuda"
        data["args"] += ["--mmproj", "/v/mmproj.gguf", "--ctx", "131072"]
        self.qcfg.write_text(json.dumps(data, indent=1))
        self.svc.config_path = str(self.qcfg)
        self.engine.max_context = 131072
        self.engine.info = {"vision": "mmproj", "vision_on": "cpu"}

    def test_chat_completions_applies_gpu_device_and_ctx_size(self):
        s, b = self.req("POST", "/v1/chat/completions",
                        {"messages": self.MESSAGES,
                         "load-options": {"vision-device": "gpu", "ctx-size": 8192}})
        self.assertEqual(s, 200, b)
        args = self.spawned[-1][0]["args"]
        self.assertIn("--vision-gpu-strict", args)
        self.assertEqual(args[args.index("--vision-gpu-strict") + 1], "on")
        self.assertEqual(args[args.index("--max-context") + 1], "8192")
        self.assertEqual(self.svc._load_options, {"vision-device": "gpu", "ctx-size": 8192})

    def test_bad_device_and_ctx_size_are_400_over_http(self):
        for bad in ({"vision-device": "auto"}, {"ctx-size": True}, {"ctx-size": 0}, {"ctx-size": 512}):
            with self.subTest(bad=bad):
                s, b = self.req("POST", "/v1/chat/completions",
                                {"messages": self.MESSAGES, "load-options": bad})
                self.assertEqual(s, 400, b)
                self.assertIn("load-options", json.dumps(b))
        self.assertEqual(self.spawned, [])


class GlmVisionOptions(Endpoints):
    MESSAGES = [{"role": "user", "content": "hi"}]

    def setUp(self):
        super().setUp()
        self.gcfg = glm_cfg(self.d / "configs", models_dir=str(self.d / "models"))
        data = json.loads(self.gcfg.read_text())
        data["backend"] = "cuda"
        data["vision"].update({"exe": "/b/maya-vision", "model": "/v/vocab.gguf", "gpu": False})
        self.gcfg.write_text(json.dumps(data, indent=1))
        self.svc.config_path = str(self.gcfg)

    def test_chat_completions_applies_resident_gpu_vision_and_cap(self):
        s, b = self.req("POST", "/v1/chat/completions",
                        {"messages": self.MESSAGES,
                         "load-options": {"vision-device": "gpu", "vision-max-tokens": 2048}})
        self.assertEqual(s, 200, b)
        vcfg = self.spawned[-1][0]["vision"]
        self.assertIs(vcfg["gpu"], True)
        self.assertIs(vcfg["resident"], True)
        self.assertIs(vcfg["strict"], True)
        self.assertEqual(vcfg["max_tokens"], 2048)
        self.assertEqual(self.svc._load_options,
                         {"vision-device": "gpu", "vision-max-tokens": 2048})

    def test_bad_vision_max_tokens_is_400_over_http(self):
        for bad in ({"vision-max-tokens": 0}, {"vision-max-tokens": True}, {"vision-max-tokens": "2048"}):
            with self.subTest(bad=bad):
                s, b = self.req("POST", "/v1/chat/completions",
                                {"messages": self.MESSAGES, "load-options": bad})
                self.assertEqual(s, 400, b)
                self.assertIn("vision-max-tokens", json.dumps(b))
        self.assertEqual(self.spawned, [])

    def test_ctx_size_applies_on_chat_completions_and_models_load(self):
        s, b = self.req("POST", "/v1/chat/completions",
                        {"messages": self.MESSAGES,
                         "load-options": {"vision-device": "gpu", "ctx-size": 65536}})
        self.assertEqual(s, 200, b)
        cfg = self.spawned[-1][0]
        self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "65536")
        self.assertIs(cfg["vision"]["strict"], True)
        self.assertEqual(self.svc._load_options, {"vision-device": "gpu", "ctx-size": 65536})

        self.engine.max_context = 65536
        s, b = self.req("POST", "/models/load", {"load-options": {"ctx-size": 131072}})
        self.assertEqual((s, b["status"]["value"]), (200, "loaded"), b)
        cfg = self.spawned[-1][0]
        self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "131072")
        self.assertIs(cfg["vision"]["gpu"], True)          # the remembered GPU device stays sticky

    def test_ctx_size_out_of_bounds_is_400_over_http(self):
        for bad in ({"ctx-size": 512}, {"ctx-size": 2097152}):
            with self.subTest(bad=bad):
                s, b = self.req("POST", "/v1/chat/completions",
                                {"messages": self.MESSAGES, "load-options": bad})
                self.assertEqual(s, 400, b)
                self.assertIn("ctx-size", json.dumps(b))
        self.assertEqual(self.spawned, [])


class LoraCompletions(Endpoints):
    """Qwen4's `lora` request field and `load-options.lora` over HTTP, without a respawn."""

    MESSAGES = [{"role": "user", "content": "hi"}]

    def setUp(self):
        super().setUp()
        self.models = self.d / "models"
        self.svc.config_path = str(qwen4_cfg(self.d / "configs", models_dir=self.models))
        self.engine.info = {}
        self.adapters = self.models / "LPFchan"
        self.adapters.mkdir(parents=True)
        self.a = self.adapters / "a.gguf"
        self.a.write_bytes(b"adapter a")
        self.sampling_seen = []
        real_gen = self.engine.generate

        def spy(ids, max_new, sampling, cancel, embeddings=None):
            self.sampling_seen.append(sampling.get("lora"))
            yield from real_gen(ids, max_new, sampling, cancel, embeddings)

        self.engine.generate = spy

    def post(self, **extra):
        return self.req("POST", "/v1/chat/completions", {"messages": self.MESSAGES, **extra})

    def test_lora_path_in_request_swaps_and_applies(self):
        s, b = self.post(lora=str(self.a))
        self.assertEqual(s, 200, b)
        self.assertEqual(self.engine.commands, [f"LORA {self.a}"])
        self.assertEqual(self.sampling_seen, [True])
        self.assertEqual(self.spawned, [])

        s, _ = self.post(lora=True)
        self.assertEqual(s, 200)
        s, _ = self.post(lora="")
        self.assertEqual(s, 200)
        self.assertEqual(self.engine.commands, [f"LORA {self.a}", "LORA OFF"])
        self.assertEqual(self.sampling_seen, [True, True, False])

    def test_load_options_lora_loads_without_applying_unless_asked(self):
        s, b = self.post(**{"load-options": {"lora": str(self.a)}})
        self.assertEqual(s, 200, b)
        self.assertEqual(self.engine.commands, [f"LORA {self.a}"])
        self.assertEqual(self.sampling_seen, [None])

    def test_lora_true_without_an_adapter_is_400(self):
        s, b = self.post(lora=True)
        self.assertEqual(s, 400, b)
        self.assertEqual(self.engine.commands, [])

    def test_an_invalid_request_body_does_not_swap_the_adapter_before_its_400(self):
        s, b = self.post(lora=str(self.a), temperature="hot")
        self.assertEqual(s, 400, b)
        self.assertEqual(self.engine.commands, [])


class Responses(Endpoints):
    def post(self, **extra):
        return self.req("POST", "/v1/responses", {"input": "hi", **extra})

    def test_bad_options_are_a_400_without_a_reload(self):
        for bad in ({"bogus": True}, {"HY4_PP": 1}, "yes"):
            with self.subTest(bad=bad):
                s, b = self.post(**{"load-options": bad})
                self.assertEqual(s, 400, b)
                self.assertIn("load-options", json.dumps(b))
        self.assertEqual(self.spawned, [])

    @staticmethod
    def stable(b):
        """The response without its generated ids: the answer a no-options request must still produce."""
        return (b["status"], b["model"],
                "".join(str(part.get("text") or "") for item in b["output"]
                        for part in (item.get("content") or []) if isinstance(part, dict)))

    def test_no_options_keeps_the_response_unchanged(self):
        old = self.svc.engine
        s, plain = self.post()
        self.assertEqual(s, 200, plain)
        self.assertIs(self.svc.engine, old)
        s, b = self.post()
        self.assertEqual(s, 200, b)
        self.assertEqual(self.stable(b), self.stable(plain))
        self.assertEqual((self.spawned, self.svc._load_options_map), ([], {}))

    def test_options_reload_before_the_answer_and_are_not_echoed(self):
        old = self.svc.engine
        s, b = self.post(**{"load-options": {"HY4_PP": True}})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["status"], "completed", b)
        self.assertIsNot(self.svc.engine, old)
        self.assertEqual(len(self.spawned), 1)
        self.assertEqual(self.spawned[0][1].get("HY4_PP"), "1")
        self.assertNotIn("load-options", json.dumps(b))
        self.assertEqual(self.post(**{"load-options": {"HY4_PP": True}})[0], 200)
        self.assertEqual(len(self.spawned), 1)

    def test_a_background_answer_is_converged_in_the_http_thread(self):
        old = self.svc.engine
        s, b = self.post(background=True, store=True, **{"load-options": {"HY4_PP": True}})
        self.assertEqual(s, 200, b)
        self.assertIn(b["status"], ("queued", "in_progress"), b)
        self.assertIsNot(self.svc.engine, old)
        self.assertEqual(len(self.spawned), 1)               # (before the worker could have done anything)
        self.assertEqual(self.spawned[0][1].get("HY4_PP"), "1")
        self.assertNotIn("load-options", json.dumps(b))
        for _ in range(100):                                  # let the worker finish before the server closes
            _, done = self.req("GET", "/v1/responses/" + b["id"])
            if done["status"] in ("completed", "failed"):
                break
            time.sleep(0.02)

    def test_background_convergence_precedes_the_fifo_place(self):
        self.assertTrue(self.svc.fifo.acquire(blocking=False))
        out = {}

        def call():
            out["answer"] = self.post(background=True, store=True, **{"load-options": {"HY4_PP": True}})

        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        time.sleep(0.2)
        self.svc.fifo.release()
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive(), "the background reload waited on a place the request already held")
        self.assertEqual(out["answer"][0], 200, out.get("answer"))
        self.assertEqual(len(self.spawned), 1)

    def test_conflicting_options_are_a_400_before_teardown(self):
        self.svc.config_path = str(hy4_cfg(self.d))
        old = self.svc.engine
        s, b = self.post(**{"load-options": {"vision": True, "HY4_PP": True}})
        self.assertEqual(s, 400, b)
        self.assertIn("vision", json.dumps(b))
        self.assertIs(self.svc.engine, old)
        self.assertEqual(self.spawned, [])


class IgnoredRoutes(Endpoints):
    """The field is not accepted on these three routes: an extra key - even a malformed one - stays ignored."""

    def test_messages_chat_and_generate_ignore_it(self):
        cases = (
            ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32},
             lambda b: (b["content"], b["usage"])),
            ("/api/chat", {"messages": [{"role": "user", "content": "hi"}], "stream": False},
             lambda b: (b["done"], b["message"]["content"])),
            ("/api/generate", {"prompt": "hi", "stream": False},
             lambda b: (b["done"], b["response"])),
        )
        for path, body, answer in cases:
            for options in ({"HY4_PP": True}, {"bogus": 1}):
                with self.subTest(path=path, options=options):
                    plain_status, plain = self.req("POST", path, body)
                    s, b = self.req("POST", path, {**body, "load-options": options})
                    self.assertEqual((s, answer(b)), (plain_status, answer(plain)), b)
                    self.assertNotIn("load-options", json.dumps(b))
        self.assertIs(self.svc.engine, self.engine)
        self.assertEqual((self.spawned, self.svc._load_options_map), ([], {}))
