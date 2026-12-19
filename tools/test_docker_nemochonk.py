"""tools/test_docker_nemochonk.py - Docker wiring for NemoChonk-Nano-95B-A7B-Preview (Maya-L).

Covers docker/build.py's nemochonk stage, docker/build.sh's engine check, and docker/start.py's
manage_nemochonk entrypoint (first-time setup, knob refresh, CPU vision, ablation, missing files).
No GPU, no Docker daemon, no network.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import maya  # noqa: E402
from serve import model_api  # noqa: E402


def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "docker" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class NemoChonkImageBuild(unittest.TestCase):
    def test_build_py_nemochonk_stage_compiles_maya_nemochonk(self):
        b = load_script("maya_docker_build", "build.py")
        with mock.patch.object(b, "in_venv", return_value=True), \
                mock.patch("setup.get_llama_cpp", return_value=ROOT / "third_party" / "llama.cpp"), \
                mock.patch.object(maya, "find_nvcc", return_value=(Path("/usr/local/cuda/bin/nvcc"), None)), \
                mock.patch.object(maya, "compile_engine", return_value={"archs": [86, 120]}) as compile_engine:
            self.assertEqual(b.main(["--stage", "nemochonk"]), 0)
        self.assertEqual(compile_engine.call_count, 1)
        self.assertEqual(compile_engine.call_args.kwargs["target"], "maya-nemochonk")
        self.assertEqual(compile_engine.call_args.args[0], [86, 120])

    def test_build_sh_checks_nemochonk_binary_and_libraries(self):
        src = (ROOT / "docker" / "build.sh").read_text(encoding="utf-8")
        self.assertIn("for e in maya maya-hy4 maya-qwen4moe maya-nemochonk; do", src)
        self.assertIn("the engines (maya, maya-hy4, maya-qwen4moe, maya-nemochonk)", src)


NC_ROOT = "/models/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF"
NC_DIRECTION = f"{NC_ROOT}/refusal-directions/NemoChonk-Nano-95B-A7B-Preview-refusal-direction.gguf"


class NemoChonkEntrypoint(unittest.TestCase):
    def setUp(self):
        self.s = load_script("maya_docker_start", "start.py")
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        tmp = Path(self._td.name)
        self.state = tmp / "state"
        self.root = tmp / "root"
        self.state.mkdir()
        self.root.mkdir()
        self.cfg = str(self.state / "maya-nemochonk-nano-95b.json")
        self._real_isdir = self.s.os.path.isdir
        self._real_isfile = self.s.os.path.isfile
        self._patches = [
            mock.patch.object(self.s, "STATE", str(self.state)),
            mock.patch.object(self.s, "ROOT", str(self.root)),
            mock.patch.dict(self.s.env, {
                "MAYA_MODEL": "qwen4-35b-a3b",
                "MAYA_PORT": "8080",
                "MAYA_IDLE_UNLOAD_S": "900",
                "MAYA_VISION": "yes",
                "MAYA_VISION_THREADS": "8",
                "MAYA_NC_GPUS": "0,1",
                "MAYA_NC_CONTEXT": "524288",
                "MAYA_NC_KV": "f16",
                "MAYA_NC_KV_STREAMING": "auto",
                "MAYA_NC_KV_RESIDENT": "",
                "MAYA_NC_DRAFT": "mtp",
                "MAYA_NC_ABLATE": "on",
                "MAYA_NC_RAM_GB": "",
                "MAYA_NC_VISION_CPU": "yes",
                "MAYA_NC_SLOT_KEEP": "1",
                "MAYA_NC_SLOT_CAP": "4",
                "MAYA_NC_SLOT_MIB": "8192",
                "MAYA_NC_SLOT_FILE": "/data/slots/nemochonk-maya-l.ncslots",
                "MAYA_NC_SLOT_FILE_MIB": "61440",
            }, clear=True),
            mock.patch.object(self.s.os.path, "isdir", side_effect=self._fake_isdir),
            mock.patch.object(self.s.os.path, "isfile", side_effect=self._fake_isfile),
        ]
        for p in self._patches:
            p.start()
            self.addCleanup(p.stop)
        self.setup_mock = mock.patch.object(self.s, "run_setup", side_effect=self._fake_setup).start()
        self.addCleanup(self.setup_mock.stop)

    def _fake_isdir(self, path):
        if str(path).startswith(NC_ROOT):
            return True
        return self._real_isdir(path)

    def _fake_isfile(self, path):
        if str(path).startswith(NC_ROOT):
            return True
        return self._real_isfile(path)

    def _fake_setup(self, args):
        written = self.root / "maya-nemochonk-maya-l.json"
        written.write_text(json.dumps({
            "exe": "/opt/project-maya/build/maya-nemochonk",
            "backend": "cuda",
            "gpu": [0, 1],
            "args": [
                "--serve", "--backend", "cuda",
                "--model", f"{NC_ROOT}/Maya-L/NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf",
                "--max-context", "524288", "--kv", "f16", "--gpus", "0,1", "--drafting", "mtp",
                "--mmproj", f"{NC_ROOT}/vision/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf",
            ],
            "cwd": "/opt/project-maya",
            "model_name": "nemochonk-nano-95b",
            "port": 8080,
        }), encoding="utf-8")

    @staticmethod
    def _flag(args, name):
        return args[args.index(name) + 1] if name in args[:-1] else None

    def test_missing_model_skips_unless_default(self):
        with mock.patch.object(self.s.os.path, "isdir", return_value=False):
            self.s.manage_nemochonk(self.cfg)
            self.setup_mock.assert_not_called()
            self.assertFalse(Path(self.cfg).exists())
            with mock.patch.dict(self.s.env, {"MAYA_MODEL": "nemochonk-nano-95b"}):
                with self.assertRaises(SystemExit):
                    self.s.manage_nemochonk(self.cfg)
            with mock.patch.dict(self.s.env, {"MAYA_MODEL": "nemochonk-maya-l"}):
                with self.assertRaises(SystemExit):
                    self.s.manage_nemochonk(self.cfg)

    def test_kept_config_is_named_nemochonk_nano_95b(self):
        self.s.manage_nemochonk(self.cfg)
        c = json.loads(Path(self.cfg).read_text(encoding="utf-8"))
        self.assertEqual(c["model_name"], "nemochonk-nano-95b")
        self.assertEqual(model_api.public_name(Path(self.cfg)).removeprefix("maya-"), "nemochonk-nano-95b")
        self.assertEqual(model_api.find_config(self.state, "nemochonk-nano-95b"), Path(self.cfg))

    def test_legacy_maya_l_config_migrates_without_setup(self):
        legacy = self.state / "maya-nemochonk-maya-l.json"
        self._fake_setup([])
        (self.root / "maya-nemochonk-maya-l.json").replace(legacy)
        self.s.manage_nemochonk(self.cfg)
        self.setup_mock.assert_not_called()
        self.assertFalse(legacy.exists())
        self.assertTrue(Path(self.cfg).is_file())
        c = json.loads(Path(self.cfg).read_text(encoding="utf-8"))
        self.assertEqual(c["model_name"], "nemochonk-nano-95b")
        self.assertEqual(model_api.find_config(self.state, "nemochonk-nano-95b"), Path(self.cfg))

    def test_main_selects_nemochonk_nano_95b_config(self):
        with mock.patch.object(self.s, "seed_data"), \
                mock.patch.object(self.s, "manage_hy4"), \
                mock.patch.object(self.s, "manage_glm"), \
                mock.patch.object(self.s, "manage_qwen4"), \
                mock.patch.object(self.s, "manage_nemochonk"), \
                mock.patch.object(self.s, "start_server", return_value=0) as start_server:
            for name in ("nemochonk-nano-95b", "nemochonk-maya-l"):
                with self.subTest(MAYA_MODEL=name), mock.patch.dict(self.s.env, {"MAYA_MODEL": name}):
                    self.assertEqual(self.s.main(), 0)
                    self.assertEqual(start_server.call_args.args, (self.cfg, []))

    def test_fresh_setup_writes_and_refreshes_kept_config(self):
        self.s.manage_nemochonk(self.cfg)
        self.setup_mock.assert_called_once()
        setup_args = self.setup_mock.call_args.args[0]
        self.assertEqual(setup_args[:3], ["--model", "nemochonk-maya-l", "--model-dir"])
        self.assertIn(NC_ROOT, setup_args)
        self.assertIn("--drafting", setup_args)
        self.assertNotIn("--kv", setup_args)

        c = json.loads(Path(self.cfg).read_text(encoding="utf-8"))
        args = c["args"]
        self.assertEqual(c["gpu"], [0, 1])
        self.assertEqual(c["idle_unload_s"], 900)
        self.assertEqual(self._flag(args, "--max-context"), "524288")
        self.assertEqual(self._flag(args, "--kv"), "f16")
        self.assertEqual(self._flag(args, "--drafting"), "mtp")
        self.assertEqual(self._flag(args, "--vision-threads"), "8")
        self.assertIn("--vision-cpu", args)
        self.assertEqual(args[args.index("--vision-cpu") + 1], "--vision-threads")
        self.assertEqual(self._flag(args, "--ablate"), NC_DIRECTION)
        self.assertEqual(self._flag(args, "--ablate-default"), "off")
        self.assertEqual(c["ablate"], {"file": NC_DIRECTION, "model": "NemoChonk-Nano-95B-A7B-Preview", "default": True})
        self.assertNotIn("--ram-gb", args)
        self.assertEqual(self._flag(args, "--kv-streaming"), "auto")
        self.assertNotIn("--kv-resident", args)
        self.assertEqual(c["env"], {
            "MAYA_Q4_SLOT_KEEP": "1",
            "MAYA_Q4_SLOT_CAP": "4",
            "MAYA_Q4_SLOT_MIB": "8192",
            "MAYA_Q4_SLOT_FILE": "/data/slots/nemochonk-maya-l.ncslots",
            "MAYA_Q4_SLOT_FILE_MIB": "61440",
        })

    def test_refresh_updates_existing_config_without_setup(self):
        self.s.manage_nemochonk(self.cfg)
        self.setup_mock.reset_mock()
        with mock.patch.dict(self.s.env, {
            "MAYA_NC_ABLATE": "off", "MAYA_NC_KV": "q8", "MAYA_NC_CONTEXT": "65536", "MAYA_NC_VISION_CPU": "no",
        }):
            self.s.manage_nemochonk(self.cfg)
        self.setup_mock.assert_not_called()
        c = json.loads(Path(self.cfg).read_text(encoding="utf-8"))
        args = c["args"]
        self.assertEqual(self._flag(args, "--max-context"), "65536")
        self.assertEqual(self._flag(args, "--kv"), "q8")
        self.assertNotIn("--ablate", args)
        self.assertNotIn("--vision-cpu", args)
        self.assertNotIn("ablate", c)

    def test_kv_streaming_and_resident_refresh(self):
        self.s.manage_nemochonk(self.cfg)
        self.setup_mock.reset_mock()
        with mock.patch.dict(self.s.env, {
            "MAYA_NC_KV": "f16", "MAYA_NC_KV_STREAMING": "on", "MAYA_NC_KV_RESIDENT": "262144",
        }):
            self.s.manage_nemochonk(self.cfg)
        self.setup_mock.assert_not_called()
        args = json.loads(Path(self.cfg).read_text(encoding="utf-8"))["args"]
        self.assertEqual(self._flag(args, "--kv"), "f16")
        self.assertEqual(self._flag(args, "--kv-streaming"), "on")
        self.assertEqual(self._flag(args, "--kv-resident"), "262144")

        with mock.patch.dict(self.s.env, {"MAYA_NC_KV_STREAMING": "off", "MAYA_NC_KV_RESIDENT": ""}):
            self.s.manage_nemochonk(self.cfg)
        args = json.loads(Path(self.cfg).read_text(encoding="utf-8"))["args"]
        self.assertEqual(self._flag(args, "--kv-streaming"), "off")
        self.assertNotIn("--kv-resident", args)

    def test_invalid_kv_streaming_rejected(self):
        with mock.patch.dict(self.s.env, {"MAYA_NC_KV_STREAMING": "sometimes"}):
            with self.assertRaises(SystemExit):
                self.s.manage_nemochonk(self.cfg)
        with mock.patch.dict(self.s.env, {"MAYA_NC_KV_RESIDENT": "-1"}):
            with self.assertRaises(SystemExit):
                self.s.manage_nemochonk(self.cfg)

    def test_invalid_draft_rejected(self):
        with mock.patch.dict(self.s.env, {"MAYA_NC_DRAFT": "dflash2"}):
            with self.assertRaises(SystemExit):
                self.s.manage_nemochonk(self.cfg)

    def test_offline_bin_direction_copied_and_missing_direction_fails(self):
        direction_bin = f"{NC_ROOT}/refusal-directions/NemoChonk-Nano-95B-A7B-Preview-refusal-direction.bin"
        copied = {}
        state = {"bin": True, "gguf": False}
        real_copy = self.s.shutil.copy
        real_isfile = self.s.os.path.isfile

        def fake_copy(src, dst):
            if src == direction_bin:
                copied["pair"] = (src, dst)
                state["gguf"] = True
            else:
                real_copy(src, dst)

        def selective_isfile(path):
            if path == NC_DIRECTION:
                return state["gguf"]
            if path == direction_bin:
                return state["bin"]
            return real_isfile(path)

        with mock.patch.object(self.s.os.path, "isfile", side_effect=selective_isfile), \
                mock.patch.object(self.s.shutil, "copy", side_effect=fake_copy):
            self.s.manage_nemochonk(self.cfg)
        self.assertEqual(copied["pair"], (direction_bin, NC_DIRECTION))
        c = json.loads(Path(self.cfg).read_text(encoding="utf-8"))
        self.assertEqual(self._flag(c["args"], "--ablate"), NC_DIRECTION)

        # without the .bin and the .gguf, MAYA_NC_ABLATE=on fails loudly instead of running stock silently
        state.update(bin=False, gguf=False)
        with mock.patch.object(self.s.os.path, "isfile", side_effect=selective_isfile):
            with self.assertRaises(SystemExit):
                self.s.manage_nemochonk(self.cfg)


if __name__ == "__main__":
    unittest.main()
