#!/usr/bin/env python3
"""Parity test of maya-nemochonk (CPU and CUDA) on the tiny synthetic NemoChonk GGUF (trunk + MTP).

Builds the tiny GGUF/checkpoint with tools/nemochonk/make_tiny_gguf.py, runs:
  1) Trunk logits parity against tests/nemochonk/ref_nemochonk.py
  2) Inline MTP + sidecar mtp-*.gguf tests via nc_test_mtp (CPU & CUDA parity + spec_decoder + restore points)
  3) --serve protocol test with MTP enabled (GEN spec=4 spec_mtp=1 vs spec=1)
"""
from __future__ import annotations

import argparse
import gc
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
sys.path.insert(0, str(ROOT / "tests" / "nemochonk"))
import make_tiny_gguf  # noqa: E402
import ref_nemochonk as R  # noqa: E402


def run_serve_gen(engine: str, gguf: pathlib.Path, backend: str, mtp_arg: pathlib.Path | None,
                  drafting: str, gen_line: str) -> tuple[list[int], str]:
    cmd = [engine, "--serve", "--model", str(gguf), "--backend", backend, "--kv", "f32",
           "--max-context", "64", "--drafting", drafting, "--spec-min-p", "0"]
    if backend in ("cuda", "hip", "sycl"):
        cmd += ["--gpus", "0"]
    if mtp_arg is not None:
        cmd += ["--mtp", str(mtp_arg)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert p.stdin is not None and p.stdout is not None
    toks = []
    dp_line = ""
    while True:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith("READY "):
            p.stdin.write(gen_line + "\n")
            p.stdin.flush()
            break
    while True:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith("T "):
            toks.append(int(line.split()[1]))
        elif line.startswith("DP "):
            dp_line = line.strip()
        elif line.startswith("DONE "):
            break
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=30)
    return toks, dp_line


def run_serve_slots(engine: str, gguf: pathlib.Path, backend: str,
                    slot_file: pathlib.Path) -> tuple[int, int]:
    """Switch A -> B -> A with kept slots enabled, then restart and resume A from .ncslots."""
    env = dict(os.environ)
    env.update({
        "MAYA_Q4_SLOT_KEEP": "1",
        "MAYA_Q4_SLOT_CAP": "4",
        "MAYA_Q4_SLOT_MIN": "1",
        "MAYA_Q4_SLOT_FILE": str(slot_file),
    })
    cmd = [engine, "--serve", "--model", str(gguf), "--backend", backend, "--kv", "f16",
           "--max-context", "128", "--drafting", "mtp", "--spec-min-p", "0"]
    if backend in ("cuda", "hip", "sycl"):
        cmd += ["--gpus", "0"]

    def session(gen_lines) -> list[tuple[list[int], int]]:
        with tempfile.TemporaryFile() as err_f:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=err_f, text=True, env=env)
            assert p.stdin is not None and p.stdout is not None
            results = []
            try:
                while True:
                    line = p.stdout.readline()
                    if not line:
                        raise RuntimeError(f"engine exited before READY: {cmd}")
                    if line.startswith("READY "):
                        break
                for gen_line in gen_lines:
                    p.stdin.write(gen_line + "\n")
                    p.stdin.flush()
                    toks: list[int] = []
                    reused = -1
                    while True:
                        line = p.stdout.readline()
                        if not line:
                            raise RuntimeError(f"engine exited during GEN: {gen_line}")
                        if line.startswith("T "):
                            toks.append(int(line.split()[1]))
                        elif line.startswith("DONE "):
                            reused = int(line.split()[8])
                            break
                    results.append((toks, reused))
                    if len(results) == 1:
                        first_toks[:] = toks
                p.stdin.write("QUIT\n")
                p.stdin.flush()
                p.wait(timeout=30)
            except Exception:
                p.kill()
                p.wait()
                err_f.seek(0)
                sys.stderr.write(err_f.read().decode("utf-8", errors="replace"))
                raise
            return results

    a1 = "1,2,3,4,5,6,7,8"
    b1 = "20,21,22,23,24,25"

    first_toks: list[int] = []

    def turns(first_two: list[str]):
        for line in first_two:
            yield line
        a1_hist = ",".join(str(t) for t in first_toks)
        yield f"GEN 4 temperature=0 {a1},{a1_hist},30"

    results = session(turns([f"GEN 4 temperature=0 {a1}", f"GEN 4 temperature=0 {b1}"]))
    if not slot_file.exists():
        raise AssertionError(f"{backend}: .ncslots was not written on QUIT: {slot_file}")
    a1_hist = ",".join(str(t) for t in results[0][0])
    after_restart = session([f"GEN 4 temperature=0 {a1},{a1_hist},30,31"])
    # A1's saved state holds the 8 prompt tokens + 3 appended generated tokens (the 4th generated
    # token is appended on the next turn), so A2 reuses >= 11 tokens instead of reading from 0.
    # After QUIT, A2's state is written to .ncslots and A3 must likewise reuse >= 11 tokens.
    return results[2][1], after_restart[0][1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(ROOT / "build" / "maya-nemochonk"))
    ap.add_argument("--mtp-test", default=str(pathlib.Path(ROOT / "build" / "nc_test_mtp")))
    ap.add_argument("--slots-test", default=str(pathlib.Path(ROOT / "build" / "nc_test_slots")))
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="nc-test-", ignore_cleanup_errors=True) as td:
        d = pathlib.Path(td)
        gguf, ckpt = d / "tiny.gguf", d / "ckpt"
        make_tiny_gguf.write_tiny_gguf(gguf, seed=0, write_checkpoint=ckpt, mtp=True)
        mref = R.NemoChonk(ckpt)
        ref = mref.forward([1, 2, 3, 4, 5]).astype(np.float32)[:, -1]
        backends = subprocess.check_output([a.engine, "--backends"], text=True).split()
        ok = True
        for backend in [b for b in ("cpu", "cuda", "hip", "sycl") if b in backends]:
            out = d / f"logits-{backend}.bin"
            cmd = [a.engine, "--model", str(gguf), "--ids", "1,2,3,4,5", "-n", "0", "--kv", "f32",
                   "--dump-logits", str(out), "--max-context", "64"]
            if backend in ("cuda", "hip", "sycl"):
                cmd += ["--backend", backend, "--gpus", "0"]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            b = out.read_bytes()
            nv, _ = struct.unpack("<II", b[:8])
            eng = np.frombuffer(b[8:], dtype="<f4").reshape(nv, -1)[:, -1]
            diff = float(np.max(np.abs(eng - ref)))
            same = int(eng.argmax()) == int(ref.argmax())
            print(f"{backend}: trunk argmax ref={ref.argmax()} engine={eng.argmax()} maxdiff={diff:.3e}")
            ok = ok and same and diff < 1e-3

        # Sidecar MTP test (auto-discovery + explicit) + Python ref_nemochonk MTP logits parity
        trunk_gguf = d / "tiny-trunk.gguf"
        sidecar_gguf = d / "mtp-tiny-trunk.gguf"
        make_tiny_gguf.write_tiny_gguf(trunk_gguf, seed=0, mtp=True, mtp_sidecar=sidecar_gguf)
        if pathlib.Path(a.mtp_test).exists():
            mtp_dump = d / "mtp-row.bin"
            print("Running nc_test_mtp (inline)...")
            subprocess.run([a.mtp_test, str(gguf), "--dump-row", str(mtp_dump)], check=True)
            next_tok = int(ref.argmax())
            ref_mtp = mref.mtp_logits(mref.h_nextn, [2, 3, 4, 5, next_tok]).astype(np.float32)[:, -1]
            eng_mtp = np.frombuffer(mtp_dump.read_bytes(), dtype="<f4")
            mtp_diff = float(np.max(np.abs(eng_mtp - ref_mtp)))
            print(f"ref vs engine mtp_row argmax ref={ref_mtp.argmax()} engine={eng_mtp.argmax()} maxdiff={mtp_diff:.3e}")
            ok = ok and (int(ref_mtp.argmax()) == int(eng_mtp.argmax())) and (mtp_diff < 1e-3)
            print("Running nc_test_mtp (sidecar auto-discovery)...")
            subprocess.run([a.mtp_test, str(trunk_gguf)], check=True)
            print("Running nc_test_mtp (explicit --mtp)...")
            subprocess.run([a.mtp_test, str(trunk_gguf), str(sidecar_gguf)], check=True)
        if pathlib.Path(a.slots_test).exists():
            print("Running nc_test_slots...")
            subprocess.run([a.slots_test, str(gguf)], check=True)

        # Serve protocol test with MTP
        for backend in [b for b in ("cpu", "cuda", "hip", "sycl") if b in backends]:
            plain_toks, _ = run_serve_gen(a.engine, trunk_gguf, backend, sidecar_gguf, "off",
                                          "GEN 10 temperature=0 1,2,3,4,5")
            mtp_toks, dp = run_serve_gen(a.engine, trunk_gguf, backend, None, "mtp",
                                         "GEN 10 temperature=0 spec=4 spec_n_min=3 spec_min_p=0 1,2,3,4,5")
            print(f"{backend} serve: plain={plain_toks} mtp={mtp_toks} ({dp})")
            ok = ok and len(plain_toks) == 10 and (plain_toks == mtp_toks) and ("ds_offered=" in dp)
            if backend in ("cpu", "cuda"):
                reused_a2, reused_a3 = run_serve_slots(a.engine, gguf, backend, d / f"slots-{backend}.ncslots")
                print(f"{backend} slots: A->B->A reused={reused_a2} (>=11), after restart reused={reused_a3} (>=11)")
                ok = ok and reused_a2 >= 11 and reused_a3 >= 11

        del mref
        gc.collect()
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
