#!/usr/bin/env python3
"""Copy-heavy GLM decode probe against a running Maya server.

The answer reproduces the prompt's document almost verbatim - the workload
prompt-lookup drafting (MAYA_GLM_LOOKUP) is meant for. Prints the decode
tok/s of one greedy request (a fresh nonce per run busts the prompt cache;
note the second run of the same document still drafts better - the drafter
has seen the pattern - so compare run N against run N).

Usage: python3 bench/glm_copy_probe.py [label]
"""
import json
import sys
import time
import urllib.request

PORT = 8082
GEN = 600

SENT = (
    "Note {i}: the calibration pass routed layer {i} tokens through experts "
    "{a} and {b}, with gate scores 0.{a} and 0.{b}, and the pack wrote both "
    "blobs to shard {c}.\n"
)

doc = "".join(SENT.format(i=i, a=(i * 7) % 97, b=(i * 13) % 89, c=i % 3) for i in range(120))
prompt = (
    "Here are the calibration notes:\n\n" + doc +
    "\nReproduce the notes above verbatim, but prefix every line with '> '. "
    "Do not add any commentary."
)

tag = str(int(time.time()))
req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/v1/chat/completions",
    data=json.dumps({
        "model": "glm-5.3-flash",
        "messages": [{"role": "user", "content": f"(run {tag})\n" + prompt}],
        "temperature": 0.0,
        "max_tokens": GEN,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
t0 = time.monotonic()
with urllib.request.urlopen(req, timeout=1800) as r:
    r.read()
wall = time.monotonic() - t0
with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/status", timeout=30) as r:
    tm = json.load(r).get("last_timings") or {}
d = tm.get("predicted_per_second")
print(
    f"copy-probe {sys.argv[1] if len(sys.argv) > 1 else ''}: decode "
    f"{d:.2f} tok/s (gen {tm.get('predicted_n')}, prompt {tm.get('prompt_n')}, "
    f"wall {wall:.1f}s)"
    if d
    else f"copy-probe {sys.argv[1] if len(sys.argv) > 1 else ''}: no timings (request failed?)"
)
