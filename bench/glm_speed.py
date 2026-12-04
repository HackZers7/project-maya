#!/usr/bin/env python3
"""GLM decode/prefill speed probe against a running Maya server.

Sends fixed greedy requests and reads the llama.cpp-style timings the server
keeps for the last finished request (GET /v1/status -> last_timings):

  decode  - short prompt, N generated tokens: the plain decode tok/s
  long    - a long unique prompt (cache-busted), N generated tokens: the
            prompt tok/s (prefill) and the decode tok/s with a long context
            behind it (the KV streaming window active) from one request

Usage: python3 bench/glm_speed.py [--port 8082] [--gen 300] [--long-tokens 16000] [--runs 3]
Prints one line per measurement and a median summary.
"""
import argparse
import json
import statistics
import time
import urllib.request

PROMPT_SHORT = (
    "Write a detailed technical explanation of how a mixture-of-experts "
    "transformer routes tokens to experts, covering the router, the expert "
    "parallelism and the load balancing loss. Then explain how speculative "
    "decoding with a draft model speeds up inference."
)

# ~25 tokens per filler sentence; the numbered sentences make the token count
# controllable and each run's prompt unique (no prompt-cache reuse).
FILLER = (
    "The routing table for layer {i} lists the experts that saw the most "
    "tokens during the calibration pass, together with their activation "
    "frequency, their average gate score and the shard each one was written "
    "to during the pack step of the installation. "
)


def post(port, path, payload, timeout=1800):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get(port, path, timeout=30):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return json.load(r)


def chat(port, prompt, max_tokens):
    t0 = time.monotonic()
    post(
        port,
        "/v1/chat/completions",
        {
            "model": "glm-5.3-flash",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
        },
    )
    wall = time.monotonic() - t0
    st = get(port, "/v1/status")
    return (st.get("last_timings") or {}), wall


def long_prompt(approx_tokens, tag):
    n = max(1, approx_tokens // 25)
    body = "".join(FILLER.format(i=i) for i in range(n))
    return f"Run {tag}. Calibration notes follow.\n\n{body}\n\nSummarize the above in detail."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--gen", type=int, default=300)
    ap.add_argument("--long-tokens", type=int, default=16000)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    dec, pre, lng = [], [], []
    for run in range(args.runs):
        tag = f"{int(time.time())}-{run}"

        tm, wall = chat(args.port, f"{PROMPT_SHORT}\n\n(run {tag})", args.gen)
        d = tm.get("predicted_per_second")
        if d:
            dec.append(d)
        print(f"decode  run{run}: {f'{d:.2f}' if d else 'n/a'} tok/s (gen {tm.get('predicted_n')}, wall {wall:.1f}s)", flush=True)

        tm, wall = chat(args.port, long_prompt(args.long_tokens, tag), args.gen)
        p, d = tm.get("prompt_per_second"), tm.get("predicted_per_second")
        if p:
            pre.append(p)
        if d:
            lng.append(d)
        print(
            f"long    run{run}: prefill {f'{p:.2f}' if p else 'n/a'} tok/s (prompt {tm.get('prompt_n')}), "
            f"decode {f'{d:.2f}' if d else 'n/a'} tok/s (wall {wall:.1f}s)",
            flush=True,
        )

    def med(x):
        return f"{statistics.median(x):.2f}" if x else "n/a"

    print(
        f"SUMMARY {args.label}: decode {med(dec)} tok/s | prefill {med(pre)} tok/s | "
        f"longctx-decode {med(lng)} tok/s (medians of {args.runs})"
    )


if __name__ == "__main__":
    main()
