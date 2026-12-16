# 01: GLM single-chunk prefill calls never report progress

**What to build:** make every GLM batched prefill call emit a `PP` progress line
when its final chunk finishes, including calls that fit in a single chunk.

**Blocked by:** None.

**Status:** done

## Root cause

All three batched prefill loops in `src/core/glm_prefill.cu` (non-pipelined,
split-pipeline, and Volta TP) gated `prefill_progress` behind `c + 1 < nc`,
skipping the last chunk of every call. With `--prefill 16384` (and the prefix
cut at the end of the system prompt), a 27,844-token prompt runs as a chain of
one-chunk calls (`nc = 1`), so no `PP` line was printed until the final token
pass 90 s later. The server then logged `reading the prompt: 27,844 tokens,
N s so far` with no `done of total`, and the dashboard's Reading bar stayed
empty. This also violated `docs/qwen4moe/PROTOCOL.md` ("a prompt read MUST write
a PP line per chunk").

## Tasks

- [x] host regression test for `prefill_progress_due` in `prefill_pieces_test`
- [x] report every finished chunk in all three GLM prefill loops
- [x] live verification on GLM-5.3-Flash in the Docker container

## Comments

- `prefill_pieces_test`: compiled and passed on the host (`g++ -O2 -std=c++20`);
  verified red on the old `c + 1 < nc` expression and green on `c >= 0 && c < nc`.
- `python -m unittest serve.test_server serve.test_multi`: 220 tests, all pass.
- Live Docker check (rebuilt `maya` in the container): an uncached 18,768-token
  prompt now streams `PP` at 16,384 tokens (23 s) and at completion, printing
  `reading the prompt: 16,384 of 18,768 tokens, 23 s so far`.
- Note: within one 16,384-token chunk (up to ~35-45 s on the RTX 3090 when its
  smaller expert pool spills experts to the CPU lane), the MoE pass still reports
  at chunk granularity. `MAYA_GLM_PREFILL=8192` halves that interval if desired.
