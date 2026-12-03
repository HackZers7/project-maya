# Spec: HY4_LEND on the local build (hy4-lend)

Merge upstream PR #1432 (`arpleasa:hy4-lend`, 8 commits, +1968/−64) into the local
`main` (v1.1.90 + hy4-pp-vision) and verify it on the two-GPU machine.

## What the feature is

`HY4_LEND=1` (opt-in, off by default): a GPU's prompt arena is idle between prompts
except for the token window's few buffers; those are carved packed at the arena's start
(the decode carve) and the rest holds more of that GPU's routed experts, a blob a record,
the hottest at the highest addresses. A lent expert takes slot `n_res + k` of its layer
through the layer's lend table, so the token path's kernels see it as one in VRAM. A
prompt takes back the room its chunk needs (every lent expert leaves the slot maps
first); a picture's encode on the head GPU does the same for its own room
(`lend_picture`). Refills copy from the model's file through pinned staging blobs on a
copy stream of lending's own, published between requests only, so an answer runs on one
placement.

Gates (the start log's `INFO lend: off (...)` names the first that holds): the DFly2
drafter, tensor parallel, the GPU fetch, `HY4_KV_GROW`, a `--chunk` at the token window,
every expert already in VRAM; beside the MTP block only with `HY4_LEND_MTP=1`. With
`HY4_LEND` unset the engine is byte-identical to before (the grouping kernels launch as
they were; a lent slot's address is set after them, only with a lend table).

## Why this build wants it

This deployment (2 GPUs, `--chunk 2048`, `--mtp`, a 307200 context) holds only ~38% of
the routed experts in VRAM; the rest run on the CPU lane. The PR measures decode +34% /
+63% on 2x RTX 5000 at `--chunk 4096`. The merge must compose with the local features:
`HY4_PP` (the pipelined prefill - the lend enter/leave bracket must cover the pipelined
path) and the vision tower's lent picture room (the PR's own `lend_picture`).

## Tickets

- `issues/01-merge-hy4-lend.md` - the merge, the conflict resolutions, the changelog.
- `issues/02-gpu-testplan.md` - the GPU verification plan (`testplan.md`), executed
  2026-12-03: all phases pass; decode median +13.2% (54.2 vs 47.9 tok/s) at
  `--chunk 2048`, byte identity with lending off, PP + vision + LEND together.
