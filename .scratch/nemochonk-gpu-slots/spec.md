# GPU `state_io()` and kept conversation slots for NemoChonk (Mistral 5 Nano)

**Status:** ready-for-agent

## Problem Statement

When running Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, Maya-L) on the GPU
backend (`--backend cuda`), switching to another conversation and coming back —
or unloading and reloading the model — always re-reads the entire prompt from
zero, even when the conversation's prefix has not changed at all. On a long
agentic conversation (tens of thousands of tokens, with or without pictures)
this costs tens of seconds to minutes on every return to the chat. By contrast,
Qwen4-35B-A3B and the CPU NemoChonk backend keep conversations aside in RAM and
in a `.ncslots` file and resume them without re-reading the prompt.

## Solution

Implement the optional `state_io()` capability (`seq_write`, `seq_read`,
`rp_write`, `rp_read`) in NemoChonk's GPU backend so the existing conversation
manager can set active conversations aside into kept slots (bounded in RAM and
persisted to the `.ncslots` file on unload) and take them back on return.
Switching back to a previous chat — or restarting the container and reloading
the model — restores the recurrent state and sparse KV cache directly from the
slot in a fraction of a second instead of re-reading the whole prompt. Records
use the same canonical byte format as the CPU reference engine, so slots are
portable across 1-GPU, multi-GPU layer-split, tensor-parallel (TP), and CPU runs.

## User Stories

1. As a user chatting with Mistral 5 Nano on NVIDIA GPUs, I want to switch to another chat and return without re-reading the whole prompt, so that long conversations stay responsive.
2. As a user, I want the restored conversation to continue from the exact same model state as before the switch, so that answers after returning are identical to an uninterrupted run.
3. As a user with a long conversation that includes pictures, I want the conversation's text and image state restored from the slot, so that returning to the chat does not re-encode or re-read the whole history.
4. As a user who restarts the container or unloads the model, I want kept conversations written to NemoChonk's own `.ncslots` file and restored on the next load, so that restarts do not lose conversation state.
5. As a server operator, I want kept slots to respect `MAYA_Q4_SLOT_KEEP`, `MAYA_Q4_SLOT_CAP`, `MAYA_Q4_SLOT_MIN`, `MAYA_Q4_SLOT_MIB`, `MAYA_Q4_SLOT_FILE`, and `MAYA_Q4_SLOT_FILE_MIB`, so that host RAM stays bounded under the container's memory limit.
6. As a user running a two-GPU layer split (RTX 3090 + RTX 5090), I want each layer's state gathered from and scattered back to its owning GPU automatically, so that slot persistence works transparently on multi-GPU setups.
7. As a user running tensor parallelism (`MAYA_NC_TP=1`), I want only one canonical copy of replicated sparse KV caches stored in the record and broadcast back to all ranks on restore, so that slot files are not multiplied in size by the GPU count.
8. As a user running a single GPU, I want the same canonical record layout as multi-GPU and CPU runs, so that slots remain portable when the GPU configuration changes.
9. As a user switching between models with different KV cache formats (`f16`, `q8`, `f32`), I want records to use the canonical FP32 row representation of the CPU reference format, so that GPU and CPU backends can read each other's slots.
10. As a user relying on built-in MTP drafting, I want any deferred MTP catch-up tokens flushed before a conversation is serialized and the MTP hidden state and KV prefix saved, so that drafting resumes cleanly after a restore.
11. As a user, I want a corrupted, truncated, or trailing-garbage slot record rejected without mutating the current live conversation, so that a damaged file never crashes the server or corrupts the active chat.
12. As a user, I want conversations with active steering (such as refusal ablation toggled mid-conversation) to keep following the existing rule of not being persisted, so that steering keys never silently mismatch cached states.
13. As a user sending parallel requests (`--parallel N`), I want each parallel conversation slot to keep its own independent saved state, so that concurrent chats do not overwrite one another.
14. As a maintainer of the fork, I want the implementation confined to the GPU backend plus tests, so that future upstream merges stay small and conflict-free.

## Implementation Decisions

- **Modules modified**: only NemoChonk's GPU backend module (`nc_gpu_backend`) and its tests. The backend interface (`nc_backend`), the conversation-state manager (`nc_convo`), the serve loop (`nc_serve`), and the Docker entrypoint (`docker/start.py`) already support `state_io()` and require no functional changes.
- **Serialization format**: match the CPU reference engine's canonical `NCRS` version 2 record (magic `NCRS`, version 2, the ten model-geometry `u64` fields, `u32` KV mode, `u32` MTP flag, `u64` sequence length; per-GDP-layer FP32 conv history and recurrent state; per-sparse-layer `u64 n` plus FP32 K, V, and indexer-key rows `[0, n)`; and for MTP the FP32 last hidden state plus the `[0, len - 1)` K/V/indexer prefix). Restore points keep the existing canonical `NCRF` version 2 record.
- **KV precision conversion**: GPU caches store `f16`, `q8`, or `f32` rows according to `--kv`. `seq_write` converts `f16`/`q8` rows to FP32 using the same rounding rules as the CPU reference; `seq_read` converts FP32 rows back into the target GPU cache format. A small CUDA conversion kernel handles row batches.
- **Chunked pinned staging**: serialization streams rows through a bounded reusable pinned-host staging buffer (tens of MiB) and device scratch space instead of allocating multi-GiB pageable temporary vectors. Copies use the existing per-device copy streams to keep multi-GiB saves/restores near PCIe line rate.
- **Layer-split ownership**: in layer-split mode each layer's GDP and sparse KV buffers live on that layer's assigned device. Serialization gathers in canonical model-layer order and `seq_read` scatters back to each shard's device, making records independent of the GPU count and layer-split ratios.
- **Tensor-parallel replication**: GDP states are sharded across TP ranks (gathered/de-interleaved and scattered as restore points already do); sparse K/V/indexer caches are replicated on every TP rank. `seq_write` reads only rank 0's replica; `seq_read` uploads to all TP ranks.
- **Validate before mutate**: `seq_read` parses and validates the entire record (magic, version, geometry, KV mode, MTP flag, `len <= max_context`, per-layer `kv.n == len`, exact element counts, MTP prefix length, and exact end-of-record offset) before allocating or writing any GPU state. On any validation failure it throws without touching the live sequence.
- **Restore-point byte accounting**: restore points contain only fixed-size recurrent state (GDP conv/state plus MTP last hidden state), independent of sequence length. The GPU `rp_bytes_at` constant is corrected to match the exact `NCRF v2` header and payload size.
- **Speculative decoding state**: `seq_write` defensively flushes any pending MTP catch-up tokens (as `rp_take` already does). `seq_read` clears any active verify-window flag and pending MTP token list so a later window commit cannot roll back into stale buffers. Captured CUDA graphs key on buffer pointers rather than lengths, so in-place restores do not invalidate them.
- **Steering and ablation**: existing engine-level steering keys continue to prevent persisting steered conversations. The record's geometry and MTP header checks reject incompatible files cleanly.
- **Scope discipline**: no new CLI flags or environment variables; `MAYA_Q4_SLOT_*` already flows from the container into NemoChonk's kept config.

## Testing Decisions

- **What makes a good test**: test external behavior at the agreed seams — restored token histories, restore-point positions, and generated logits/token IDs compared against an uninterrupted run or the CPU reference — rather than private buffer layouts or helper internals.
- **Primary seam — `nc::backend` + `nc::convo` (C++ test, mirroring `tests/nemochonk/test_mtp.cpp`)**:
  - Drive a real `nc::convo` with kept slots enabled through chat A → chat B → chat A, asserting the live sequence resumes from the full prefix without re-reading and produces identical logits/tokens.
  - Exercise `save()` / `load()` through a `.ncslots` file across a simulated restart.
  - Verify CPU ↔ GPU record parity for `f32`, `f16`, and `q8` KV modes, with and without MTP.
  - Run on 1 GPU, a 2-GPU layer split (`--gpus 0,1 --layer-split auto`), and TP mode, including cross-configuration restore (saved on 2-GPU split, read on 1 GPU or TP).
  - Verify truncated, corrupted, wrong-geometry, and trailing-byte records are rejected and leave the current live conversation untouched.
  - Verify kept-slot RAM budgets evict least-recently-used conversations first and steered conversations are never persisted.
- **End-to-end seam — `maya-nemochonk --serve` protocol (extending `tests/nemochonk/test_engine.py` on tiny GGUFs)**:
  - With `MAYA_Q4_SLOT_KEEP=1`, run two distinct conversations A → B → A over stdin/stdout and assert turn A's return reuses its saved prefix rather than reporting zero reuse.
  - Restart the engine process and assert the conversation is restored from the `.ncslots` file.
- **Live hardware verification**: build inside the CUDA 13 Docker image (`nvcc`, `cmake`, `ninja` present) and verify on the RTX 3090 + RTX 5090 server with the real Maya-L model at a long context: switch chats, confirm near-instant resume, restart the container, and confirm `.ncslots` recovery within the 80 GB container RAM limit.

## Out of Scope

- Upstream PR #1840 (prefix reuse when appending pictures inside the live conversation) — tracked and cherry-picked separately.
- Hybrid VRAM + RAM KV streaming or decode-graph optimizations (upstream PRs #1853 / #1854).
- HIP and SYCL `state_io()` implementations — this spec covers the CUDA backend, though the canonical record format keeps HIP/SYCL compatible for future work.
- Changes to Qwen4, GLM, or Hy4 slot formats.
- Upstreaming the patch as a PR to `mw00/project-maya` (can be proposed separately once verified locally).

## Further Notes

- At a 512K context with `f16` KV in VRAM (~5.6 GiB), the canonical FP32 `NCRS` record for a full-length conversation is roughly 6.4 GiB in RAM. The deployment's `MAYA_NC_SLOT_MIB=8192` budget holds one full-length conversation in RAM (or several shorter ones); additional evicted conversations spill to `.ncslots` on unload.
- Implementation size estimate: ~500–650 lines of C++/CUDA in the GPU backend plus ~250–400 lines of tests.
- Ticket hygiene: implementation tickets live under `.scratch/nemochonk-gpu-slots/issues/` and are marked `Status: done` in the same single commit as the code changes.
