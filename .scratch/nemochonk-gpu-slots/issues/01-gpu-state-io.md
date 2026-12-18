# 01: GPU state_io() and kept conversation slots for NemoChonk

**What to build:** Implement the optional `state_io()` capability (`seq_write`, `seq_read`, `rp_write`,
`rp_read`) in NemoChonk's CUDA backend (`src/nemochonk/gpu/nc_gpu_backend.cu`) using the canonical
`NCRS` v2 / `NCRF` v2 record layout of the CPU reference engine (`nc_ref.cpp`). Serialize and restore
GDP conv/recurrent state and sparse K/V/indexer caches through bounded pinned-host staging buffers and
device conversion kernels, handling single-GPU, multi-GPU layer-split, and tensor-parallel (TP) modes.
Fix the GPU restore-point KV type field to use the canonical GGML type (`T_Q8_0 = 8`, not `kv_mode_ = 2`)
and correct `rp_bytes_at()` to the exact `NCRF` v2 byte count. Validate full records before mutating any
live GPU sequence. Add C++ (`tests/nemochonk/test_slots.cpp`) and `--serve` (`test_engine.py`) tests.

**Spec:** `.scratch/nemochonk-gpu-slots/spec.md`

**Blocked by:** None (can start immediately).

**Status:** done

- [x] `state_io()` returns true; `rp_bytes_at()` matches the exact `NCRF` v2 size (and canonical KV type)
- [x] `seq_write` / `seq_read` stream through bounded pinned staging with GPU f32/f16/q8 conversion
- [x] Layer-split scatters/gathers per owning GPU; TP reads rank 0's replicated KV and broadcasts on restore
- [x] `seq_read` and `rp_read` validate the whole record before touching live state; pending MTP flushed on write and verify-window/pending flags cleared on restore
- [x] C++ `nc_test_slots` covers `nc::convo` A->B->A, `.ncslots` restart, CPU<->GPU parity (f32/f16/q8, MTP on/off), 1-GPU/2-GPU split/TP, cross-config restore, corrupted/trailing records, LRU eviction, and steering exclusion
- [x] `test_engine.py` asserts `--serve` reuses a switched-away conversation and restores it from `.ncslots` across a restart
- [x] Build and tests verified inside the CUDA 13 Docker image on RTX 3090 + RTX 5090

## Comments

Verified inside the CUDA 13.0 Docker image (`sm_86` + `sm_120`):
- `nc_test_slots` on 1 GPU and on 2 GPUs (layer-split, TP, and bidirectional cross-config restore): PASS.
- Full standalone `ctest` suite (4/4, including `test_engine.py` CPU + CUDA `--serve` A->B->A and `.ncslots` restart): PASS.
- `tools/check_hip_compat.py`, `tools/test_intel_src_pass.py`, `tools/test_qwen4_parity.py`, and `tools/test_setup_nemochonk.py`: PASS.
- Real Maya-L (`MXFP4`, 2-GPU layer split, RTX 3090 + RTX 5090): 600-token, 12,000-token, and 40,000-token conversations resumed from RAM slots and from `.ncslots` after a process restart with token-for-token parity against an uninterrupted run. At 40K tokens (multi-chunk staging), cold prefill took 21,802 ms vs ~388 ms (RAM slot) and ~426 ms (`.ncslots` reload).
