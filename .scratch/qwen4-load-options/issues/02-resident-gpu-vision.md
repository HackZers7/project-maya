# 02: Keep Qwen4 GPU vision weights and workspace resident in strict mode

**What to build:** when `load-options` sets `"vision-device": "gpu"` for Qwen4
(spawning `maya-qwen4moe` with `--vision-gpu on --vision-gpu-strict on`), keep the
vision tower's weights and worst-case activation workspace in VRAM on the first
GPU across picture requests instead of streaming weights in 24 MiB chunks and
allocating/freeing the arena per picture.

**Blocked by:** None (builds on 01-vision-device-and-context).

**Status:** done

## Agreed design

- **Strict mode only**: plain `--vision-gpu on` / `MAYA_Q4_VISION_GPU=on` keeps
  the existing transient arena and 24 MiB weight streaming.
- **One-time upload**: on the first picture, `build_resident` uploads every
  matrix, per-block/global vector and the GELU table, and allocates the arena
  for the tower's real `smart_resize` row cap (`--image-max-tokens`).
- **Reuse**: subsequent pictures (including smaller ones) carve their buffers
  from the resident arena without freeing it; only the picture's input pixels,
  position embeddings and rotary tables are copied to the device.
- **Planner accounting**: `vision_gpu_reserve_bytes` now returns
  `worst_case_arena + resident_weight_bytes`, still applied only to `devices[0]`.
- **Clean teardown**: `release_vision_gpu()` runs from an RAII guard in `main()`
  constructed before any GPU allocation, avoiding static-destruction-order
  crashes against the CUDA driver or CPU emulator.

## Tasks

- [x] engine: resident weight/vector/arena storage and reuse in `q4g_vision.cu`
- [x] engine: include resident weights in the first-card VRAM reserve
- [x] tests: persistent reuse, smaller follow-up picture, double-free/lifecycle
      checks in `q4_gpu_test_vision_gpu_w16/w32/w64`
- [x] docs: `SWITCHES.md`, `SETTINGS.md`, `QWEN4.md`

## Comments

Validation on this host:
- GPU emulation (`q4_gpu_test_vision_gpu_w16/w32/w64`): 3/3 pass. Caught and fixed
  a borrowed-arena double free (`vg_arena::owned`) and a static-destruction-order
  segfault (`release_vision_gpu()` guard).
- Full C++ suite (`ctest -E "gpu_test|golden|real_oracle"` in `build-q4`):
  48/48 pass.
- Expected strict reserve on RTX 3090 + RTX 5090 with `mmproj-F32.gguf` and
  `--image-max-tokens 8192`: ~2974 MiB on GPU 0 only (1309 MiB arena + ~1665 MiB
  F32 weights).
- Not verified here: real NVIDIA GPU execution (no CUDA GPU on this host).
