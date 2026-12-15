# 01: load-options vision-device and ctx-size for Qwen4

**What to build:** allow `load-options` to select whether Qwen4's vision tower
runs on CPU or GPU (`"vision-device": "cpu" | "gpu"`) and which per-sequence
context size (`"ctx-size": <tokens>`) the engine loads with, with guaranteed
VRAM headroom and no silent CPU fallback when `gpu` is requested via `load-options`.

**Blocked by:** None (builds on the `qwen4-vision-gpu` branch).

**Status:** done

## Agreed design

- **Keys**: `vision-device` (`"cpu"` | `"gpu"`) and `ctx-size` (positive integer,
  per sequence). `vision-device` accepts no `"auto"`.
- **Independence**: `vision: false` turns vision off without discarding the
  remembered `vision-device`.
- **Defaults**: omitting `vision-device` leaves the model's configured
  `--vision-gpu` / `MAYA_Q4_VISION_GPU` in charge.
- **State**: sticky in-memory merge per model config; no disk writes.
- **Reload**: both keys trigger the existing `_swap_run` engine respawn and roll
  back on failure.
- **Strict GPU mode (`load-options` only)**:
  - 400 on non-`qwen4moe` models, non-CUDA/repeatable backends, or missing `--mmproj`.
  - Engine flag `--vision-gpu-strict on|off` (`--serve` only) reserves worst-case
    GPU tower VRAM (weights + arena for `--image-max-tokens`) in the backend
    memory plan and raises an error instead of falling back to the CPU tower.
  - Insufficient VRAM or an unavailable GPU runner fails the reload with an error.

## Tasks

- [x] server: `load_options` whitelist, parsing, env/args plumbing, reload compare
- [x] server: `Service` validation, config overrides, loaded-state tracking
- [x] engine: `--vision-gpu-strict` with VRAM reservation and no CPU fallback
- [x] tests: Python unit/service/endpoint tests and C++ serve/vision tests
- [x] docs: `SETTINGS.md`, `QWEN4.md`, `SWITCHES.md`, `PROTOCOL.md`, `PARITY.md`

## Comments

Two-axis review (Standards + Spec, run before commit):
- Standards: restricted `--vision-gpu-strict` to `--serve` (the `--encode-image`
  branch exits before the strict checks, so the flag was silently ignored there).
- Spec: added the `--repeatable` pre-reload check (400 instead of a 503 rollback),
  refused `--vision-gpu-strict on` without `--vision-gpu on` (which would have
  reserved VRAM and still run on the CPU), and added an HTTP endpoint test plus a
  `PROTOCOL.md` note on the strict-mode `GENI` error.

Validation on this host:
- `cmake --build build-q4` + `ctest -E "gpu_test|golden|real_oracle"`: 48/48 pass
  (including the new `gpu_strict` section in `q4_test_vision`).
- GPU emulation (`q4_gpu_test_vision_gpu_w16/w32/w64` in `build-q4`): 3/3 pass,
  checking the registered worst-case VRAM estimator against the runner's arena.
- `python -m unittest serve.test_load_options serve.test_load_options_service
  serve.test_load_options_endpoints`: 93 tests, all pass.
- Full `serve/` discovery: 1721 tests, the same 9 pre-existing host failures
  documented in `qwen4-lora` ticket 02 (dashboard JS locale decimals;
  `test_response_jobs` vision encoder fixture).
- `tools/qwen4/parity_inventory.py --write` regenerated `PARITY.md`; its check
  still reports the pre-existing `MAYA_MODELS_DIRS` row gap from `d9a3fd0c`.
- Real-hardware follow-up (RTX 3090 + RTX 5090, `--gpus 0,1`, `--image-max-tokens 8192`):
  the first version reserved 4332 MiB on *both* cards because it sized the arena
  from `vision_tower::max_rows()` (a 4x safety bound) and added it to the shared
  `vram_reserve`. Fixed by sizing from the real `smart_resize` cap
  (`image_max_pixels / factor^2` = 8192 rows, 1309 MiB for `mmproj-F32.gguf`) and
  adding `gpu_backend_options::vision_reserve` applied only to `devices[0]`
  (`reserve_for(d)` / `q4_mem_plan_multi(..., dev0_extra_reserve)`). 48/48 C++
  tests and `q4_gpu_test_vision_gpu_w16` pass after the fix.
- Not verified here: real NVIDIA GPU execution after this reserve fix.
