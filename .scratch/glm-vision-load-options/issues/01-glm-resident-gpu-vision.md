# 01: load-options resident GPU vision for GLM-5.3-Flash

**What to build:** allow `load-options` on GLM-5.3-Flash (`"glm"`) to select where
its external `maya-vision` encoder runs (`"vision-device": "cpu" | "gpu"`) and its
image-token cap (`"vision-max-tokens": <tokens>`). When `"gpu"` is requested, keep
`maya-vision` resident on the first GPU for the model's lifetime with its measured
VRAM footprint reserved out of the engine's expert pool, and fail with an explicit
error instead of silently falling back to CPU.

**Blocked by:** None (builds on the `qwen4-vision-gpu` branch's `load-options`).

**Status:** done

## Agreed design

- **Keys**: `vision-device` (`"cpu"` | `"gpu"`) and `vision-max-tokens` (positive
  JSON integer). `vision-max-tokens` maps to `maya-vision --max-tokens` on both
  GPU and CPU.
- **Independence**: `vision: false` turns vision off without discarding the
  remembered `vision-device` or `vision-max-tokens`.
- **State**: sticky in-memory merge per model config; no disk writes.
- **Reload**: both keys trigger the existing `_swap_run` engine respawn and roll
  back on failure.
- **Strict resident GPU mode (`load-options` only)**:
  - 400 on non-`glm` models (except Qwen4's existing `vision-device`), non-CUDA
    backends, or configs with no `mmproj` encoder.
  - Explicit `"gpu"` overrides a config's `"gpu": false` (e.g. the Docker default).
  - `vision_plan` measures the footprint on `dev0` for the requested cap (or the
    4096 / 2048 / 1024 auto-cap when none is set), forces `resident: true`, and
    exports `MAYA_GLM_VISION_RESIDENT_MB` instead of `MAYA_GLM_VISION_LEND_MB`.
  - The GLM engine subtracts the resident reserve from `dev0`'s expert-pool
    budget before sizing the pool, and refuses to start if the pool or the
    encoder's footprint cannot fit.
  - The encoder stays alive across pictures; if it fails to start or loses its
    GPU, the reload fails (503) and rolls back to the previous engine and options.

## Tasks

- [x] server: `load_options` whitelist, parsing, reload compare for `vision-max-tokens`
- [x] server: `Service` validation, `cfg["vision"]` overrides, loaded-state tracking
- [x] server: `vision_plan` strict resident planning on `dev0`
- [x] engine: strict `MAYA_GLM_VISION_RESIDENT_MB` budget reservation on `dev0`
- [x] tests: Python unit/service/endpoint/`vision_plan` tests
- [x] docs: `SETTINGS.md`, `GLM5-FLASH.md`
- [x] live verification in the Docker container on RTX 3090 + RTX 5090

## Comments

Two-axis review (Standards + Spec, before commit):
- Standards: unified the `reserve_vision_resident` boundary with `fast_setup`,
  replaced the hardcoded `CUDA0` in the reserve log/error with `dev_`, and
  deduplicated the `gpu`/`strict` computation in `Service.load_options_cfg`.
- Spec: preserved an explicit `"gpu": <n>` pin in the model config instead of
  overwriting it with `true`; fixed a spurious reload when repeating
  `{"vision": false, "vision-device": "gpu"}` (`needs_reload` only requires a
  strict reservation once vision is enabled); refused the degraded `no_pool`
  start when a resident vision reserve is requested.

Validation on this host (RTX 3090 + RTX 5090, Docker container `maya`):
- `python -m unittest serve.test_load_options serve.test_load_options_service
  serve.test_load_options_endpoints serve.test_server`: 305 tests, all pass.
- Full `serve/` discovery: 1734 tests, the same 9 pre-existing host failures
  (dashboard JS locale decimals and the `test_response_jobs` vision fixture).
- `glm_memory_test`: built and passed both on the host and inside the container.
- `tools/qwen4/parity_inventory.py --write` regenerated `PARITY.md`; `--check`
  still reports only the pre-existing `MAYA_MODELS_DIRS` gap from `d9a3fd0c`.
- Live Docker verification (incremental `maya` rebuild, GLM-5.3-Flash on GPUs
  0,1 with a 307200-token context):
  - `load-options: {"vision-device": "gpu", "vision-max-tokens": 2048}` loaded
    `maya-vision` resident on GPU 0 (1904 MiB held alongside the 21.2 GiB engine
    share); two consecutive picture requests answered "Red" on a red test image
    with the same encoder PID (no restart or reclaim between pictures).
  - `load-options: {"vision-max-tokens": 1000000}` and `32768` failed with
    HTTP 503 and left the previous engine and resident encoder untouched (no
    silent CPU fallback).
  - `load-options: {"vision-device": "cpu"}` freed GPU 0 of the encoder and ran
    it on the CPU with the remembered 2048-token cap.
  - Note: the container's writable layer was patched for the live test; rebuild
    the image (`docker compose build` / `docker/build.sh`) to bake the commit in.
