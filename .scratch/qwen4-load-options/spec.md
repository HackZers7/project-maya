# Qwen4 load-options: vision device and context size

Per-request `load-options` control over where Qwen4's vision tower runs (`cpu`
or `gpu`) and which per-sequence context size (`ctx-size`) the engine loads with.

## Decisions (agreed in design)

- **Scope**: `qwen4moe` only for now. External `maya-vision` encoders are out of scope.
- **Two independent keys**:
  - `vision-device`: `"cpu"` or `"gpu"` (strictly two values; no `"auto"`).
  - `ctx-size`: positive JSON integer, per-sequence context tokens (same meaning
    as `--max-context` and `/api/context`).
- **Separate from `vision`**: the existing boolean `vision` key stays independent.
  Setting `vision: false` disables vision while remembering `vision-device` for
  the next `vision: true`.
- **Defaults**: when `vision-device` is absent, the model's configured
  `--vision-gpu` / `MAYA_Q4_VISION_GPU` (default `off`) applies. Existing CLI
  flags and env vars are reused; none are duplicated.
- **Sticky, in-memory only**: merges into the per-model desired set like the
  other `load-options` keys, dies with the server process, never writes the JSON
  run config on disk (unlike `/api/context`).
- **Reload**: changing either key diverges from the loaded state and triggers
  the existing `_swap_run` respawn; on failure the previous engine and desired
  set are restored.
- **Strict GPU vision (only when `vision-device: "gpu"` arrives via `load-options`)**:
  - Requires a CUDA build, non-repeatable CUDA backend, and a configured `--mmproj`;
    otherwise 400 before any reload.
  - The engine reserves VRAM for the GPU vision tower's worst-case weights and
    activation arena (sized by `--image-max-tokens`) alongside the model weights
    and the requested context's KV cache.
  - If GPU execution is unavailable or the configuration does not fit in VRAM,
    the load/picture fails with an explicit error — never a silent CPU fallback.
  - Normal `--vision-gpu on` / `MAYA_Q4_VISION_GPU=on` launches keep the existing
    lazy allocation and per-picture CPU fallback.
- **Ticket hygiene**: the issue file is closed (`Status: done`) in the same single
  commit as the code.

## Layout of work

- `serve/load_options.py`: whitelist, type validation, env export, reload compare.
- `serve/server.py`: validation against model capabilities and context limits,
  config override (`--vision-gpu`, `--vision-gpu-strict`, `--max-context`),
  loaded-state introspection.
- `src/qwen4moe/`: `--vision-gpu-strict` flag, worst-case vision VRAM reservation
  in the GPU memory planner, hard error instead of CPU fallback in strict mode.
- Tests: `serve/test_load_options.py`, `serve/test_load_options_service.py`,
  `serve/test_load_options_endpoints.py`, `tests/qwen4moe/test_serve.cpp` /
  `tests/qwen4moe/test_vision.cpp`.
- Docs: `docs/SETTINGS.md`, `docs/QWEN4.md`, `docs/qwen4moe/SWITCHES.md`,
  `docs/qwen4moe/PROTOCOL.md`, `docs/qwen4moe/PARITY.md`.
