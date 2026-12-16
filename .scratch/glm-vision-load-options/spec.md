# GLM-5.3-Flash load-options: resident GPU vision

Per-request `load-options` control over where GLM-5.3-Flash's external vision
encoder (`maya-vision`) runs (`"cpu"` or `"gpu"`) and which image-token cap
(`"vision-max-tokens"`) it loads with. In GPU mode the encoder stays resident on
the first GPU for the model's lifetime with its VRAM reserved up front and no
silent CPU fallback.

## Decisions (agreed in design)

- **Scope**: the `"glm"` model family (`glm-5.3-flash`), whose 24-block GLM5Next
  tower runs in the external `maya-vision` process managed by `serve/server.py`
  (no in-engine tower port).
- **Two keys**:
  - `vision-device`: `"cpu"` or `"gpu"` (strictly two values; no `"auto"`).
  - `vision-max-tokens`: positive JSON integer passed to `maya-vision --max-tokens`,
    applied to both GPU and CPU encoders. An explicit value must fit in VRAM in
    GPU mode (no silent downscale).
- **Separate from `vision`**: the existing boolean `vision` key stays independent.
  Setting `vision: false` disables vision while remembering `vision-device` and
  `vision-max-tokens` for the next `vision: true`.
- **Defaults**: when `vision-device` is absent, the model's `cfg["vision"]`
  applies. Omitting `vision-max-tokens` keeps the existing `cfg["vision"]["max_tokens"]`
  or the 4096 / 2048 / 1024 auto-selection (within 15% of the card).
- **Sticky, in-memory only**: merges into the per-model desired set like the
  other `load-options` keys, dies with the server process, never writes the JSON
  run config on disk.
- **Reload**: changing either key diverges from the loaded state and triggers
  the existing `_swap_run` respawn; on failure the previous engine and desired
  set are restored.
- **Strict resident GPU vision (`"vision-device": "gpu"`)**:
  - Overrides a config's `"gpu": false` (including the Docker default); refuses
    (400) non-CUDA configs or configs without an `mmproj` encoder before reload.
  - Measured on the first GPU (`dev0`) with `maya-vision --measure`; its footprint
    is reserved out of the engine's expert-pool budget on `dev0` so the VRAM
    stays free for the encoder.
  - `maya-vision` starts resident on `dev0` after the engine loads and is never
    stopped/reclaimed between pictures; it exits with the model.
  - If the reserve cannot be carved out or the encoder cannot start on the GPU,
    the load fails with an explicit error (503 + rollback) — never a silent CPU
    fallback.
- **Multi-GPU**: by default the reserve and the resident encoder sit on `dev0`;
  an explicit `"gpu": <n>` pin in the model config keeps running on card `n`
  without touching `dev0`'s pool.
- **Ticket hygiene**: the issue file is closed (`Status: done`) in the same single
  commit as the code.

## Layout of work

- `serve/load_options.py`: whitelist, type validation, reload compare.
- `serve/server.py`: family validation, `cfg["vision"]` overrides (`gpu`,
  `resident`, `max_tokens`), loaded-state introspection, `vision_plan` resident
  reservation (`MAYA_GLM_VISION_RESIDENT_MB`), no on-demand teardown.
- `src/core/glm_fast_path.cu`, `src/core/glm_prefill.cu`: subtract the resident
  vision reserve on `dev0` from the expert-pool budget; fail startup when strict
  and the reserve or encoder footprint does not fit.
- Tests: `serve/test_load_options.py`, `serve/test_load_options_service.py`,
  `serve/test_load_options_endpoints.py`, `serve/test_server.py`.
- Docs: `docs/SETTINGS.md`, `docs/GLM5-FLASH.md`.
