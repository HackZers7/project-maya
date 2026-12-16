# 01: load-options ctx-size for GLM-5.3-Flash

**What to build:** accept `"ctx-size": <positive int>` in `load-options` for
GLM-5.3-Flash (`"glm"`), validating it against `models.context_range()` before
any reload, passing it to the engine as `--max-context` in memory only, and
reloading/rolling back through the existing `_swap_run` path (including when
combined with `"vision-device": "gpu"`).

**Blocked by:** None (builds on the `qwen4-vision-gpu` branch's `load-options`).

**Status:** done

## Tasks

- [x] server: allow `ctx-size` for `"glm"` in `_load_options_check` and validate
      it with the running engine's context/trained bounds
- [x] tests: service-level tests for GLM `ctx-size` (respawn, sticky no-op,
      bounds 400 before teardown, resident GPU vision combination, rollback)
- [x] tests: endpoint tests for GLM `ctx-size` on `/v1/chat/completions` and
      `/models/load`
- [x] docs: `SETTINGS.md`, `GLM5-FLASH.md`
- [x] live verification in the Docker container on RTX 3090 + RTX 5090

## Comments

Two-axis review (Standards + Spec, before commit):
- Standards: no hard violations; extracted `models.CTX_SIZE_FAMILIES` and a
  single `fam = models.family(cfg)` in `Service._load_options_check` to avoid
  repeating the `("qwen4moe", "glm")` literal.
- Spec: no missing or unrequested behavior; added the `running.restarts == 1`
  assertion to the 503 rollback test and verified the exact 1,048,576 native
  ceiling is accepted when the GGUF trained context is 1M.

Validation on this host (RTX 3090 + RTX 5090, Docker container `maya`):
- `python -m unittest serve.test_load_options serve.test_load_options_service
  serve.test_load_options_endpoints serve.test_server serve.test_models`:
  384 tests, all pass.
- Full `serve/` discovery: 1740 tests, the same 9 pre-existing host failures
  (dashboard JS locale decimals and the `test_response_jobs` vision fixture).
- `tools/qwen4/parity_inventory.py --write` regenerated `PARITY.md`; `--check`
  still reports only the pre-existing `MAYA_MODELS_DIRS` gap.
- Live Docker verification (patched Python files in the container, no C++
  rebuild needed; GLM-5.3-Flash across GPUs 0,1):
  - `ctx-size: 512` returned HTTP 400 (`must be between 4096 and 1048576
    tokens, not 512`) before any load, leaving the model unloaded.
  - `load-options: {"vision-device": "gpu", "vision-max-tokens": 2048,
    "ctx-size": 65536}` loaded with `n_ctx: 65536`, the resident `maya-vision`
    holding 1904 MiB on GPU 0 and 2.13 GB reserved out of the expert pool
    (16.48 GB pool, 2037 slots). Repeating the same request was a no-op (same
    engine and encoder PIDs), and the JSON config on disk kept
    `--max-context 307200`.
  - Switching to `ctx-size: 32768` respawned with the smaller context (16.58 GB
    pool, 2049 slots) and the resident encoder intact.
  - `ctx-size: 1048576` (the full 1M native context) also fit beside the
    resident GPU vision reserve (15.73 GB pool, 1946 slots on CUDA0).
  - The container was restarted afterwards to clear the in-memory sticky test
    options and return the model to its unloaded 307200-token default. Rebuild
    the image (`docker compose build` / `docker/build.sh`) to bake the commit in.
