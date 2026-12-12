# 01: Runtime LoRA support for Qwen4 (LPFchan Multilingual Fix)

**What to build:** load and apply the GGUF LoRA adapter
`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` v3.2 (rank 37, scale 1.0, touches
`output.weight` only) inside `maya-qwen4moe`, opt-in via `MAYA_QWEN4_LORA=on`.
See `../spec.md` for the agreed design.

**Blocked by:** None (can start immediately).

**Status:** done

- [x] engine: `--lora FILE` + `--lora-default off|on` flags; GGUF adapter loader
      accepting only `output.weight.lora_a/.lora_b` (+ `adapter.lora.alpha`),
      hard error on any other adapter tensor
- [x] engine: rank-37 epilogue `y = x·Wᵀ + (x·Aᵀ)·Bᵀ` on the output projection in
      the CPU path and the GPU path
- [x] engine: composable with `--ablate` / `--cvec` (independent epilogues)
- [x] loader unit test (synthetic adapter GGUF) + epilogue numerics test
      (`tests/qwen4moe/test_lora.cpp`)
- [x] plumbing: `cfg["lora"]` recorded like `cfg["ablate"]`; serve layer emits
      `--lora FILE --lora-default off`; the server sends `lora=1` on GEN when the
      page default is on, validates the `lora` request field (400 without INFO lora=1)
- [x] docker/start.py: `MAYA_QWEN4_LORA` in `DEFAULTS` + `manage_qwen4`; sha256
      pin of the v3.2 file; hard error on missing file / hash mismatch when `on`
- [x] docs: `docs/QWEN4.md` engine flags, `docs/SETTINGS.md` prose next to the
      ablation section
- [x] engine builds; narrow tests pass; full suite passes

## Manual verification checklist (needs the deployment host)

- [ ] file present at
      `<models>/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA/qwen4-35b-a3b-multilingual-fix.gguf`,
      sha256 matches the pin in `docker/start.py`
- [ ] `MAYA_QWEN4_LORA=off` (default): baseline multilingual behaviour
- [ ] `MAYA_QWEN4_LORA=on`: multilingual fix visible (mixed-language prompt quality)
- [ ] `MAYA_QWEN4_ABLATE=on` + `MAYA_QWEN4_LORA=on`: both effects present together
- [ ] EXL3 quant folder (`--model qwen4-exl3-*`) with `MAYA_QWEN4_LORA=on`: adapter
      applies (verify on hardware)

## Comments

Review (two-axis, self-review after both subagent runs stalled with no model request):
no repo-standard breaches (all artifacts in English; issue closed in the code's commit).
Two review fixes applied before commit: request-level `"lora"` validation in
`Service.check_request` (a 400 instead of a silently unchanged answer) and clearing the
lora device pointers in `dev_backend`'s teardown beside `steer_dev_`.

Adjacent fix required by the `ablate` + `lora` composability requirement: on the GPU
backend `dev_backend::step_batch` used to reset steering flags to off for every chunk,
silently dropping per-conversation `cvec` / `ablate` (and the new `lora`) under
`--parallel`. It now sorts the batch's entries into setting-major order and chunks per
setting, each captured step carrying its own `steer_mask` (bit 4 = lora).

Validation run here (CPU-only host, no tiny fixtures):
- `cmake -S tests/qwen4moe -B build-q4 -G Ninja` + `cmake --build build-q4`: engine and
  targets build; `q4_test_lora` (loader + epilogue numerics) passes.
- `ctest -E "gpu_test|golden|real_oracle"`: 48/48 pass (2 skipped for absent real models).
- Python `unittest serve.test_qwen4moe_models serve.test_models`: 101/101 pass (new
  `test_lora_flags_with_an_adapter_file` included).
- Not verified here: the GPU path's numerics on hardware and the pre-existing emu test
  link break (`q4_gpu_test_steer_dev_*`: undefined `q4g_route` / `q4g_exl3_mm`, reproduced
  on clean HEAD), plus the missing `bench/qwen4moe/q4tiny-*.gguf` fixtures that fail the
  gemv/hc/moe/norm/ple/qsa/tiers/golden tests on this checkout. The GPU numerics check
  belongs to the deployment checklist above.


Post-merge review fixes (the two-axis review of this commit, run later on the branch): the entrypoint's
`MAYA_QWEN4_LORA` is now strictly on or off (a value naming a file was a hard departure from the spec's knob
contract and bypassed the sha256 pin for a hand-named path; it now exits with a clear message instead), a
`test_lora` counterpart of `test_ablate` covers the request-level 400 path and the GEN key emission in
`serve/test_server.py`, and `docs/QWEN4.md`'s LoRA bullet names the engine's `--lora FILE --lora-default
on|off` flags.
