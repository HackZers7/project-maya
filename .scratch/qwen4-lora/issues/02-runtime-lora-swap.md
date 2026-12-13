# 02: Runtime LoRA hot-swap for Qwen4

**What to build:** load, replace, and unload a Qwen4 GGUF LoRA adapter on the
running engine without reloading the base model, selected per request or via
`load-options`.

**Blocked by:** None (builds on 01-lora-support).

**Status:** done

## Agreed design

- **Single active slot:** one adapter held by the engine; loading a new file
  replaces it, and an empty value (`""`) unloads it back to the base model.
- **Request field `lora`:** `/v1/chat/completions` accepts
  `true | false | "<path>.gguf" | ""` (previously `true | false` only):
  - `true`: apply the adapter currently in the slot (400 when none is loaded);
  - `"<path>.gguf"`: hot-swap to that adapter if it is not already loaded, then
    apply it to this request;
  - `false`: generate on the base model without touching the loaded adapter;
  - `""`: unload the adapter from memory and generate on the base model.
- **`load-options.lora`:** accepted both in `POST /models/load` and in
  `load-options` on `/v1/chat/completions` / `/v1/responses`
  (`true | false | "<path>.gguf" | ""`; `false` leaves the slot unchanged).
  When only `lora` diverges, the engine process is not restarted; if `vision` /
  `HY4_PP` also require a reload, the respawned engine starts with the requested
  adapter.
- **Engine control command:** `LORA <path>` and `LORA OFF` on `maya-qwen4moe
  --serve`, answered with `LORA OK rank=<n> scale=<s>` / `LORA OK off` or `ERR
  <message>` (no DONE). Executed between requests under the service FIFO.
- **Atomic failure handling:** the adapter is validated and prepared before the
  old one is released; on any error the previous adapter stays active.
- **Path safety:** only `.gguf` files inside configured model directories
  (`models_dirs`) are accepted; traversal and escaping symlinks are rejected.
- **Runtime-only:** in-memory state; startup config and `MAYA_QWEN4_LORA` are
  untouched. Qwen4 (`qwen4moe`) only.

## Tasks

- [x] engine: `LORA <path>` / `LORA OFF` serve command and runtime `lora` state
- [x] engine: GPU backend `set_lora` keeps the old adapter until the new one is
      uploaded
- [x] server: `load_options` whitelist and validation for `lora`
- [x] server: `Service` hot-swap via `StrataEngine.command`, path containment
      checks, and request-field wiring
- [x] tests: C++ serve/loader checks and Python unit/endpoint tests
- [x] docs: `docs/SETTINGS.md` and `docs/qwen4moe/PROTOCOL.md`

## Comments

Two-axis review (Standards + Spec, run before commit):
- Standards: fixed `load-options: {"lora": false}` so it leaves the loaded slot
  untouched (only `""` unloads), extracted the duplicated string-`lora`
  normalization into `_take_lora`, and replaced nested `std::pair`s in the GPU
  backend's two-phase `set_lora` with a named `pending_lora` struct.
- Spec: dropped the mistaken `/v1/completions` mention (Maya serves
  `/v1/chat/completions` and `/v1/responses`), caught `expanduser()`'s
  `RuntimeError` on unknown `~user` paths as a 400, moved `engine.info` /
  `_lora_path` updates inside the FIFO hold, checked `lora: true` against the
  target model's own config in `load_options_set`, and restored request-body
  validation before `load_options_apply` side effects (`pending_lora`).

Validation on this host:
- `cmake --build build-q4` + `ctest -E "gpu_test|golden|real_oracle"`: 48/48 pass
  (`q4_test_serve` 4044 checks including the new `lora command` section;
  `q4_test_lora` all checks passed).
- `python -m unittest` for `test_load_options*`, `test_server`, `test_responses`,
  `test_qwen4moe_models`: all pass.
- Full `serve/` discovery: 1709 tests, 9 pre-existing host failures reproduced
  on clean HEAD (locale comma decimals in dashboard JS tests; vision encoder
  fixture in `test_response_jobs`). No new failures.
- Not verified here: GPU device execution (no CUDA toolchain/GPU on this host;
  `q4_dev_backend.cpp` compiles in `build-q4`).
