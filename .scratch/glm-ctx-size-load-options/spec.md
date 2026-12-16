# GLM-5.3-Flash load-options: per-request context size (`ctx-size`)

Allow `load-options` on GLM-5.3-Flash (`"glm"`) to set the engine's per-sequence
context window (`"ctx-size": <tokens>`), matching Qwen4's existing `ctx-size`
behavior.

## Decisions (agreed in design)

- **Scope**: the `"glm"` model family (GLM-5.3-Flash) on any backend (CUDA,
  Intel, Metal), since `--max-context` is a backend-independent engine flag.
  Other families still get HTTP 400 for `ctx-size`.
- **Bounds**: validated through `models.context_range()` before any teardown —
  minimum 4096 tokens (`CONTEXT_MIN`), maximum the model's trained context from
  the GGUF header (1,048,576 for GLM-5.3-Flash; `CONTEXT_FALLBACK_MAX` = 262,144
  when unreadable), never below the currently running context. Out-of-range
  values are HTTP 400 with the previous engine and options untouched.
- **Resident GPU vision interaction**: a larger context consumes more VRAM for
  the KV cache and prefill buffers alongside the resident `maya-vision` reserve
  (`MAYA_GLM_VISION_RESIDENT_MB`). If the combination does not fit, the engine
  fails to start and the reload returns 503 and rolls back — never a silent
  context shrink or CPU fallback. The vision encoder's own footprint measurement
  is independent of the text context.
- **Sticky, in-memory only**: merges into the per-model desired set like the
  other `load-options` keys, never writes the JSON run config on disk (unlike
  `/api/context`), and dies with the server process. Repeating the same value is
  a no-op; omitting the key leaves the current context in charge.
- **No C++ changes**: the GLM engine already reads `--max-context` for its state
  carve and expert-pool budget.
- **Ticket hygiene**: the issue file is closed (`Status: done`) in the same
  single commit as the code.
