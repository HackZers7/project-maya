# Spec: load-options — per-request model load parameters

Status: agreed (grill-me session, 2026-11-30). Implementation notes for this
repo live in /home/akuporosov/projects/maya-planning/notes/ (seam-notes.md,
hy4-pp-vision-facts.md, repo-conventions.md).

## Goal

Let a client steer how the model is *loaded* (engine environment and vision
capability) through a custom field in the request body, and reload the model
synchronously when the loaded state does not match what the request needs.

## API surface

- New top-level request-body key `load-options` (a JSON object) accepted on:
  - `POST /models/load`
  - `POST /v1/chat/completions`
  - `POST /v1/responses` (the key is added to that route's strict parameter
    whitelist)
- `POST /v1/messages`, `/api/chat`, `/api/generate` do NOT accept it.
- On the completion routes the options apply to the currently loaded model
  (there is no per-request model choice there, and none is added).

## Format and validation

- Strict key whitelist: `vision` and `HY4_PP` today. Extending the list is an
  explicit code change. An unknown key inside `load-options` → 400.
- Values are strictly JSON booleans `true`/`false`. Strings, numbers, null →
  400. `load-options` itself must be an object when present; otherwise → 400.
- Validation runs before any reload work, on every route that accepts the
  field.

## Semantics

- Sticky desired-state with merge semantics: a request carrying `load-options`
  merges the listed keys into the stored desired set for the target model; a
  request without the field leaves the desired state untouched. Rolling back
  is an explicit request with the opposite boolean.
- The desired set is remembered per model (in-process map keyed by config
  identity). Re-loading a model (swap away and back) applies the remembered
  set immediately — no extra reload to converge.
- In-memory only: a server restart returns every model to its config defaults.
  Nothing is written to disk.
- Reload decision is a semantic comparison of the desired set against the
  actually loaded state, not a textual diff:
  - `vision`: unset/`false` are equivalent (no vision); `true` means vision
    must be active. The loaded state is `svc.vision is not None` (server
    encoder) or the engine's own tower (`engine.info["vision"]` where the
    family provides it).
  - `HY4_PP`: unset and `false` are equivalent (engine keeps PP off when
    `HY4_PP` is unset — verified at `src/hy4/hy4_model.cu:9195`, documented in
    `docs/SETTINGS.md:2784` "Unset: serial behaviour retained"); `true` means
    the engine must be spawned with `HY4_PP=1`.
  - A key that is absent from the desired set is not enforced: if the client
    never sent `HY4_PP`, the engine runs with whatever the model config has.
  - No-op requests (desired set matches the loaded state) must not restart
    the engine.
- Semantics of value forms in env: booleans are exported as `1`/`0` env
  values to the engine (e.g. `HY4_PP=1`).

## Reload behaviour

- Synchronous everywhere the field is accepted:
  - a completion request whose merged desired set diverges from the loaded
    state performs (or waits for) the reload and then runs on the reloaded
    model; concurrent requests wait on the existing FIFO, exactly as during a
    hot swap;
  - `POST /models/load` WITH `load-options` blocks until the model is ready
    (or fails) and reports `loaded` or the error — a deliberate departure
    from today's background-swap convention; `POST /models/load` WITHOUT the
    field keeps today's behaviour (background swap / status response).
- Reload implementation: teardown the current engine and re-spawn the same
  model config with the overridden environment and vision state (the
  `_swap_run` pattern, but the engine spawn env/args carry the overrides).
  The FIFO discipline of `_swap_run` (all places held during the swap) is
  preserved.
- Failure: rollback to the last working state — both the engine and the
  desired-state map return to the pre-request values (the `_swap_back`
  pattern). The initiating request gets a 5xx; subsequent requests keep
  running on the old parameters; no automatic retry loop.

## Conflicts and errors (HTTP 400)

- `vision: true` together with `HY4_PP: true` on an hy4 model → 400 (the
  engine would disable PP anyway when a vision tower is loaded).
- `vision: true` for a model with no vision capability (neither an mmproj
  encoder nor an in-pack tower) → 400, not a silent text-only load.
- `HY4_PP` on a non-hy4 model is NOT an error: it is silently proxied into
  the engine env (no effect — the engine never reads it).
- Engine-internal reasons for turning PP off (tensor parallel, GPU layout,
  KV spill, ...) remain the engine's business and stay visible only in its
  `INFO PP: off (reason)` log line.

## Access and observability

- No new gates: the ability to force a reload follows from access to the
  endpoints (an existing server API key, when set, already covers them).
- No changes to status/endpoint response shapes (`/models`, `/v1/models`,
  health): application of the options is visible only in server logs.

## Non-goals

- Per-request model selection on the OpenAI/Anthropic routes.
- Persisting desired state across server restarts.
- Whitelisting more keys (thread counts, context size, GPU layers) — this
  spec covers exactly `vision` and `HY4_PP`.
- Changing `/v1/messages`, `/api/chat`, `/api/generate`.
- Making the engine report PP state through a structured `INFO` field.

## Language constraint

All code, comments, commit messages, and docs written into this repository
must be in English. (Conversation with the user stays in Russian.)
