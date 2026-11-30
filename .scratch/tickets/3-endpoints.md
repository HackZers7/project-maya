# Ticket 3: endpoint wiring

Blocked by: Ticket 2.

Spec: /home/akuporosov/projects/maya-planning/SPEC.md
Notes: /home/akuporosov/projects/maya-planning/notes/seam-notes.md (sections
a,b,f — _llamacpp_model, _mapi_target/swap_now sync pattern, BadBody
mapping), notes/hy4-pp-vision-facts.md (engine vision reporting).

## Deliverable

Wire `load-options` into the three endpoints in serve/server.py (and
serve/responses.py for the whitelist):

1. `POST /models/load` (`_llamacpp_model`):
   - Body still defaults `model` to the running model. Parse `load-options`
     via serve/load_options.py before any action; invalid → 400 (BadBody
     pattern, English message).
   - WITH valid `load-options`: run the synchronous convergence path from
     Ticket 2 (blocks until loaded/failed; on success respond with the
     loaded/status shape the endpoint already produces — e.g.
     {"status":{"value":"loaded"}}; on reload failure return the 5xx error).
     This includes the same-model reload case AND the
     different-model+options case (apply options while switching — follow the
     same-config identity logic as _mapi_target).
   - WITHOUT `load-options`: behaviour byte-identical to today (background
     swap, status "loading", ensure_engine, etc.). Regression risk: keep
     serve/test_model_api.py green untouched.
2. `POST /v1/chat/completions` (`_openai` path in do_POST):
   - Parse and validate `load-options` (400 on invalid); pop it from the body
     before it reaches the OpenAI translation layer; then converge (sync
     reload if needed) BEFORE the request takes a FIFO place; then the normal
     flow. No-op → zero behaviour change.
3. `POST /v1/responses` (serve/responses.py whitelist + the _responses
   handler):
   - Add `load-options` to the strict `allowed` set so it is not rejected;
     pop+validate; converge; same rules as chat completions.
4. `/v1/messages`, `/api/chat`, `/api/generate`: no changes; an extra
   `load-options` key in their bodies must keep being ignored exactly as
   today (verify with a test that asserts the field is ignored, not
   rejected).

TDD: extend the real-HTTP test class pattern from serve/test_server.py
(MaxTokens) and/or test_model_api.py to cover: 400 on unknown key / non-bool
value / load-options not an object; 400 on vision+HY4_PP conflict (hy4
fixture if available, else a family-stubbed fake); 400 on vision=true for a
no-vision-capability model; silent no-op when options match the loaded
state (no respawn); sync reload visible in engine spawn env (HY4_PP=1
recorded by the fake); ignored (not rejected) on /v1/messages and /api/chat.
Run the unittest discovery command from repo root; must stay green.

All code/comments in English.

## Write limits

Modify serve/server.py, serve/responses.py, plus test files. Nothing else.
