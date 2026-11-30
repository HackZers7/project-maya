# Ticket 2: Service desired-state, sync reload with rollback

Blocked by: Ticket 1 (uses serve/load_options.py).

Spec: /home/akuporosov/projects/maya-planning/SPEC.md
Notes: /home/akuporosov/projects/maya-planning/notes/seam-notes.md (sections
a,c,d,h,j — _llamacpp_model, _switch/_swap_run/_swap_back, constructor,
FIFO ordering, rollback), notes/hy4-pp-vision-facts.md.

## Deliverable

Extend `Service` in serve/server.py:

1. State (init in constructor near the other self.* inits, see seam-notes d):
   - `self._load_options` — desired options dict for the CURRENT model (or
     None); `self._load_options_map` — per-model memory, keyed the same way
     the running-config identity is keyed today (config file name — see
     seam-notes a/_mapi_target).
2. `Service.load_options_sync(a, cfg, parts, opts)` (name to match repo
   conventions; adjust freely) — the synchronous convergence path:
   - Validates conflicts (delegating to serve/load_options.py) BEFORE any
     teardown; 400-raising via the repo's BadBody pattern (see seam-notes f).
   - Merges opts into the desired set (merge is sticky), computes
     needs_reload against the actually-loaded state:
     - loaded vision: `self.vision is not None` or engine tower info
       (`engine.info.get("vision")` per hy4-pp-vision-facts.md);
     - loaded PP: derived from the current engine spawn env
       (`StrataEngine.spawn` holds the env tuple — see seam-notes j).
   - No-op → update stored desired state and return without touching the
     engine.
   - Otherwise: perform the reload with the _swap_run discipline (hold every
     FIFO place; teardown old engine; spawn the same cfg with overrides:
     HY4_PP exported into the engine spawn env via the cfg["env"]/engine_env
     seam documented in seam-notes i; vision applied by flipping the config
     vision state the way seam-notes g describes per family — cfg["vision"]
     vs cfg["vision_off"] and/or the --vision arg; then maya_parts +
     maya_engine + remodel). On failure: rollback BOTH the engine and the
     desired-state map (pattern _swap_back, seam-notes c) and re-raise as a
     5xx-shaped error.
   - Update `_load_options`/`_load_options_map` on success (per-model memory
     survives a swap away/back — set on remodel so the swap path also applies
     remembered options).
   - IMPORTANT deadlock note (seam-notes h): do the convergence BEFORE the
     request takes a FIFO place (or otherwise release it), because the reload
     itself holds all FIFO places. Preserve the existing 503 behaviour for
     completion routes (do not set svc.reload — that gates them).
3. Wire the remembered options into the existing swap path so that loading a
   model with a remembered desired set applies it (converges at swap time —
   the swap builds the engine env with the overrides).

TDD: extend an existing test file or create serve/test_load_options_service.py
in repo style. Use the fake-engine patterns from serve/test_model_api.py
(seam-notes j): inject spawn env via the recorded `StrataEngine.spawn` /
maya_parts patch points; simulate failure and assert engine + desired state
roll back; assert no-op does not respawn; assert options are remembered
per-model across a swap. Run the unittest discovery command; it must stay
green.

All code/comments in English. Touch only serve/server.py (+ the new test
file). No endpoint changes (that is Ticket 3).

## Write limits

Modify serve/server.py; add one test file. No docs, no endpoint wiring.
