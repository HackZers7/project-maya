# Ticket 1: load-options pure module

Blocked by: (none)

Spec: /home/akuporosov/projects/maya-planning/SPEC.md
Notes: /home/akuporosov/projects/maya-planning/notes/repo-conventions.md

## Deliverable

New file `serve/load_options.py` — a pure, dependency-free module (imports at
most `json`/`typing`; NO imports from serve.server or other serve modules)
holding all validation and normalisation logic:

- `KEYS = ("vision", "HY4_PP")` — the strict whitelist.
- `parse(req)` — given a decoded JSON body (dict), return the validated
  options dict (only keys present in the body, values as Python bools) or
  `None` when the body carries no `load-options`. Raises `ValueError` with an
  English message for: `load-options` not an object; unknown key; value not a
  JSON boolean. Error messages must name the offending key/value.
- `merge(stored, incoming)` — sticky-merge: returns a new dict = stored with
  incoming keys overwritten; never mutates inputs; `None`-friendly.
- `export_env(opts)` — map options to engine env entries: `HY4_PP` → `1`/`0`
  (only when present; `None` → `{}`). `vision` is NOT an env var — it is
  handled config-side; this function returns env vars only.
- Family helpers (pure, given flags the caller supplies — no imports of
  serve.models):
  - `vision_capability(has_config_vision, has_engine_tower) -> bool`
- Semantic-compare helpers:
  - `same(desired, loaded_vision: bool|None, pp_active: bool|None, env_hy4_pp: str|None)` —
    actually design it as: `needs_reload(desired, loaded)` where `loaded` is a
    dict of the same shape describing the actually-loaded state. Returns
    True when any desired key present in the dict diverges from the loaded
    state. unset HY4_PP ≡ false; unset/False vision ≡ no vision.
- `HY4_FAMILY = "hy4"`, `conflict(hy4: bool, desired) -> str|None` — returns
  an English conflict message when hy4 and both vision and HY4_PP are true.

TDD: write `serve/test_load_options.py` first (unittest, repo style — see
notes/repo-conventions.md). Cover: parse None, parse valid both keys, every
400 case, merge semantics (sticky, no mutation), export_env, needs_reload
semantic equivalences (unset≡false for HY4_PP, unset≡False for vision), no-op
case returns False, conflict detection. Run:
`python -m unittest discover -s serve -p "test_*.py" -t .` from repo root
(that command must stay green overall — run at least test_load_options).

All code/comments in English. Match repo style (no type annotations if the
repo avoids them — check neighbouring serve/*.py; short single-word function
names; English error strings).

## Write limits

Create `serve/load_options.py`, `serve/test_load_options.py`. Touch nothing
else.
