# 06: Unify NemoChonk's Docker model-management name to nemochonk-nano-95b

**What to build:** the Docker-managed NemoChonk config was named `/state/maya-nemochonk-maya-l.json`, so
`POST /models/load` and `/v1/models` exposed `nemochonk-maya-l` while inference used `model_name`
`nemochonk-nano-95b` — and clients asking to load `nemochonk-nano-95b` got `404 model not found`. Rename the
managed config to `/state/maya-nemochonk-nano-95b.json` (migrating an existing `maya-nemochonk-maya-l.json` on
start without re-running setup), pin `model_name` to `nemochonk-nano-95b`, and accept both
`MAYA_MODEL=nemochonk-nano-95b` and the legacy `nemochonk-maya-l`. The upstream setup CLI alias
(`--model nemochonk-maya-l`) and the default `.ncslots` path stay unchanged.

**Blocked by:** None (can start immediately).

**Status:** done

- [x] regression tests in `tools/test_docker_nemochonk.py` failed before the fix and pass with it (kept config
      named `maya-nemochonk-nano-95b.json`, legacy config migrated without setup, `main()` selects it for both
      `nemochonk-nano-95b` and legacy `nemochonk-maya-l`, `model_api.find_config` resolves `nemochonk-nano-95b`)
- [x] `docker/start.py` docstrings, `CHANGELOG.md`, and `.scratch/nemochonk-docker/` updated
- [x] targeted tests (`tools.test_docker_nemochonk`, `tools.test_setup_nemochonk`, `serve.test_model_api`,
      `serve.test_load_options_endpoints`: 124 tests) pass
