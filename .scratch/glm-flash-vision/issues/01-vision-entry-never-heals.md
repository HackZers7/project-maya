# 01: GLM-5.3-Flash in Docker: a config born without "vision" never gets pictures

**What to build:** two fixes that together keep pictures on for GLM-5.3-Flash in the container across image
rebuilds. (1) `docker/start.py`'s per-start refresh of the kept GLM config adds the `vision` entry when it is
missing - the image's encoder (`build-vision/bin/maya-vision`) and the shared vision files linked into the
quant's folder - unless the Models page turned Images off (`vision_off`: the user's choice, kept); before this,
the setup ran only while the config file was missing and the refresh only adjusted an entry that was there, so a
config whose first setup skipped vision stayed text-only forever. (2) `setup.py`'s `source_hash` ignores
`__pycache__`/`*.pyc`: Python drops .pyc files beside `tools/vision`'s sources as the container runs, the
fingerprint moved without a source change, the baked encoder's stamp (`build-vision/MAYA-BUILD.json`) never
matched at setup time, and every container setup recompiled (or, as on this PC's 2026-11-24 setup, failed to
compile) the encoder instead of trusting the image.

**Blocked by:** None (can start immediately).

**Status:** done

- [x] `manage_glm` adds `vision` (encoder + mmproj + vocab, then pinned to the CPU by the existing block) when
      `MAYA_VISION=yes` and neither `vision` nor `vision_off` is in the kept config
- [x] `vision_off` (Images=off on the Models page) is left alone
- [x] `source_hash` is stable when a `.pyc` appears under a hashed tree (verified: identical hash before/after)
- [x] The encoder starts in the container with the healed entry's arguments (`READY 4096`)
- [x] The live deployment's config gained the same entry by hand (outside the repo; works after a restart,
      before any rebuild)

## Comments

Root cause, for the record: the live config (written 2026-11-24 by the pre-`37e9b559` deployment) had no `vision`
key, so `vision_plan` saw `vcfg=None` and the server never created the encoder - no images, silently. The engine
side was never the problem: the glm-pack serve loop answers GENI unconditionally (no `--vision` flag needed).

Follow-up (same day, after the heal landed): the healed entry starts the encoder on the CPU (`"gpu": false`), and
the encoder still died at start - `Vision.__init__`'s `isinstance(cfg.get("gpu"), int)` read json's `false` as a
card number (a bool IS an int in Python), appended `--gpu`, and mtmd put the 1075 MiB mmproj on the model's card
(574 MiB free: `cudaMalloc failed: out of memory`, "the vision encoder did not start"). Fixed in
`serve/server.py` (the bool guard the other `gpu` readers already had) with a regression test in
`serve/test_server.py` (`VisionArgs`). Verified end-to-end on the live deployment: `/models` reports
`input_modalities: ["text", "image", "video"]`, and a red-square PNG through `/v1/chat/completions` came back
"Red".
