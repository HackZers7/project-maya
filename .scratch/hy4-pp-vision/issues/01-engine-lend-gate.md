# 01: Engine: lend-gate for PP with a vision tower, plus docs and changelog

**What to build:** maya-hy4 starts with `HY4_PP=1` and a vision tower whose picture room is lent by the prompt
buffers (`HY4_VISION_LEND` on, the default — and the arena held even a shrunken picture): PP runs, pictures encode
between forwards as today, picture-carrying forwards stay serial. With `HY4_VISION_LEND=0`, or with an arena too
small for even a shrunken picture, PP stays off and the start log's INFO line says why, naming `HY4_VISION_LEND=0`
as the cause. The blanket "a vision tower is loaded" refusal is gone. A comment at the gate records the reason lend
is the condition: PP's `hx` and a picture's own-allocated room share the head GPU's free VRAM; a lent picture lives
in the arena and never touches it. No new configuration surface — `HY4_PP=1` alone enables the combination. In the
same pass, the documentation stops describing the old gate: the PP doc's "When it runs" and "Limitations" state the
lend condition and that a picture's forward reads serial while the encode runs between forwards; the settings doc's
`HY4_PP` and `HY4_VISION_LEND` rows describe the compatibility; the changelog records the behaviour change with no
unverified measurements (the GPU run adds numbers later). All on branch `hy4-pp-vision`, one commit, English, the
repo's commit style; the server and `load-options` are not touched.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] `HY4_PP=1` with a tower and a lent picture room: the start log shows PP on (no "a vision tower is loaded"
      refusal), the INFO line for vision still shows the room lent by the prompt buffers
- [ ] `HY4_VISION_LEND=0` + `HY4_PP=1`: PP off, the INFO line names `HY4_VISION_LEND=0` as the cause
- [ ] Tower whose room did not fit the arena (engine reports `vision_room` not lent): PP off with the same reason
- [ ] The gate's comment explains the shared-free-VRAM reason (hx vs an own-allocated picture room)
- [ ] No new env var or flag; `pp_init`'s other gates unchanged; the per-forward `imgs` serial gate unchanged
- [ ] PP doc: "When it runs" and "Limitations" describe the lend condition, the serial picture forward, the
      between-forwards encode; "no vision tower loaded" is gone
- [ ] Settings doc: `HY4_PP` and `HY4_VISION_LEND` rows describe the compatibility both ways
- [ ] Changelog entry states the behaviour change, no speedup numbers, no "tested" claims
- [ ] Server tree untouched (`serve/`, `load-options`, its tests)
- [ ] One commit on `hy4-pp-vision`, English, repo style; not pushed
