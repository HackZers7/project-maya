# HY4_PP + vision tower in one maya-hy4 engine

Status: ready-for-agent

## Problem Statement

The operator runs Hy4-Flash on a two-GPU layer split with `HY4_PP` (pipelined prompt prefill, ~20% faster at 8K)
and conversation slots (`MAYA_HY4_SLOT_KEEP=1`). Working with pictures needs the vision tower — but a loaded tower
turns PP off for the whole engine lifetime (a load-time gate in the engine's `pp_init`). So a conversation that mixes
text and pictures today either runs without PP entirely, or the operator unloads and reloads the model by hand every
time a picture arrives: text requests want PP on / vision off, picture requests want PP off / vision on. The manual
reload costs the engine start, a slot flush to disk and back, and breaks the flow of a single conversation.

## Solution

Let PP and the vision tower run together in one engine, with no reloads. The combination is already mechanically
sound: the tower's picture room is *lent* by the head GPU's prompt buffers (`HY4_VISION_LEND`, on by default), so it
never touches the free VRAM PP's `hx` buffer comes from; a forward that carries a picture already takes the serial
path (an existing per-forward gate); and a picture's encode runs between forwards, when the pipeline is drained and
the prompt buffers are idle. The work removes the blanket load-time gate and replaces it with a precise one: PP
stays off only where a picture's room is *not* lent (the `HY4_VISION_LEND=0` comparison mode, or a prompt buffer too
small to hold even a shrunken picture). The operator's conversation then runs in one engine: text prompts pipeline,
a picture encodes between forwards, its forward reads serial, the conversation's slot carries on — PP back on for
the next text prompt.

## User Stories

1. As the operator of a two-GPU Hy4-Flash server, I want PP and the vision tower enabled at the same time, so that
   I never reload the model when a conversation gains a picture.
2. As the operator, I want a text-only prompt in a vision-enabled engine to be read by the PP pipeline, so that long
   prompts keep their ~20% prefill speedup in conversations that contain pictures.
3. As the operator, I want a prompt carrying a picture to read serially, so that picture requests stay correct
   exactly as they are today.
4. As the operator, I want a picture's encode to run between forwards on a drained stream, so that the tower never
   races the pipeline.
5. As the operator, I want the engine to refuse PP with a clear INFO reason when `HY4_VISION_LEND=0` is set, so
   that the comparison mode's kept-free picture room is never silently eaten by PP's `hx` allocation.
6. As the operator, I want the engine to refuse PP with the same clear reason when the prompt buffers cannot hold
   even a shrunken picture's room, so that a picture's own-VRAM allocation never collides with `hx` at request time.
7. As the operator, I want text answers to stay bit-identical with the tower loaded and PP on versus PP off, so that
   enabling the combination changes speed only, never tokens.
8. As the operator, I want conversation slots to keep working across the whole mixed scenario (text, picture,
   text), so that no context is re-read and no picture is re-encoded.
9. As the operator, I want slot identity to stay independent of PP and vision (as it already is), so that slots
   saved under any PP/vision combination restore under any other.
10. As the operator, I want `HY4_PP=1` alone to enable the combination — no new flag — so that my existing
    configuration starts working unchanged.
11. As the operator, I want the server's `load-options` subsystem left untouched, so that this change carries no
    server-side regression surface.
12. As the maintainer, I want the docs (`HY4_PP.md`, `SETTINGS.md`) and the changelog updated in the same commit, so
    that the repo's documentation never describes the old gate.
13. As the maintainer, I want the changelog entry to state the behaviour change without unverified measurements, so
    that nothing claims a speedup that has not been re-measured on the new combination.
14. As the test agent on the GPU machine, I want an executable test plan with phases, commands and pass/fail
    criteria, so that I can verify the change without access to the design conversation.
15. As the test agent, I want the plan to start from environment setup (CUDA toolchain, build, pack with mmproj),
    so that nothing is assumed about the machine's state.
16. As the test agent, I want a failure protocol (fix a point cause, revert the gate on a deep cause), so that a
    failed verification has a defined exit instead of open-ended debugging.

## Implementation Decisions

- **One module changes: the maya-hy4 engine's load-time PP gate** (the `pp_init` function in the model
  implementation). The blanket "a vision tower is loaded" refusal is removed.
- **The replacement gate is precise**: PP stays off when a tower is loaded AND its picture room is not lent by the
  prompt buffers — i.e. `HY4_VISION_LEND=0`, or the arena could not hold even a shrunken picture (the engine's
  `vis_lent` state, already computed by the vision load before `pp_init` runs). The INFO line names
  `HY4_VISION_LEND=0` as the cause. A code comment records why lend is the condition: PP's `hx` and a picture's room
  share the head GPU's free VRAM; lent pictures live in the arena and never touch it.
- **No new configuration surface.** `HY4_PP=1` enables the combination; the feature branch itself is the safety gate
  until the GPU verification runs. No `HY4_PP_VISION`-style flag.
- **The per-forward behaviour is unchanged**: a forward carrying picture tokens takes the serial path (the existing
  `imgs.empty()` gate); the encode stays where it is (between forwards, lending the arena, zeroing what it used).
- **The server is not touched.** The `load-options` subsystem keeps its `vision`+`HY4_PP` conflict check; it fires
  only on an explicit request field, which the operator's env/config path never sends. Removing `load-options`
  (considered dead by the operator) is a separate task if it ever happens.
- **Slots are untouched.** Slot identity already excludes PP and vision; pictures in slots already match by position
  and pixel hash. No migration, no format change.
- **Documentation in the same commit**: the PP doc's "When it runs" and "Limitations" sections gain the lend
  condition and lose "no vision tower loaded"; the settings doc's `HY4_PP` and `HY4_VISION_LEND` rows describe the
  compatibility; the changelog records the behaviour change with no unverified numbers.
- **Delivery shape**: one commit on a branch `hy4-pp-vision` off `main`, in English, in the repo's commit style;
  the push stays with the operator. The GPU verification is a later phase on another machine, merged separately.
- **The test plan lives beside this spec** (`.scratch/hy4-pp-vision/testplan.md`), per the repo's local-markdown
  tracker conventions.

## Testing Decisions

- **What makes a good test here**: only external behaviour is asserted — logit hashes, token identity, engine INFO
  lines, server answers — never internals (thread interleavings, event orders). The repo's own PP testing
  methodology is the prior art: `HY4_LOGIT_HASH` over a prompt of 3+ chunks, compared between PP off and PP on,
  must match hex-for-hex and row-for-row.
- **Seams (one, the highest available)**: the engine binary driven by environment variables and token-id files —
  no new seams are introduced. The server end-to-end scenario is the second arm of the same seam (HTTP requests
  against a running server), already used by the repo's end-to-end checks.
- **The arms** (full commands and pass/fail criteria in the test plan):
  1. *Environment*: CUDA toolchain present, engine builds, unit-test targets pass.
  2. *Pack*: a Hy4 pack with the mmproj packed in; start log shows the tower lent by the prompt buffers.
  3. *Byte identity*: PP0 vs PP1 with the tower loaded, text prompt > 2 chunks — identical hashes.
  4. *The operator's scenario*: server with slots — text, continuation from slot, picture, continuation — PP lines
     on text prompts, serial on the picture's forward, slot restored without re-encode.
  5. *Regression*: PP off + vision on, and PP on + vision off, match `main` on a control prompt.
  6. *The new gate*: `HY4_VISION_LEND=0` + `HY4_PP=1` starts with PP off and the new reason in the log.
- **Failure protocol**: a point cause (a missed ordering, a wrong gate) is fixed within the work; a deep cause
  (arena lifetime, stream structure) reverts the gate and becomes a separate task with the diagnosis attached.
- **Deferred execution**: the dev machine has no CUDA toolchain, so even compilation is phase 1 of the GPU run;
  the branch is accepted as code + docs + plan, verified later by a test agent working from the plan alone.

## Out of Scope

- Server-side automation of model reloads on picture arrival (the auto-swap idea) — superseded by this change.
- Removing or altering the `load-options` subsystem.
- Supporting `HY4_VISION_LEND=0` together with PP (would require moving `hx`'s reservation into the memory plan —
  a larger refactor for a comparison-only mode).
- Pipelining a forward that carries picture tokens (stays serial; a picture's span is a single chunk anyway).
- The GPU verification run itself, and any performance re-measurement of the combination.
- Slot format or identity changes of any kind.

## Further Notes

- The dev machine cannot compile the engine (no nvcc/cmake); the C++ edit is deliberately minimal and conservative,
  but the first build on the GPU machine may still surface a trivial fix.
- Repacking a pack with `--mmproj` changes the pack's file set, which changes slot identity — old slots are
  invalidated by the repack, not by this change. Expected, not a regression.
- The design conversation (a grilling session) settled: the goal (coexistence, not auto-swap), the engine-only
  scope, the LEND=0 refusal, no new flag, English artifacts, the branch/commit shape, and the failure protocol.
