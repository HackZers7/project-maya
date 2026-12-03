# 02: Test plan for the GPU machine

**What to build:** `.scratch/hy4-pp-vision/testplan.md` — an executable checklist the test agent on the two-GPU
machine can run from alone, without the design conversation. Phases, each with commands and pass/fail criteria:
(0) environment — install the CUDA toolchain (nvcc matching the driver), cmake >= 3.24, a C++20 g++; check
`nvidia-smi` lists both GPUs, versions print, head-GPU free VRAM covers `hx` (~192 MB) plus `HY4_PP_KEEP_MB`
(256 MB) on top of the plan; configure with CUDA on and native architectures, build the engine and the unit-test
targets, run them. (1) pack — a Hy4 pack with the mmproj packed in (repack if absent; note the repack invalidates
old slots via slot identity — expected); the start log shows the tower lent by the prompt buffers. (2) byte identity
— `HY4_LOGIT_HASH` PP0 vs PP1 with the tower loaded, a text prompt over twice the chunk (the PP doc's testing
methodology): identical hashes and row counts. (3) the operator's scenario — server with slots on: text, a
continuation from the slot, a request with a picture, a continuation; PP lines on the text prompts, a serial forward
for the picture, the slot restored without a re-encode, sensible answers. (4) regression — PP off + vision on, and
PP on + vision off, match `main` on a control prompt. (5) the new gate — `HY4_VISION_LEND=0` + `HY4_PP=1` starts
with PP off and the reason ticket 01 added. Plus the failure protocol: a point cause is fixed within the work; a
deep cause (arena lifetime, stream structure) reverts the gate and becomes a separate task with the diagnosis
attached. Written in English; asserts external behaviour only (hashes, tokens, INFO lines), never internals.

**Blocked by:** 01 (phase 5 quotes the exact INFO reason string ticket 01 adds; the phases exercise its gates).

**Status:** ready-for-agent

- [ ] Every phase has concrete commands, expected outputs and an explicit pass/fail criterion
- [ ] Phase 0 starts from a bare machine: packages to install, versions to check, the exact cmake configure and
      build commands, the unit-test targets to run
- [ ] Phase 1 covers both cases: pack already has the mmproj, and the repack path (with the slot-invalidation note)
- [ ] Phase 2 uses the repo's documented `HY4_LOGIT_HASH` methodology and states the > 2-chunk prompt requirement
- [ ] Phase 3 lists the four requests in order and what the log must show for each (PP lines, serial picture
      forward, slot restore, no re-encode)
- [ ] Phase 4 names the control prompt and the comparison against `main`
- [ ] Phase 5 quotes the exact INFO reason from ticket 01
- [ ] The failure protocol (point cause vs deep cause, revert path) is written out
- [ ] A reader with no conversation context can execute it top to bottom
