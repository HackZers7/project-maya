# 01: Merge upstream PR #1432 (HY4_LEND) into the local build

**What to build:** upstream PR #1432 (`arpleasa:hy4-lend`, 8 commits) merged onto the local
`main` (v1.1.90 + hy4-pp-vision): `HY4_LEND=1` (opt-in) carves the token window's buffers
packed at the prompt arena's start between prompts and lends the rest to routed experts
(record r at `top - (r + 1) * rec_b`, the hottest highest); a lent expert takes slot
`n_res + k` of its layer through the layer's lend table, so the token path sees it as one
in VRAM. Off by default; refuses (with the reason in the INFO line) beside the DFly2
drafter, tensor parallel, the GPU fetch, `HY4_KV_GROW`, `--chunk` at the token window, or
every expert already in VRAM; beside the MTP block only with `HY4_LEND_MTP=1`.

Conflict resolution against the local tree: `src/hy4/hy4_kernels.cu` and
`tests/hy4_kernels_test.cu` keep BOTH the local `HY4_ABLATE` additions (the include, the
ablate tests, `test_ablate()` in `main`) and the PR's lend additions (the include, the
`lend` namespace, `test_lend_slots()`, the `argv`-taking `main` with the `lend` selector).
`src/hy4/hy4_model.cu` auto-merged; verified that `Model::forward` brackets BOTH the
serial chunk loop and the local `HY4_PP` pipelined path (`pp_go`/`pp_forward`) with
`lend_enter`/`lend_leave`, and that the PR's own `lend_picture` (experts out of the maps,
records below the picture's room freed) composes with the local vision-lend gate.

This deployment runs `--mtp`, so the GPU verification uses `HY4_LEND=1 HY4_LEND_MTP=1`.

**Blocked by:** None.

**Status:** done

- [x] Merge conflicts resolved keeping both ABLATE and LEND (kernels + tests)
- [x] `Model::forward` lend bracket covers the PP path (code-read, recorded here)
- [x] Build clean, full ctest green (incl. `hy4_lend_test`, `hy4_kernels_test_lend_*`)
- [x] GPU verification per `02-gpu-testplan.md` (ticket 02): byte identity with lending
      off, logit parity lend-on vs lend-off, PP + vision + LEND together, decode tok/s
      measured on the two-GPU machine
- [x] docs/SETTINGS.md row present (came with the PR); CHANGELOG entry for the merge

## Comments

- Merge dry-run before the branch: conflicts only in `src/hy4/hy4_kernels.cu` (include
  block) and `tests/hy4_kernels_test.cu` (both-added test blocks + `main`). All resolved
  by keeping both sides; the PR's `main(argc, argv)` wins (its `lend` selector is used by
  the new ctest entries), `test_ablate()` called beside `test_lend_slots()`.
- Upstream's own reverts of #1310/#1312/#1316 do not touch this PR's files.
