# 05: Enable kept conversation slots for steered conversations

**What to build:** With refusal ablation on by default (`MAYA_NC_ABLATE=on`, `steer_key = 2`), every normal request
was excluded from kept slots: `nc_convo.cpp`'s `set_aside()` and `save()` returned early for `steer_key != 0`, and
`set_steer(key)` wiped the live conversation and all kept ones on any key change. Track `steer_key` per live and
per kept conversation (`kept_conv`), set the old live conversation aside under its old key when the request's key
changes (when `keep_max > 0` and `state_io()` allows), only restore kept candidates whose `steer_key` matches, and
persist the key in `.ncslots` layout v3 (skipping v1/v2 files cleanly after the header CRC check, with per-record
CRC-32 unchanged).

**Blocked by:** None (can start immediately).

**Status:** done

- [x] regression tests in `tests/nemochonk/test_slots.cpp` and `tests/nemochonk/test_vision.py` fail before the
      fix and pass with it (ablated A -> B -> A resumes from RAM and `.ncslots` v3; `ablate=0` and `ablate=1`
      never reuse each other's state in RAM or on disk; cold requests reuse 0; v1/v2 `.ncslots` skipped)
- [x] per-conversation `steer_key` in `nc::convo`, steering-key change sets the old live conversation aside,
      `.ncslots` layout v3 with per-record CRC-32 and picture signatures
- [x] CUDA build (`sm_86` + `sm_120`), `nc_test_slots` (1-GPU and 2-GPU split/TP), `ctest` (4/4),
      `test_vision.py` (CPU + CUDA), and host `tools.test_docker_nemochonk` + `tools.test_setup_nemochonk` pass
- [x] Docker image rebuilt and `maya` recreated; live 2-GPU Maya-L with default `ablate=on` logs `slots: set aside`,
      `slots: took back`, and `reused > 0`; flipping `"ablate": false` on the same history reuses no ablated state
- [x] `docker stats` checked, model unloaded, test `.ncslots` files moved to `/tmp/maya-slots-backup/`

## Comments

Red before the fix (CUDA 13, RTX 5090):
- `nc_test_slots`: `FAIL: ... ablated A -> B sets A aside under key 2`, `ablated A2 resumes from kept slot (got 0)`,
  `steered conversation is written to .ncslots`, `v2 .ncslots skip is logged clearly`.
- `test_vision.py::check_steered_kept_slots`: `AssertionError: ('cuda', 'ablated A2', 0)`.

Green with the fix:
- `nc_test_slots` (CPU f32/f16/q8, CUDA 1-GPU f32/f16/q8, MTP off/on, 2-GPU layer split and TP, bidirectional
  cross-config `.ncslots` restore): PASS.
- `test_vision.py` (CPU + CUDA, including `check_steered_kept_slots` with `--ablate-default on`): ALL VISION TESTS PASS.
- Standalone `ctest`: 4/4 PASS. Host `tools.test_setup_nemochonk` + `tools.test_docker_nemochonk`: 30 OK.

Live verification (`project-maya:local` rebuilt from `898c7cdf`, 2-GPU Maya-L split, default `MAYA_NC_ABLATE=on`,
3,113-token chat A with a PNG -> short chat B -> chat A -> same history with `"ablate": false` -> chat A):
- Chat B displaced ablated A: `slots: set aside a conversation of 3134 tokens (189.7 MiB, 3 restore points)`.
- Returning to A (no `ablate` key): `slots: took back a conversation of 3134 tokens (3 restore points)`,
  `prompt 3152 tokens (3134 reused)`.
- Same history with `"ablate": false`: A set aside (281.0 MiB), and the engine read from scratch:
  `prompt 3152 tokens (0 reused) in 2082.4 ms`.
- Returning to A again (default `ablate=on`): `slots: took back a conversation of 3166 tokens (6 restore points)`,
  `prompt 3178 tokens (3166 reused)`.
- Unload wrote `.ncslots` v3 (`slots: wrote 2 conversations (6358 tokens, 532.3 MiB)`); `docker stats` peaked at
  13.64 GiB / 80 GiB loaded and 526.8 MiB unloaded; test `.ncslots` files moved to `/tmp/maya-slots-backup/`.
