# 04: Keep picture signatures on kept conversation slots

**What to build:** Upstream PR #1840 (`b28ecfa0`, `prompt_plan::needs_reread` in `src/nemochonk/nc_serve.cpp`)
checks picture signatures against `cv.kept()` and `cv.live()` before `cv.prepare()` runs, so any kept
conversation or any dropped picture forces a cold re-read from token 0. Returning to a long kept chat that
carries pictures (`0 reused` instead of `slots: took back`) loses the kept slot. Move the ordered
`(input offset, pixel digest)` signature into `nc::convo` so the live conversation and every kept
conversation carry their own signature; reuse a live or kept candidate only when its signature is a prefix
of the new prompt's, cap reuse strictly before the first new picture's input offset, skip incompatible
candidates without poisoning compatible ones, and persist signatures in `.ncslots` layout v2 (skipping
v1 records with a clear log line while keeping CRC-32 checks).

**Blocked by:** None (can start immediately).

**Status:** done

- [x] regression tests in `tests/nemochonk/test_slots.cpp` and `tests/nemochonk/test_vision.py` fail on
      `b28ecfa0` and pass with the fix (A -> B -> A text follow-up and appended picture, dropped reply
      before a new picture, changed pixels / removed pictures, `.ncslots` v2 roundtrip and v1 skip)
- [x] `nc::convo` owns live and kept picture signatures; `prompt_plan::needs_reread` and the blanket
      `cv.kept() != 0` cold-reread rule are gone
- [x] CUDA build and `nc_test_slots` / `test_vision.py` pass inside the Docker toolchain on both GPUs
- [ ] Docker image rebuilt and `maya` recreated; live 2-GPU Maya-L log shows `slots: took back` and
      `reused > 0` when returning to a chat with pictures and when appending a second PNG
- [ ] `docker stats` within limits, model unloaded, test `.ncslots` moved out of the deployment slots dir

## Comments

Red on `b28ecfa0` (CUDA 13, RTX 5090):
- `test_vision.py::check_kept_picture_slots`: `AssertionError: ('cuda', 'A2 text', 0)`.
- `test_vision.py::check_image_prefix`: appending picture 2 over placeholder tokens cached as plain text
  re-read from 0 instead of capping at the last restore point before the picture.

Green with the fix:
- `nc_test_slots` (1-GPU f32/f16/q8, MTP off/on, 2-GPU layer split and TP, bidirectional cross-config
  `.ncslots` restore): PASS.
- `test_vision.py` (CPU + CUDA): ALL VISION TESTS PASS.
- Standalone `ctest`: 4/4 PASS. Host `tools.test_setup_nemochonk` + `tools.test_docker_nemochonk`: 30 OK.
