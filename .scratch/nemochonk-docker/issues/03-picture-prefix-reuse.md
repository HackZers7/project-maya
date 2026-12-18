# 03: Cherry-pick upstream PR #1840 (NemoChonk picture prefix reuse) and verify live

**What to build:** cherry-pick upstream PR #1840 (`2d4973b3857f`, `fix(nemochonk): reuse the conversation prefix
when appending pictures`) onto `main` after `d7031902` (CUDA `state_io()` and kept conversation slots). Previously,
appending a second picture to a conversation forced a cold prefill of the whole prompt (`pictures_differ` compared
the full picture signature). With per-picture `(input offset, pixel digest)` signatures and `prompt_plan::needs_reread`,
both the single-sequence and `--parallel` serving paths reuse the text prefix and earlier pictures when the new
picture starts after the live sequence, while still falling back to cold prefill for ambiguous overlaps or kept
states without picture keys. Add a CHANGELOG entry, run the host unit tests, rebuild the Docker image, and verify
both picture-prefix reuse and GPU kept-slot restore live on the two-GPU server (`nemochonk-maya-l`).

**Blocked by:** None (can start immediately).

**Status:** done

- [x] cherry-picked `upstream/pr-1840` cleanly (`-x`, original authorship preserved) and added a `## Unreleased`
      bullet to `CHANGELOG.md`
- [x] host unit tests `tools.test_docker_nemochonk` and `tools.test_setup_nemochonk` pass
- [x] Docker image `project-maya:local` rebuilt and `maya` container recreated healthy on the new image
- [x] live Test A on `nemochonk-maya-l`: turn 2 with an appended second PNG reuses the pre-picture prefix
      (`cached_tokens` > 0 / engine `reused` > 0), whereas turn 1 read cold
- [x] live Test B: switching to a short chat and back restores the long conversation from a kept GPU slot
      (`reused` > 0, `slots: set aside` / `took back` in the engine log), container memory stays within limits,
      and the model is unloaded afterwards
