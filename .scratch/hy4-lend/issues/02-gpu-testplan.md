# 02: GPU test plan for the HY4_LEND merge

**What to build:** the executable test plan at `.scratch/hy4-lend/testplan.md`: phase 0
(build + ctest 11/11 in a throwaway container), phase 1 (byte identity with lending off
vs the image's reference engine), phase 2 (lending on, CLI: the lend lines, determinism
with `HY4_LEND_ASYNC=0`), phase 3 (the MTP gate with and without `HY4_LEND_MTP`), phase 4
(the operator's full combination in serve mode: `HY4_PP=1` + vision tower + MTP + slots +
lending - text pipelines, a picture encodes through `lend_picture`, PP resumes after),
phase 5 (decode tok/s off vs on, median of 3, regression threshold 5%). Failure protocol
and teardown included.

**Blocked by:** None.

**Status:** done

- [x] The plan names every command, expected output and pass criterion per phase
- [x] The asserted log lines are quoted from the branch's source (`lend_off_reason`,
      `lend_init`, the `HY4_LEND_LOG` suspend/resume prints)
- [x] The lend arms account for this deployment running `--mtp` (`HY4_LEND_MTP=1`)
- [x] The server-env constraint is handled (the engine inherits the server's env, so the
      on/off arms are two throwaway starts via a `docker commit` snapshot)
