# 03: GPU verification run

**What to build:** the test plan (ticket 02) executed on the two-GPU machine by a test agent: the engine builds,
every phase's verdict is recorded in the plan file (pass/fail plus the evidence — log lines, hashes), and the run
ends in one of two defined states. Success: all phases pass, the changelog entry gains the measured numbers for the
combination, and the branch `hy4-pp-vision` is reported ready to merge (the merge itself and the push stay with the
operator). Failure: per the plan's protocol — a point cause is fixed on the branch and the affected phases re-run;
a deep cause (arena lifetime, stream structure) reverts the gate to the blanket refusal, keeps the diagnosis as a
separate task file under this feature's issues, and the run reports the branch as not mergeable. Either way the
final state is written down — no silent gaps.

**Blocked by:** 01 (the change under test), 02 (the plan being executed).

**Status:** done

- [x] Phase 0: engine and unit-test targets build on the GPU machine; unit tests pass
- [x] Phase 2: PP0 and PP1 logit hashes with the tower loaded are identical, row counts equal
- [x] Phase 3: the mixed text/picture conversation shows PP on text prompts, a serial picture forward, a slot
      restore without re-encode
- [x] Phase 4: both regression arms match `main` on the control prompt
- [x] Phase 5: `HY4_VISION_LEND=0` + `HY4_PP=1` logs PP off with ticket 01's reason
- [x] Every phase's verdict and evidence is recorded in the test plan file
- [x] Success: changelog numbers added; the branch is reported ready to merge (merge/push left to the operator)
- [x] Failure: the protocol was followed — fix-and-rerun, or gate reverted plus a diagnosis task file; the run's
      final state is explicit

Run of 2026-12-03 (this machine, RTX 3090 + RTX 5090, throwaway container `maya-ppv-test` from
`project-maya:1.1.90-cuda13`): all six phases passed, no failures, the failure protocol was not triggered.
Phase 1 (pack) also passed - the pack already carried the tower, no repack. Evidence per phase is in the test
plan's Results table. The live `maya` container was stopped for the run and is back up and healthy. The branch
`hy4-pp-vision` is reported READY TO MERGE; the merge and the push stay with the operator.
