# GLM decode optimizations - upstream PRs A/B on this PC (2026-12-04)

Branch `glm-decode-opts`: upstream PRs #1147, #1148, #1018, #960 (2 commits), #1016
cherry-picked onto main (v1.1.94). #1166 (prompt-lookup drafts) was dropped up front here:
it hooks the DFlash decode path only, and this PC drafts with the model's own MTP block.
(Update, 2026-12-05: picked after all when DFlash2 itself was retried - see
`2026-12-05-glm-pool-dflash.md`; it stays off by default.)

Setup: RTX 3090 + RTX 5090 (no NVLink), Ryzen 7 5800X (1 socket), 94 GB RAM with a 62 GB
pinned expert tier, NVMe. GLM-5.3-Flash Maya-M (110 GB), 300K context, KV streaming on,
`--prefill 16384`, MTP drafting. Method: `bench/glm_speed.py` (3 runs a config, medians;
greedy, fixed prompts, a fresh container per config). Engine decode stats from the
container log.

## Results (tok/s, medians of 3)

| Config | decode | prefill (~30K) | longctx decode |
| --- | ---: | ---: | ---: |
| previous image (baseline) | 17.40 | 469.6 | 21.00 |
| new image, all flags off | 20.10 | 538.0 | 22.90 |
| `SHEXP_SIDE=1` (#1147) | 21.70 | 543.3 | 22.30 |
| `POOL_FILL=1` (#1148) | 21.10 | 510.4 | 20.60 |
| `FETCH_EARLY=1` (#1018) | 21.10 | 503.8 | 20.70 |
| `DEMOTE=all ADMIT=all` (#960, re-measured after the name fix) | 22.70 | 540.3 | 21.30 |
| `AHEAD=2 CHUNKS=4 THREADS=4 INFLIGHT=8` (#1016) | 19.40 | 542.8 | 20.70 |
| `SHEXP_SIDE=1 FETCH_EARLY=1` (kept) | 21.30 | 516.6 | 20.40 |

Run-to-run drift is ±10-15% (warm-up: later runs of a config are faster as the expert
cache settles), so only effects past ~10% are resolvable; none of the flags produced one.

## Why so little: where decode time goes here

Engine stats, typical decode: `47 ms/tok | vram hit 75% | ram fetches ~21/tok | disk
~0.3 reads/tok, ~1 ms/tok | cpu lane ~70/tok in ~44 ms/tok`. The CPU lane (the Ryzen
computing the experts that fit neither VRAM nor the fetch window) is ~44 of the ~47
ms/tok - the decode is CPU-lane-bound. The disk the PRs #960/#1016/#1018 optimize costs
~1 ms/tok on this PC (the 110 GB model just fits VRAM + the 62 GB RAM tier), so their
ceiling here is a few percent; the +21% / 17% of the PR threads were measured on
disk-bound setups (2x RTX 5090 with a smaller relative tier, a 7900 XT on Windows).

- **#1147 SHEXP_SIDE**: maybe +2-3% decode, bit-exact, no cost. KEPT ON. (Inactive on
  the CUDA-graph path - `MAYA_GLM_KDA_GRAPH`, off here - the flag gates itself off.)
- **#1148 POOL_FILL**: no effect - the pool budget on this 2-GPU split has almost no
  leftover past one slot an expert (the flag added ~15 slots a card). Off.
- **#1018 FETCH_EARLY**: speed-neutral here. The PR thread reports it also fixes a
  wait_seq race that corrupted ~1% of disk-streamed experts on the legacy path (not
  mentioned in the commit message or SETTINGS.md). KEPT ON for the fix.
- **#960 DEMOTE/ADMIT**: no resolvable effect - disk reads are already ~0.3/tok, and the
  decode median (the highest of the matrix) sits inside the ±10-15% drift band with the
  disk counters unchanged. Off (right flag for a disk-bound machine, not this one).
  NOTE: the first measurement of this pair ran with DEMOTE silently OFF - the upstream
  commit reads `STRATA_GLM_DEMOTE` while the docs and commit message say
  `MAYA_GLM_DEMOTE` (fixed on this branch; the row above is the re-measurement with the
  fix, and it confirms the verdict).
- **#1016 AHEAD**: slower on cold runs (17.9 tok/s run0): the 4 reader threads steal
  cores from the CPU lane, which is the bottleneck. Off.

## The actual lever, if decode needs to go faster

The CPU lane. Not covered by these PRs: #1054 (WORKERS_FAST) was skipped as NUMA-oriented
(dual-Xeon measurements), but its micro-optimizations (skip empty MoE launches, sampling
over the reduced vocab) are architecture-independent and worth a separate look.
