# GLM pool growth, DFlash2 and prompt-lookup drafts - A/B on this PC (2026-12-05)

Follow-up to `2026-12-04-glm-decode-opts.md`: can the expert pool be grown so
`MAYA_GLM_POOL_FILL` (#1148) gets room, and is DFlash2 (with #1166's prompt-lookup
drafts) worth switching to from the MTP block. Same setup and method as the first
round (3 runs a config, medians; the keepers `SHEXP_SIDE=1 FETCH_EARLY=1` on
everywhere; `bench/glm_speed.py` + `bench/glm_copy_probe.py`).

## The pool cannot be grown here

The setup log settles it: the pool holds **104-144 of 256 experts a layer**
(CUDA0 18.5 GB / 2282 slots, CUDA1 23.4 GB / 2837 slots) - it never reaches one
slot an expert, so POOL_FILL's precondition (budget left past one slot an expert)
does not exist on this split; the flag added ~15 slots in round 1. What the knobs
actually do:

| Knob | Effect measured | Verdict |
| --- | --- | --- |
| `MAYA_GLM_PREFILL=8192` | prompt borrow 3184 -> 2212 MB, but prefill 517 -> 430 tok/s (-17%): chunk overhead beats the saved evictions | rejected, keep 16384 |
| `MAYA_GLM_KV_RESIDENT=32768` | freed ~0.1 GB a card (state/KV 0.46->0.38, 0.62->0.50 GB); CUDA1's "other" grew and ate it - pool 5152 -> 5136 slots | no effect, keep 65536 |
| `MAYA_VRAM_LATE_MB=0` | not tried: the engine measured on this PC that the late allocations need those ~800 MiB; overriding risks runtime OOM | left alone |

## DFlash2 vs the MTP block

`MAYA_DRAFT=dflash2` (setup downloads the 0.7 GB Anbeeld DFlash2 drafter; the MTP
config is backed up as `config/maya-glm-5.3-flash.json.mtp-backup`). Drafter
acceptance 78-84%.

| Drafting | decode | prefill (~30K) | longctx decode |
| --- | ---: | ---: | ---: |
| MTP block (round-1 combo) | 21.30 | 516.6 | 20.40 |
| DFlash2 | 17.70-18.60 | 592-609 | 19.70-20.10 |

Decode -12-15% on DFlash2, prefill +13-15% (stable across runs; the DFlash path
shows ram fetches ~0 and the CPU lane carrying ~90-100 experts/tok vs ~70 on MTP).
The old local measurement (DFlash2 12 vs MTP 23-27 tok/s) no longer reproduces -
the DFlash path improved since. For this decode-heavy, slot-cached agentic use MTP
stays the default; DFlash2 is the prefill-oriented alternative.

## MAYA_GLM_LOOKUP (#1166) on the DFlash path

Copy probe: `bench/glm_copy_probe.py` - the answer reproduces a ~5K-token document
verbatim; the lookup's target workload. Probes compare run N to run N (a repeated
document drafts better on the second run regardless - the drafter has seen it).

| Config | bench decode | prefill | longctx | probe 1 | probe 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LOOKUP off | 18.60 | 609.4 | 20.10 | 19.30 | 28.80 |
| LOOKUP=1 | 17.50 | 626.5 | 19.30 | 17.30 | 24.30 |
| LOOKUP=2 | 17.10 | 558.6 | 19.10 | 19.00 | 28.20 |

Both modes lose: =1 is slower everywhere (the per-round host work - propose/observe
over a 300K-token index - costs more than its drafts win back when the drafter
already lands 78-84%); =2 matches off on the probes but is slower on the bench.
The PR's +2.4-6% were measured on GPU-bound 8x3090 agentic sessions; this box is
CPU-lane-bound, a different balance. LOOKUP stays off; #1166 remains on the branch,
off by default.

## Deployment state after the round

MTP restored from the backup config; `MAYA_GLM_LOOKUP` / `MAYA_DRAFT` remain
.env-switchable (the compose `MAYA_DRAFT` hardcode `'mtp'` was parameterized
during the round - it had silently forced MTP on the first DFlash attempt).
