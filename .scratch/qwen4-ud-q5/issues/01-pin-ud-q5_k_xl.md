# 01: Docker's Qwen4-35B-A3B pins UD-Q5_K_XL instead of UD-Q4_K_XL

**What to build:** switch the quant the container's `manage_qwen4` (docker/start.py) pins from unsloth's
UD-Q4_K_XL to UD-Q5_K_XL, now that both shards of the Q5 set sit in the model tree. The kept configuration
embeds its quant (the `--model` shard path and the calibration file), so the entrypoint must also handle the
config written for the old quant: one naming another quant's folder is moved aside under its quant's name
(not `maya-*.json`, so the model API's glob never shows it) and the setup rewrites the configuration for the
pinned quant. A config already naming the pinned quant is only refreshed from MAYA_QWEN4_* as before.

**Blocked by:** None (can start immediately).

**Status:** done

- [x] `manage_qwen4` pins `UD-Q5_K_XL` (the `quant` constant, the docstring, the module docstring, the
      missing-set error, the `maya-qwen4-ud-q5_k_xl.json` written-name check)
- [x] a kept config whose `--model` is outside the pinned quant's folder is moved aside as
      `maya-qwen4-<old-quant>.json.bak` and the setup reruns (verified by a three-scenario simulation of the
      real `start.py`: fresh state, stale Q4 config, matching Q5 config - 13/13 checks)
- [x] the Q5 set's shard sizes match the download manifest's pins (27,838,636,640 + 15,360,344,256 bytes)
- [x] the VRAM comment updated (27.5 GB resident; the 3090 still cannot hold it)
- [x] the live deployment's kept config hand-switched to the Q5 shards and
      `qwen4moe-calibration-ud-q5_k_xl.txt` (a missing calibration store is fine: the engine measures and
      writes it at the first start), with the Q4 config kept as `maya-qwen4-ud-q4_k_xl.json.bak`; works on
      the next container restart, before any image rebuild
- [x] the deployment's docker-compose.yml comments name UD-Q5_K_XL and 27.5 GB

## Comments

The image rebuild is still pending: `docker/build.sh` archives a committed ref, so the start.py change reaches
the image only after this branch is committed and the image is rebuilt (`docker compose up -d` then recreates
the container). Until then the hand-switched kept config carries the Q5 set on the current image.

VRAM headroom on the RTX 5090 (32 GB): Q5's resident weights are ~27.5 GB where Q4's were ~24.5, ~3 GB
heavier; with the deployment's f16 KV and a 65536-position resident window the fit is tighter than before.
If the first load falls short, `MAYA_QWEN4_KV=q8` or a smaller `MAYA_QWEN4_KV_RESIDENT` are the levers - the
compose file's own comments say a number there is this PC's tuning, not the engine's.
