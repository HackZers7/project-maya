# 01: Docker's Qwen4-35B-A3B pins UD-Q6_K_XL instead of UD-Q5_K_XL

**What to build:** switch the quant the container's `manage_qwen4` (docker/start.py) pins from unsloth's
UD-Q5_K_XL to UD-Q6_K_XL, now that both shards of the Q6 set sit in the model tree. The kept configuration
embeds its quant (the `--model` shard path and the calibration file), so the entrypoint moves a kept config
naming another quant's folder aside under its quant's name (not `maya-*.json`, so the model API's glob never
shows it) and the setup rewrites the configuration for the pinned quant. Also re-pin UD-Q6_K_XL part 1's
sha256 in `tools/qwen4/download.json` (and `tools/qwen4/spec_manifest.json`) to unsloth's current `main`
(`3260a77d`), where unsloth's "Fix script" commit (`252c8a4e`) replaced the first shard after the manifest's
`400b9113` pin — otherwise the setup's integrity check rejects the freshly downloaded shard.

**Blocked by:** None (can start immediately).

**Status:** done

- [x] `manage_qwen4` pins `UD-Q6_K_XL` (the `quant` constant, the docstrings, the missing-set error, the
      `maya-qwen4-ud-q6_k_xl.json` written-name check, the VRAM comment)
- [x] `tools/qwen4/download.json` pins `3260a77d` and UD-Q6_K_XL part 1's current sha256 in both the `files`
      map and the `quants` section; `tools/qwen4/spec_manifest.json` and the revision assertions in
      `tools/test_qwen4moe_download.py` / `tools/test_qwen4moe_quants.py` follow (29 tests pass)
- [x] a three-scenario simulation of `manage_qwen4` passes (fresh state, stale Q5 config, matching Q6 config)
- [x] both UD-Q6_K_XL shards match their Hub sha256 after download
- [x] the image rebuilds (`docker compose build`), the container starts with `MAYA_MODEL=qwen4-35b-a3b`,
      and the engine loads UD-Q6_K_XL and answers a test request across the RTX 3090 + RTX 5090 split
- [x] the deployment's docker-compose.yml comments and `.env` name UD-Q6_K_XL
