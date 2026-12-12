# 01: Port PR #1596 (without Native EXL3) and local Qwen4 Docker features onto main

**What to build:** a merge branch `qwen4moe-tp2-kvstream` off `main` (v1.2.12, `f1fc7a23`) carrying all ten
non-EXL3 serving and memory capabilities of upstream PR #1596 plus the local Qwen4-35B-A3B Docker features from
`qwen4moe-exl3-tp2-kvstream`, with every EXL3 model/quant file, loader branch, kernel and test removed, and the
shared code paths reconciled with upstream v1.2.12.

**Blocked by:** none.

**Status:** done

- [x] Create `qwen4moe-tp2-kvstream` from `main` and merge `qwen4moe-exl3-tp2-kvstream` (`--no-ff --no-commit`)
- [x] Remove all EXL3 sources, CPU/GPU kernels, loaders, tests, goldens, reference checkout and docs; strip
      `is_exl3_type()` / `is_exl3_model()` / `moe_exl3_*` branches and EXL3-only RPC offload from shared files
- [x] Keep PR #1596's non-EXL3 capabilities: two-GPU tensor parallelism (`--tp`, `MAYA_Q4_TP_EP`,
      `MAYA_Q4_NO_TP_AR2`), KV streaming (`--kv-streaming`, `--kv-resident`), GGUF hybrid CPU expert lane
      (`--pcie-share`, `MAYA_Q4_NO_MOE_DMA`), Direct I/O (`--direct`), hot-cache expert promotion
      (`--adapt-every`, `--adapt-swaps`, `MAYA_Q4_NO_PROMO`), external drafters (`--draft-model`, `--dflash`),
      vision, GPU control vectors and ablation, parallel conversations, calibration and Monitor wiring
- [x] Keep PR #1596's fused GGUF kernels (`q4k_attn_pf.h`, `q4k_gdn_wy.h`, `q4k_hc.h`, `q4k_head.h`,
      `q4k_dec_mm.h`, `q4k_gemv.h`, `q4k_route.h`) and expose the tuning switches (`MAYA_Q4_NO_HELPER`,
      `MAYA_Q4_HOST_ROUTE`, `MAYA_Q4_NO_HC_FUSE`, `MAYA_Q4_POOL_SPIN_US`)
- [x] Keep the local Docker features: `MAYA_QWEN4_*` configuration knobs, the UD-Q5_K_XL quant pin, runtime LoRA
      (`--lora`, `--lora-default`, `MAYA_QWEN4_LORA`) and steered-only conversation slots
- [x] Reconcile with upstream v1.2.12: `argmax_out` / `fast_greedy_argmax` instead of the PR's duplicate greedy
      output path, `dev_part` layer-split placement alongside TP ranks, atomic spin-wait thread pool beside
      `start_async` / `wait_async`, FITQ calibration key, and `Service.remodel` idle-unload / effort handling
- [x] Update `docs/QWEN4.md`, `docs/MODELS.md`, `docs/SETTINGS.md`, `CHANGELOG.md`, and regenerate
      `docs/qwen4moe/PARITY.md` (118 rows, 1802 items, `parity: clean`)
- [x] Pass `tools/check_qwen4moe_clean.py --base main` (`OK, no violations`), Docker syntax checks, and the
      emulated-GPU C++ test suite (`Q4_TINY_OPTIONAL=1 ctest --test-dir /tmp/q4-build`, 133/133 passed)
- [x] Run the `code-review` skill and commit the port, including this ticket, in a single merge commit

## Merge regressions found and fixed during verification

1. **Layer-split state layout and compact KV offsets:** `place()` gave each split part a compact `pt.sl` while
   `slot_ptr_p` / `owned_spans` / `slot_put` indexed the full-model `sl_`, and `page_ptr_by_id` / `put_kpool` /
   `put_pool_dev` used the full-model `kl_` strides instead of `pf(part).kl`. Fixed by budgeting against the
   compact share and then assigning `pt.sl = sl_`, plus indexing compact KV pages through `pf(part).kl`.
2. **Manual layer split with a recurrent-only first part (`test_multi`):** `q4tiny-split` layer 0 is GDN, so
   manual counts `{1, n_layer - 1}` leave device 0 without attention layers or a `page_tab`. `upload_pages()`
   copied to a null pointer; it now skips parts whose `page_tab` is null, as `upload_pages_dev()` did on `main`.
3. **MTP draft double residual combine (`test_backend`):** `mtp_block_attn()` and `mtp_block_moe()` both ran
   `hc_combine()` when fused HC was off. The combine is now deferred to `mtp_block_moe()` only.
4. **Hot-cache promotion corrupting FITQ experts (`test_same_bits` lend):** `q4_expert_tiers::promote()` treated
   experts staged in lent scratch/cache blocks as swappable VRAM residents and copied `max_expert_bytes()` between
   slots. Because FITQ RAM slots are packed to each expert's own `expert_size()`, copying the maximum span
   overwrote neighbouring experts. `promote()` now skips staged copies and only pairs experts that pass
   `same_sizes()`, copying exactly `expert_size(hot_e)` bytes.

## Verification notes and remaining hardware gap

- Emulated GPU (warp widths 16, 32 and 64) C++ suite: 133/133 passed with `Q4_TINY_OPTIONAL=1` (the quantized
  tiny-model fixtures are optional, as on `main`).
- Python `serve` suite (`.venv`): 1693 tests, 9 failures — identical to the pre-merge `main` baseline (ru-locale
  number formatting and the vision idle-unload trio). Python `tools` suite: 1671 tests, 6 errors — identical to
  the pre-merge `main` baseline (missing optional modules and the pre-existing `test_setup_hy4` nesting error).
- Clean-room guard: `result: OK, no violations`. Parity inventory: `parity: clean`.
- CUDA kernel compilation (`gpu_compile_check.sh`) and live GPU runs could not be executed on this host (no
  `nvcc` or GPU). Building the CUDA container and running a live `--tp 2` + `--kv-streaming` check on the target
  GPUs remains the deployment-side verification step.
