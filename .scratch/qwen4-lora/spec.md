# Qwen4 LoRA support: LPFchan Multilingual Fix

Runtime support for the GGUF LoRA adapter
[LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)
(v3.2, rank 37, alpha = rank, effective scale 1.0) in the `maya-qwen4moe` engine,
opted into from the container via `MAYA_QWEN4_LORA=on`.

## Decisions (agreed in design)

- **Mechanism**: native runtime LoRA in the engine — a `--lora FILE` flag with a
  `--lora-default off|on` companion (the `--ablate*` pattern), applying the adapter
  as a rank-37 epilogue `y = x·Wᵀ + (x·Aᵀ)·Bᵀ` on the output projection in **both**
  the CPU and the GPU matmul paths. No offline merge, no quant-specific artifacts.
- **v1 scope**: only adapters touching `output.weight` are supported. The loader
  hard-errors on any other `*.lora_a/b` tensor. Scale is fixed at 1.0; there is no
  scale knob.
- **Artifact**: the LoRA's own GGUF file (`qwen4-35b-a3b-multilingual-fix.gguf`,
  f16, 17.67 MiB). The PEFT safetensors sibling is not used.
- **Placement contract**: the file is placed **manually** ahead of time at
  `<models>/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA/qwen4-35b-a3b-multilingual-fix.gguf`.
  Nothing is added to `tools/qwen4/download.json`; setup does not download it.
- **sha256 pin**: the v3.2 file's sha256 is hardcoded in `docker/start.py`; with
  `MAYA_QWEN4_LORA=on`, a missing file or hash mismatch is a hard error (the
  `MAYA_QWEN4_ABLATE` pattern).
- **Knob**: `MAYA_QWEN4_LORA=off|on` strictly — no path override, no scale.
- **Composability**: the LoRA must work together with `--ablate` (and `--cvec`):
  independent epilogues, both applied. Manual verification covers ablate alone,
  lora alone, and both together.
- **Ticket hygiene**: the issue file is closed (`Status: done`) in the same single
  commit as the code.

## Layout of work

- Engine: flag parsing, GGUF adapter loader, rank-37 epilogue on the output
  matmul (CPU + GPU).
- Plumbing: `cfg["lora"]` recorded like `cfg["ablate"]`, engine args emitted by
  the serve layer.
- Docker: `MAYA_QWEN4_LORA` in `DEFAULTS` + `manage_qwen4`.
- Docs: `docs/QWEN4.md` flags, `docs/SETTINGS.md` prose next to the ablation
  section.
- Ticket: `.scratch/qwen4-lora/issues/01-lora-support.md` with the manual
  multilingual verification checklist.

## Known limitations / risks

- v1 reads only `output.weight` LoRA tensors; a future adapter targeting other
  layers needs loader + epilogue generalisation.
- The GGUF-path quants (UD-*) share the base `output.weight`, so one adapter file
  serves all of them. The EXL3 folder path (`qwen4-exl3-*`) should expose the same
  output layer, but is marked "verify on hardware" in the checklist.
- A quantized output projection means the epilogue runs at activation precision
  next to the dequant matmul; this matches llama.cpp's `--lora` semantics.
