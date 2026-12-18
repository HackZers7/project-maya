# NemoChonk in Docker

Wire Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, Maya-L quant) into this fork's Docker image and entrypoint,
following the existing `manage_glm` / `manage_hy4` / `manage_qwen4` pattern:

- `docker/build.py` compiles the `maya-nemochonk` engine at image build time (`--stage nemochonk`), and
  `docker/build.sh` verifies the binary and its shared libraries in the image.
- `docker/start.py` manages `/state/maya-nemochonk-nano-95b.json` (renaming an existing `maya-nemochonk-maya-l.json`):
  on the first start it runs Maya's own setup
  (`./maya.sh --setup --model nemochonk-maya-l --model-dir /models/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF ...`)
  against the mounted model tree, and on every start it refreshes the kept configuration from `MAYA_NC_*`.
- The deployment keeps `MAYA_MODEL=qwen4-35b-a3b` as the default; NemoChonk is loaded or hot-swapped at runtime via
  `POST /models/load {"model": "nemochonk-nano-95b"}`, the same name inference uses.
- Runtime defaults for the deployment: 512K context, `f16` KV cache (VRAM-resident; the engine ignores KV streaming),
  explicit `mtp` drafting, vision projector on CPU (`--vision-cpu`), refusal ablation on in the deployment `.env`,
  and the engine's own `auto` RAM tier (`--ram-gb` unset).
