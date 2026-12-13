# 03: Allow the container's /models mount for runtime LoRA paths

**What to build:** let runtime LoRA requests resolve adapters placed beside the
model trees in the container's `/models` mount (e.g.
`models/LPFchan/.../adapter.gguf` and `models/0xHgageface/.../adapter.gguf`),
not only inside a single config's `installer.models_dir`.

**Blocked by:** 02-runtime-lora-swap.

**Status:** done

## Problem

In the container, `docker/start.py` writes each config's `installer.models_dir`
as the model's own GGUF tree (e.g. `/models/unsloth/Qwen4-35B-A3B-GGUF`), while
hand-placed adapters live in sibling folders under `/models` (`/models/LPFchan`,
`/models/0xHgageface`). `models_dirs()` therefore rejected those adapter paths
as outside the models folders.

## Change

- `serve/models.py`: `models_dirs()` also accepts existing directories listed in
  `MAYA_MODELS_DIRS` (`os.pathsep`-separated), keeping the same home/project
  exclusions.
- `docker/start.py`: defaults `MAYA_MODELS_DIRS` to `/models`.
- `docs/SETTINGS.md`: documented `MAYA_MODELS_DIRS`.
- `serve/test_load_options_service.py`: covers resolving an adapter under an
  extra mount root and still refusing paths outside every allowed root.

## Validation

- `python -m unittest serve.test_load_options_service serve.test_models`:
  101 tests passed.
