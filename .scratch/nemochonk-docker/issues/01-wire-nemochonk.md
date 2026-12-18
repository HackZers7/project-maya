# 01: Add NemoChonk (Mistral 5 Nano Maya-L) to the Docker image and entrypoint

**What to build:** compile `maya-nemochonk` into the Docker image (`docker/build.py`, `docker/build.sh`,
`docker/Dockerfile`) and manage its kept configuration in `docker/start.py` (`manage_nemochonk` plus `MAYA_NC_*`
knobs and `MAYA_MODEL=nemochonk-nano-95b` support, with `maya-nemochonk-maya-l.json` migrated on start). The first start runs the repository's own setup against
`/models/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF` (Maya-L, already downloaded); every start refreshes
the context, KV format, drafting mode, CPU vision (`--vision-cpu`, `--vision-threads`), and refusal ablation flags.
Update the deployment's `docker-compose.yml` and `.env` (keeping `qwen4-35b-a3b` as `MAYA_MODEL`), add a CHANGELOG
entry, rebuild the image, and verify a live load and inference on the two-GPU server.

**Blocked by:** None (can start immediately).

**Status:** done

- [x] `docker/build.py` has a `nemochonk` stage compiling `maya-nemochonk`; `docker/build.sh` checks it and its `ldd`
- [x] `docker/start.py` manages `/state/maya-nemochonk-nano-95b.json` from `MAYA_NC_*` and accepts
      `MAYA_MODEL=nemochonk-nano-95b` (and legacy `nemochonk-maya-l`); vision runs on CPU (`--vision-cpu`); `--ram-gb` stays unset (`auto`)
- [x] unit tests in `tools/test_docker_nemochonk.py` cover the build stage, build.sh check, fresh-state setup,
      knob refresh, ablation toggle, offline `.bin` direction reuse, and missing-model handling
- [x] deployment `docker-compose.yml` and `.env` configured (512K context, `f16` KV, explicit `mtp`, ablation on,
      `MAYA_MODEL=qwen4-35b-a3b` kept)
- [x] targeted tests (66) and downloaded Maya-L / vision / direction sha256 pins pass; image rebuilt and container
      restarted; live `/models/load` + smoke request pass
