# 02: Separate NemoChonk's conversation slot file from Qwen4's

**What to build:** `maya-nemochonk` reads the `MAYA_Q4_SLOT_*` environment variables (`src/nemochonk/nc_main.cpp`),
so in the container it inherited Qwen4's `MAYA_Q4_SLOT_FILE=/data/slots/qwen4-35b-a3b.q4slots` and would overwrite
Qwen4's kept conversations on unload. Add `MAYA_NC_SLOT_KEEP` / `CAP` / `MIB` / `FILE` / `FILE_MIB` knobs to
`docker/start.py` (`/data/slots/nemochonk-maya-l.ncslots` by default) and write them into the NemoChonk kept
config's `env` section only.

**Engine limitation found while diagnosing prompt re-reads:** `maya-nemochonk`'s GPU backend returns
`state_io() == false` (`src/nemochonk/gpu/nc_gpu_backend.cu`), so kept conversation slots (RAM/disk) are currently
a no-op on CUDA/HIP/SYCL - only the CPU backend implements `state_io()` (`src/nemochonk/nc_backend_cpu.cpp`).
Within the live conversation, prefix snapshots (`MAYA_Q4_SNAPSHOTS=8`) do reuse the prefix across turns; switching
to another conversation clears the live sequence on GPU. Enabling cross-chat slots on GPU requires upstream engine
support for GPU `state_io()`.

**Blocked by:** None (can start immediately).

**Status:** done

- [x] `docker/start.py` writes `MAYA_Q4_SLOT_*` into `/state/maya-nemochonk-maya-l.json`'s `env` from `MAYA_NC_SLOT_*`
- [x] unit test asserts the kept config's `env` carries the separate `/data/slots/nemochonk-maya-l.ncslots` path
- [x] deployment `docker-compose.yml` and `.env` carry `MAYA_NC_SLOT_*` with NemoChonk's own file
