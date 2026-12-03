# Test plan: HY4_LEND on the two-GPU build (hy4-lend)

This plan verifies, on the two-GPU machine, the branch that merges upstream PR #1432
(`HY4_LEND` - the idle prompt arena lent to routed experts between prompts) into the local
build (v1.1.90 + hy4-pp-vision). It is executable on its own: every phase gives its
commands, the expected outputs and an explicit pass/fail criterion. Run the phases in
order.

Only external behaviour is asserted - logit hashes, generated tokens, INFO/log lines,
HTTP answers, tok/s figures - never internals.

## The machine and the fixed facts

Same machine and deployment as `.scratch/hy4-pp-vision/testplan.md` (verified there
2026-12-03; re-verified in phase 0 here):

- GPUs: CUDA0 = RTX 3090 (24576 MiB), CUDA1 = RTX 5090 (32607 MiB); the kept config's
  `--main-gpu 0` puts the head and the MTP block on CUDA0.
- Image: `project-maya:1.1.90-cuda13` (nvcc 13.0.48, g++ 13.3.0, cmake/ctest 4.5.1,
  ninja 1.13.2 under `/opt/project-maya/.venv/bin/`, ccache). The image's own engine
  `/opt/project-maya/build/maya-hy4` is the phase-1 reference binary.
- Live deployment: container `maya`, serving on `127.0.0.1:8082`; STOPPED for the whole
  run (the user approved testing; the previous run stopped/started it the same way),
  restarted in the teardown.
- Mounts shared with the live deployment: `models` -> `/models`, `config` -> `/state`,
  `data/slots` -> `/data/slots`, `data/maya` -> `/opt/project-maya/data` (all under
  `/home/hackzers/containers/docker/project-maya/`).
- The Hy4 pack `/models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4` carries the vision
  tower (verified; not re-checked here - nothing in this branch touches the pack).
- Kept engine config: `--pack ... --mtp --main-gpu 0 --max-context 307200
  --kv-streaming on --kv-resident 65536 --chunk 2048`. **`--chunk 2048`**: "over 2
  chunks" below means over 4096 tokens.
- The live server config runs with drafting on (`--mtp`), so every server-mode lend arm
  needs `HY4_LEND_MTP=1` (the gate refuses lending beside the MTP block without it).
- Where the log lines land (as in the previous plan): engine stderr (the `INFO lend: ...`
  lines at load, the `maya-hy4: HY4_LEND: ...` suspend/resume lines, `HY4_LOGIT_HASH`) ->
  `/opt/project-maya/maya-hy4-flash.log` in the container; in `--serve` mode the load-time
  INFO sentences are re-printed by the server as `[maya] INFO ...` in `docker logs`.
- The repo on the host: `/mnt/projects/project-maya`, branch under test `hy4-lend`. The
  source gets into the container as a `git archive` tar.

## The lines this plan asserts (quoted from the branch's source)

- `INFO lend: off (the MTP block is loaded; HY4_LEND_MTP=1 lends beside it)` - the gate
  with `--mtp` and no `HY4_LEND_MTP` (`lend_off_reason`, src/hy4/hy4_lend.hpp).
- `INFO lend: beside the MTP block (HY4_LEND_MTP=1): ...` - lending on beside MTP.
- `INFO lend: CUDA<d> lends <X> GB (<N> experts)` - one per lending GPU.
- `HY4_LEND` unset: **no** `INFO lend:` line at all (`lend_init` returns before any line).
- With `HY4_LEND_LOG=1`, per prompt/picture: `maya-hy4: HY4_LEND: CUDA<d> suspended for
  ...` and `... resumed: ...` on stderr.

## Conventions

- `export WORK=/mnt/projects/project-maya T=maya-lend-test` first.
- `mark_engine` / `engine_since` as in the previous plan (wc -l + tail on the engine log).
- `SINCE=$(date -u +%Y-%m-%dT%H:%M:%S)` + `docker logs --since "$SINCE" "$T"` for the
  server's own log.

## Phase 0 - environment and build

1. Stop the live server (it saves its state; allow up to 2 min):

   ```sh
   docker stop maya
   docker ps --format '{{.Names}}' | grep -x maya && echo "STILL RUNNING - do not continue" || echo "maya stopped"
   ```

2. The throwaway env, mirroring the live compose env with `MAYA_MODEL=hy4-flash` and
   `HY4_PP=1`, WITHOUT any `HY4_LEND*` key (the lend arms add them per phase):

   ```sh
   cat > /tmp/maya-lend-test.env <<'EOF'
   MAYA_UPDATE_CHECK=0
   MAYA_GPUS=0,1
   MAYA_MODEL=hy4-flash
   MAYA_START_UNLOADED=1
   MAYA_IDLE_UNLOAD_S=900
   MAYA_RAM_GB=62
   MAYA_CONTEXT=307200
   MAYA_DRAFT=mtp
   MAYA_PORT=8080
   MAYA_VISION=yes
   MAYA_VISION_THREADS=8
   MAYA_KV_STREAMING=on
   MAYA_GLM_KV_RESIDENT=65536
   MAYA_HY4_KV_RESIDENT=65536
   MAYA_GLM_PREFILL=16384
   MAYA_HY4_PREFILL=2048
   MAYA_PARALLEL=1
   MAYA_ABLATE=on
   MAYA_HY4_ABLATE=on
   MAYA_GLM_SLOT_KEEP=1
   MAYA_GLM_SLOTS=32
   MAYA_GLM_SLOT_GB=64
   MAYA_GLM_SLOT_DIR=/data/slots/glm-5.3-flash
   MAYA_HY4_SLOT_KEEP=1
   MAYA_HY4_SLOT_CAP=4
   MAYA_HY4_SLOT_RAM_GB=0
   MAYA_HY4_SLOT_GB=32
   MAYA_HY4_SLOT_DIR=/data/slots/hy4-flash
   MAYA_MANAGE_ALLOW=10.0.2.2
   HY4_DENSE_MAX=8192
   HY4_STREAM_PIPE=1
   HY4_LAT16=1
   HY4_VISION=on
   HY4_PP=1
   EOF
   ```

3. Start the throwaway container (same image, mounts, port 8082, both GPUs, 80g):

   ```sh
   docker run -d --name "$T" --gpus all \
     --memory 80g --memory-swap 80g \
     -p 127.0.0.1:8082:8080 \
     -v /home/hackzers/containers/docker/project-maya/models:/models \
     -v /home/hackzers/containers/docker/project-maya/config:/state \
     -v /home/hackzers/containers/docker/project-maya/data/slots:/data/slots \
     -v /home/hackzers/containers/docker/project-maya/data/maya:/opt/project-maya/data \
     --env-file /tmp/maya-lend-test.env \
     project-maya:1.1.90-cuda13
   for i in $(seq 1 30); do curl -sf http://127.0.0.1:8082/health && break; sleep 2; done
   ```

   Expected: health JSON with `"unloaded": true`.

4. Toolchain + GPU check (as the previous plan's phase 0 steps 4-5): nvcc 13.0.48,
   g++ 13.3.0, cmake/ctest 4.5.1, ninja 1.13.2; GPU 0 RTX 3090 and GPU 1 RTX 5090 both
   ~fully free.

5. Copy the branch's source in and prove it is the branch:

   ```sh
   git -C "$WORK" archive --format=tar --output=/tmp/hy4lend.tar hy4-lend
   docker cp /tmp/hy4lend.tar "$T":/tmp/
   docker exec "$T" bash -lc 'rm -rf /tmp/hy4lend-src && mkdir -p /tmp/hy4lend-src && \
     tar -xf /tmp/hy4lend.tar -C /tmp/hy4lend-src && \
     cp -a /opt/project-maya/third_party/llama.cpp /tmp/hy4lend-src/third_party/llama.cpp'
   docker exec "$T" bash -lc 'ls /tmp/hy4lend-src/src/hy4/hy4_lend.hpp && \
     grep -c "test_lend_slots\|test_ablate" /tmp/hy4lend-src/tests/hy4_kernels_test.cu'
   ```

   Expected: `hy4_lend.hpp` listed; the grep count is 4 or more (both test suites kept).
   NOTE: `git archive hy4-lend` needs the merge committed, and the repo's convention
   commits the merge only after this run (the ticket marked done rides in the same
   commit). So archive the staged merge tree instead: `git -C "$WORK" add -A && \
   git -C "$WORK" archive --format=tar --output=/tmp/hy4lend.tar $(git -C "$WORK" write-tree)`
   (the tree id of the staged index; this is the path the run below used).

6. Configure and build (the previous run's two adaptations included:
   `-DCMAKE_MAKE_PROGRAM` and `-DMAYA_GGML_DIR`):

   ```sh
   docker exec "$T" bash -lc '/opt/project-maya/.venv/bin/cmake -S /tmp/hy4lend-src -B /tmp/hy4lend-build -G Ninja \
     -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;120" \
     -DCMAKE_MAKE_PROGRAM=/opt/project-maya/.venv/bin/ninja \
     -DMAYA_GGML_DIR=/tmp/hy4lend-src/third_party/llama.cpp \
     -DCMAKE_C_COMPILER=/usr/lib/ccache/gcc -DCMAKE_CXX_COMPILER=/usr/lib/ccache/g++ \
     -DCMAKE_CUDA_COMPILER=/usr/lib/ccache/nvcc -DMAYA_BUILD_TESTS=ON && \
     /opt/project-maya/.venv/bin/cmake --build /tmp/hy4lend-build --target \
       maya-hy4 hy4_plan_test hy4_populate_test hy4_ring_test hy4_pstream_test hy4_snap_test \
       hy4_experts_test hy4_kernels_test hy4_vision_test hy4_lend_test'
   ```

   Pass: every target built (`/tmp/hy4lend-build/maya-hy4` exists).

7. Run the hy4 unit tests:

   ```sh
   docker exec "$T" bash -lc '/opt/project-maya/.venv/bin/ctest --test-dir /tmp/hy4lend-build -R hy4 --output-on-failure'
   ```

   Expected: `100% tests passed, 0 tests failed out of 11` - the previous 8 plus
   `hy4_lend_test`, `hy4_kernels_test_lend_par`, `hy4_kernels_test_lend_serial`.

**Phase 0 pass criterion:** the build succeeds and ctest reports 11/11.

## Phase 1 - regression: lending off is byte-identical to the reference

The PR promises `HY4_LEND` off launches the grouping kernels exactly as before. Same CLI
run as the previous plan's phase 2 (6000 ids, gen 16, deterministic settings), `HY4_LEND`
unset, with the branch binary and with the image's reference binary.

1. The ids file (as before):

   ```sh
   docker exec "$T" bash -lc 'cd /tmp/hy4lend-src && /opt/project-maya/.venv/bin/python3 - <<'"'"'PY'"'"'
   import sys
   sys.path.insert(0, "tools")
   from strata_tokenizer import Tokenizer
   tk = Tokenizer.from_dir("/models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4/tokenizer")
   ids = tk.encode(open("README.md", encoding="utf-8").read() * 40)[:6000]
   open("/tmp/ids-6k.txt", "w").write(",".join(map(str, ids)))
   print(len(ids), "ids")
   PY'
   ```

2. Preserve the reference, run both binaries:

   ```sh
   docker exec "$T" bash -lc 'cp -a /opt/project-maya/build/maya-hy4 /tmp/maya-hy4-reference && \
     for bin in /tmp/hy4lend-build/maya-hy4 /tmp/maya-hy4-reference; do
       tag=$(basename $(dirname $bin))
       CUDA_VISIBLE_DEVICES=0,1 HY4_HOT=0 HY4_Q4X=0 HY4_ROUTE=stream HY4_LOGIT_HASH=1 \
         HY4_PP=0 HY4_VISION=on \
         $bin --pack /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4 \
         --max-context 32768 --chunk 2048 --kv q8 --ids @/tmp/ids-6k.txt --gen 16 \
         2>&1 | tee /tmp/off-$tag.log | grep -E "HY4_LOGIT_HASH|INFO lend"
     done'
   ```

**Phase 1 pass criterion:** the two `HY4_LOGIT_HASH` lines are identical (hex and rows);
NEITHER log holds an `INFO lend:` line (unset = silent). Cross-check: the hash should
also equal `2cc7fe7a527d73b4 over 22 rows` recorded for this exact run in the
hy4-pp-vision run (same machine, same settings) - a mismatch there with the two binaries
matching each other means the machine/pack drifted, not the branch; record it.

## Phase 2 - lending on, CLI: the lines, determinism, a completed run

Same run, branch binary, lending on and deterministic (`HY4_LEND_ASYNC=0` - refills in
line), `HY4_LEND_LOG=1`. No `--mtp` here (the CLI runs of phase 1 had none; this keeps
the gate's MTP clause out and the comparison clean).

```sh
docker exec "$T" bash -lc 'for i in 1 2; do
  CUDA_VISIBLE_DEVICES=0,1 HY4_HOT=0 HY4_Q4X=0 HY4_ROUTE=stream HY4_LOGIT_HASH=1 \
    HY4_PP=0 HY4_VISION=on HY4_LEND=1 HY4_LEND_ASYNC=0 HY4_LEND_LOG=1 \
    /tmp/hy4lend-build/maya-hy4 --pack /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4 \
    --max-context 32768 --chunk 2048 --kv q8 --ids @/tmp/ids-6k.txt --gen 16 \
    2>&1 | tee /tmp/on$i.log | grep -E "INFO lend|HY4_LEND|HY4_LOGIT_HASH"
done'
```

Expected, per run:
- `INFO lend: CUDA0 lends <X> GB (<N> experts)` and `INFO lend: CUDA1 lends ...` (both
  GPUs have CPU-lane layers at this context, so both lend; N > 0);
- at least one `maya-hy4: HY4_LEND: CUDA<d> suspended for a prompt of 2048 rows ...` and a
  matching `resumed:` line (the 6000-token prompt = 3 chunks);
- the run completes with a `HY4_LOGIT_HASH` line.

**Phase 2 pass criterion:** both runs print the lend-on lines and complete; the two runs'
`HY4_LOGIT_HASH` lines are IDENTICAL to each other (determinism with `HY4_LEND_ASYNC=0`).
The hash may or may not equal phase 1's lend-off hash - the PR documents that answers can
differ from lending off (a different placement, as with `HY4_HOT`); record which it is,
either is a pass. A crash, a missing lends line, or run-to-run hash drift = fail.

## Phase 3 - the gates, CLI

Two quick runs (`--gen 1`), branch binary, `--mtp` added so the MTP block is loaded:

```sh
docker exec "$T" bash -lc 'CUDA_VISIBLE_DEVICES=0,1 HY4_HOT=0 HY4_Q4X=0 HY4_ROUTE=stream \
  HY4_PP=0 HY4_VISION=on HY4_LEND=1 \
  /tmp/hy4lend-build/maya-hy4 --pack /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4 \
  --mtp --max-context 32768 --chunk 2048 --kv q8 --ids @/tmp/ids-6k.txt --gen 1 \
  2>&1 | tee /tmp/gate-mtp.log | grep "INFO lend:"'
docker exec "$T" bash -lc 'CUDA_VISIBLE_DEVICES=0,1 HY4_HOT=0 HY4_Q4X=0 HY4_ROUTE=stream \
  HY4_PP=0 HY4_VISION=on HY4_LEND=1 HY4_LEND_MTP=1 \
  /tmp/hy4lend-build/maya-hy4 --pack /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4 \
  --mtp --max-context 32768 --chunk 2048 --kv q8 --ids @/tmp/ids-6k.txt --gen 1 \
  2>&1 | tee /tmp/gate-mtp-lend.log | grep "INFO lend:"'
```

Expected:
- first run: exactly `INFO lend: off (the MTP block is loaded; HY4_LEND_MTP=1 lends
  beside it)` and no `lends` line;
- second run: `INFO lend: beside the MTP block (HY4_LEND_MTP=1): ...` and the
  `INFO lend: CUDA<d> lends ...` lines.

**Phase 3 pass criterion:** both expected line sets match. (The DFly2 / tensor-parallel /
GPU-fetch / KV-grow gates are not reproducible in this deployment's configuration - noted,
not tested; their logic is covered by `hy4_lend_test`'s `lend_off_reason` cases.)

## Phase 4 - the operator's scenario with everything on (serve)

The full combination this deployment runs: `HY4_PP=1` + vision tower + MTP drafting +
slots + **`HY4_LEND=1 HY4_LEND_MTP=1 HY4_LEND_LOG=1`**. The server spawns the engine the
kept config names (`/opt/project-maya/build/maya-hy4`), so put the branch build there
(the reference is preserved in phase 1; the image itself is untouched - the swap lives in
the throwaway's writable layer):

```sh
docker exec "$T" bash -lc 'cp /tmp/hy4lend-build/maya-hy4 /opt/project-maya/build/maya-hy4'
```

The lend keys must be in the SERVER's environment (the engine inherits it), so recreate
the throwaway with them (seconds; the build tree lives in the container - commit it
first):

```sh
docker commit "$T" maya-lend-test-snapshot >/dev/null
docker rm -f "$T"
docker run -d --name "$T" --gpus all --memory 80g --memory-swap 80g \
  -p 127.0.0.1:8082:8080 \
  -v /home/hackzers/containers/docker/project-maya/models:/models \
  -v /home/hackzers/containers/docker/project-maya/config:/state \
  -v /home/hackzers/containers/docker/project-maya/data/slots:/data/slots \
  -v /home/hackzers/containers/docker/project-maya/data/maya:/opt/project-maya/data \
  --env-file /tmp/maya-lend-test.env \
  -e HY4_LEND=1 -e HY4_LEND_MTP=1 -e HY4_LEND_LOG=1 \
  maya-lend-test-snapshot
for i in $(seq 1 30); do curl -sf http://127.0.0.1:8082/health && break; sleep 2; done
```

1. Load the model and check the start log:

   ```sh
   SINCE=$(date -u +%Y-%m-%dT%H:%M:%S)
   curl -s --max-time 600 -X POST http://127.0.0.1:8082/models/load \
     -H 'Content-Type: application/json' -d '{"model":"hy4-flash"}'
   docker logs --since "$SINCE" "$T" 2>&1 | grep -E 'INFO lend:|INFO PP: |INFO vision tower:'
   ```

   Expected, all present: `[maya] INFO lend: beside the MTP block (HY4_LEND_MTP=1) ...`;
   `[maya] INFO lend: CUDA0 lends ...` and `CUDA1 lends ...` (the numbers recorded - they
   are this deployment's lend gain); `[maya] INFO PP: on (...)`; `[maya] INFO vision
   tower: ... lent by the prompt buffers ...`.

2. Request 1 - text over 2 chunks (~6000 tokens; body as the previous plan's r1):

   ```sh
   python3 - <<'PY'
   import json
   u1 = ("Summarise the following text in one sentence.\n\n"
         + "The quick brown fox jumps over the lazy dog. " * 600
         + "\n\nIn one sentence: what animal jumps over the dog?")
   open("/tmp/u1.txt", "w").write(u1)
   open("/tmp/r1.json", "w").write(json.dumps(
       {"model": "hy4-flash", "max_tokens": 128, "messages": [{"role": "user", "content": u1}]}))
   PY
   M=$(mark_engine)
   curl -s --max-time 600 http://127.0.0.1:8082/v1/chat/completions \
     -H 'Content-Type: application/json' -d @/tmp/r1.json > /tmp/r1.out
   python3 -c 'import json; print(json.load(open("/tmp/r1.out"))["choices"][0]["message"]["content"])' | tee /tmp/a1.txt
   engine_since "$M" | grep -E 'PP: forward|HY4_LEND'
   ```

   Expected: a sensible answer naming the fox; a `PP: forward n=... chunks=3 pipelined`
   line (PP still pipelines with lending on); `HY4_LEND: CUDA<d> suspended for a prompt
   of 2048 rows ...` and `resumed:` lines around it.

3. Request 2 - the picture (a red circle PNG, body as the previous plan's r3, built from
   r1's answer):

   ```sh
   docker exec "$T" bash -lc '/opt/project-maya/.venv/bin/python3 - <<'"'"'PY'"'"'
   from PIL import Image, ImageDraw
   im = Image.new("RGB", (512, 512), "white")
   ImageDraw.Draw(im).ellipse((106, 106, 406, 406), fill="red")
   im.save("/tmp/red-circle.png")
   PY'
   docker exec "$T" base64 -w0 /tmp/red-circle.png > /tmp/red-circle.b64
   python3 - <<'PY'
   import json
   u1 = open("/tmp/u1.txt").read(); a1 = open("/tmp/a1.txt").read()
   b64 = open("/tmp/red-circle.b64").read().strip()
   u2 = [{"type": "text", "text": "What is in this picture? One short sentence."},
         {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]
   open("/tmp/r2.json", "w").write(json.dumps({"model": "hy4-flash", "max_tokens": 128, "messages": [
     {"role": "user", "content": u1},
     {"role": "assistant", "content": a1},
     {"role": "user", "content": u2}]}))
   PY
   M=$(mark_engine)
   curl -s --max-time 600 http://127.0.0.1:8082/v1/chat/completions \
     -H 'Content-Type: application/json' -d @/tmp/r2.json > /tmp/r2.out
   python3 -c 'import json; print(json.load(open("/tmp/r2.out"))["choices"][0]["message"]["content"])' | tee /tmp/a2.txt
   engine_since "$M" | grep -E 'PP: forward|HY4_LEND'
   ```

   Expected: the answer describes the picture (`grep -iE 'red|circle'` hits) - the
   picture's encode took the head GPU's arena WITH lending on (`lend_picture`: the lent
   experts left the maps first, no crash, no hang); a `HY4_LEND: CUDA0 suspended for a
   picture ...` line; NO pipelined `PP: forward` line for this request (a picture's
   forward reads serial, unchanged).

4. Request 3 - a fresh long text conversation (the picture's conversation is set aside;
   the new one is over 2 chunks so the pipeline and the lend suspend/resume run again
   after a picture): same shape as request 1 with different text. Expected: sensible
   answer, `PP: forward ... pipelined`, lend lines.

**Phase 4 pass criterion:** the start log holds every expected line; request 1 pipelines
with lend suspend/resume; request 2 answers about the picture with a `suspended for a
picture` line and no pipelined forward; request 3 pipelines again; no `INFO lend: off
(...)` after the load, no engine crash/restart anywhere (`docker logs "$T" | grep -c
'lend: off ('` shows only lines from BEFORE the load, i.e. none).

## Phase 5 - decode speed: lending off vs on (serve, measured)

The point of the feature. Same request, same server config, two arms; the engine log's
per-request `N generated in X ms (Y tok/s)` is the figure. The generated tok/s depends on
the accepted-draft rate, so each arm runs the SAME request 3 times and the median is
taken; the request asks for a long deterministic-ish answer (max_tokens 256).

Arm ON = phase 4's container (already running, model loaded). The measurement request:

```sh
python3 - <<'PY'
import json
u = ("Write a detailed 200-word technical explanation of how a hash map resolves "
     "collisions, covering chaining and open addressing.")
open("/tmp/perf.json", "w").write(json.dumps(
    {"model": "hy4-flash", "max_tokens": 256, "temperature": 0,
     "messages": [{"role": "user", "content": u}]}))
PY
for i in 1 2 3; do
  M=$(mark_engine)
  curl -s --max-time 600 http://127.0.0.1:8082/v1/chat/completions \
    -H 'Content-Type: application/json' -d @/tmp/perf.json > /dev/null
  engine_since "$M" | grep -oE '[0-9]+ generated in [0-9]+ ms \([0-9.]+ tok/s\)'
done
```

(Each repetition resends the same single-turn conversation; the prompt is short and the
same, the slot machinery may reuse it - the DECODE figure is what is read, and decode
re-runs in full every time.)

Then arm OFF - recreate the throwaway without the lend keys (the snapshot image keeps the
build; `docker rm -f "$T"` + the phase-4 `docker run` with `--env-file
/tmp/maya-lend-test.env` only, no `-e HY4_LEND*`), load the model, verify
`docker logs ... | grep 'INFO lend:'` prints NOTHING (unset = silent), and repeat the
3 measurements.

**Phase 5 pass criterion:** all six measurements recorded in the Results table with the
lend-on/off `INFO lend:` evidence; lend-on's median decode tok/s is not SLOWER than
lend-off's by more than 5% (a regression beyond noise = fail); the gain, whatever it is,
is recorded (the PR measures +34%/+63% on 2x RTX 5000 at `--chunk 4096`; this deployment's
`--chunk 2048` arena is ~3 GB, so the lent room - and the gain - is expected to be
smaller; the phase-4 `INFO lend: CUDA<d> lends ...` lines say exactly how much).

## Failure protocol

- **Point cause** (a missed log line, a gate reason string off by wording, a trivial
  compile fix): fix on the branch `hy4-lend`, rebuild (phase 0 steps 5-6; ccache makes it
  cheap), re-run the failed phase and every phase after it. Earlier phases stand only if
  the fix cannot touch what they assert; say why in the Results.
- **Deep cause** (the lent-arena lifetime against PP's pipeline or the vision encode -
  crashes, hangs, wrong answers with lending on): stop. The merge is still correct with
  the feature off (`HY4_LEND` unset is byte-identical - phase 1); record the diagnosis as
  a new ticket under `.scratch/hy4-lend/issues/`, mark ticket 01 done with the feature
  documented as merged-but-broken-on-this-config in the changelog entry, and report.
- Every failure, its diagnosis and its resolution is recorded in the Results section.

## Teardown

```sh
docker rm -f "$T"
docker image rm maya-lend-test-snapshot
docker start maya
for i in $(seq 1 30); do curl -sf http://127.0.0.1:8082/health && break; sleep 2; done
```

Expected: the live `maya` back, `/health` answering. The throwaway shared the live
`./config` and `./data/slots`: start.py rewrites the kept config with the same values at
every start (no drift), and the test conversations' slot files are ordinary bounded
slots, only ever restored by an identical conversation prefix.

## Results

Run 2026-12-03 on the two-GPU machine, branch `hy4-lend` (the merge of upstream PR #1432
onto v1.1.90 + hy4-pp-vision), source delivered as `git archive` of the staged merge tree
(`git write-tree` 666a7a72 - the merge was not yet committed; the plan's step-5 note).

| Phase | Verdict | Evidence | Notes |
|-------|---------|----------|-------|
| 0 - environment and build | pass | toolchain as expected (nvcc 13.0.48, g++ 13.3.0, cmake/ctest 4.5.1, ninja 1.13.2); GPUs: RTX 3090 24160/24576 MiB free, RTX 5090 31050/32607 MiB free (the ~1.5 GiB on GPU 1 is another of this PC's containers, same as in the hy4-pp-vision run); `hy4_lend.hpp` present in the copied tree, both test suites in `hy4_kernels_test.cu`; build ended `[77/78] Linking CXX executable maya-hy4`; ctest: `100% tests passed out of 11` (35.26 s), incl. `hy4_lend_test`, `hy4_kernels_test_lend_par`, `hy4_kernels_test_lend_serial` | `maya` stopped cleanly; the two configure adaptations from the previous run (`CMAKE_MAKE_PROGRAM`, `MAYA_GGML_DIR`) were already in the plan |
| 1 - regression, lending off | pass | branch `HY4_LOGIT_HASH 2cc7fe7a527d73b4 over 22 rows of logits` == reference (the image's engine) `2cc7fe7a527d73b4 over 22 rows`; neither log holds an `INFO lend:` line | the hash also equals the one recorded for this exact run in the hy4-pp-vision run - no machine/pack drift |
| 2 - lending on, CLI | pass | both runs: `INFO lend: CUDA0 lends 2.79 GB (608 experts)`, `INFO lend: CUDA1 lends 2.79 GB (608 experts)`, `INFO lend: 0 copier threads a GPU, prompts up to 512 rows carved without the staging slots` (ASYNC=0), one `suspended for a prompt of 2048 rows with the staging slots ... 608 evicted` + `resumed ... copied in line` pair per GPU (one forward of 6000 tokens = one suspend, not one per chunk), refill 0.27-0.93 s in line; `HY4_LOGIT_HASH d77986be908a3f1e over 22 rows` in BOTH runs | the lend-on hash differs from lend-off's `2cc7fe7a...` - expected and documented (a different expert placement, as with `HY4_HOT`; the lent experts compute on the GPU where the off arm's CPU lane computes them). Determinism holds |
| 3 - the gates | pass | `--mtp` + `HY4_LEND=1`: exactly `INFO lend: off (the MTP block is loaded; HY4_LEND_MTP=1 lends beside it)`, no `lends` line; adding `HY4_LEND_MTP=1`: `INFO lend: beside the MTP block (HY4_LEND_MTP=1): its passes in chunks of the head GPU's carve (W rows between prompts)` + both `lends 2.79 GB (608 experts)` lines | DFly2/TP/GPU-fetch/KV-grow gates not reproducible in this configuration; covered by `hy4_lend_test`'s `lend_off_reason` cases |
| 4 - operator's scenario | pass | start log: `INFO lend: beside the MTP block (HY4_LEND_MTP=1) ...`, `INFO lend: CUDA0 lends 2.79 GB (608 experts)` + `CUDA1 ...`, `... refill by copier threads (HY4_LEND_ASYNC)`, `INFO PP: on (stage 0 = GPU 0 layers 0-14 + head, stage 1 = GPU 1 layers 15-41, ...)`, `INFO vision tower: ... lent by the prompt buffers (3011 MB) ...`. R1 (fresh 7242-token text): `A silver rocket lifts quietly above the green valley at dawn.` + `PP: forward n=7242 chunks=4 pipelined, 19297.4 ms` + suspend (608 evicted a GPU) / resume / `refill published: 608 experts, 3.01 s after it was planned` on both GPUs. R2 (the picture): `A large red circle sits on a white background.` + `HY4_LEND: CUDA0 suspended for a picture: 212 MB of the arena ... 608 lent experts kept, 0 evicted` + the 306-row prompt carving 647 MB (540 kept, 68 evicted, refilled after) + NO pipelined PP line. R3 (fresh 9016-token text, after the picture): `An old lighthouse keeper counts the waves.` + `PP: forward n=9016 chunks=5 pipelined, 19681.8 ms` + clean suspend/resume | R1's first attempt restored a same-text conversation from the previous run's slots (`took back a 6443-token conversation ... from the folder`) - correct slot behaviour, but no PP/lend lines to assert; the request was re-run with fresh text. `lend_picture` composes with the local vision-lend exactly as designed: the encode took 212 MB, every lent expert stayed |
| 5 - decode speed | pass | arm ON (`HY4_LEND=1 HY4_LEND_MTP=1`): 33.56 / 54.22 / 64.34 tok/s, median **54.22**; arm OFF (same snapshot image, no lend keys; start log silent, `CPU lane: 8036 of 20992 routed experts in VRAM (38%)`): 14.71 / 47.88 / 59.51 tok/s, median **47.88**. Median gain **+13.2%**; warm-run pair 64.34 vs 59.51 (+8.1%); cold-run pair 33.56 vs 14.71 (+128% - with lending the first answer after a load already finds 1216 more experts in VRAM). Arm ON's last request: `expert cache 90.4% hit` vs arm OFF's 89.7% (warm) / 41.7% (cold) | the first measurement of each arm follows a model load / long prompts (refills in flight) - the medians absorb it. The gain is smaller than the PR's +34%/+63% (2x RTX 5000 at `--chunk 4096`): this deployment's `--chunk 2048` arena lends 2.79 GB a GPU (608 experts of 4.38 MB), and the MTP drafts already absorb part of the CPU-lane latency |

Teardown: `docker rm -f maya-lend-test`, `docker image rm maya-lend-test-snapshot`,
`docker start maya`; `/health` answers on 127.0.0.1:8082 (live deployment back,
2026-12-03). The test conversations' slot files stay in `/data/slots/hy4-flash` as
ordinary bounded slots.
