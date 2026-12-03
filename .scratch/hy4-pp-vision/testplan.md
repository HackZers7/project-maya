# Test plan: HY4_PP with a vision tower (hy4-pp-vision)

This plan verifies, on the two-GPU machine, the branch that lets `HY4_PP` (the pipelined prompt prefill,
`docs/HY4_PP.md`) run in a maya-hy4 engine that has the vision tower loaded. It is executable on its own: every
phase gives its commands, the expected outputs and an explicit pass/fail criterion. Run the phases in order
(phase 1's log criterion is checked on phase 2's first engine start; phase 3 needs the build from phase 0).

Only external behaviour is asserted - logit hashes, generated tokens, INFO/log lines, HTTP answers - never
internals (thread interleavings, event orders, allocation addresses).

## The machine and the fixed facts

Everything below was verified on this machine on 2026-12-03. The plan runs on the docker host; the engine and the
server run in containers.

- GPUs: CUDA0 = RTX 3090 (24576 MiB), CUDA1 = RTX 5090 (32607 MiB). The engine's layer split puts the head on
  CUDA0 (`--main-gpu 0` in the kept config).
- Image: `project-maya:1.1.90-cuda13`. Inside it: nvcc 13.0.48, g++ 13.3.0, cmake/ctest 4.5.1 and ninja 1.13.2
  under `/opt/project-maya/.venv/bin/`, ccache fronting the compilers (`/usr/lib/ccache/`), Pillow 13.0.0 in the
  venv. The image's own engine build (the reference binary for phase 4) is `/opt/project-maya/build/maya-hy4`.
- The live deployment: container `maya` (compose dir `/home/hackzers/containers/docker/project-maya`), serving
  on `127.0.0.1:8082`. It must be STOPPED for the whole run (the user has approved this); it is restarted in the
  teardown. The engine saves its state on a stop and can take up to ~2 min to exit.
- Mounts the throwaway container shares with the live deployment:
  - `/home/hackzers/containers/docker/project-maya/models` -> `/models`
  - `/home/hackzers/containers/docker/project-maya/config` -> `/state`
  - `/home/hackzers/containers/docker/project-maya/data/slots` -> `/data/slots`
  - `/home/hackzers/containers/docker/project-maya/data/maya` -> `/opt/project-maya/data`
- The Hy4 pack: `/models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4` (host:
  `/home/hackzers/containers/docker/project-maya/models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4`). Its
  `sources.json` already lists `mmproj-Hy4-flash-bf16.gguf` and its `hy4.txt` carries the `vision.*` geometry -
  the tower is packed in (verified; phase 1 re-checks).
- The kept engine config `config/maya-hy4-flash.json`: exe `/opt/project-maya/build/maya-hy4`, args `--pack
  /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4 --mtp --main-gpu 0 --max-context 307200 --kv-streaming on
  --kv-resident 65536 --chunk 2048`, env `MAYA_HY4_SLOT_KEEP=1`, `MAYA_HY4_SLOT_DIR=/data/slots/hy4-flash`.
  **`--chunk 2048`**: every "prompt over 2 chunks" below means over 4096 tokens.
- The server starts with no model loaded (`MAYA_START_UNLOADED=1`): a model loads on `POST /models/load` or on
  the first request. The server port inside the container is 8080.
- Where the log lines land:
  - the engine's stderr (the `maya-hy4: PP: forward ...` lines, the `hy4 slots: ...` lines, the CLI mode's
    `INFO ...` lines, `HY4_LOGIT_HASH ...`) goes to the server config's log file,
    `/opt/project-maya/maya-hy4-flash.log` inside the container (read it with `docker exec`);
  - in `--serve` mode the engine's INFO sentences go to its stdout as `NOTE ...` and the server re-prints them
    with a `[maya] ` prefix, so `INFO PP: on (...)`, `INFO vision tower: ...` and the slot notes
    (`[maya] sessions: ...`) are in `docker logs <container>`;
  - the CLI engine (no `--serve`) prints its INFO lines to stderr, so the phase 2/4/5 commands below capture them
    with `2>&1 | tee`.
- The repo on the host: `/mnt/projects/project-maya`. The branch under test is `hy4-pp-vision` (the integration
  branch; it contains ticket 01's gate). The host repo is NOT mounted in any container - the branch's source gets
  in as a `git archive` tar (phase 0).

PP needs the head GPU's free VRAM to hold `hx` (about 192 MB at these shapes) plus `HY4_PP_KEEP_MB` (256 MB by
default) of headroom on top of the memory plan (`docs/HY4_PP.md`, "Buffers and cost"). With the live server
stopped both cards are empty, so this holds; the authoritative check is the `INFO PP: on` line of phase 2.

## Conventions used below

- Host shell is bash. `WORK=/mnt/projects/project-maya` and `T=maya-ppv-test` (the throwaway container's name)
  are assumed exported: run `export WORK=/mnt/projects/project-maya T=maya-ppv-test` first.
- "Engine log" means `/opt/project-maya/maya-hy4-flash.log` inside the throwaway container.
- To attribute log lines to one request, mark the engine log before the request and tail from the mark after it:

  ```sh
  mark_engine()  { docker exec "$T" bash -c 'wc -l < /opt/project-maya/maya-hy4-flash.log'; }
  engine_since() { docker exec "$T" bash -c "tail -n +$(( $1 + 1 )) /opt/project-maya/maya-hy4-flash.log"; }
  ```

  and for the server's own log take a timestamp: `SINCE=$(date -u +%Y-%m-%dT%H:%M:%S)` before the request, then
  `docker logs --since "$SINCE" "$T" 2>&1 | grep ...` after it.

## Phase 0 - environment and build

The machine needs nothing installed: the image carries the whole toolchain. This phase stops the live server,
starts the throwaway container, verifies the toolchain and the GPUs, copies the branch's source in, builds the
engine and the unit-test targets, and runs the hy4 unit tests.

1. Stop the live server (approved; it saves its state, allow up to 2 min):

   ```sh
   docker stop maya
   docker ps --format '{{.Names}}' | grep -x maya && echo "STILL RUNNING - do not continue" || echo "maya stopped"
   ```

   Expected: `maya stopped`.

2. The throwaway container's environment, mirroring the live compose env and `.env`
   (`/home/hackzers/containers/docker/project-maya/docker-compose.yml`, `.env`), with `MAYA_MODEL=hy4-flash` and
   `HY4_PP=1` (what ticket 01 makes usable):

   ```sh
   cat > /tmp/maya-ppv-test.env <<'EOF'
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

3. Start the throwaway container from the same image with the same mounts and both GPUs. It publishes the same
   host port (the live `maya` is stopped, so 8082 is free):

   ```sh
   docker run -d --name "$T" --gpus all \
     --memory 80g --memory-swap 80g \
     -p 127.0.0.1:8082:8080 \
     -v /home/hackzers/containers/docker/project-maya/models:/models \
     -v /home/hackzers/containers/docker/project-maya/config:/state \
     -v /home/hackzers/containers/docker/project-maya/data/slots:/data/slots \
     -v /home/hackzers/containers/docker/project-maya/data/maya:/opt/project-maya/data \
     --env-file /tmp/maya-ppv-test.env \
     project-maya:1.1.90-cuda13
   ```

   Wait for the server (seconds; it starts unloaded):

   ```sh
   for i in $(seq 1 30); do curl -sf http://127.0.0.1:8082/health && break; sleep 2; done
   ```

   Expected: a JSON answer containing `"unloaded": true`. Pass: the health endpoint answers.

4. Toolchain check (verify, do not install):

   ```sh
   docker exec "$T" bash -lc 'nvcc --version | tail -2; g++ --version | head -1; \
     /opt/project-maya/.venv/bin/cmake --version | head -1; \
     /opt/project-maya/.venv/bin/ctest --version | head -1; \
     /opt/project-maya/.venv/bin/ninja --version'
   ```

   Expected: `Cuda compilation tools, release 13.0, V13.0.48`; `g++ (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0`;
   `cmake version 4.5.1`; `ctest version 4.5.1`; ninja `1.13.2...`.

5. GPU check:

   ```sh
   docker exec "$T" bash -lc 'nvidia-smi -L; nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv'
   ```

   Expected: GPU 0 = NVIDIA GeForce RTX 3090, GPU 1 = NVIDIA GeForce RTX 5090; `memory.free` within ~1 GiB of
   `memory.total` on both (nothing loaded). Pass: both GPUs listed, both effectively free.

6. Copy the branch's source into the container. The repo carries no `third_party/llama.cpp` (the image build
   fetches it; the build needs it as `MAYA_GGML_DIR`), so the image's copy is borrowed into the unpacked tree:

   ```sh
   git -C "$WORK" archive --format=tar --output=/tmp/hy4ppv.tar hy4-pp-vision
   docker cp /tmp/hy4ppv.tar "$T":/tmp/
   docker exec "$T" bash -lc 'rm -rf /tmp/hy4ppv-src && mkdir -p /tmp/hy4ppv-src && \
     tar -xf /tmp/hy4ppv.tar -C /tmp/hy4ppv-src && \
     cp -a /opt/project-maya/third_party/llama.cpp /tmp/hy4ppv-src/third_party/llama.cpp'
   ```

   Prove the tree is the branch under test (ticket 01's gate must be in it):

   ```sh
   docker exec "$T" grep -n 'vis && !vis_lent' /tmp/hy4ppv-src/src/hy4/hy4_model.cu
   ```

   Expected: one hit (in `pp_init`, around line 9354). Pass: the gate line is present.

7. Configure and build, mirroring the image's own configure (`/opt/project-maya/build/CMakeCache.txt`: Release,
   CUDA on, architectures `86;120`, ccache-fronted compilers, Ninja) plus the test suite
   (`MAYA_BUILD_TESTS=ON` - the image's build has it OFF). ccache is cold in the throwaway, so the build takes
   as long as a from-scratch engine build (~15-40 min):

   ```sh
   docker exec "$T" bash -lc '/opt/project-maya/.venv/bin/cmake -S /tmp/hy4ppv-src -B /tmp/hy4ppv-build -G Ninja \
     -DCMAKE_BUILD_TYPE=Release \
     -DMAYA_ENABLE_CUDA=ON \
     -DCMAKE_CUDA_ARCHITECTURES="86;120" \
     -DCMAKE_C_COMPILER=/usr/lib/ccache/gcc \
     -DCMAKE_CXX_COMPILER=/usr/lib/ccache/g++ \
     -DCMAKE_CUDA_COMPILER=/usr/lib/ccache/nvcc \
     -DMAYA_BUILD_TESTS=ON && \
     /opt/project-maya/.venv/bin/cmake --build /tmp/hy4ppv-build --target \
       maya-hy4 hy4_plan_test hy4_populate_test hy4_ring_test hy4_pstream_test hy4_snap_test \
       hy4_experts_test hy4_kernels_test hy4_vision_test'
   ```

   Pass: the configure prints no error and the build ends with every target built
   (`ls /tmp/hy4ppv-build/maya-hy4` inside the container exists).

8. Run the hy4 unit tests (the three CUDA ones use the GPUs, which are free):

   ```sh
   docker exec "$T" bash -lc '/opt/project-maya/.venv/bin/ctest --test-dir /tmp/hy4ppv-build -R hy4 --output-on-failure'
   ```

   Expected: `100% tests passed, 0 tests failed out of 8` (hy4_plan_test, hy4_populate_test, hy4_ring_test,
   hy4_pstream_test, hy4_snap_test, hy4_experts_test, hy4_kernels_test, hy4_vision_test). Pass: 8/8.

**Phase 0 pass criterion:** steps 1-5 print the expected outputs, the branch gate is found in the copied tree,
the build succeeds, and ctest reports 8/8.

## Phase 1 - the pack

The pack must carry the vision tower. On this machine it already does (verified 2026-12-03), so no repack is
needed and no slots are invalidated; the repack path is given as a conditional branch for completeness.

1. Check the pack (inside the container, or on the host under
   `/home/hackzers/containers/docker/project-maya/models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4`):

   ```sh
   docker exec "$T" bash -lc 'grep -o "mmproj[^\"]*" /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4/sources.json; \
     grep -c "^vision\." /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4/hy4.txt'
   ```

   Expected: `mmproj-Hy4-flash-bf16.gguf` and a `vision.*` line count > 0 (16 as verified). Pass: both present.

2. Conditional - only if step 1 finds no mmproj: repack with the tower (the mmproj sits in the model's folder;
   `--mmproj` may be dropped, the tool finds it there). NOTE: repacking changes the pack's file set, which
   changes the slots' identity - every conversation kept in `/data/slots/hy4-flash` is invalidated. That is
   expected, not a regression:

   ```sh
   docker exec "$T" bash -lc 'cd /opt/project-maya && /opt/project-maya/.venv/bin/python3 tools/hy4/pack_gguf.py \
     --model /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash \
     --mmproj /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/mmproj-Hy4-flash-bf16.gguf'
   ```

   then re-run step 1.

3. The log criterion: the engine start log's `INFO vision tower:` line must say the picture room is lent -
   `... a picture at a time on CUDA0 (up to ... MB, lent by the prompt buffers), ...` - not `kept free there
   between pictures`. This is checked on the first engine start, phase 2's `pp=1` run (CLI mode prints INFO
   lines to stderr):

   ```sh
   docker exec "$T" grep 'INFO vision tower:' /tmp/pp1.log
   ```

   (run after phase 2 step 2). Pass: the line contains `lent by the prompt buffers`.

**Phase 1 pass criterion:** the pack lists the mmproj (no repack needed on this machine), and the first engine
start's `INFO vision tower:` line says `lent by the prompt buffers`.

## Phase 2 - byte identity: PP0 vs PP1 with the tower loaded

The repo's documented methodology (`docs/HY4_PP.md`, "Testing"): `HY4_LOGIT_HASH` over a prompt of more than
twice `--chunk`, PP off vs PP on; the two hashes and row counts must match. Here `--chunk 2048`, so the prompt
must exceed 4096 tokens; 6000 ids give 3 chunks. The deterministic settings the doc states are kept:
`HY4_HOT=0 HY4_Q4X=0 HY4_ROUTE=stream`. The tower is loaded (`HY4_VISION=on`), which is the combination under
test. Each run loads the model (~1-2 min).

1. Make the ids file with the branch's tokenizer tool and the pack's own tokenizer directory:

   ```sh
   docker exec "$T" bash -lc 'cd /tmp/hy4ppv-src && /opt/project-maya/.venv/bin/python3 - <<'"'"'PY'"'"'
   import sys
   sys.path.insert(0, "tools")
   from strata_tokenizer import Tokenizer
   tk = Tokenizer.from_dir("/models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4/tokenizer")
   ids = tk.encode(open("README.md", encoding="utf-8").read() * 40)[:6000]
   open("/tmp/ids-6k.txt", "w").write(",".join(map(str, ids)))
   print(len(ids), "ids")
   PY'
   ```

   Expected: `6000 ids`. Pass: the file `/tmp/ids-6k.txt` exists in the container with 6000 comma-separated ids.

2. Run the two arms (the `pp=1` run's log doubles as phase 1's evidence):

   ```sh
   docker exec "$T" bash -lc 'for pp in 0 1; do
     CUDA_VISIBLE_DEVICES=0,1 HY4_HOT=0 HY4_Q4X=0 HY4_ROUTE=stream HY4_LOGIT_HASH=1 HY4_PP=$pp HY4_VISION=on \
       /tmp/hy4ppv-build/maya-hy4 --pack /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4 \
       --max-context 32768 --chunk 2048 --kv q8 --ids @/tmp/ids-6k.txt --gen 16 2>&1 | tee /tmp/pp$pp.log \
       | grep -E "HY4_LOGIT_HASH|INFO PP: |PP: forward"
   done'
   ```

   Expected:
   - `pp=0`: `INFO PP: off (HY4_PP=0)` and one `HY4_LOGIT_HASH <16 hex> over <N> rows of logits` line;
   - `pp=1`: `INFO PP: on (stage 0 = GPU 0 layers ... + head, stage 1 = GPU 1 layers ..., hx ... MB own
     allocation, ...)`, one `maya-hy4: PP: forward n=6000 chunks=3 pipelined, ... ms` line (the prompt pipelines),
     and one `HY4_LOGIT_HASH` line.

3. Compare:

   ```sh
   docker exec "$T" bash -lc 'grep HY4_LOGIT_HASH /tmp/pp0.log; grep HY4_LOGIT_HASH /tmp/pp1.log'
   ```

**Phase 2 pass criterion:** the two `HY4_LOGIT_HASH` lines are the same hex over the same row count, and the row
count is over 4096 (3 chunks were read); the `pp=1` log shows `INFO PP: on` and a pipelined forward; the `pp=0`
log shows `INFO PP: off (HY4_PP=0)`. Any difference in hex or rows = fail.

## Phase 3 - the operator's scenario: server, slots, a picture

One engine, the whole mixed conversation: a long text prompt, a continuation from the slot, a request with a
picture, another text continuation. The throwaway's server is already running with `HY4_PP=1`, `HY4_VISION=on`
and the slots on (`MAYA_HY4_SLOT_KEEP=1`, cap 4 in RAM, the folder `/data/slots/hy4-flash`).

The server spawns the engine the kept config names: `exe` = `/opt/project-maya/build/maya-hy4`. Inside the
throwaway that path still holds the IMAGE's binary, so put the branch's build there first - the image itself is
untouched (the change lives in the throwaway's writable layer and dies with it), and the live `maya` container
keeps its own. The image's binary is preserved as phase 4's reference:

```sh
docker exec "$T" bash -lc 'cp -a /opt/project-maya/build/maya-hy4 /tmp/maya-hy4-reference && \
  cp /tmp/hy4ppv-build/maya-hy4 /opt/project-maya/build/maya-hy4 && \
  ls -la /opt/project-maya/build/maya-hy4 /tmp/maya-hy4-reference'
```

Expected: both files listed; `/opt/project-maya/build/maya-hy4` now has the branch build's timestamp. Pass: the
server's `exe` path holds the branch binary.

The conversation is driven OpenAI-style: every request resends the whole message list, so build each request
body from the previous answers with python3 on the host. Two short "displacer" requests from a different
conversation are interleaved: a request that does not continue the cached conversation sets it aside into a slot,
which is what makes the restore observable (`[maya] sessions: took back ...`).

1. Load the model (the start log this produces is part of the pass criteria):

   ```sh
   SINCE=$(date -u +%Y-%m-%dT%H:%M:%S)
   curl -s --max-time 600 -X POST http://127.0.0.1:8082/models/load \
     -H 'Content-Type: application/json' -d '{"model":"hy4-flash"}'
   ```

   Expected: `{"success": true, "model": "hy4-flash", "status": {"value": "loaded"}}` (the load takes ~90 s).
   Then check the start log:

   ```sh
   docker logs --since "$SINCE" "$T" 2>&1 | grep -E 'INFO PP: on|INFO vision tower:|sessions: on'
   ```

   Expected, all three:
   - `[maya] INFO PP: on (stage 0 = GPU 0 layers ...` - PP is on WITH the tower loaded (ticket 01's change);
   - `[maya] INFO vision tower: ... lent by the prompt buffers ...`;
   - `[maya] sessions: on - 4 in RAM (no byte cap), the rest in /data/slots/hy4-flash (32 GB at most), ...`.

2. Request 1 - text over 2 chunks (~6000 tokens):

   ```sh
   python3 - <<'PY'
   import json
   u1 = ("Summarise the following text in one sentence.\n\n"
         + "The quick brown fox jumps over the lazy dog. " * 600
         + "\n\nIn one sentence: what animal jumps over the dog?")
   open("/tmp/u1.txt", "w").write(u1)
   body = {"model": "hy4-flash", "max_tokens": 128, "messages": [{"role": "user", "content": u1}]}
   open("/tmp/r1.json", "w").write(json.dumps(body))
   PY
   M=$(mark_engine); SINCE=$(date -u +%Y-%m-%dT%H:%M:%S)
   curl -s --max-time 600 http://127.0.0.1:8082/v1/chat/completions \
     -H 'Content-Type: application/json' -d @/tmp/r1.json > /tmp/r1.out
   python3 -c 'import json; print(json.load(open("/tmp/r1.out"))["choices"][0]["message"]["content"])' | tee /tmp/a1.txt
   engine_since "$M" | grep 'PP: forward'
   ```

   Expected: a sensible one-sentence answer naming the fox (`grep -i fox /tmp/a1.txt` hits); the engine log since
   the mark holds `maya-hy4: PP: forward n=... chunks=3 pipelined, ... ms` (chunks = 3 or more - the prompt is
   over twice the 2048 chunk). Pass: both.

3. Displacer D1 - a different conversation, so request 1's conversation is set aside into a slot:

   ```sh
   curl -s --max-time 300 http://127.0.0.1:8082/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model":"hy4-flash","max_tokens":8,"messages":[{"role":"user","content":"Say OK."}]}' \
     | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
   ```

   Expected: a short answer (e.g. "OK"). No log assertion.

4. Request 2 - the continuation, restored from the slot:

   ```sh
   python3 - <<'PY'
   import json
   u1 = open("/tmp/u1.txt").read(); a1 = open("/tmp/a1.txt").read()
   body = {"model": "hy4-flash", "max_tokens": 64, "messages": [
     {"role": "user", "content": u1},
     {"role": "assistant", "content": a1},
     {"role": "user", "content": "What does the fox jump over? Answer with one word."}]}
   open("/tmp/r2.json", "w").write(json.dumps(body))
   PY
   SINCE=$(date -u +%Y-%m-%dT%H:%M:%S)
   curl -s --max-time 600 http://127.0.0.1:8082/v1/chat/completions \
     -H 'Content-Type: application/json' -d @/tmp/r2.json > /tmp/r2.out
   python3 -c 'import json; print(json.load(open("/tmp/r2.out"))["choices"][0]["message"]["content"])' | tee /tmp/a2.txt
   docker logs --since "$SINCE" "$T" 2>&1 | grep 'sessions: took back'
   ```

   Expected: the answer is one word meaning the dog (`grep -i dog /tmp/a2.txt` hits); the server log shows
   `[maya] sessions: took back a <N>-token conversation from RAM (... s); <M> new tokens to read` with N in the
   thousands (the whole conversation came from the slot, not re-read) and M small (only the new turn). Pass:
   both. (No PP assertion here: the restored continuation reads only the few new tokens, under one chunk, so its
   forward is serial by design.)

5. The picture: generate a PNG the answer can be checked against (a red circle on white), then request 3 - the
   same conversation plus the picture:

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
   u1 = open("/tmp/u1.txt").read(); a1 = open("/tmp/a1.txt").read(); a2 = open("/tmp/a2.txt").read()
   b64 = open("/tmp/red-circle.b64").read().strip()
   u3 = [{"type": "text", "text": "What is in this picture? One short sentence."},
         {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]
   body = {"model": "hy4-flash", "max_tokens": 128, "messages": [
     {"role": "user", "content": u1},
     {"role": "assistant", "content": a1},
     {"role": "user", "content": "What does the fox jump over? Answer with one word."},
     {"role": "assistant", "content": a2},
     {"role": "user", "content": u3}]}
   open("/tmp/r3.json", "w").write(json.dumps(body))
   PY
   M=$(mark_engine)
   curl -s --max-time 600 http://127.0.0.1:8082/v1/chat/completions \
     -H 'Content-Type: application/json' -d @/tmp/r3.json > /tmp/r3.out
   python3 -c 'import json; print(json.load(open("/tmp/r3.out"))["choices"][0]["message"]["content"])' | tee /tmp/a3.txt
   engine_since "$M" | grep 'PP: forward' || echo "no PP forward lines"
   ```

   Expected: the answer describes the picture (`grep -iE 'red|circle' /tmp/a3.txt` hits); the engine log since
   the mark holds NO pipelined PP forward for this request (the grep prints `no PP forward lines` - a forward carrying picture
   tokens reads serial, and the picture's encode runs between forwards; that ordering is internal, its external
   signs are exactly these: no pipelined line, a correct answer). Pass: both.

6. Displacer D2 (as D1, any fresh one-liner), so the conversation - now carrying the picture - goes to a slot:

   ```sh
   curl -s --max-time 300 http://127.0.0.1:8082/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model":"hy4-flash","max_tokens":8,"messages":[{"role":"user","content":"Say OK."}]}' > /dev/null
   ```

7. Request 4 - a long text continuation (~6000 new tokens, so the restored read pipelines again), still in the
   picture's conversation:

   ```sh
   python3 - <<'PY'
   import json
   u1 = open("/tmp/u1.txt").read(); a1 = open("/tmp/a1.txt").read()
   a2 = open("/tmp/a2.txt").read(); a3 = open("/tmp/a3.txt").read()
   b64 = open("/tmp/red-circle.b64").read().strip()
   u3 = [{"type": "text", "text": "What is in this picture? One short sentence."},
         {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]
   u4 = ("Here is some more text to read. " + "The quick brown fox jumps over the lazy dog. " * 600
         + "\n\nEarlier in this conversation I sent you a picture. What colour was the shape in it? One word.")
   open("/tmp/u4.txt", "w").write(u4)
   body = {"model": "hy4-flash", "max_tokens": 64, "messages": [
     {"role": "user", "content": u1},
     {"role": "assistant", "content": a1},
     {"role": "user", "content": "What does the fox jump over? Answer with one word."},
     {"role": "assistant", "content": a2},
     {"role": "user", "content": u3},
     {"role": "assistant", "content": a3},
     {"role": "user", "content": u4}]}
   open("/tmp/r4.json", "w").write(json.dumps(body))
   PY
   M=$(mark_engine); SINCE=$(date -u +%Y-%m-%dT%H:%M:%S)
   curl -s --max-time 600 http://127.0.0.1:8082/v1/chat/completions \
     -H 'Content-Type: application/json' -d @/tmp/r4.json > /tmp/r4.out
   python3 -c 'import json; print(json.load(open("/tmp/r4.out"))["choices"][0]["message"]["content"])' | tee /tmp/a4.txt
   docker logs --since "$SINCE" "$T" 2>&1 | grep 'sessions: took back'
   engine_since "$M" | grep 'PP: forward'
   ```

   Expected, all four:
   - the answer names the colour (`grep -i red /tmp/a4.txt` hits) - the picture's content survived the slot
     round-trip;
   - `[maya] sessions: took back a <N>-token conversation from RAM (... s); <M> new tokens to read` with M only
     the size of the new turn (the picture's span came back with the slot - it was not re-read, and the same
     pixels at the same position mean no re-encode);
   - the engine log since the mark holds `maya-hy4: PP: forward n=... chunks=3 pipelined, ... ms` (chunks 3 or
     more) - PP pipelines text prompts again after the picture;
   - the answer is sensible.

**Phase 3 pass criterion:** the start log shows PP on with the tower lent; request 1 pipelines; request 2
restores from the slot with only the new tokens read; request 3's forward has no pipelined PP line and its answer
describes the picture; request 4 restores from the slot, pipelines, and its answer still names the picture's
colour. Every answer sensible.

## Phase 4 - regression: the arms the change must not touch

Two arms, each run with the branch's binary (`/tmp/hy4ppv-build/maya-hy4`) and with the reference binary, and the
hashes compared per arm. The reference is the image's own engine, preserved in phase 3 as
`/tmp/maya-hy4-reference` (it was `/opt/project-maya/build/maya-hy4` - the build the live deployment runs, from
the image's source, release 1.1.90: `docker exec "$T" cat /opt/project-maya/VERSION`). The branch's base is
`main` at 1da1c529; whatever few commits separate the image's
source from that base (and ticket 01's gate on top) do not touch the serial text path these two arms exercise,
so a matching hash per arm proves the branch did not regress them. (If a stricter reference is wanted, build
`main`'s engine from a `git archive` of `main` exactly as phase 0 built the branch and compare against that
instead.) The control prompt is the same `/tmp/ids-6k.txt` from phase 2; the deterministic settings are phase
2's.

The server's engine still holds the model from phase 3 - unload it first, or the CLI runs below have no GPU/RAM
to load into:

```sh
curl -s --max-time 300 -X POST http://127.0.0.1:8082/models/unload \
  -H 'Content-Type: application/json' -d '{"model":"hy4-flash"}'
docker exec "$T" nvidia-smi --query-gpu=index,memory.free --format=csv
```

Expected: `{"model": "hy4-flash", "status": {"value": "unloaded"}}`, then both GPUs back to ~full free memory
(allow a few seconds for the engine to exit; it writes the kept conversations to the slots folder on its way
out).

```sh
docker exec "$T" bash -lc 'for bin in /tmp/hy4ppv-build/maya-hy4 /tmp/maya-hy4-reference; do
  tag=$(basename $(dirname $bin))
  # arm A: PP off + vision on
  CUDA_VISIBLE_DEVICES=0,1 HY4_HOT=0 HY4_Q4X=0 HY4_ROUTE=stream HY4_LOGIT_HASH=1 HY4_PP=0 HY4_VISION=on \
    $bin --pack /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4 \
    --max-context 32768 --chunk 2048 --kv q8 --ids @/tmp/ids-6k.txt --gen 16 2>&1 | tee /tmp/regA-$tag.log \
    | grep HY4_LOGIT_HASH
  # arm B: PP on + vision off
  CUDA_VISIBLE_DEVICES=0,1 HY4_HOT=0 HY4_Q4X=0 HY4_ROUTE=stream HY4_LOGIT_HASH=1 HY4_PP=1 HY4_VISION=off \
    $bin --pack /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4 \
    --max-context 32768 --chunk 2048 --kv q8 --ids @/tmp/ids-6k.txt --gen 16 2>&1 | tee /tmp/regB-$tag.log \
    | grep -E "HY4_LOGIT_HASH|INFO PP: "
done'
```

Expected: four `HY4_LOGIT_HASH` lines - arm A identical between the two binaries, arm B identical between the two
binaries (arm B's logs also show `INFO PP: on` on both: with no tower loaded, PP runs as before).

**Phase 4 pass criterion:** per arm, the branch binary's hash and row count equal the reference binary's.

## Phase 5 - the new gate: HY4_VISION_LEND=0 refuses PP

With the tower loaded but its picture room NOT lent (`HY4_VISION_LEND=0`), PP must stay off and say why. Same
control prompt, one token generated:

```sh
docker exec "$T" bash -lc 'CUDA_VISIBLE_DEVICES=0,1 HY4_HOT=0 HY4_Q4X=0 HY4_ROUTE=stream HY4_LOGIT_HASH=1 \
  HY4_PP=1 HY4_VISION=on HY4_VISION_LEND=0 \
  /tmp/hy4ppv-build/maya-hy4 --pack /models/AngelSlim/Hy4-flash-GGUF/Hy4-flash/maya-hy4 \
  --max-context 32768 --chunk 2048 --kv q8 --ids @/tmp/ids-6k.txt --gen 1 2>&1 | tee /tmp/gate.log | grep "INFO PP:"'
```

Expected, exactly this line (the reason string ticket 01 added, quoted from `src/hy4/hy4_model.cu`, `pp_init`):

```
INFO PP: off (a vision tower whose picture room is not lent by the prompt buffers (HY4_VISION_LEND=0 or the room did not fit them))
```

**Phase 5 pass criterion:** `grep -F 'INFO PP: off (a vision tower whose picture room is not lent by the prompt
buffers (HY4_VISION_LEND=0 or the room did not fit them))' /tmp/gate.log` hits, and the run still answers (the
engine works, serially). The same refusal must appear for the other not-lent case (an arena too small for even a
shrunken picture) - not reproducible on this machine's cards, noted here for completeness; the code path is the
same `vis && !vis_lent` gate.

## Failure protocol

- **Point cause** - the diagnosis localises the failure to a specific check or ordering in the branch's change (a
  missed ordering, a wrong gate condition, a trivial compile fix): fix it on the branch `hy4-pp-vision`, rebuild
  (re-run phase 0 steps 6-7; ccache makes the rebuild cheap), re-run the failed phase and every phase after it.
  Earlier phases stand only if the fix cannot touch what they assert; say why in the Results.
- **Deep cause** - the diagnosis implicates the lent-arena lifetime or the pipeline's stream/event structure:
  stop. Revert the gate to the blanket refusal on the branch (restore `if (vis) return off("a vision tower is
  loaded");` in `pp_init`, i.e. revert ticket 01's gate change), keep the diagnosis as a task file under
  `.scratch/hy4-pp-vision/issues/` (a new `NN-<slug>.md` with the phase, the commands and the log evidence), and
  report the branch NOT mergeable.
- Every failure, its diagnosis and its resolution is recorded in the Results section below, whether or not the
  run recovers.

## Teardown

After the last phase (or on abort):

```sh
docker rm -f "$T"
docker start maya
for i in $(seq 1 30); do curl -sf http://127.0.0.1:8082/health && break; sleep 2; done
```

Expected: the live `maya` container back, `/health` answering. Note: the throwaway shared the live `./config`
and `./data/slots`; start.py rewrites the kept config with the same values at every start (no drift), and the
test conversations' slot files in `/data/slots/hy4-flash` are ordinary slots - bounded by `MAYA_HY4_SLOT_GB` and
removed after 7 days unused; they are only ever restored by an identical conversation prefix, so they do not
affect the live deployment.

## Results

Fill in per phase: verdict (pass / fail / blocked), the evidence (the exact lines, hashes, answers), and notes.
A run is complete only when every phase has a verdict.

| Phase | Verdict | Evidence | Notes |
|-------|---------|----------|-------|
| 0 - environment and build | pass | toolchain: `Cuda compilation tools, release 13.0, V13.0.48`, `g++ (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0`, `cmake version 4.5.1`, `ctest version 4.5.1`, ninja `1.13.2.git.kitware.jobserver-pipe-1`; GPUs: GPU 0 RTX 3090 (24160/24576 MiB free), GPU 1 RTX 5090 (31565/32607 MiB free); gate line `9354:        if (vis && !vis_lent)` in the copied tree; build ended `[75/76] Linking CXX executable hy4_experts_test` with `/tmp/hy4ppv-build/maya-hy4` (44379656 bytes) present; ctest: `100% tests passed out of 8` (33.74 s) | two environmental adaptations (recorded, no plan-command semantics changed): configure needed `-DCMAKE_MAKE_PROGRAM=/opt/project-maya/.venv/bin/ninja` (ninja is not on PATH in the image; the image's own CMakeCache has the same value) and `-DMAYA_GGML_DIR=/tmp/hy4ppv-src/third_party/llama.cpp` (without it CMake FetchContent-clones ggml and git is absent in the image; step 6's note already names MAYA_GGML_DIR as the mechanism). `WORK` pointed at the ticket-03 worktree (same repository; `hy4-pp-vision` resolves to d18dbd1d there). `maya` stopped cleanly (`maya stopped`) |
| 1 - pack | pass | `sources.json` lists `mmproj-Hy4-flash-bf16.gguf`; `grep -c "^vision\." hy4.txt` = 16; pp1.log: `INFO vision tower: 1063 MB in host memory (the pack's mapping), a picture at a time on CUDA0 (up to 829 MB, lent by the prompt buffers (2995 MB) while a picture is read: no VRAM kept for pictures), up to 4194304 pixels a picture (a square one: 4160 image tokens)` | no repack needed (step 2 skipped); the log criterion was checked on phase 2's pp=1 run as planned |
| 2 - byte identity | pass | pp=0: `INFO PP: off (HY4_PP=0)`, `HY4_LOGIT_HASH 2cc7fe7a527d73b4 over 22 rows of logits`; pp=1: `INFO PP: on (stage 0 = GPU 0 layers 0-23 + head, stage 1 = GPU 1 layers 24-41, hx 96 MB own allocation, host stage-1 buffers 597 MB)`, `maya-hy4: PP: forward n=6000 chunks=3 pipelined, 37613.1 ms`, `HY4_LOGIT_HASH 2cc7fe7a527d73b4 over 22 rows of logits` - identical hex and rows; 3 chunks read | the plan's "row count over 4096" expectation does not match the tool's semantics: rows are the hashed logit windows (22 here: chunk-boundary + generated rows), not tokens; the doc's criterion (same hex over the same row count) is met and chunks=3 is proven by the forward line. Measured prompt speed: 130.2 tok/s serial vs 159.5 tok/s pipelined (`prompt: 6000 tokens in 46.09 s` vs `in 37.61 s`) |
| 3 - operator's scenario | pass | start log: `[maya] INFO PP: on (stage 0 = GPU 0 layers 0-14 + head, stage 1 = GPU 1 layers 15-41, hx 96 MB own allocation, host stage-1 buffers 597 MB)`, `[maya] INFO vision tower: ... lent by the prompt buffers (3011 MB) ...`, `[maya] sessions: on - 4 in RAM (no byte cap), the rest in /data/slots/hy4-flash (32 GB at most), 4096 ring rows a conversation; 22 kept from earlier runs`. R1: answer `A fox jumps over the dog.` + `maya-hy4: PP: forward n=6043 chunks=3 pipelined, 14135.6 ms`. R2: answer `dog` + `[maya] sessions: took back a 6116-token conversation at token 6044 from RAM (0.08 s); 30 new tokens to read`. R3: answer `A large red circle is shown.` + `no PP forward lines`. R4: answer `Red` + `[maya] sessions: took back a 6443-token conversation at token 6371 from RAM (0.08 s); 6049 new tokens to read` + `maya-hy4: PP: forward n=6048 chunks=3 pipelined, 14177.6 ms` | `docker logs --since` has second granularity, so R4's window also showed R2's took-back line; the R4 line is the 6443-token one. Pipelined server-config prompt speed measured: n=6043 in 14135.6 ms (~428 tok/s), n=6048 in 14177.6 ms (~427 tok/s) |
| 4 - regression | pass | arm A (PP off + vision on): branch `HY4_LOGIT_HASH 2cc7fe7a527d73b4 over 22 rows of logits` == reference `2cc7fe7a527d73b4 over 22 rows`; arm B (PP on + vision off): branch `2cc7fe7a527d73b4 over 22 rows` == reference `2cc7fe7a527d73b4 over 22 rows`; both arm-B logs show `INFO PP: on (stage 0 = GPU 0 layers 0-23 + head, ...)` | reference binary = the image's own engine (`/opt/project-maya/build/maya-hy4`, preserved as `/tmp/maya-hy4-reference`, built 2026-12-02 19:06); unload before the arms returned both GPUs to ~full free (24160 / 31577 MiB) |
| 5 - the new gate | pass | `grep -F 'INFO PP: off (a vision tower whose picture room is not lent by the prompt buffers (HY4_VISION_LEND=0 or the room did not fit them))' /tmp/gate.log` hits (exact line present); the run still answered serially: `prompt: 6000 tokens in 46.74 s (128.4 tok/s)`, `decode: 1 tokens in 0.05 s`, `HY4_LOGIT_HASH ddcead690153b597 over 7 rows of logits` (gen=1, hence a different row count than phase 2) | the vision INFO line in this arm correctly says `kept free there between pictures` (LEND=0); the arena-too-small not-lent case is not reproducible on these cards (same `vis && !vis_lent` gate), as the plan notes |

Teardown: `docker rm -f maya-ppv-test`, `docker start maya`; `docker ps` shows `maya Up (healthy)` and
`curl http://127.0.0.1:8082/health` answers `{"status": "ok", ...}` (live deployment back, 2026-12-03).
