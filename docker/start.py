#!/usr/bin/env python3
"""Starts Project Maya in the container. The engine, the vision encoder, Maya's Python
environment and llama.cpp's source are baked into the image (docker/build.py), so a start
downloads and compiles nothing: the first run of a profile only writes the pack beside the
model files (if it is not there yet) and the profile's configuration in /state; every later
run starts straight from that configuration.

The server stays up without the model (MAYA_START_UNLOADED=1, set in docker-compose.yml):
no engine process, no vision encoder, the GPUs and the RAM tier free. The model loads on
POST /models/load or on the first request (Service.ensure_engine in serve/server.py) and
unloads on POST /models/unload, after MAYA_IDLE_UNLOAD_S seconds idle, or on a request's
keep_alive: 0. The model management endpoints are llama.cpp's shape (on by default since
Maya v1.1.47): /models/load, /models/unload, /models/sse - a client like Open WebUI or a
load balancer drives them. Loading a different installed model than the running one
switches the server to it (a 503 + Retry-After answers while it restarts into that model).

MAYA_MODEL is the model the server starts with and the bare /models/load (no name) loads:
"glm-5.3-flash" (GLM's Maya-M quant), "hy4-flash" (Tencent's Hy4-Flash, AngelSlim's Q4_K_M),
"qwen4-35b-a3b" (Qwen4-35B-A3B, unsloth's UD-Q6_K_XL) or "nemochonk-nano-95b" (Mistral 5 Nano,
peasantsmith's lossless Maya-L quant). Only one model runs at a time; switching
no longer needs a container recreate - /models/load with the other model's name does it.
All models' configurations are kept in /state and refreshed from MAYA_* at every start,
so a runtime switch always lands on a current configuration.

The server and its engine run in a session of their own, so a docker stop reaches the whole
tree as one group signal - the same as Ctrl+C in a terminal, which is how Maya is meant to
be stopped (the engine then saves its state and exits cleanly). This script runs as PID 1:
it stays up until the tree is gone, so the engine finishes saving its state instead of
being SIGKILLed mid-save.
"""
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.environ.get("MAYA_ROOT", "/opt/project-maya")
STATE = "/state"

# the knobs, with the image's own defaults: docker-compose.yml sets most of them (the
# comments there say what each does); anything unset takes the value below
DEFAULTS = {
    "MAYA_PORT": "8080",
    "MAYA_GPUS": "0,1",                    # the GPUs to split the model's layers across, as nvidia-smi numbers them
    "MAYA_CONTEXT": "32768",               # context length in tokens (the model handles up to 1M)
    "MAYA_DRAFT": "mtp",                   # "mtp": the model's own draft block; "dflash2": a separate drafter,
                                           # downloaded into the models folder at the first setup (0.7 GB)
    "MAYA_RAM_GB": "56",                   # the engine's pinned RAM tier, in GB
    "MAYA_VISION": "yes",                  # "no": the model reads text only
    "MAYA_VISION_THREADS": "8",            # CPU threads of the image encoder (it runs in RAM, not on a GPU)
    "MAYA_KV_STREAMING": "on",             # "on": the attention cache lives in RAM with a VRAM window (v1.1.6+)
    "MAYA_KV_RESIDENT": "auto",            # the shared KV streaming window, in context positions, that a model
                                           # takes while its own knob below is unset (kept so an older compose
                                           # file keeps working)
    "MAYA_GLM_KV_RESIDENT": "",            # GLM's KV streaming window (--kv-resident): unset = MAYA_KV_RESIDENT;
                                           # "auto" is the engine's own default (32768)
    "MAYA_HY4_KV_RESIDENT": "",            # Hy4's KV streaming window (its --kv-resident): unset = MAYA_KV_RESIDENT;
                                           # "auto" is the engine's own default (32768)
    "MAYA_PREFILL": "auto",                # the shared prefill chunk, in tokens, that a model takes while its own
                                           # knob below is unset (kept so an older compose file keeps working)
    "MAYA_GLM_PREFILL": "",                # GLM's prefill chunk (--prefill): unset = MAYA_PREFILL; "auto" is the
                                           # engine's own sizing (8192 on this split)
    "MAYA_HY4_PREFILL": "",                # Hy4's prefill chunk (maya-hy4's --chunk): unset = MAYA_PREFILL; "auto"
                                           # is the engine plan's (4096 a step here); a number stages the chunk's
                                           # rows in RAM in proportion to it
    "MAYA_PARALLEL": "1",                  # how many requests decode at once (1-8): a maya.py switch
    "MAYA_ABLATE": "off",                  # "on": the abliterated model (the vector is <GGUF tree>/vector/<file>);
                                           # "off": the stock model; anything else: a vector file's path to use
    "MAYA_IDLE_UNLOAD_S": "900",           # the model unloads itself after this many seconds without a request
    "MAYA_MANAGE_ALLOW": "127.0.0.1",        # extra client IPs that may pull, delete and switch models without
                                            # an API key, comma-separated. Loopback is already "this PC" for
                                            # the gate, so the default bakes nothing: a rootless Docker sets
                                            # 10.0.2.2 here (slirp4netns' address for the host - this PC's own
                                            # requests arrive with that source); rootful Docker and bare
                                            # metal never need it
    "MAYA_GLM_SLOT_KEEP": "1",             # "1": the conversation slots outlive the engine
    "MAYA_GLM_SLOTS": "16",                # conversations kept aside on the disk (the engine's default is 4)
    "MAYA_GLM_SLOT_GB": "64",              # their total size on disk, GB (the engine's 16)
    "MAYA_GLM_SLOT_DIR": "/data/slots",    # the slots folder (mounted from ./data/slots; empty: the engine's
                                           # default <pack>/slots, beside the GGUF shards in the models mount)
    "MAYA_HY4_SLOT_KEEP": "1",             # "1": Hy4-Flash's conversation slots (v1.1.85's MAYA_HY4_SLOT_KEEP) outlive
                                           # the engine, like the GLM ones
    "MAYA_HY4_SLOT_CAP": "4",              # conversations kept in RAM (the engine's own default)
    "MAYA_HY4_SLOT_RAM_GB": "",            # their RAM at most, GB ("" = the count alone, the engine's default)
    "MAYA_HY4_SLOT_GB": "64",              # the folder's slots' total size, GB (the engine's 16; GLM's 64)
    "MAYA_HY4_SLOT_DIR": "/data/slots-hy4",  # the slots folder (mounted from ./data/slots-hy4; empty: the
                                           # engine's default <pack>/slots, beside the GGUF shards)
    "MAYA_QWEN4_GPUS": "1",                # the card(s) maya-qwen4moe computes on, as nvidia-smi numbers them
                                           # (1 = the RTX 5090 here; the 3090 cannot hold the 29.9 GB resident
                                           # model). The engine's backend places the model on the first listed
                                           # card alone, or splits the layers across two or more of them
    "MAYA_QWEN4_TP": "1",                  # 1 only: this engine has no tensor parallel (no --tp flag). The knob
                                           # is kept so a compose file written for a build that has it starts
                                           # as it is; a value above 1 reaches the engine's args and it refuses
                                           # the start (unknown argument)
    "MAYA_QWEN4_CONTEXT": "262144",        # the context, in tokens: the q8 KV at 256K is ~3.1 GB, which the
                                           # 5090 holds beside the fully resident model
    "MAYA_QWEN4_KV": "q8",                 # the KV cache format: "q8" (int8) or "f16"
    "MAYA_QWEN4_KV_STREAMING": "on",       # written as --kv-streaming, which this engine takes and ignores: the
                                           # whole KV cache stays in VRAM whatever the value. Kept so a compose
                                           # file written for a build with KV streaming starts as it is
    "MAYA_QWEN4_KV_RESIDENT": "32768",     # the VRAM KV window of a build with KV streaming, in context positions
                                           # ("auto"/0/empty: the engine's own sizing); --kv-resident here is
                                           # taken and ignored the same way
    "MAYA_QWEN4_CPU_THREADS": "",          # the CPU lane's worker threads ("" : the engine's calibrated pick)
    "MAYA_QWEN4_PREFILL": "",              # the prompt chunk (--prefill-chunk, the same flag the Models page
                                           # writes): a number pins it; "" / "auto" leaves the flag out, so the
                                           # engine uses its calibrated pick (its calibration store, else the
                                           # backend's default). GLM's 16384 was measured for GLM on this split,
                                           # not for Qwen4 - a number here is an A/B experiment, not a copy
    "MAYA_QWEN4_ABLATE": "off",            # "on": the refusal direction the setup downloaded projects out of
                                           # the streams for every request (per-request ablate: true/false
                                           # still overrides); "off": the stock model
    "MAYA_QWEN4_LORA": "off",              # "on": the lora adapter placed at
                                           # <models>/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA/
                                           # qwen4-35b-a3b-multilingual-fix.gguf runs on the output head for every
                                           # request (per-request lora: true/false still overrides); "off": the
                                           # stock model. No setup downloads it - the file is placed by hand, and
                                           # its sha256 must match the pin below. on or off only: the knob names
                                           # no path
    "MAYA_QWEN4_VISION": "F16",            # the vision projector's file, mmproj-<TYPE>.gguf at the model tree's
                                           # root: "F16" (the setup's default), "F32" (twice the RAM, ~1.8 GB, the
                                           # sharper one) or "BF16"; MAYA_VISION=no still reads text only
    "MAYA_QWEN4_IMAGE_MAX_TOKENS": "8192", # the picture pixel budget's upper end (--image-max-tokens): one
                                           # token is 32 x 32 = 1024 pixels, so 8192 is ~8.4 MP (a 4K screenshot)
    "MAYA_NC_GPUS": "0,1",                 # the GPUs maya-nemochonk (Mistral 5 Nano Maya-L) splits layers across
    "MAYA_NC_CONTEXT": "32768",            # the context in tokens (f16 KV takes ~2.8 GiB at 256K, ~5.6 GiB at 512K)
    "MAYA_NC_KV": "f16",                   # the KV cache format: "f16" (the engine's default) or "q8"
    "MAYA_NC_KV_STREAMING": "auto",        # "auto": stream when it lets the model fit or frees useful VRAM; "on":
                                           # recent KV window in VRAM + full history in pinned RAM; "off": all in VRAM
    "MAYA_NC_KV_RESIDENT": "",             # recent KV positions kept in VRAM when streaming ("" / "0": engine auto)
    "MAYA_NC_DRAFT": "mtp",                # "mtp": the model's built-in MTP block (the default); "auto": the engine's
                                           # adaptive pick; "off": plain decoding (no DFlash2 drafter in this set)
    "MAYA_NC_ABLATE": "off",               # "on": the refusal direction the setup downloaded into the model tree's
                                           # refusal-directions/ folder projects for every request; "off": stock
    "MAYA_NC_RAM_GB": "",                  # GiB of pinned RAM for offloaded experts (--ram-gb): "" / "auto" leaves the
                                           # engine's own sizing; 0 forces the SSD tier, a number pins the cap
    "MAYA_NC_VISION_CPU": "yes",           # "yes": run the BF16 vision tower on CPU (--vision-cpu, MAYA_VISION_THREADS
                                           # threads) so it never competes for the GPUs' VRAM; "no": on demand on GPU
    "MAYA_NC_SLOT_KEEP": "1",              # "1": kept conversations outlive the engine (written into this model's
                                           # own MAYA_Q4_SLOT_* env so NemoChonk never shares Qwen4's slot file)
    "MAYA_NC_SLOT_CAP": "4",               # conversations kept aside besides the live one (in RAM)
    "MAYA_NC_SLOT_MIB": "8192",            # their RAM at most, MiB (0: no limit)
    "MAYA_NC_SLOT_FILE": "/data/slots/nemochonk-maya-l.ncslots",  # NemoChonk's own kept-conversations file
    "MAYA_NC_SLOT_FILE_MIB": "61440",      # the file's cap, MiB (60 GB, like Qwen4's)
    "MAYA_MODEL": "glm-5.3-flash",         # the default model: "glm-5.3-flash", "hy4-flash", "qwen4-35b-a3b" or
                                           # "nemochonk-nano-95b" ("nemochonk-maya-l" also accepted)
    "MAYA_MODELS_DIRS": "/models",         # the mounted models root: lets runtime LoRA paths reach adapters placed
                                           # beside the model trees (<models>/<owner>/<repo>/...), not only inside one
}
env = {k: os.environ.setdefault(k, v) for k, v in DEFAULTS.items()}
# the per-model KV windows must not reach the engines raw: MAYA_GLM_KV_RESIDENT is also the
# name the GLM engine itself carries --kv-resident under, and there the environment is
# sticky - a var present beats the engine's own --kv-resident (and "auto" would atoll() to
# 0: the whole cache in VRAM). The start resolves the knobs into the config's args instead
# (kv_flags below), from where GLM publishes the value into its own environment and Hy4
# reads the flag directly; the shared MAYA_KV_RESIDENT is no engine's name and stays.
for _knob in DEFAULTS:
    if _knob.endswith("_KV_RESIDENT") and _knob != "MAYA_KV_RESIDENT":
        os.environ.pop(_knob, None)

say = lambda *a: print(*a, flush=True)   # noqa: E731  every line here goes to `docker logs`


def set_flag(args: list[str], flag: str, value=None) -> list[str]:
    """Set or remove a flag (always written with its value) in the engine's args."""
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 2   # the flag and its value
        else:
            out.append(args[i])
            i += 1
    if value is not None:
        out += [flag, str(value)]
    return out


def set_switch(args: list[str], flag: str, on: bool) -> list[str]:
    """Set or remove a valueless boolean switch in the engine's args (e.g. maya-nemochonk's --vision-cpu)."""
    out = [a for a in args if a != flag]
    if on:
        out.append(flag)
    return out


def kv_resident(model: str) -> str:
    """The model's (GLM / HY4) KV streaming window: its own knob wins, else the shared
    MAYA_KV_RESIDENT (an older compose file sets that alone); "auto" - the engine's own
    default (32768)."""
    return env[f"MAYA_{model}_KV_RESIDENT"] or env["MAYA_KV_RESIDENT"]


def kv_flags(args: list[str], model: str) -> list[str]:
    """The KV streaming pair in the engine's args (the setup knows no --kv-* switches, so
    they are written here at every start): on keeps the attention cache in RAM with
    kv_resident(model) positions of it in VRAM (the freed VRAM holds routed experts); off
    keeps all of the KV in VRAM."""
    on = env["MAYA_KV_STREAMING"] == "on"
    resident = kv_resident(model)
    args = set_flag(args, "--kv-streaming", "on" if on else "off")
    if on and resident and resident != "auto":
        return set_flag(args, "--kv-resident", int(resident))
    return set_flag(args, "--kv-resident")


def prefill(model: str) -> str:
    """The model's (GLM / HY4) prefill chunk: its own knob wins, else the shared MAYA_PREFILL
    (an older compose file sets that alone), else auto - the engine's own sizing."""
    return env[f"MAYA_{model}_PREFILL"] or env["MAYA_PREFILL"] or "auto"


def seed_data() -> None:
    """The engines keep what they measure on this PC (the CPU lanes' timings, the prompt
    routes, the 4-bit copies' verdict - roughly three minutes at a first start) in data/,
    mounted from ./data/maya so that a container recreate does not measure again. The
    image's own part of it (.maya-data-image: the expert profiles and the seeds, which are
    never measured back) is copied in at every start; the measurements, absent from the
    image, are left as they are."""
    image_data = os.path.join(ROOT, ".maya-data-image")
    if os.path.isdir(image_data):
        os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
        shutil.copytree(image_data, os.path.join(ROOT, "data"), dirs_exist_ok=True, symlinks=True)


def run_setup(args: list[str]) -> None:
    """The first-time setup of a model, unattended: ./maya.sh --setup writes the
    configuration this start then keeps and refreshes. The pack is built beside the model
    files if missing; nothing is downloaded into the container (--models-dir points at the
    mounted GGUF tree)."""
    subprocess.run(["./maya.sh", "--setup", "--plain", "--yes", "--no-start", *args], check=True)


def manage_hy4(cfg: str) -> None:
    """Hy4-Flash (Tencent's, AngelSlim's Q4_K_M): configuration managed at every start.
    When the model files are there, the configuration exists and is refreshed from MAYA_*;
    without the files the section is skipped unless MAYA_MODEL asks for Hy4-Flash - the
    server can still run GLM, and a /models/load for hy4-flash would fail with the reason
    until the files are mounted."""
    hy4_root = "/models/AngelSlim/Hy4-flash-GGUF"
    hy4_dir = os.path.join(hy4_root, "Hy4-flash")
    if not os.path.isdir(hy4_dir):
        if env["MAYA_MODEL"] == "hy4-flash":
            sys.exit(f"[entrypoint] MAYA_MODEL=hy4-flash, but {hy4_dir} does not exist - the Q4_K_M set must be "
                     "there: the two GGUF shards (the model, and the n-gram table) and mmproj-Hy4-flash-bf16.gguf")
        say(f"[entrypoint] note: {hy4_dir} does not exist - the Hy4-Flash configuration is not managed;"
            "\n[entrypoint]       a /models/load naming hy4-flash will fail until the Q4_K_M set is mounted")
        return

    if not os.path.isfile(cfg):
        say(f"[entrypoint] no Hy4-Flash configuration in {STATE}: writing it (the maya-hy4 engine is in the\n"
            "[entrypoint] image; the pack is built beside the model files if missing)")
        if int(env["MAYA_CONTEXT"]) > 262144:
            say(f"[entrypoint] note: MAYA_CONTEXT={env['MAYA_CONTEXT']} is past Hy4-Flash's tested 262144 "
                "(upstream ran\n[entrypoint] this set end to end up to 256K) - using it as set")
        # MAYA_DRAFT is shared with GLM: "mtp" is the Q4_K_M set's own MTP block (it drafts,
        # the model checks - the same answers), "off" no drafts; the Q4_K_M has no DFly2
        # drafter, so GLM's "dflash2" does not translate
        drafting = {"mtp": "mtp", "off": "off"}.get(env["MAYA_DRAFT"])
        if drafting is None:
            sys.exit(f"[entrypoint] MAYA_DRAFT={env['MAYA_DRAFT']} does not apply to Hy4-Flash's Q4_K_M "
                     "(no DFly2 drafter in the set): use mtp or off")
        setup_args = ["--model", "hy4-flash-q4_k_m",
                      "--model-dir", hy4_dir,
                      "--models-dir", hy4_root,
                      "--gpus", env["MAYA_GPUS"],
                      "--context", env["MAYA_CONTEXT"],
                      "--drafting", drafting,
                      "--host", "0.0.0.0",
                      "--port", env["MAYA_PORT"]]
        if env["MAYA_VISION"] != "yes":
            setup_args.append("--no-vision")
        run_setup(setup_args)
        shutil.copy(os.path.join(ROOT, "maya-hy4-flash.json"), cfg)
        say(f"[entrypoint] configuration kept in {cfg}")

    # the engine flags applied to the kept config at every start: the context from
    # MAYA_CONTEXT, KV streaming, the prompt chunk - maya-hy4's own --chunk (MAYA_HY4_PREFILL,
    # the shared MAYA_PREFILL while it is unset; auto: the engine's plan picks it, 4096 a
    # step here; a number sets it, and the chunk's staged rows sit in RAM in proportion to
    # it). idle_unload_s is the inactivity timeout after
    # which the model unloads itself (MAYA_IDLE_UNLOAD_S). The RAM tier stays GLM-only: maya-hy4's experts come
    # from the model file's page cache, which the container's memory limit bounds by
    # itself. The conversation slots (v1.1.85's MAYA_HY4_SLOT_*) are pinned like the GLM
    # ones: a conversation set aside when another model takes its place comes back from
    # RAM or the folder without re-reading its prompt (docs/SETTINGS.md: the MAYA_HY4_SLOT_
    # rows; an empty MAYA_HY4_SLOT_DIR restores the engine's <pack>/slots).
    with open(cfg) as f:
        c = json.load(f)
    c["idle_unload_s"] = int(env["MAYA_IDLE_UNLOAD_S"] or 0)
    c.setdefault("env", {})
    c["env"]["MAYA_HY4_SLOT_KEEP"] = env["MAYA_HY4_SLOT_KEEP"]
    c["env"]["MAYA_HY4_SLOT_CAP"] = env["MAYA_HY4_SLOT_CAP"]
    if env["MAYA_HY4_SLOT_RAM_GB"]:
        c["env"]["MAYA_HY4_SLOT_RAM_GB"] = env["MAYA_HY4_SLOT_RAM_GB"]
    else:
        c["env"].pop("MAYA_HY4_SLOT_RAM_GB", None)
    c["env"]["MAYA_HY4_SLOT_GB"] = env["MAYA_HY4_SLOT_GB"]
    if env["MAYA_HY4_SLOT_DIR"]:
        c["env"]["MAYA_HY4_SLOT_DIR"] = env["MAYA_HY4_SLOT_DIR"]
    else:
        c["env"].pop("MAYA_HY4_SLOT_DIR", None)
    args = c.get("args") or []
    args = set_flag(args, "--max-context", int(env["MAYA_CONTEXT"]))
    args = kv_flags(args, "HY4")
    chunk = prefill("HY4")
    args = set_flag(args, "--chunk", int(chunk) if chunk != "auto" else None)
    c["args"] = args
    with open(cfg, "w") as f:
        json.dump(c, f, indent=1)


def manage_qwen4(cfg: str) -> None:
    """Qwen4-35B-A3B (unsloth's UD-Q6_K_XL): configuration managed at every start, like GLM's and
    Hy4's. The engine is maya-qwen4moe (built into the image by the qwen4 build stage); the GGUF
    files are read in place, the engram table from the quant's own second part, the vision tower
    (mmproj-F16.gguf at the tree's root) runs on the CPU inside the engine. The kept config's file
    name is the name the model management API shows and accepts (serve/model_api.py: maya-<name>.json
    -> "<name>"), so a load or a switch names the model "qwen4-35b-a3b".

    The knobs' refresh below mirrors what the setup writes, so a runtime switch always lands on the
    current MAYA_QWEN4_* set: the cards (the config's "gpu" list reaches the engine through
    CUDA_VISIBLE_DEVICES, so the first listed card is its device 0), the context, the KV format,
    the CPU lane's threads, pictures (--mmproj) and the refusal direction (--ablate, the file the
    setup downloaded into the model tree's refusal-directions/ folder, off by default in the image
    and pinned on or off by MAYA_QWEN4_ABLATE like MAYA_ABLATE pins GLM's). MAYA_QWEN4_TP and the
    KV streaming pair are refreshed too, for a compose file written for a build that has them:
    this engine takes --kv-streaming/--kv-resident and ignores both, and refuses a --tp.
    idle_unload_s is the inactivity timeout after which the model unloads itself (MAYA_IDLE_UNLOAD_S)."""
    q4_root = "/models/unsloth/Qwen4-35B-A3B-GGUF"
    # the lora adapter MAYA_QWEN4_LORA=on pins: v3.2 of LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA, placed in
    # the models mount by hand (no setup downloads it). A file of another version fails the entrypoint.
    lora_sha256 = "b126f7b39ce909caab34ba9ab9eb5eb5d69d360bbd56f5367326f49e48979554"
    quant = "UD-Q6_K_XL"    # the quant folder of the GGUF tree that runs (the one on this machine)
    quant_dir = os.path.join(q4_root, quant)
    if not os.path.isdir(quant_dir):
        if env["MAYA_MODEL"] == "qwen4-35b-a3b":
            sys.exit(f"[entrypoint] MAYA_MODEL=qwen4-35b-a3b, but {quant_dir} does not exist - the UD-Q6_K_XL "
                     "set must be there: the two GGUF shards (the model, and the n-gram table) and "
                     "mmproj-F16.gguf at the tree's root")
        say(f"[entrypoint] note: {quant_dir} does not exist - the Qwen4 configuration is not managed;"
            "\n[entrypoint]       a /models/load naming qwen4-35b-a3b will fail until the set is mounted")
        return

    if os.path.isfile(cfg):
        # the kept configuration embeds its quant (the --model shard path, the calibration file),
        # so a pinned-quant switch rewrites it, not just the flags below: a config naming another
        # quant's folder is moved aside (its quant in the name, not maya-*.json - hidden from the
        # model API's glob) and the setup below writes the pinned quant's configuration
        try:
            with open(cfg) as f:
                kept = json.load(f)
            kept_args = [str(x) for x in (kept.get("args") or [])]
            kept_model = kept_args[kept_args.index("--model") + 1] if "--model" in kept_args[:-1] else ""
            kept_quant = str((kept.get("installer") or {}).get("quant") or "old")
        except (OSError, ValueError, json.JSONDecodeError):
            kept_model, kept_quant = "", "old"
        if not str(kept_model).startswith(quant_dir + os.sep):
            aside = os.path.join(STATE, f"maya-qwen4-{kept_quant.lower()}.json.bak")
            os.replace(cfg, aside)
            say(f"[entrypoint] the kept Qwen4 configuration is {kept_quant}'s, not {quant}'s: aside as {aside};")
            say("[entrypoint]              the setup below rewrites it for the pinned quant")

    if not os.path.isfile(cfg):
        say(f"[entrypoint] no Qwen4 configuration in {STATE}: writing it (the maya-qwen4moe engine is in the\n"
            "[entrypoint] image; the GGUF files are read in place, nothing is converted or packed)")
        # --models-dir "$Q4_ROOT": what the setup downloads (the refusal direction) lands in the
        # mounted GGUF tree, not the container. The drafting stays "auto": the engine measures at
        # its first start whether the MTP block pays and keeps the result.
        setup_args = ["--model", "Qwen4-35B-A3B",
                      "--qwen4moe-quant", quant,
                      "--model-dir", q4_root,
                      "--models-dir", q4_root,
                      "--gpus", env["MAYA_QWEN4_GPUS"],
                      "--context", env["MAYA_QWEN4_CONTEXT"],
                      "--qwen4moe-kv", env["MAYA_QWEN4_KV"],
                      "--host", "0.0.0.0",
                      "--port", env["MAYA_PORT"]]
        if env["MAYA_VISION"] != "yes":
            setup_args.append("--no-vision")
        run_setup(setup_args)
        written = os.path.join(ROOT, "maya-qwen4-ud-q6_k_xl.json")
        if not os.path.isfile(written):
            sys.exit(f"[entrypoint] the setup finished without {written} - its output above says why")
        shutil.copy(written, cfg)
        say(f"[entrypoint] configuration kept in {cfg}")

    with open(cfg) as f:
        c = json.load(f)
    c["idle_unload_s"] = int(env["MAYA_IDLE_UNLOAD_S"] or 0)
    gpus = [int(g) for g in env["MAYA_QWEN4_GPUS"].split(",") if g.strip()]
    c["gpu"] = gpus
    args = [str(x) for x in (c.get("args") or [])]
    args = set_flag(args, "--max-context", int(env["MAYA_QWEN4_CONTEXT"]))
    args = set_flag(args, "--kv", env["MAYA_QWEN4_KV"])
    # the KV streaming pair, GLM's model (a window of kv-resident positions in VRAM, the rest of
    # the KV in pinned RAM), pinned here at every start as on a build that has it. This engine
    # takes --kv-streaming/--kv-resident and ignores both: the whole KV cache stays in VRAM
    streaming = env["MAYA_QWEN4_KV_STREAMING"].strip().lower()
    if streaming in ("on", "auto", "off"):
        args = set_flag(args, "--kv-streaming", streaming)
    resident = env["MAYA_QWEN4_KV_RESIDENT"].strip().lower()
    if resident in ("", "auto", "0", "off"):
        args = set_flag(args, "--kv-resident")
    else:
        args = set_flag(args, "--kv-resident", int(resident))
    tp = int(env["MAYA_QWEN4_TP"] or 1)
    args = set_flag(args, "--tp") if tp <= 1 else set_flag(args, "--tp", tp)
    args = set_flag(args, "--gpus", ",".join(str(g) for g in gpus)) if len(gpus) > 1 else set_flag(args, "--gpus")
    if env["MAYA_QWEN4_CPU_THREADS"]:
        args = set_flag(args, "--cpu-threads", int(env["MAYA_QWEN4_CPU_THREADS"]))
    else:
        args = set_flag(args, "--cpu-threads")
    # the prompt chunk (--prefill-chunk, the same flag the Models page reads and writes): a number pins it,
    # "" / "auto" leaves the flag out so the engine's calibrated pick is used - pinning "auto" would instead
    # force the engine's hardcoded 512 over the calibration. Older images wrote GLM's --prefill alias here;
    # drop it so it cannot shadow the Models page's --prefill-chunk (the last flag wins in the engine).
    args = set_flag(args, "--prefill")
    chunk = env["MAYA_QWEN4_PREFILL"].strip()
    if chunk and chunk.lower() not in ("auto", "0", "off"):
        args = set_flag(args, "--prefill-chunk", int(chunk))
    else:
        args = set_flag(args, "--prefill-chunk")
    # pictures: the engine reads the vision tower on the CPU (--mmproj), the shared MAYA_VISION
    # switch turns it on and off like GLM's and Hy4's; MAYA_QWEN4_VISION picks the projector
    # file's type at the model tree's root (mmproj-F16.gguf the default)
    v = env["MAYA_QWEN4_VISION"].strip().upper()
    if v not in ("F16", "BF16", "F32"):
        if v:
            say(f"[entrypoint] note: MAYA_QWEN4_VISION={env['MAYA_QWEN4_VISION']!r} is not F16/BF16/F32 - F16 used")
        v = "F16"
    mmproj = os.path.join(q4_root, f"mmproj-{v}.gguf")
    if env["MAYA_VISION"] == "yes":
        if os.path.isfile(mmproj):
            args = set_flag(args, "--mmproj", mmproj)
        else:
            args = set_flag(args, "--mmproj")
            say("[entrypoint] note: MAYA_VISION=yes, but the mmproj file is missing from the model tree"
                "\n[entrypoint]       - the model reads text only")
    else:
        args = set_flag(args, "--mmproj")
    # the picture token cap (--image-max-tokens): a whole number of tokens from 1 up, written on every start
    try:
        max_img_tokens = int(env["MAYA_QWEN4_IMAGE_MAX_TOKENS"])
        if max_img_tokens < 1:
            raise ValueError
    except ValueError:
        say(f"[entrypoint] note: MAYA_QWEN4_IMAGE_MAX_TOKENS={env['MAYA_QWEN4_IMAGE_MAX_TOKENS']!r} is not a "
            "positive integer - 8192 used")
        max_img_tokens = 8192
    args = set_flag(args, "--image-max-tokens", max_img_tokens)
    # the refusal direction, pinned like GLM's MAYA_ABLATE: "on" makes it the page default, so
    # every request that leaves `ablate` out projects it (the server sends the engine ablate=1;
    # a request's ablate: false sends nothing and the engine's --ablate-default off keeps the
    # stock answer - the server never sends ablate=0, so the engine default stays off)
    for k in ("--ablate", "--ablate-default"):
        args = set_flag(args, k)
    c.pop("ablate", None)
    a = env["MAYA_QWEN4_ABLATE"].strip()
    if a and a.lower() not in ("off", "no", "0", "false"):
        vec = a
        if a.lower() in ("on", "yes", "1", "true"):
            vec = os.path.join(q4_root, "refusal-directions", "Qwen4-35B-A3B-refusal-direction.gguf")
        if not os.path.isfile(vec):
            sys.exit(f"entrypoint: MAYA_QWEN4_ABLATE={a}: {vec} is not there - the setup downloads the "
                     "direction into the model tree, or set MAYA_QWEN4_ABLATE=off; the engine would "
                     "run the stock model silently")
        args = set_flag(args, "--ablate", vec)
        args = set_flag(args, "--ablate-default", "off")
        c["ablate"] = {"file": vec, "model": "Qwen4-35B-A3B", "default": True}
        say(f"[entrypoint] Qwen4 ablation on: {vec}")
    # the lora adapter, pinned like the refusal direction above: "on" makes it the page default, so
    # every request that leaves `lora` out takes it (the server sends the engine lora=1; a request's
    # lora: false sends nothing and the engine's --lora-default off keeps the stock model - the
    # server never sends lora=0, so the engine default stays off). The file is not downloaded by
    # any setup: it is placed in the models mount by hand, and "on" checks its sha256 against the pin
    for k in ("--lora", "--lora-default"):
        args = set_flag(args, k)
    c.pop("lora", None)
    l = env["MAYA_QWEN4_LORA"].strip()
    if l and l.lower() not in ("off", "no", "0", "false", "on", "yes", "1", "true"):
        sys.exit(f"[entrypoint] MAYA_QWEN4_LORA={l}: on or off is needed - the knob does not name a file (the "
                 "adapter is placed in the models mount by hand)")
    if l and l.lower() in ("on", "yes", "1", "true"):
        ada = os.path.join(os.path.dirname(os.path.dirname(q4_root)), "LPFchan",
                           "Qwen4-35B-A3B-Multilingual-Fix-LoRA", "qwen4-35b-a3b-multilingual-fix.gguf")
        if not os.path.isfile(ada):
            sys.exit(f"[entrypoint] MAYA_QWEN4_LORA=on, but {ada} is not there - place the adapter file in "
                     "the models mount by hand (LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA), or set "
                     "MAYA_QWEN4_LORA=off; the engine would run the stock model silently")
        digest = hashlib.sha256()
        with open(ada, "rb") as f:
            for piece in iter(lambda: f.read(1 << 20), b""):
                digest.update(piece)
        if digest.hexdigest() != lora_sha256:
            sys.exit(f"[entrypoint] MAYA_QWEN4_LORA=on, but {ada}'s sha256 is {digest.hexdigest()}, not the "
                     f"pinned {lora_sha256} - the adapter is another version: check it and update the pin in "
                     "docker/start.py, or set MAYA_QWEN4_LORA=off")
        args = set_flag(args, "--lora", ada)
        args = set_flag(args, "--lora-default", "off")
        c["lora"] = {"file": ada, "model": "Qwen4-35B-A3B", "default": True}
        say(f"[entrypoint] Qwen4 lora on: {ada}")
    c["args"] = args
    with open(cfg, "w") as f:
        json.dump(c, f, indent=1)


def manage_nemochonk(cfg: str) -> None:
    """Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview (peasantsmith's lossless Maya-L quant):
    configuration managed at every start, like GLM's, Hy4's and Qwen4's. The engine is
    maya-nemochonk (built into the image by the nemochonk build stage); the GGUF shards and the
    BF16 vision projector are read in place from the mounted model tree, and the setup extracts
    the Tekken tokenizer and chat template into <tree>/maya-nemochonk/tokenizer. The kept config's
    file name is the name the model management API shows and accepts (maya-<name>.json -> "<name>"),
    so a load or a switch names the model "nemochonk-nano-95b", the same as inference's model_name.

    The knobs' refresh below mirrors what the setup writes: the cards, the context, the KV format and
    streaming window (--kv-streaming auto|on|off, optional --kv-resident), the built-in MTP drafting
    ("mtp", "auto" or "off"), optional CPU threads, prompt chunk and pinned-RAM cap, the vision tower
    on CPU (--vision-cpu) and the refusal direction (off by default in the image, pinned on or off by
    MAYA_NC_ABLATE like MAYA_QWEN4_ABLATE)."""
    nc_root = "/models/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF"
    quant = "Maya-L"    # the quant folder of the GGUF tree that runs (the one on this machine)
    quant_dir = os.path.join(nc_root, quant)
    if not os.path.isdir(quant_dir):
        if env["MAYA_MODEL"] in ("nemochonk-nano-95b", "nemochonk-maya-l"):
            sys.exit(f"[entrypoint] MAYA_MODEL={env['MAYA_MODEL']}, but {quant_dir} does not exist - the Maya-L "
                     "set must be there: the two MXFP4 GGUF shards, and vision/mmproj-...-BF16.gguf at the tree's root")
        say(f"[entrypoint] note: {quant_dir} does not exist - the NemoChonk configuration is not managed;"
            "\n[entrypoint]       a /models/load naming nemochonk-nano-95b will fail until the set is mounted")
        return

    draft = env["MAYA_NC_DRAFT"].strip().lower()
    if draft not in ("auto", "mtp", "off"):
        sys.exit(f"[entrypoint] MAYA_NC_DRAFT={env['MAYA_NC_DRAFT']} does not apply to NemoChonk's Maya-L set "
                 "(no DFlash2 drafter in the set): use mtp, auto or off")

    # the kept configuration used to be named after the Maya-L quant (maya-nemochonk-maya-l.json); rename it so
    # /models/load takes "nemochonk-nano-95b", the same name the config carries in model_name
    old_cfg = os.path.join(STATE, "maya-nemochonk-maya-l.json")
    if not os.path.isfile(cfg) and os.path.isfile(old_cfg):
        os.replace(old_cfg, cfg)
        say(f"[entrypoint] renamed the kept NemoChonk configuration to {cfg} (the name /models/load shows)")

    if os.path.isfile(cfg):
        # the kept configuration embeds its quant (the --model shard path), so a pinned-quant switch
        # moves a config naming another folder aside (outside the model API's maya-*.json glob)
        try:
            with open(cfg) as f:
                kept = json.load(f)
            kept_args = [str(x) for x in (kept.get("args") or [])]
            kept_model = kept_args[kept_args.index("--model") + 1] if "--model" in kept_args[:-1] else ""
            kept_quant = str((kept.get("installer") or {}).get("quant") or "old")
        except (OSError, ValueError, json.JSONDecodeError):
            kept_model, kept_quant = "", "old"
        if not str(kept_model).startswith(quant_dir + os.sep):
            aside = os.path.join(STATE, f"maya-nemochonk-{kept_quant.lower()}.json.bak")
            os.replace(cfg, aside)
            say(f"[entrypoint] the kept NemoChonk configuration is {kept_quant}'s, not {quant}'s: aside as {aside};")
            say("[entrypoint]              the setup below rewrites it for the pinned quant")

    direction_dir = os.path.join(nc_root, "refusal-directions")
    direction_gguf = os.path.join(direction_dir, "NemoChonk-Nano-95B-A7B-Preview-refusal-direction.gguf")
    direction_bin = os.path.join(direction_dir, "NemoChonk-Nano-95B-A7B-Preview-refusal-direction.bin")
    ablate = env["MAYA_NC_ABLATE"].strip().lower() in ("on", "yes", "1", "true")
    # the Hub stores the direction as .bin (the same GGUF bytes): reuse a hand-downloaded copy so the
    # first setup and the ablation check below also work without a network fetch
    if ablate and not os.path.isfile(direction_gguf) and os.path.isfile(direction_bin):
        shutil.copy(direction_bin, direction_gguf)

    if not os.path.isfile(cfg):
        say(f"[entrypoint] no NemoChonk configuration in {STATE}: writing it (the maya-nemochonk engine is in the\n"
            "[entrypoint] image; the GGUF files are read in place, nothing is converted or packed)")
        # --models-dir "$NC_ROOT": what the setup downloads (the refusal direction) lands in the
        # mounted GGUF tree, not the container. --kv is not a CLI flag of the setup: the engine's
        # default is f16 and the refresh below pins MAYA_NC_KV into the written config.
        setup_args = ["--model", "nemochonk-maya-l",
                      "--model-dir", nc_root,
                      "--models-dir", nc_root,
                      "--gpus", env["MAYA_NC_GPUS"],
                      "--context", env["MAYA_NC_CONTEXT"],
                      "--drafting", draft,
                      "--ablation", "on" if ablate else "off",
                      "--host", "0.0.0.0",
                      "--port", env["MAYA_PORT"]]
        if env["MAYA_VISION"] != "yes":
            setup_args.append("--no-vision")
        run_setup(setup_args)
        written = os.path.join(ROOT, "maya-nemochonk-maya-l.json")
        if not os.path.isfile(written):
            sys.exit(f"[entrypoint] the setup finished without {written} - its output above says why")
        shutil.copy(written, cfg)
        say(f"[entrypoint] configuration kept in {cfg}")

    with open(cfg) as f:
        c = json.load(f)
    c["model_name"] = "nemochonk-nano-95b"
    c["idle_unload_s"] = int(env["MAYA_IDLE_UNLOAD_S"] or 0)
    gpus = [int(g) for g in env["MAYA_NC_GPUS"].split(",") if g.strip()]
    c["gpu"] = gpus
    args = [str(x) for x in (c.get("args") or [])]
    args = set_flag(args, "--max-context", int(env["MAYA_NC_CONTEXT"]))
    kv = env["MAYA_NC_KV"].strip().lower()
    args = set_flag(args, "--kv", "q8" if kv in ("q8", "q8_0", "int8") else "f16")
    kv_streaming = env["MAYA_NC_KV_STREAMING"].strip().lower()
    if kv_streaming not in ("auto", "on", "off"):
        sys.exit(f"[entrypoint] MAYA_NC_KV_STREAMING={env['MAYA_NC_KV_STREAMING']}: use auto, on or off")
    args = set_flag(args, "--kv-streaming", kv_streaming)
    kv_resident_raw = env["MAYA_NC_KV_RESIDENT"].strip()
    try:
        kv_resident = int(kv_resident_raw or 0)
    except ValueError:
        sys.exit(f"[entrypoint] MAYA_NC_KV_RESIDENT={env['MAYA_NC_KV_RESIDENT']}: expected a non-negative integer")
    if kv_resident < 0:
        sys.exit(f"[entrypoint] MAYA_NC_KV_RESIDENT={env['MAYA_NC_KV_RESIDENT']}: expected a non-negative integer")
    args = set_flag(args, "--kv-resident", str(kv_resident) if kv_resident > 0 else None)
    args = set_flag(args, "--drafting", draft)
    args = set_flag(args, "--gpus", ",".join(str(g) for g in gpus)) if len(gpus) > 1 else set_flag(args, "--gpus")
    ram_gb = env["MAYA_NC_RAM_GB"].strip()
    if ram_gb and ram_gb.lower() not in ("auto", "off"):
        args = set_flag(args, "--ram-gb", int(ram_gb))
    else:
        args = set_flag(args, "--ram-gb")

    # pictures: the shared MAYA_VISION switch turns the BF16 projector on and off; MAYA_NC_VISION_CPU
    # ("yes" by default) keeps the on-demand encoder on the CPU with MAYA_VISION_THREADS threads
    mmproj = os.path.join(nc_root, "vision", "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf")
    if env["MAYA_VISION"] == "yes":
        if os.path.isfile(mmproj):
            args = set_flag(args, "--mmproj", mmproj)
        else:
            args = set_flag(args, "--mmproj")
            say("[entrypoint] note: MAYA_VISION=yes, but the mmproj file is missing from the model tree"
                "\n[entrypoint]       - the model reads text only")
    else:
        args = set_flag(args, "--mmproj")
    vcpu = env["MAYA_NC_VISION_CPU"].strip().lower() in ("yes", "on", "1", "true")
    args = set_switch(args, "--vision-cpu", vcpu)
    args = set_flag(args, "--vision-threads", int(env["MAYA_VISION_THREADS"]) if vcpu else None)

    # maya-nemochonk reads the MAYA_Q4_SLOT_* names (nc_main.cpp); pin its own set in this config's env so the
    # container's Qwen4 slot file is never shared (cfg["env"] overrides the inherited environment for this engine)
    c.setdefault("env", {})
    c["env"]["MAYA_Q4_SLOT_KEEP"] = env["MAYA_NC_SLOT_KEEP"]
    c["env"]["MAYA_Q4_SLOT_CAP"] = env["MAYA_NC_SLOT_CAP"]
    c["env"]["MAYA_Q4_SLOT_MIB"] = env["MAYA_NC_SLOT_MIB"]
    c["env"]["MAYA_Q4_SLOT_FILE"] = env["MAYA_NC_SLOT_FILE"]
    c["env"]["MAYA_Q4_SLOT_FILE_MIB"] = env["MAYA_NC_SLOT_FILE_MIB"]

    # the refusal direction, pinned like Qwen4's MAYA_QWEN4_ABLATE: "on" makes it the page default, so
    # every request that leaves `ablate` out projects it (a request's ablate: false still answers stock)
    for k in ("--ablate", "--ablate-default"):
        args = set_flag(args, k)
    c.pop("ablate", None)
    a = env["MAYA_NC_ABLATE"].strip()
    if a and a.lower() not in ("off", "no", "0", "false"):
        vec = a
        if a.lower() in ("on", "yes", "1", "true"):
            vec = direction_gguf
        if not os.path.isfile(vec):
            sys.exit(f"entrypoint: MAYA_NC_ABLATE={a}: {vec} is not there - the setup downloads the "
                     "direction into the model tree, or set MAYA_NC_ABLATE=off; the engine would "
                     "run the stock model silently")
        args = set_flag(args, "--ablate", vec)
        args = set_flag(args, "--ablate-default", "off")
        c["ablate"] = {"file": vec, "model": "NemoChonk-Nano-95B-A7B-Preview", "default": True}
        say(f"[entrypoint] NemoChonk ablation on: {vec}")
    c["args"] = args
    with open(cfg, "w") as f:
        json.dump(c, f, indent=1)


def manage_glm(cfg: str) -> None:
    """GLM-5.3-Flash (the default): configuration managed at every start. The kept config's
    file name is the name the model management API shows and accepts (serve/model_api.py:
    maya-<name>.json -> "<name>"), so it matches MAYA_MODEL: a load or a switch can name the
    model "glm-5.3-flash"."""
    glm_root = "/models/peasantsmith/GLM-5.3-Flash-Maya-GGUF"
    quant = "Maya-M"    # the quant folder of the GGUF tree that runs (the one on this machine)
    quant_dir = os.path.join(glm_root, quant)
    if not os.path.isdir(quant_dir):
        if env["MAYA_MODEL"] == "glm-5.3-flash":
            listing = ""
            try:
                listing = ", ".join(sorted(os.listdir(glm_root)))
            except OSError:
                pass
            sys.exit(f"[entrypoint] MAYA_MODEL=glm-5.3-flash, but {quant_dir} does not exist;"
                     f" the folders of the GGUF tree: {listing or 'unreadable'}")
        if env["MAYA_MODEL"] not in ("hy4-flash", "qwen4-35b-a3b", "nemochonk-nano-95b", "nemochonk-maya-l"):
            sys.exit(f"[entrypoint] MAYA_MODEL={env['MAYA_MODEL']} is neither glm-5.3-flash, hy4-flash, "
                     f"qwen4-35b-a3b nor nemochonk-nano-95b, and {quant_dir} does not exist")
        say(f"[entrypoint] note: {quant_dir} does not exist - the GLM configuration is not managed;"
            "\n[entrypoint]       a /models/load naming glm-5.3-flash will fail until it is mounted")
        return

    # the config kept under the old name (by the quant) becomes the one under MAYA_MODEL's name
    old_cfg = os.path.join(STATE, f"maya-{quant}.json")
    if not os.path.isfile(cfg) and os.path.isfile(old_cfg):
        os.replace(old_cfg, cfg)
        say(f"[entrypoint] renamed the kept GLM configuration to {cfg} (the name /models/load shows)")

    # the vision files (the vision tower, its tokenizer) are shared by every quant, but the
    # setup looks for them in the model's own folder (<model folder>/vision): link the
    # shared folder in
    if env["MAYA_VISION"] == "yes":
        shared = os.path.join(glm_root, "vision")
        link = os.path.join(quant_dir, "vision")
        if os.path.isdir(shared) and not os.path.exists(link):
            try:
                os.symlink(os.path.relpath(shared, quant_dir), link)
            except OSError as e:
                sys.exit(f"[entrypoint] could not link the shared vision folder into {quant_dir}: {e}")

    if not os.path.isfile(cfg):
        say(f"[entrypoint] no configuration for {quant} in {STATE}: writing it (the engine, the\n"
            "[entrypoint] vision encoder and llama.cpp's source are in the image; the pack is built\n"
            "[entrypoint] beside the model files if missing)")
        # --models-dir "$GLM_ROOT": what the setup downloads (the DFlash2 drafter) lands in
        # the mounted GGUF tree, not the container. --no-speed-calibration: an unattended
        # start keeps the drafter it was told to use instead of measuring 5-20 min and
        # possibly switching back to the MTP block - measure by hand with:
        # ./maya.sh --speed-calibration
        setup_args = ["--gguf-dir", quant_dir,
                      "--models-dir", glm_root,
                      "--gpus", env["MAYA_GPUS"],
                      "--context", env["MAYA_CONTEXT"],
                      "--draft", env["MAYA_DRAFT"],
                      "--no-speed-calibration",
                      "--host", "0.0.0.0",
                      "--port", env["MAYA_PORT"]]
        if env["MAYA_VISION"] != "yes":
            setup_args.append("--no-vision")
        run_setup(setup_args)
        shutil.copy(os.path.join(ROOT, f"maya-{quant.lower()}.json"), cfg)
        say(f"[entrypoint] configuration kept in {cfg}")

    # /proc/meminfo inside a container reports the host's RAM, not the container's limit, so
    # the engine would size its tier from ~80 free GB and get OOM-killed: pin the tier to
    # MAYA_RAM_GB here (also after a later change of the setting, which the setup would not
    # see). The image encoder is pinned to the CPU: gpu:false starts strata-vision without
    # --gpu, so it holds its ~1.2 GB in RAM and never touches the model's GPUs or their
    # expert cache. MAYA_ABLATE pins the ablation vector in the env section the same way:
    # the engine reads STRATA_GLM_ABLATE (the file) and STRATA_GLM_ABLATE_LAYERS (the
    # layers the file holds, parsed from its name, as tools/glm_ablate_config.py does) at
    # every start - so it can be turned on or off without re-running a setup. A missing
    # file ends the start here: the engine would only log a warning and run the stock model
    # instead. The slots (MAYA_GLM_SLOT_KEEP/MAYA_GLM_SLOTS/MAYA_GLM_SLOT_GB/MAYA_GLM_SLOT_DIR)
    # are pinned the same way (docs/SETTINGS.md: MAYA_GLM_SLOT_KEEP and the slots row); an
    # empty MAYA_GLM_SLOT_DIR restores the engine's <pack>/slots. idle_unload_s is the
    # inactivity timeout after which the model unloads itself (MAYA_IDLE_UNLOAD_S).
    with open(cfg) as f:
        c = json.load(f)
    c["idle_unload_s"] = int(env["MAYA_IDLE_UNLOAD_S"] or 0)
    c.setdefault("env", {})
    c["env"]["STRATA_GLM_RAM_GB"] = env["MAYA_RAM_GB"]
    c["env"]["MAYA_GLM_SLOT_KEEP"] = env["MAYA_GLM_SLOT_KEEP"]
    c["env"]["MAYA_GLM_SLOTS"] = env["MAYA_GLM_SLOTS"]
    c["env"]["MAYA_GLM_SLOT_GB"] = env["MAYA_GLM_SLOT_GB"]
    if env["MAYA_GLM_SLOT_DIR"]:
        c["env"]["MAYA_GLM_SLOT_DIR"] = env["MAYA_GLM_SLOT_DIR"]
    else:
        c["env"].pop("MAYA_GLM_SLOT_DIR", None)
    for k in ("STRATA_GLM_ABLATE", "STRATA_GLM_ABLATE_LAYERS", "STRATA_GLM_ABLATE_SCALE"):
        c["env"].pop(k, None)
    a = env["MAYA_ABLATE"].strip()
    if a and a.lower() not in ("off", "no", "0", "false"):
        vec = a
        if a.lower() in ("on", "yes", "1", "true"):
            vec = os.path.join(glm_root, "vector", "glm53-refusal-per-block-3dir.layers45.f32")
        if not os.path.isfile(vec):
            sys.exit(f"entrypoint: MAYA_ABLATE={a}: {vec} is not there - the engine would run the stock model "
                     "silently; put the vector in the models mount or set MAYA_ABLATE=off")
        c["env"]["STRATA_GLM_ABLATE"] = vec
        m = re.search(r"\.layers(\d+)\.", os.path.basename(vec))
        if m:
            c["env"]["STRATA_GLM_ABLATE_LAYERS"] = m.group(1)
        say(f"[entrypoint] ablation on: {vec}" + (f", layers {c['env']['STRATA_GLM_ABLATE_LAYERS']}" if m else ""))
    # a config written without a vision entry (a setup whose encoder build failed, or one from before the
    # encoder was baked into the image) never gains one on its own: the setup runs only while the config file
    # is missing, and the refresh below only adjusts an entry that is there. With MAYA_VISION=yes the entry
    # the setup would have written is added here - the image's encoder and the shared vision files (linked
    # into the quant's folder above). "vision_off" is the Models page's Images=off: the user's choice, kept.
    if env["MAYA_VISION"] == "yes" and "vision" not in c and "vision_off" not in c:
        exe = os.path.join(ROOT, "build-vision", "bin", "maya-vision")
        mmproj = os.path.join(quant_dir, "vision", "mmproj-GLM-5.3-Flash-F16.gguf")
        vocab = os.path.join(quant_dir, "vision", "GLM-5.3-Flash-vocab.gguf")
        if os.path.isfile(exe) and os.path.isfile(mmproj) and os.path.isfile(vocab):
            c["vision"] = {"exe": exe, "mmproj": mmproj, "model": vocab, "gpu": True}
            say(f"[entrypoint] the kept configuration had no vision entry: added ({mmproj})")
        else:
            say("[entrypoint] note: MAYA_VISION=yes, but the image's encoder or the vision files are missing"
                "\n[entrypoint]       - the model reads text only")
    if env["MAYA_VISION"] == "yes" and c.get("vision"):
        c["vision"]["gpu"] = False
        c["vision"]["threads"] = int(env["MAYA_VISION_THREADS"])
    args = c.get("args") or []
    args = kv_flags(args, "GLM")
    # the prefill chunk: the engine's --prefill flag, pinned like the KV pair so it can be
    # changed any time (prefill(): the model's own knob, else MAYA_PREFILL, else "auto" -
    # the engine's own sizing, 8192 on this split)
    args = set_flag(args, "--prefill", prefill("GLM"))
    c["args"] = args
    with open(cfg, "w") as f:
        json.dump(c, f, indent=1)


def start_server(cfg: str, start_args: list[str]) -> int:
    """The server and its engine in a session of their own: a docker stop reaches the whole
    tree as one group signal, and this PID 1 stays up until the tree is gone - the engine
    finishes saving its state instead of being SIGKILLed mid-save. start_args: the default
    model's own extra start flags (GLM's --parallel; maya-hy4 serves one request at a time
    and takes none)."""
    say(f"[entrypoint] starting Maya on port {env['MAYA_PORT']} (with MAYA_START_UNLOADED=1 the model loads "
        "on the first request or POST /models/load)")
    child = subprocess.Popen(["./maya.sh", "--config", cfg, "--host", "0.0.0.0", "--port", env["MAYA_PORT"],
                              *start_args], start_new_session=True)
    pgid = child.pid      # start_new_session: the child leads its own process group

    def forward(signum, _frame):    # the whole tree gets the signal, as one Ctrl+C would
        try:
            os.killpg(pgid, signum)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    rc = child.wait()
    # `wait` returns as soon as a signal interrupts the child, and the child itself dies at
    # once - but the tree it started (the server, the engine: the child's whole session)
    # runs its own graceful shutdown, and PID 1 must stay up until that tree is gone. The
    # group is probed with killpg(signal 0) - the real syscall, unlike dash's builtin; the
    # re-parented children are reaped along the way (a zombie would keep the loop alive
    # forever).
    while True:
        try:
            os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            pass
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.2)
    return 128 - rc if rc < 0 else rc


def main() -> int:
    os.chdir(ROOT)
    seed_data()
    say(f"[entrypoint] Project Maya {read_image_ref()}, default model: {env['MAYA_MODEL']}")

    glm_cfg = os.path.join(STATE, "maya-glm-5.3-flash.json")
    hy4_cfg = os.path.join(STATE, "maya-hy4-flash.json")
    q4_cfg = os.path.join(STATE, "maya-qwen4-35b-a3b.json")
    nc_cfg = os.path.join(STATE, "maya-nemochonk-nano-95b.json")
    manage_hy4(hy4_cfg)
    manage_glm(glm_cfg)
    manage_qwen4(q4_cfg)
    manage_nemochonk(nc_cfg)

    # the config the server starts with: MAYA_MODEL is the default model. START_ARGS: the
    # default model's own extra start flags
    if env["MAYA_MODEL"] == "hy4-flash":
        cfg, start_args = hy4_cfg, []          # maya-hy4 serves one request at a time
    elif env["MAYA_MODEL"] == "qwen4-35b-a3b":
        cfg, start_args = q4_cfg, []           # maya-qwen4moe takes its concurrency in the config's args
    elif env["MAYA_MODEL"] in ("nemochonk-nano-95b", "nemochonk-maya-l"):
        cfg, start_args = nc_cfg, []           # maya-nemochonk serves one answer at a time
    else:
        cfg, start_args = glm_cfg, ["--parallel", env["MAYA_PARALLEL"]]
    return start_server(cfg, start_args)


def read_image_ref() -> str:
    """which Maya this image carries (written by docker/build.sh at image build time)"""
    try:
        with open(os.path.join(ROOT, ".maya-image-ref")) as f:
            return f.read().strip()
    except OSError:
        return "unknown version"


if __name__ == "__main__":
    sys.exit(main())
