"""serve/load_options.py - how a request steers the way the model is loaded: the "load-options" field's validation,
the sticky desired state kept per model, the engine environment it exports, and the semantic compare that decides a
reload - all the pure parts, no server, no engine.

The field is a JSON object in the request body whose keys are a strict whitelist (KEYS): vision and HY4_PP take JSON
booleans, lora (Qwen4's output-head adapter) takes a boolean or an adapter path string ("" unloads), vision-device
(Qwen4's tower placement, or GLM-5.3-Flash's external encoder) takes "cpu" or "gpu", and ctx-size and
vision-max-tokens (GLM-5.3-Flash's image-token cap) take a positive integer token count; anything else is
the request's own error, before any reload work runs.  Semantics, in short:

  parse(req)          the body's "load-options" as {vision: bool, HY4_PP: bool, lora: bool | str,
                      vision-device: str, ctx-size: int, vision-max-tokens: int} - only the keys the body
                      carries - or None when it carries none.  A bad field raises ValueError (400).
  merge(stored, incoming)   the sticky desired set: the stored keys with the incoming ones over-written, as a new
                      dict (a request without the field leaves the desired state as it is; rolling back is an
                      explicit request with the opposite value).
  export_env(opts)    the engine environment the options call for: HY4_PP and HY4_VISION as "1"/"0", each only when
                      its key is present (the engine keeps PP off with the variable unset, and reads HY4_VISION as
                      --vision's default - an engine that has no such option ignores it).  vision is additionally
                      handled config-side (models.apply), so a family whose vision is the server's own encoder -
                      which no engine variable could reach - flips too.  lora exports no variable: the server
                      hot-swaps it in place, or sets cfg["lora"] when a reload is needed anyway.
  needs_reload(desired, loaded)   a semantic compare over the launch-time options (vision, HY4_PP): a lora-only
                      change never forces a reload.  A key absent from the desired set is not enforced.  Equivalences:
                      unset HY4_PP means PP off, unset or false vision means no vision.
  conflict(hy4, desired)     hy4 cannot have both: the engine turns PP off when a vision tower is loaded, so
                      asking for both is the request's error, not a silent half-applied reload.

Nothing here imports the server: the module is importable (and testable) on its own.  serve/server.py does the I/O
and owns the per-model map and the reload; this is its vocabulary.
"""
from __future__ import annotations

KEYS = ("vision", "HY4_PP", "lora", "vision-device", "ctx-size", "vision-max-tokens")    # the strict whitelist
HY4_FAMILY = "hy4"
VISION_DEVICES = ("cpu", "gpu")


def parse(req: dict | None) -> dict | None:
    """The body's "load-options": the whitelisted keys it carries - or None when the body has no such field (an
    explicit {} is a present field that asks for nothing, not None).  vision and HY4_PP are strictly JSON booleans;
    lora is a JSON boolean or a string path ("" unloads); vision-device is "cpu" or "gpu"; ctx-size and
    vision-max-tokens are positive JSON integers (tokens per sequence / per picture).  Anything else raises
    ValueError naming it (400)."""
    if not isinstance(req, dict) or "load-options" not in req:
        return None
    opts = req["load-options"]
    if not isinstance(opts, dict):
        raise ValueError(f"load-options: an object of {', '.join(KEYS)}, not {type(opts).__name__}")
    out = {}
    for key, value in opts.items():
        if key not in KEYS:
            raise ValueError(f"load-options: {key} is not an option ({', '.join(KEYS)})")
        if key == "lora":
            if not isinstance(value, (bool, str)) or "\x00" in (value if isinstance(value, str) else ""):
                raise ValueError(f"load-options: lora: true, false or an adapter path, not {value!r}")
        elif key == "vision-device":
            if not isinstance(value, str) or value not in VISION_DEVICES:
                raise ValueError(f"load-options: vision-device: 'cpu' or 'gpu', not {value!r}")
        elif key in ("ctx-size", "vision-max-tokens"):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"load-options: {key}: a positive integer (tokens), not {value!r}")
        elif not isinstance(value, bool):    # (strictly a JSON boolean: 1 or "true" is not one)
            raise ValueError(f"load-options: {key}: true or false, not {value!r}")
        out[key] = value
    return out


def merge(stored: dict | None, incoming: dict | None) -> dict:
    """The sticky desired set: `stored` with `incoming`'s keys over-written, as a new dict (the inputs are never
    changed in place).  None counts as {} on either side."""
    out = dict(stored or {})
    out.update(incoming or {})
    return out


def export_env(opts: dict | None) -> dict:
    """The engine environment the options call for: HY4_PP and HY4_VISION as "1"/"0", each only when its key is
    present - unset stays unset (the engine keeps PP off with no variable, and "0" would only add its own INFO
    line).  maya-hy4 reads HY4_VISION as --vision's default (the flag wins); an engine with no such option never
    reads it, so the export is safe for every family."""
    out = {}
    if not opts:
        return out
    if "HY4_PP" in opts:
        out["HY4_PP"] = "1" if opts["HY4_PP"] else "0"
    if "vision" in opts:
        out["HY4_VISION"] = "1" if opts["vision"] else "0"
    if "vision-device" in opts:
        out["MAYA_Q4_VISION_GPU"] = "on" if opts["vision-device"] == "gpu" else "off"
    if "vision-max-tokens" in opts:
        out["MAYA_GLM_VISION_MAX_TOKENS"] = str(opts["vision-max-tokens"])
    return out


def needs_reload(desired: dict | None, loaded: dict | None) -> bool:
    """Does any launch-time key the request asked for diverge from the loaded state?  `lora` never forces a reload:
    the server swaps it in the running engine.  A key absent from the desired set is not enforced: if the client
    never sent HY4_PP, the engine runs with whatever it has.  Unset HY4_PP means PP off, unset/false vision means no
    vision, unset vision-device means cpu.  Asking for vision-device "gpu" on an engine that was not spawned in
    strict GPU-vision mode (guaranteed VRAM, no CPU fallback) forces a reload even if the tower was already on."""
    if not desired:
        return False
    loaded = loaded or {}
    for key, want in desired.items():
        if key == "lora":
            continue
        if key == "vision":
            if bool(want) != bool(loaded.get("vision")):     # (None and False are both: no vision)
                return True
        elif key == "HY4_PP":
            if bool(want) != _pp_on(loaded.get("HY4_PP")):
                return True
        elif key == "vision-device":
            if want != (loaded.get("vision-device") or "cpu"):
                return True
            if want == "gpu" and desired.get("vision") is not False and loaded.get("vision-device-strict") is not True:
                return True
        elif key in ("ctx-size", "vision-max-tokens"):
            if loaded.get(key) is None or int(want) != int(loaded[key]):
                return True
    return False


def _pp_on(v) -> bool:
    """Whether a loaded state's HY4_PP means on: the env value export_env wrote ("1"; "0" and unset mean off), or a
    plain bool - the compare is semantic, not textual."""
    if isinstance(v, bool):
        return v
    return v is not None and str(v).strip() == "1"


def vision_capability(has_config_vision, has_engine_tower) -> bool:
    """Whether the model can do vision at all: a server-side encoder (the setup's mmproj) or the engine's own tower.
    The caller supplies both flags (serve/models.py knows where each family keeps them); with neither, a request
    asking for vision is the request's error, not a silent text-only load."""
    return bool(has_config_vision or has_engine_tower)


def conflict(hy4: bool, desired: dict | None) -> str | None:
    """The 400 for an impossible pair: on an hy4 model, vision and HY4_PP both true - the engine would disable PP
    anyway when a vision tower is loaded (src/hy4 pp_init's "a vision tower is loaded" gate), so the request should
    say which one it wants.  None: no conflict."""
    if hy4 and desired and desired.get("vision") is True and desired.get("HY4_PP") is True:
        return ("vision and HY4_PP: an hy4 model cannot have both - the engine turns PP off when a vision tower "
                "is loaded; ask for one of them")
    return None
