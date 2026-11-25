"""Model metadata, default parameters, and filename validation shared by the CLI and GUI."""

import json
import os
import re
from pathlib import Path
from typing import Any, TypedDict

MODEL_ORDER = ("googlenet", "inceptionv3", "vgg16", "vgg19")

# Video container extensions accepted by video mode and zoom animations.
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")

INVALID_FILENAME_CHARS = frozenset('<>:"/\\|?*')
WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
# Max --name stem length; the full output path is bounded by the CLI's MAX_PATH check.
MAX_NAME_LEN = 150


def filename_stem_error(name, what="--name", max_len=MAX_NAME_LEN):
    """Return an error message for an invalid filename stem, or None if valid."""
    if name in ("", ".", ".."):
        return f"Error: {what} must not be empty, '.', or '..'"
    bad = sorted(INVALID_FILENAME_CHARS & frozenset(name))
    if bad:
        return f"Error: {what} contains invalid filename character(s): {' '.join(bad)}"
    if any(ord(c) < 32 for c in name):
        return f"Error: {what} must not contain control characters"
    if name.split(".")[0].strip().upper() in WINDOWS_RESERVED_NAMES:
        return f"Error: {what} '{name}' is a reserved device name on Windows"
    if name.rstrip(" .") != name:
        return f"Error: {what} must not end with a space or a dot"
    if max_len is not None and len(name) > max_len:
        return f"Error: {what} too long ({len(name)} chars, max {max_len})"
    return None


MODEL_LABELS = {
    "googlenet": "GoogLeNet (InceptionV1)",
    "inceptionv3": "InceptionV3",
    "vgg16": "VGG16",
    "vgg19": "VGG19",
}

# One-line summary printed by the CLI when the weights are loaded.
MODEL_DESCRIPTIONS = {
    "googlenet": "GoogLeNet / InceptionV1: the original 2015 DeepDream model",
    "inceptionv3": "InceptionV3: deeper Inception; input must be >=75px (299px recommended)",
    "vgg16": "VGG16: deep conv stacks, strong hallucinations",
    "vgg19": "VGG19: deeper VGG, detailed textures",
}

# Shorter copy shown on the GUI model card.
MODEL_GUI_DESCRIPTIONS = {
    "googlenet": "The original 2015 DeepDream model",
    "inceptionv3": "Deeper Inception; 299px input recommended",
    "vgg16": "Deep conv stacks, strong hallucinations",
    "vgg19": "Deeper VGG, detailed textures",
}

# Ordered (key, display label) pairs the user may target, per model.
MODEL_LAYERS = {
    # GoogLeNet: direct children of the torchvision GoogLeNet module.
    "googlenet": [
        ("inception3a", "inception3a - fine texture swirls"),
        ("inception3b", "inception3b - soft, wispy patterns"),
        ("inception4a", "inception4a - simple shapes & edges"),
        ("inception4b", "inception4b - shapes forming"),
        ("inception4c", "inception4c - classic dogs, eyes, faces (default)"),
        ("inception4d", "inception4d - stronger hallucinations"),
        ("inception4e", "inception4e - bolder objects"),
        ("inception5a", "inception5a - large, abstract structures"),
        ("inception5b", "inception5b - high-level abstraction"),
    ],
    # InceptionV3: direct children of the torchvision Inception3 module.
    "inceptionv3": [
        ("Mixed_5b", "Mixed_5b - early textures & edges"),
        ("Mixed_5c", "Mixed_5c - fine patterns"),
        ("Mixed_5d", "Mixed_5d - soft swirls"),
        ("Mixed_6a", "Mixed_6a - simple shapes forming"),
        ("Mixed_6b", "Mixed_6b - richer shapes"),
        ("Mixed_6c", "Mixed_6c - objects appearing"),
        ("Mixed_6d", "Mixed_6d - complex feature combinations (default)"),
        ("Mixed_6e", "Mixed_6e - strong hallucinations"),
        ("Mixed_7a", "Mixed_7a - bold, complex objects"),
        ("Mixed_7b", "Mixed_7b - vivid structures"),
        ("Mixed_7c", "Mixed_7c - high-level abstraction"),
    ],
    # VGG16: indices into model.features. 31 layers (0-30).
    #   Block 1 (64ch):  conv+relu 0-1, conv+relu 2-3,  pool 4
    #   Block 2 (128ch): conv+relu 5-6, conv+relu 7-8,  pool 9
    #   Block 3 (256ch): conv+relu 10-11, 12-13, 14-15,  pool 16
    #   Block 4 (512ch): conv+relu 17-18, 19-20, 21-22,  pool 23
    #   Block 5 (512ch): conv+relu 24-25, 26-27, 28-29,  pool 30
    "vgg16": [
        ("features.3", "features.3 - block 1, fine textures"),
        ("features.8", "features.8 - block 2, soft patterns"),
        ("features.15", "features.15 - block 3, shapes & edges"),
        ("features.22", "features.22 - block 4, objects forming (default)"),
        ("features.29", "features.29 - block 5, deep hallucinations"),
    ],
    # VGG19: 37 layers (0-36). Same blocks as VGG16, but blocks 3/4/5 each
    # have 4 conv layers instead of 3.
    #   Block 1 (64ch):  relu 1, 3          pool 4
    #   Block 2 (128ch): relu 6, 8          pool 9
    #   Block 3 (256ch): relu 11, 13, 15, 17  pool 18
    #   Block 4 (512ch): relu 20, 22, 24, 26  pool 27
    #   Block 5 (512ch): relu 29, 31, 33, 35  pool 36
    "vgg19": [
        ("features.3", "features.3 - block 1, fine textures"),
        ("features.8", "features.8 - block 2, soft patterns"),
        ("features.17", "features.17 - block 3, shapes & edges"),
        ("features.26", "features.26 - block 4, objects forming (default)"),
        ("features.35", "features.35 - block 5, deep hallucinations"),
    ],
}

MODEL_RECOMMENDED = {
    "googlenet": "inception4c",
    "inceptionv3": "Mixed_6d",
    "vgg16": "features.22",
    "vgg19": "features.26",
}

MODEL_MIN_SIZE = {
    "googlenet": 15,
    "inceptionv3": 75,
    "vgg16": 32,
    "vgg19": 32,
}

# Oldest torch the engine is tested against; must match the torch floor in
# requirements.txt so the runtime check and the installer agree.
MIN_TORCH_VERSION = (2, 4, 1)

MODEL_DEFAULTS = {
    "googlenet": {
        "iterations": 20,
        "octaves": 0,
        "octave_scale": 1.4,
        "lr": 0.03,
        "jitter": 32,
        "size": 512,
    },
    "inceptionv3": {
        "iterations": 30,
        "octaves": 0,
        "octave_scale": 1.35,
        "lr": 0.025,
        "jitter": 32,
        "size": 512,
    },
    "vgg16": {
        "iterations": 20,
        "octaves": 0,
        "octave_scale": 1.32,
        "lr": 0.018,
        "jitter": 32,
        "size": 512,
    },
    "vgg19": {
        "iterations": 25,
        "octaves": 0,
        "octave_scale": 1.32,
        "lr": 0.018,
        "jitter": 32,
        "size": 512,
    },
}

# Ordered model keys, and the model a fresh session starts with.
MODEL_KEYS = list(MODEL_ORDER)
DEFAULT_MODEL_KEY = "vgg16"

# Assembled per-model metadata for presentation layers (labels, layer lists,
# recommended defaults). Lives here so the torch-free GUI modules share one
# definition without importing app.gui.
MODEL_META: dict[str, dict[str, Any]] = {
    key: {
        "label": MODEL_LABELS[key],
        "description": MODEL_GUI_DESCRIPTIONS[key],
        "layers": list(MODEL_LAYERS[key]),
        "recommended": dict(MODEL_LAYERS[key])[MODEL_RECOMMENDED[key]],
        "defaults": dict(MODEL_DEFAULTS[key]),
    }
    for key in MODEL_ORDER
}

MODEL_BY_LABEL = {MODEL_META[k]["label"]: k for k in MODEL_KEYS}
DEFAULT_MODEL_LABEL = MODEL_META[DEFAULT_MODEL_KEY]["label"]


def layer_display_list(model_key):
    """Return the list of display labels for layers in the given model."""
    return [label for _, label in MODEL_META[model_key]["layers"]]


def layer_value_map(model_key):
    """Return a {display_label: layer_key} dict for the given model."""
    return {label: key for key, label in MODEL_META[model_key]["layers"]}


# H.264 CRF, encoder speed preset, and encode-geometry scale per quality name.
# scale multiplies encode width/height (2x = 4x pixels); saved frames stay native.
class VideoQualityPreset(TypedDict):
    crf: int
    preset: str
    scale: int


# "lossless" means visually lossless, not bit-exact: CRF 12 at 2x resolution
# (4x pixels) in YUV 4:2:0, so chroma density after subsampling matches
# native-resolution 4:4:4. All presets use yuv420p, so even CRF 0 (--crf 0) is
# not bit-exact. The 2x frame can exceed the H.264 Level 5.1 frame-size limit;
# see "Frame-size limit" in CLI/README.md.
VIDEO_QUALITY_PRESETS: dict[str, VideoQualityPreset] = {
    "small": {"crf": 28, "preset": "fast", "scale": 1},
    "balanced": {"crf": 17, "preset": "medium", "scale": 1},
    "lossless": {"crf": 12, "preset": "medium", "scale": 2},
}

VIDEO_FRAMES_META = "meta.json"


def write_video_frames_meta(
    frames_dir: str | Path,
    fps: float | int = 30,
    mode: str = "zoom",
    source: str | None = None,
    width: int = 0,
    height: int = 0,
    model: str | None = None,
    layers: str | list[str] | tuple[str, ...] | None = None,
    size: int | None = None,
    iterations: int | None = None,
    target_class: str | int | None = None,
    class_name: str | None = None,
    guide: str | None = None,
    custom_name: str | None = None,
    zoom_scale: float | None = None,
    zoom_rot: float | None = None,
    zoom_cx: float | None = None,
    zoom_cy: float | None = None,
    video_blend: float | None = None,
    lr: float | None = None,
    jitter: int | None = None,
    seed: int | None = None,
    total_frames: int | None = None,
    **extra: Any,
) -> bool:
    """Write a small meta.json next to a video frame sequence.
    Records the generation parameters so the .mp4 can be encoded later with
    systematic naming. Best-effort: never raises."""
    try:
        os.makedirs(frames_dir, exist_ok=True)
        meta: dict[str, Any] = {
            "mode": mode,
            "fps": float(fps) if fps else 30.0,
            "source": str(source) if source else None,
            "width": int(width) if width else 0,
            "height": int(height) if height else 0,
        }
        if model is not None:
            meta["model"] = str(model)
        if layers is not None:
            if isinstance(layers, (list, tuple)):
                meta["layers"] = [str(lay) for lay in layers]
            else:
                meta["layers"] = str(layers)
        for key, val, cast_fn in (
            ("size", size, int),
            ("iterations", iterations, int),
            ("zoom_scale", zoom_scale, float),
            ("zoom_rot", zoom_rot, float),
            ("zoom_cx", zoom_cx, float),
            ("zoom_cy", zoom_cy, float),
            ("video_blend", video_blend, float),
            ("lr", lr, float),
            ("jitter", jitter, int),
            ("seed", seed, int),
            ("total_frames", total_frames, int),
        ):
            if val is not None:
                try:
                    meta[key] = cast_fn(val)
                except (TypeError, ValueError):
                    pass
        # Keep null distinct from an older metadata file that never recorded
        # the seed; resume compatibility uses it to reject seeded/unseeded mixes.
        if "seed" not in meta:
            meta["seed"] = None
        if target_class is not None:
            meta["target_class"] = target_class
        if class_name is not None:
            meta["class_name"] = str(class_name)
        if guide is not None:
            meta["guide"] = str(guide)
        if custom_name is not None:
            meta["custom_name"] = str(custom_name)
        for k, v in extra.items():
            if v is not None and k not in meta:
                meta[k] = v

        tmp = os.path.join(frames_dir, VIDEO_FRAMES_META + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        os.replace(tmp, os.path.join(frames_dir, VIDEO_FRAMES_META))
        return True
    except (OSError, TypeError, ValueError):
        return False


def read_video_frames_meta(frames_dir: str | Path | None) -> dict[str, Any]:
    """Read a video frame sequence's meta.json; returns {} when absent."""
    if not frames_dir:
        return {}
    try:
        with open(os.path.join(frames_dir, VIDEO_FRAMES_META), encoding="utf-8") as fh:
            meta = json.load(fh)
        return meta if isinstance(meta, dict) else {}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


_RESUME_PATH_KEYS = ("source", "guide")
_RESUME_FLOAT_KEYS = (
    "zoom_scale",
    "zoom_rot",
    "zoom_cx",
    "zoom_cy",
    "video_blend",
    "lr",
    "octave_scale",
)
_RESUME_OPTIONAL_KEYS = ("target_class", "guide", "seed")
_RESUME_OPTIONAL_DEFAULTS: dict[str, Any] = {
    "octaves": 1,
    "tile_size": 0,
    "tile_overlap": 64,
}


def _norm_resume_value(key: str, val: Any) -> Any:
    if val is None:
        return None
    if key in _RESUME_PATH_KEYS:
        return os.path.normcase(os.path.abspath(str(val)))
    if key == "layers":
        if isinstance(val, (list, tuple)):
            return [str(v) for v in val]
        return [str(val)]
    if key in _RESUME_FLOAT_KEYS:
        try:
            return float(val)
        except (TypeError, ValueError):
            return val
    if key in (
        "width",
        "height",
        "iterations",
        "jitter",
        "seed",
        "octaves",
        "tile_size",
        "tile_overlap",
    ):
        try:
            return int(val)
        except (TypeError, ValueError):
            return val
    return str(val)


def resume_mismatches(saved: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Compare a saved sequence's meta.json against the settings of a resumed run.
    Keys missing from either side are not compared. Returns human-readable
    differences; an empty list means the run can safely resume."""
    problems: list[str] = []
    saved_tile_size = _norm_resume_value("tile_size", saved.get("tile_size", 0))
    expected_tile_size = _norm_resume_value("tile_size", expected.get("tile_size", 0))
    tiling_disabled_both = saved_tile_size == 0 and expected_tile_size == 0
    for key, want in expected.items():
        if key == "tile_overlap" and tiling_disabled_both:
            continue
        if key in saved:
            have = saved[key]
        elif key in _RESUME_OPTIONAL_KEYS and "model" in saved:
            have = None
        elif key in _RESUME_OPTIONAL_DEFAULTS and "model" in saved:
            have = _RESUME_OPTIONAL_DEFAULTS[key]
        else:
            continue
        a = _norm_resume_value(key, have)
        b = _norm_resume_value(key, want)
        if a is None and b is None:
            continue
        if key in _RESUME_FLOAT_KEYS and isinstance(a, float) and isinstance(b, float):
            if abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b)):
                continue
        elif a == b:
            continue
        problems.append(f"{key}: saved {have!r}, now {want!r}")
    return problems


def sanitize_stem_part(text: str | None, fallback: str = "dream") -> str:
    """Clean a string for safe inclusion in a filename stem."""
    if not text:
        return fallback
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(text)).strip(" ._")
    if not cleaned:
        return fallback
    if cleaned.split(".")[0].strip().upper() in WINDOWS_RESERVED_NAMES:
        return f"{fallback}_{cleaned}"
    return cleaned


def _safe_int(val: Any, default: int = 0) -> int:
    """int(val) with a fallback for None or garbage input."""
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def build_systematic_video_name(
    source: str | None = None,
    custom_name: str | None = None,
    size: int | None = None,
    width: int | None = None,
    height: int | None = None,
    model: str | None = None,
    layers: str | list[str] | tuple[str, ...] | None = None,
    iterations: int | None = None,
    target_class: str | int | None = None,
    class_name: str | None = None,
    guide: str | None = None,
    mode: str | None = "zoom",
    crf: int | None = None,
    max_len: int = MAX_NAME_LEN,
) -> str:
    """Build a descriptive filename for an exported video.
    Combines input/custom name, resolution, model, layers/guidance, iterations,
    mode, and CRF, sanitized and bounded to *max_len*."""
    if custom_name and str(custom_name).strip():
        base_raw = str(custom_name).strip()
    elif source and str(source).strip():
        base_raw = Path(str(source).strip()).stem
    else:
        base_raw = "video_frames"
    base_clean = sanitize_stem_part(base_raw, fallback="video")

    size_part = ""
    size_int = _safe_int(size)

    if size_int > 0:
        size_part = f"{size_int}px"
    else:
        w_int = _safe_int(width)
        h_int = _safe_int(height)
        if w_int > 0 and h_int > 0:
            size_part = f"{w_int}x{h_int}"

    model_part = ""
    if model:
        m_slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(model).strip().lower()).strip("_")
        if m_slug:
            model_part = m_slug

    target_parts = []
    if layers:
        if isinstance(layers, (list, tuple)):
            layer_strs = [str(lay).strip() for lay in layers if str(lay).strip()]
        else:
            layer_strs = [
                item.strip() for item in re.split(r"[,+\s]+", str(layers)) if item.strip()
            ]
        cleaned_layers = [
            re.sub(r"[^a-zA-Z0-9_-]+", "-", lay.replace(".", "-")).strip("-") for lay in layer_strs
        ]
        cleaned_layers = [lay for lay in cleaned_layers if lay]
        if cleaned_layers:
            target_parts.append("_".join(cleaned_layers))

    if target_class is not None and str(target_class).strip():
        resolved_cname = class_name
        if not resolved_cname:
            try:
                from .imagenet_categories import lookup_category

                res = lookup_category(target_class)
                if res:
                    resolved_cname = res[1]
            except (ImportError, KeyError, ValueError):
                pass
        if resolved_cname:
            cslug = re.sub(r"[^a-zA-Z0-9]+", "-", str(resolved_cname)).strip("-")
        else:
            cslug = re.sub(r"[^a-zA-Z0-9]+", "-", str(target_class)).strip("-")
        if cslug:
            target_parts.append(f"class-{cslug}")

    if guide and str(guide).strip():
        gstem = Path(str(guide).strip()).stem
        gslug = re.sub(r"[^a-zA-Z0-9_]+", "-", gstem).strip("-")
        if gslug:
            target_parts.append(f"guide-{gslug}")

    targets_str = "_".join(target_parts)

    iter_part = ""
    iter_int = _safe_int(iterations)
    if iter_int > 0:
        iter_part = f"i{iter_int}"

    m_str = str(mode).lower() if mode else "zoom"
    mode_part = "zoom" if "zoom" in m_str else "video"

    crf_part = ""
    if crf is not None:
        try:
            crf_part = f"crf{int(crf)}"
        except (TypeError, ValueError):
            pass

    suffix_items = [
        p for p in (size_part, model_part, targets_str, iter_part, mode_part, crf_part) if p
    ]
    suffix = "_" + "_".join(suffix_items) if suffix_items else ""

    if max_len and len(base_clean) + len(suffix) > max_len:
        available = max(8, max_len - len(suffix))
        base_clean = base_clean[:available].rstrip(" ._")
        if not base_clean:
            base_clean = "video"

    stem = f"{base_clean}{suffix}"
    if max_len and len(stem) > max_len:
        stem = stem[:max_len].rstrip(" ._")

    return f"{stem}.mp4"


def resolve_name_conflict(directory: str | Path | None, filename: str) -> str:
    """Return an unused filename in *directory*, appending _1, _2, etc. if needed.
    Case-insensitive; returns *filename* unchanged when *directory* is not an
    existing directory."""
    if not directory or not filename:
        return filename
    dir_path = Path(directory)
    if not dir_path.is_dir():
        return filename

    try:
        existing_lower = {f.name.lower() for f in dir_path.iterdir() if f.is_file()}
    except OSError:
        existing_lower = set()

    if filename.lower() not in existing_lower:
        return filename

    p = Path(filename)
    stem = p.stem
    ext = p.suffix

    match = re.match(r"^(.*)_(\d+)$", stem)
    if match:
        base_stem = match.group(1)
        start_counter = int(match.group(2)) + 1
    else:
        base_stem = stem
        start_counter = 1

    counter = start_counter
    while True:
        candidate = f"{base_stem}_{counter}{ext}"
        if candidate.lower() not in existing_lower:
            return candidate
        counter += 1


# Shared temp-file and frame-sequence naming conventions across CLI and GUI.
COMPLETE_SUFFIX = ".complete"
PID_TEMP_RE = re.compile(r"\.p(\d+)\.(?:tmp|(?:remux\.)?temp\.mp4)$", re.IGNORECASE)
FRAMES_DIR_RE = re.compile(r"^frames_job\d+_p(\d+)$", re.IGNORECASE)
SEQUENCE_TEMP_RE = re.compile(r"^\.frame_\d+\.tmp\.png$", re.IGNORECASE)
VIDEO_FRAME_PATTERN = re.compile(r"^frame_(\d+)\.png$", re.IGNORECASE)
ITERATION_FRAME_RE = re.compile(r"^o(\d+)_i(\d+)\.png$", re.IGNORECASE)
ITERATION_TEMP_RE = re.compile(r"^o\d+_i\d+\.png\.p\d+\.tmp(?:\.complete)?$", re.IGNORECASE)


def list_video_frames(frames_dir: str | os.PathLike | None) -> list[str]:
    """Return sorted PNG frame paths in *frames_dir*.

    Prefers ``frame_NNNNNN.png``, then ``o*_i*.png`` iteration frames, then
    natural-sorted generic PNGs while skipping preview/atomic temp files.
    """
    if not frames_dir:
        return []
    base = os.fspath(frames_dir)
    try:
        names = os.listdir(base)
    except OSError:
        return []

    numbered: list[tuple[int, str]] = []
    for name in names:
        m = VIDEO_FRAME_PATTERN.match(name)
        if m:
            try:
                numbered.append((int(m.group(1)), name))
            except ValueError:
                continue
    if numbered:
        numbered.sort()
        return [os.path.join(base, name) for _, name in numbered]

    octave_frames: list[tuple[int, int, str]] = []
    for name in names:
        m = ITERATION_FRAME_RE.match(name)
        if m:
            try:
                octave_frames.append((int(m.group(1)), int(m.group(2)), name))
            except ValueError:
                continue
    if octave_frames:
        octave_frames.sort()
        return [os.path.join(base, name) for _, _, name in octave_frames]

    generic = [
        n
        for n in names
        if n.lower().endswith(".png")
        and not n.lower().startswith(("_gui_preview", "."))
        and not n.lower().endswith((".tmp", ".tmp.png"))
    ]
    generic.sort(
        key=lambda text: [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", text)]
    )
    return [os.path.join(base, n) for n in generic]


def suggest_video_name_from_meta(
    meta: dict[str, Any],
    *,
    out_dir: str | Path | None,
    crf: int | None,
    job: Any = None,
    source_fallback: str | None = None,
    mode_fallback: str | None = None,
) -> str:
    """Combine optional job parameters and persisted metadata into a unique .mp4 name."""
    candidate = build_systematic_video_name(
        source=getattr(job, "image_path", None) or meta.get("source") or source_fallback,
        custom_name=getattr(job, "custom_name", None) or meta.get("custom_name"),
        size=(
            getattr(job, "size", None)
            if getattr(job, "size", None) is not None
            else meta.get("size")
        ),
        width=meta.get("width"),
        height=meta.get("height"),
        model=getattr(job, "model_key", None) or meta.get("model"),
        layers=getattr(job, "layer_spec", None) or meta.get("layers"),
        iterations=(
            getattr(job, "iterations", None)
            if getattr(job, "iterations", None) is not None
            else meta.get("iterations")
        ),
        target_class=getattr(job, "target_class", None) or meta.get("target_class"),
        class_name=meta.get("class_name"),
        guide=getattr(job, "guide_path", None) or meta.get("guide"),
        mode=getattr(job, "mode", None) or meta.get("mode") or mode_fallback or "zoom",
        crf=crf,
    )
    return resolve_name_conflict(out_dir, candidate)
