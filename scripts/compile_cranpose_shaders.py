#!/usr/bin/env python3
"""Batch-compiles Cranpose framework and desktop-demo WGSL shader modules into
NVIDIA CRNV binaries (40-byte header + 128-byte SPH v4 + SASS) via `wgsl2spv`
(naga 31.0.1) + Mesa NAK, with optional packing into a CRNP v1/v2 archive."""

import argparse
import concurrent.futures
import ctypes
import itertools
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

FRAMEWORK_MODULES: list[tuple[str, str, list[str]]] = [
    ("SHAPE", "shape.wgsl", []),
    ("IMAGE", "image.wgsl", ["sdf_rounded_rect_fn.wgsl"]),
    ("GLYPH_ATLAS", "glyph_atlas.wgsl", []),
    ("RRECT_SHADOW", "rrect_shadow.wgsl", []),
    ("BLUR", "blur_fs.wgsl", ["fullscreen_quad_vs.wgsl"]),
    ("OFFSET", "offset_fs.wgsl", ["fullscreen_quad_vs.wgsl"]),
    ("BLIT", "blit_fs_main.wgsl", ["fullscreen_quad_vs.wgsl", "sdf_rounded_rect_fn.wgsl", "blit_fs.wgsl", "composite_sample_fn.wgsl"]),
    ("PROJECTIVE_BLIT", "projective_blit_main.wgsl", ["projective_blit_fs.wgsl", "composite_sample_fn.wgsl"]),
    ("OUTPUT_CONVERSION", "output_conversion.wgsl", []),
    ("MESH_SURFACE", "mesh_surface.wgsl", ["mesh_common.wgsl"]),
    ("LIQUID_GLASS", "liquid_glass.wgsl", ["runtime_shader_prelude.wgsl", "glass_geometry.wgsl"]),
    ("GRADIENT_BLUR", "gradient_blur.wgsl", ["runtime_shader_prelude.wgsl"]),
    ("GRADIENT_CUT_MASK", "gradient_cut_mask.wgsl", ["runtime_shader_prelude.wgsl"]),
    ("ROUNDED_ALPHA_MASK", "rounded_alpha_mask.wgsl", ["runtime_shader_prelude.wgsl", "sdf_rounded_rect_fn.wgsl"]),
    ("GRADIENT_FADE_DST_OUT", "gradient_fade_dst_out.wgsl", ["runtime_shader_prelude.wgsl"]),
    ("LIQUID_VIBRANCY", "liquid_vibrancy.wgsl", ["runtime_shader_prelude.wgsl", "glass_geometry.wgsl"]),
    ("LIQUID_TAB_LIGHTING", "liquid_tab_lighting.wgsl", ["runtime_shader_prelude.wgsl", "glass_geometry.wgsl"]),
    ("LIQUID_CONTROL_CONTENT", "liquid_control_content.wgsl", ["runtime_shader_prelude.wgsl", "glass_geometry.wgsl"]),
    ("LIQUID_FLOATING_LIGHTING", "liquid_floating_lighting.wgsl", ["runtime_shader_prelude.wgsl", "glass_geometry.wgsl"]),
    ("GPU_TEXT_BRUSH_EFFECT", "gpu_text_brush_effect.wgsl", ["runtime_shader_prelude.wgsl"]),
]

# Each entry is (label, repo-relative ordered WGSL file parts or "inline:<text>").
FW = "crates/cranpose-ui-graphics/shaders"
DEMO = "apps/desktop-demo/src/app"
EXP = f"{DEMO}/explainer"
RT_PRE = [f"{FW}/runtime_shader_prelude.wgsl"]
MESH_PRE = [f"{FW}/mesh_common.wgsl", f"{FW}/mesh_shaded.wgsl"]

DEMO_MODULES: list[tuple[str, list[str]]] = [
    ("DEMO_RAIN_WINDOW", RT_PRE + [f"{DEMO}/music/rain_window.wgsl"]),
    ("DEMO_RAIN_DROP", RT_PRE + [f"{DEMO}/music/rain_drop.wgsl"]),
    ("DEMO_CONTROLS_UI", RT_PRE + [f"{DEMO}/controls_shading.wgsl", f"{DEMO}/controls_stage.wgsl", f"{DEMO}/controls_ui.wgsl"]),
    ("DEMO_CHOCOLATE", RT_PRE + [f"{EXP}/chocolate.wgsl"]),
    ("DEMO_OIL_BAKE", RT_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/oil_bake.wgsl"]),
    ("DEMO_OIL_LIGHT", RT_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/oil_light.wgsl"]),
    ("DEMO_PLATE", RT_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/plate.wgsl"]),
    ("DEMO_HALFTONE", RT_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/halftone.wgsl"]),
    ("DEMO_CONTROLS_PART", MESH_PRE + [f"{DEMO}/controls_shading.wgsl", f"{DEMO}/controls_part.wgsl"]),
    ("DEMO_BACKROOMS_FINISH", MESH_PRE + ["inline:const UNIT: f32 = 300.0;\nconst HEIGHT: f32 = 280.0;\n", f"{DEMO}/backrooms/finish.wgsl"]),
    ("DEMO_SKIRTING", MESH_PRE + [f"{EXP}/skirting.wgsl"]),
    ("DEMO_STAMP_PAPER", MESH_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/stamp_paper.wgsl"]),
    ("DEMO_SWEEP", MESH_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/sheet_paper.wgsl", f"{EXP}/sweep.wgsl"]),
    ("DEMO_BOARD_FACE", MESH_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/sheet_paper.wgsl", f"{EXP}/board_face.wgsl"]),
    ("DEMO_FLOOR", MESH_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/floor.wgsl"]),
    ("DEMO_PLASTER", MESH_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/plaster.wgsl"]),
    ("DEMO_PAPER", MESH_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/paper.wgsl"]),
    ("DEMO_PRINT", MESH_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/sheet_paper.wgsl", f"{EXP}/print.wgsl"]),
    ("DEMO_BRASS", MESH_PRE + [f"{EXP}/studio.wgsl", f"{EXP}/brass.wgsl"]),
    ("DEMO_SILK", MESH_PRE + [f"{EXP}/studio.wgsl", f"{EXP}/noise.wgsl", f"{EXP}/silk.wgsl"]),
    ("DEMO_CORD", MESH_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/sheet_paper.wgsl", f"{EXP}/cord.wgsl"]),
    ("DEMO_COTTON", MESH_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/cotton.wgsl"]),
    ("DEMO_MARIGOLD", MESH_PRE + [f"{EXP}/noise.wgsl", f"{EXP}/marigold.wgsl"]),
    ("DEMO_POOL", MESH_PRE + [f"{EXP}/noise.wgsl", "swell_wgsl:", f"{EXP}/pool.wgsl"]),
    ("DEMO_FIRE_HALO", RT_PRE + [
        f"rs_const:{DEMO}/shader_rect.rs:WGSL_HELPERS",
        f"rs_env:{DEMO}/shader_rect.rs:FIRE_FIELD_WGSL",
        f"rs_fmt:{DEMO}/shader_rect.rs:fire_halo_wgsl",
    ]),
    ("DEMO_HALO_BORDER", RT_PRE + [
        f"rs_const:{DEMO}/shader_rect.rs:WGSL_HELPERS",
        f"rs_fmt:{DEMO}/shader_rect.rs:halo_border_wgsl",
    ]),
    ("DEMO_PET", RT_PRE + [
        f"rs_const:{DEMO}/shader_rect.rs:WGSL_HELPERS",
        f"rs_const:{DEMO}/shader_rect.rs:FIRE_FIELD_WGSL",
        f"rs_const:{DEMO}/pet.rs:PET_FRAGMENT_WGSL",
    ]),
    ("DEMO_ROOM_FLAMES", RT_PRE + [
        f"rs_const:{DEMO}/shader_rect.rs:WGSL_HELPERS",
        f"rs_fmt:{DEMO}/room/balls.rs:flames_wgsl",
    ]),
    ("DEMO_VIDEO_PRISM", RT_PRE + ["inline:\n", f"rs_const:{DEMO}/video_playground/shaders.rs:PRISM_FS"]),
    ("DEMO_VIDEO_WAVE", RT_PRE + ["inline:\n", f"rs_const:{DEMO}/video_playground/shaders.rs:WAVE_FS"]),
    ("DEMO_VIDEO_CINEMA", RT_PRE + ["inline:\n", f"rs_const:{DEMO}/video_playground/shaders.rs:CINEMA_FS"]),
]

EXTRA_FRAMEWORK_MODULES: list[tuple[str, list[str]]] = [
    ("SHAPE_STORAGE", ["shape_storage:"]),
    ("SHAPE_FILLING", ["shape_storage:", f"{FW}/arc_trig_fill.wgsl"]),
    ("MESH_FALLBACK", ["rs_const:crates/cranpose-render/wgpu/src/mesh_fallback.rs:MESH_WGSL"]),
]


def strip_wgsl(text: str) -> str:
    # Mirrors `cranpose-ui-graphics/build.rs::strip` and `cranpose-macros/src/include_wgsl.rs::strip_into`.
    if text.endswith("\n"):
        text = text[:-1]
    out = []
    for line in text.split("\n"):
        if line.endswith("\r"):
            line = line[:-1]
        code = line.split("//", 1)[0].strip()
        out.append(code + "\n")
    return "".join(out)


def build_storage_shape_wgsl(root: pathlib.Path) -> str | None:
    p = root / FW / "shape.wgsl"
    if not p.exists():
        return None
    source = strip_wgsl(p.read_text(encoding="utf-8"))
    sig = "fn placement_at(index: u32) -> Placement {"
    if sig not in source:
        return None
    before, rest = source.split(sig, 1)
    _, after = rest.split("\n}\n", 1)
    source = before + after
    for old, new in (
        ("var<uniform> brush_words: array<vec4<u32>, 768>;", "var<storage, read> brush_words: array<vec4<u32>>;"),
        ("var<uniform> gradient_stop_words: array<vec4<f32>, 512>;", "var<storage, read> gradient_stop_words: array<vec4<f32>>;"),
        ("var<uniform> placement_words: array<vec4<f32>, 640>;", "var<storage, read> placements: array<Placement>;"),
        ("return placement_at(record.placement);", "return placements[record.placement];"),
    ):
        source = source.replace(old, new)
    return source


def _extract_rust_raw_str(text: str, start: int) -> str | None:
    m = re.search(r'r(#*)"', text[start:])
    if not m:
        return None
    hashes = m.group(1)
    body_start = start + m.end()
    body_end = text.find('"' + hashes, body_start)
    return None if body_end < 0 else text[body_start:body_end]


def extract_rs_const(path: pathlib.Path, ident: str) -> str | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    m = re.search(rf'\bconst\s+{re.escape(ident)}\s*:\s*&str\s*=', text)
    return _extract_rust_raw_str(text, m.end()) if m else None


def extract_rs_fmt(path: pathlib.Path, fn_name: str, env: dict[str, str]) -> str | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    m = re.search(rf'\bfn\s+{re.escape(fn_name)}\s*\(', text)
    if not m:
        return None
    fpos = text.find("format!(", m.end())
    if fpos < 0:
        return None
    raw = _extract_rust_raw_str(text, fpos + len("format!("))
    if raw is None:
        return None
    # Strip the leading `{IDENT}` prefix placeholders already emitted by prior entries.
    raw = re.sub(r'^(\{[A-Z0-9_]+\})+', "", raw)
    for k, v in env.items():
        raw = raw.replace("{" + k + "}", v)
    return raw.replace("{{", "{").replace("}}", "}")


def build_swell_wgsl() -> str:
    # Mirrors `apps/desktop-demo/src/app/explainer/swell.rs::Swell::new().wgsl()` in IEEE f32.
    def _f32(v: float) -> float:
        return struct.unpack("<f", struct.pack("<f", v))[0]

    try:
        libm = ctypes.CDLL("libm.so.6" if sys.platform.startswith("linux") else "libSystem.B.dylib")
        sinf, cosf, powf, sqrtf = libm.sinf, libm.cosf, libm.powf, libm.sqrtf
        for fn in (sinf, cosf, sqrtf):
            fn.argtypes = [ctypes.c_float]
            fn.restype = ctypes.c_float
        powf.argtypes = [ctypes.c_float, ctypes.c_float]
        powf.restype = ctypes.c_float
    except OSError:
        sinf = lambda x: _f32(math.sin(x))
        cosf = lambda x: _f32(math.cos(x))
        powf = lambda a, b: _f32(math.pow(a, b))
        sqrtf = lambda x: _f32(math.sqrt(x))

    def seeded(i: int) -> float:
        x = math.sin(float(i) * 127.1 + 311.7) * 43758.5453
        return _f32(x - math.floor(x))

    tau = _f32(math.tau)
    long_headings = [_f32(2.2), _f32(0.5), _f32(4.0)]
    travel, crest = [], []
    for i in range(20):
        share = _f32(float(i) / 16.0)
        if i >= 17:
            length = _f32(430.0 + _f32(130.0 * float(i - 17)))
            heading = long_headings[i - 17]
            depth_rate, slope, gusty = _f32(300.0), _f32(0.052), 0.0
        else:
            length = _f32(_f32(40.0 * powf(_f32(6.2), share)) * _f32(0.92 + _f32(0.16 * seeded(i))))
            heading = _f32(_f32(float(i) * _f32(2.39996)) + _f32(0.5 * seeded(i + 40)))
            depth_rate, slope, gusty = _f32(520.0), _f32(_f32(0.0052) + _f32(_f32(0.0125) * share)), 1.0
        number = _f32(tau / length)
        dx, dy = _f32(cosf(heading)), _f32(sinf(heading))
        speed = _f32(sqrtf(_f32(depth_rate * number)) * _f32(0.9 + _f32(0.2 * seeded(i + 9))))
        phase = _f32(seeded(i + 80) * tau)
        travel.append(f"    vec4<f32>({_f32(dx * number):.7f}, {_f32(dy * number):.7f}, {speed:.7f}, {phase:.7f}),\n")
        crest.append(f"    vec4<f32>({_f32(dx * slope):.7f}, {_f32(dy * slope):.7f}, {gusty:.1f}, 0.0),\n")
    return (
        "const SWELL_WAVES: u32 = 20u;\n"
        "const SWELL_GUST_RATE: f32 = 0.11;\n"
        f"const SWELL_TRAVEL: array<vec4<f32>, 20> = array<vec4<f32>, 20>(\n{''.join(travel)});\n"
        f"const SWELL_CREST: array<vec4<f32>, 20> = array<vec4<f32>, 20>(\n{''.join(crest)});\n"
    )

CRNP_MAGIC = 0x504E5243  # "CRNP" LE

# Semantic WGSL pipeline override defaults mirrored verbatim by `wgpu_custom::semantic_entry_key`.
SEMANTIC_DEFAULTS: dict[str, int] = {
    "SHAPE_TIER": 0,
    "SHAPE_TURNS": 0,
    "SHAPE_ROUNDED_CLIP": 0,
    "SHAPE_DITHER": 0,
    "SHAPE_BANDS": 1,
    "BLUR_BLOCK": 2,
    "BLUR_TILE_MODE": 0,
    "BLIT_UNMASKED_NEAREST": 0,
    "PROJECTIVE_TEXELS": 0,
    "VIBRANCY_MASK": 0,
    "CONTROL_FOREGROUND": 0,
}


def entry_override_key(entry: str, overrides: dict[str, int]) -> str:
    pairs = []
    dither_on = overrides.get("SHAPE_DITHER", 0) != 0
    for k, v in sorted(overrides.items()):
        if k == "SHAPE_SOLID":
            if dither_on and v != 0:
                pairs.append(f"{k}={v}")
            continue
        default = SEMANTIC_DEFAULTS.get(k)
        if default is not None and v != default:
            pairs.append(f"{k}={v}")
    return entry if not pairs else f"{entry}?{'&'.join(pairs)}"


def shape_variants(bands: int) -> list[dict[str, int]]:
    out = []
    dither_solid = ((0, 0), (1, 0), (1, 1)) if bands == 1 else ((0, 0),)
    turns_vals = (0, 1, 2) if bands == 1 else (0, 2)
    for tier, turns, rounded, (dither, solid) in itertools.product((0, 1, 2), turns_vals, (0, 1), dither_solid):
        ov = {
            "SHAPE_TIER": tier,
            "SHAPE_TURNS": turns,
            "SHAPE_ROUNDED_CLIP": rounded,
            "SHAPE_INTERIOR": 0 if rounded else 1,
            "SHAPE_DITHER": dither,
            "SHAPE_SOLID": solid,
            "SHAPE_BANDS": bands,
        }
        out.append(ov)
    return out


MODULE_VARIANTS: dict[str, list[dict[str, int]]] = {
    "SHAPE_STORAGE": shape_variants(1),
    "SHAPE": [{}] + shape_variants(0),
    "BLUR": (
        [{"BLUR_TILE_MODE": m} for m in (0, 1, 2, 3)]
        + [{"BLUR_BLOCK": b, "BLUR_TILE_MODE": m} for b in (4,) for m in (0, 1, 2, 3)]
    ),
    "BLIT": [{}, {"BLIT_UNMASKED_NEAREST": 1}],
    "PROJECTIVE_BLIT": [{}, {"PROJECTIVE_TEXELS": 1}],
    "LIQUID_VIBRANCY": [{}, {"VIBRANCY_MASK": 1}],
    "LIQUID_CONTROL_CONTENT": [{}, {"CONTROL_FOREGROUND": 1}],
}


def filter_entries_for_variant(label: str, ov: dict[str, int]) -> list[str] | None:
    if label == "BLUR" and entry_override_key("", ov):
        return ["fullscreen_vs", "blur_downsample_fs"] if ov.get("BLUR_BLOCK", 2) != 2 else ["fullscreen_vs", "blur_fs", "blur_downsample_fs"]
    return None


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def canonical_overrides_hash(constants: dict[str, int | float]) -> int:
    """Matches `cranos_runtime::shader_handles::canonical_overrides_hash` bit-for-bit."""
    if not constants:
        return 0
    h = 0xCBF29CE484222325
    for k, v in sorted(constants.items()):
        payload = k.encode("utf-8") + b"\x00" + struct.pack("<d", float(v))
        for b in payload:
            h ^= b
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def pinned_nak_provenance_compiler_id(script_dir: pathlib.Path) -> int:
    """Matches `cranos_runtime::shader_handles::pinned_nak_provenance_compiler_id` bit-for-bit."""
    mesa_ver = "26.0.1"
    build_sh = script_dir / "build_nak_compiler.sh"
    if build_sh.is_file():
        for line in build_sh.read_text(encoding="utf-8").splitlines():
            trimmed = line.strip()
            if trimmed.startswith("MESA_VER="):
                unquoted = trimmed[len("MESA_VER="):].strip("\"'")
                if ":-" in unquoted:
                    ver = unquoted.split(":-", 1)[1].rstrip("}").strip()
                else:
                    ver = unquoted.strip()
                if ver:
                    mesa_ver = ver
                    break
    nak_c = script_dir / "cranos_nak_compile.c"
    c_bytes = nak_c.read_bytes() if nak_c.is_file() else b""
    payload = b"CRANOS_MESA_NAK_PIN_V1\x00" + mesa_ver.encode("utf-8") + b"\x00" + c_bytes
    return fnv1a64(payload) or 1


def resolve_compiler_id(explicit_id: str | None, nak_path: str | None) -> int:
    """Matches `crates/cranos-kernel/build.rs::pinned_compiler_id` priority and hash."""
    raw = explicit_id if explicit_id is not None else os.environ.get("CRANOS_NAK_COMPILER_ID")
    if raw is not None and raw.strip():
        t = raw.strip()
        return int(t, 16) if t.lower().startswith("0x") else int(t, 10)
    candidate = nak_path or os.environ.get(
        "CRANOS_NAK_COMPILE",
        os.path.expanduser("~/develop/tools/mesa-nak/mesa/build/src/nouveau/compiler/cranos-nak-compile"),
    )
    if candidate:
        p = pathlib.Path(candidate)
        if p.is_file():
            data = p.read_bytes()
            if data:
                return fnv1a64(data) or 1
    return pinned_nak_provenance_compiler_id(pathlib.Path(__file__).resolve().parent)


def write_crnp_pack(pack_path: pathlib.Path, sm: int, entries: list[tuple[int, int, bytes]]) -> int:
    # Deduplicate identical compiled CRNV blobs while keeping every (wgsl_hash, entry_hash) key.
    header_size = 16 + len(entries) * 24
    blob_offsets: dict[bytes, int] = {}
    payload = bytearray()
    index = bytearray()
    for wgsl_hash, entry_hash, blob in entries:
        off = blob_offsets.get(blob)
        if off is None:
            while len(payload) % 4 != 0:
                payload.append(0)
            off = header_size + len(payload)
            blob_offsets[blob] = off
            payload.extend(blob)
        index.extend(struct.pack("<QQII", wgsl_hash, entry_hash, off, len(blob)))
    header = struct.pack("<IIII", CRNP_MAGIC, 1, sm, len(entries))
    data = header + index + payload
    pack_path.parent.mkdir(parents=True, exist_ok=True)
    pack_path.write_bytes(data)
    return len(data)


def write_crnp_v2_pack(
    pack_path: pathlib.Path,
    sm: int,
    compiler_id: int,
    entries: list[tuple[int, int, int, bytes]],
) -> int:
    """Packs `(source_hash, overrides_hash, entry_hash, crnv_bytes)` into CRNP v2 stamped with `compiler_id`."""
    header_size = 24 + len(entries) * 32
    blob_offsets: dict[bytes, int] = {}
    payload = bytearray()
    index = bytearray()
    for source_hash, overrides_hash, entry_hash, blob in entries:
        off = blob_offsets.get(blob)
        if off is None:
            while len(payload) % 4 != 0:
                payload.append(0)
            off = header_size + len(payload)
            blob_offsets[blob] = off
            payload.extend(blob)
        index.extend(struct.pack("<QQQII", source_hash, overrides_hash, entry_hash, off, len(blob)))
    header = struct.pack("<IIIIQ", CRNP_MAGIC, 2, sm, len(entries), compiler_id)
    data = header + index + payload
    pack_path.parent.mkdir(parents=True, exist_ok=True)
    pack_path.write_bytes(data)
    return len(data)


def assemble_parts(root: pathlib.Path, parts: list[str]) -> bytes | None:
    chunks: list[bytes] = []
    env: dict[str, str] = {}
    for part in parts:
        if part.startswith("inline:"):
            chunks.append(part[len("inline:"):].encode("utf-8"))
        elif part == "swell_wgsl:":
            chunks.append(build_swell_wgsl().encode("utf-8"))
        elif part == "shape_storage:":
            val = build_storage_shape_wgsl(root)
            if val is None:
                return None
            chunks.append(val.encode("utf-8"))
        elif part.startswith("rs_const:"):
            _, rel, ident = part.split(":", 2)
            val = extract_rs_const(root / rel, ident)
            if val is None:
                return None
            chunks.append(val.encode("utf-8"))
        elif part.startswith("rs_env:"):
            _, rel, ident = part.split(":", 2)
            val = extract_rs_const(root / rel, ident)
            if val is None:
                return None
            env[ident] = val
        elif part.startswith("rs_fmt:"):
            _, rel, fn_name = part.split(":", 2)
            val = extract_rs_fmt(root / rel, fn_name, env)
            if val is None:
                return None
            chunks.append(val.encode("utf-8"))
        else:
            p = root / part
            if not p.exists():
                return None
            if p.suffix == ".wgsl":
                chunks.append(strip_wgsl(p.read_text(encoding="utf-8")).encode("utf-8"))
            else:
                chunks.append(p.read_bytes())
    return b"".join(chunks)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile Cranpose WGSL modules to NVIDIA CRNV binaries.")
    ap.add_argument("cranpose_root", help="Path to Cranpose checkout")
    ap.add_argument("--out-dir", required=True, help="Output directory for compiled .crnv blobs")
    ap.add_argument("--sm", type=int, default=75, help="Target NVIDIA SM architecture (default: 75)")
    ap.add_argument("--include-demo", action="store_true", help="Also compile apps/desktop-demo .wgsl shaders")
    ap.add_argument("--pack", default=None, help="Optional output path for packed CRNP binary archive")
    ap.add_argument("--pack-version", type=int, choices=(1, 2), default=2, help="CRNP pack format version (default: 2)")
    ap.add_argument("--compiler-id", default=None, help="Explicit 64-bit Mesa NAK compiler_id (default: FNV-1a-64 of cranos-nak-compile)")
    ap.add_argument("--nak", default=None, help="Optional path to cranos-nak-compile binary")
    args = ap.parse_args()

    drv = pathlib.Path(__file__).resolve().parent / "compile_wgsl_nak.py"
    compiler_id = resolve_compiler_id(args.compiler_id, args.nak)
    root = pathlib.Path(args.cranpose_root)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, list[str]]] = [
        (label, [f"{FW}/{p}" for p in pres] + [f"{FW}/{name}"])
        for label, name, pres in FRAMEWORK_MODULES
    ] + list(EXTRA_FRAMEWORK_MODULES)
    if args.include_demo:
        jobs.extend(DEMO_MODULES)

    tot_ok = 0
    tot_fail = 0
    tot_bytes = 0
    tot_spills = 0
    manifest = []
    pack_entries_v1: list[tuple[int, int, bytes]] = []
    pack_entries_v2: list[tuple[int, int, int, bytes]] = []
    with tempfile.TemporaryDirectory(prefix="cranos_pack_src_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        tasks: list[tuple[int, str, int, pathlib.Path, int, dict[str, int], pathlib.Path, str | None]] = []
        seen_mod_keys: set[tuple[str, str]] = set()
        for mod_idx, (label, parts) in enumerate(jobs):
            exact = assemble_parts(root, parts)
            if exact is None:
                print(f"  {label:26s} SKIP (missing source part)")
                continue
            wgsl_hash = fnv1a64(exact)
            src_file = tmp_dir / f"{label.lower()}.wgsl"
            src_file.write_bytes(exact)
            variants = MODULE_VARIANTS.get(label, [{}])
            for v_idx, ov in enumerate(variants):
                tag_key = entry_override_key("", ov)
                if (label, tag_key) in seen_mod_keys:
                    continue
                seen_mod_keys.add((label, tag_key))
                v_dir = out_dir / label.lower() / (f"v{v_idx:02d}" if v_idx > 0 else "base")
                only = filter_entries_for_variant(label, ov)
                only_arg = ",".join(only) if only else None
                tasks.append((mod_idx, label, wgsl_hash, src_file, v_idx, ov, v_dir, only_arg))

        def run_one(t):
            mod_idx, label, wgsl_hash, src_file, v_idx, ov, v_dir, only_arg = t
            cmd = [sys.executable, str(drv), "--sm", str(args.sm), "--out-dir", str(v_dir)]
            if args.nak:
                cmd += ["--nak", args.nak]
            for k, v in sorted(ov.items()):
                cmd += ["--override", f"{k}={v}"]
            if only_arg:
                cmd += ["--only-entries", only_arg]
            cmd.append(str(src_file))
            r = subprocess.run(cmd, capture_output=True, text=True)
            return t, r

        workers = max(1, min(os.cpu_count() or 4, 16))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            completed = list(pool.map(run_one, tasks))

        mod_summary: dict[str, list[int | list[str]]] = {}
        seen_pack_keys_v1: set[tuple[int, int]] = set()
        seen_pack_keys_v2: set[tuple[int, int, int]] = set()
        for (mod_idx, label, wgsl_hash, _src, v_idx, ov, _v_dir, _only), r in completed:
            acc = mod_summary.setdefault(label, [0, 0, 0, []])
            if r.stdout.strip().startswith("{"):
                d = json.loads(r.stdout)
                tot_ok += d["compiled"]
                tot_fail += d["failed"]
                acc[0] += d["compiled"]
                acc[1] += d["failed"]
                for s in d["shaders"]:
                    ekey = entry_override_key(s["entry"], ov)
                    s["module"] = label
                    s["entry_key"] = ekey
                    s["wgsl_fnv1a64"] = f"{wgsl_hash:#018x}"
                    s["compiler_id"] = f"{compiler_id:#018x}"
                    manifest.append(s)
                    if s["ok"]:
                        sz = s["hdr_bytes"] + s["code_bytes"]
                        tot_bytes += sz
                        acc[2] += sz
                        tot_spills += s["spills_mem"]
                        blob = pathlib.Path(s["crnv"]).read_bytes()
                        pk1 = (wgsl_hash, fnv1a64(ekey.encode("utf-8")))
                        if pk1 not in seen_pack_keys_v1:
                            seen_pack_keys_v1.add(pk1)
                            pack_entries_v1.append((pk1[0], pk1[1], blob))
                        pk2 = (
                            wgsl_hash,
                            canonical_overrides_hash(ov),
                            fnv1a64(s["entry"].encode("utf-8")),
                        )
                        if pk2 not in seen_pack_keys_v2:
                            seen_pack_keys_v2.add(pk2)
                            pack_entries_v2.append((pk2[0], pk2[1], pk2[2], blob))
                acc[3].extend(f"{s['entry']}:{s['error'][:65]}" for s in d["shaders"] if not s["ok"])
            else:
                tot_fail += 1
                acc[1] += 1
                err = " | ".join(r.stderr.strip().splitlines()[-2:])[:120]
                acc[3].append(f"FRONTEND_ERR:{err}")
        for label, _ in jobs:
            if label in mod_summary:
                ok_n, fail_n, mbytes, errs = mod_summary[label]
                print(f"  {label:26s} ok={ok_n:4d} fail={fail_n:2d} bytes={mbytes:8d} {errs[:2]}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    pack_msg = ""
    if args.pack:
        if args.pack_version == 1:
            packed_bytes = write_crnp_pack(pathlib.Path(args.pack), args.sm, pack_entries_v1)
            entry_cnt = len(pack_entries_v1)
        else:
            packed_bytes = write_crnp_v2_pack(pathlib.Path(args.pack), args.sm, compiler_id, pack_entries_v2)
            entry_cnt = len(pack_entries_v2)
        pack_msg = f" crnp_v{args.pack_version}_bytes={packed_bytes} entries={entry_cnt} compiler_id={compiler_id:#018x}"
    print(f"TOTAL sm_{args.sm}: modules={len(jobs)} ok={tot_ok} fail={tot_fail} bytes={tot_bytes} spills={tot_spills}{pack_msg}")
    return 0 if tot_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
