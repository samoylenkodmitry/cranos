#!/usr/bin/env python3
"""Batch-compiles Cranpose framework and desktop-demo WGSL shader modules into
NVIDIA CRNV binaries (40-byte header + 128-byte SPH v4 + SASS) via `wgsl2spv`
(naga 31.0.1) + Mesa NAK, with optional packing into a single CRNP v1 archive."""

import argparse
import json
import pathlib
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
]

CRNP_MAGIC = 0x504E5243  # "CRNP" LE


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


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


def assemble_parts(root: pathlib.Path, parts: list[str]) -> bytes | None:
    chunks: list[bytes] = []
    for part in parts:
        if part.startswith("inline:"):
            chunks.append(part[len("inline:"):].encode("utf-8"))
        else:
            p = root / part
            if not p.exists():
                return None
            chunks.append(p.read_bytes())
    return b"".join(chunks)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile Cranpose WGSL modules to NVIDIA CRNV binaries.")
    ap.add_argument("cranpose_root", help="Path to Cranpose checkout")
    ap.add_argument("--out-dir", required=True, help="Output directory for compiled .crnv blobs")
    ap.add_argument("--sm", type=int, default=75, help="Target NVIDIA SM architecture (default: 75)")
    ap.add_argument("--include-demo", action="store_true", help="Also compile apps/desktop-demo .wgsl shaders")
    ap.add_argument("--pack", default=None, help="Optional output path for packed CRNP v1 binary archive")
    args = ap.parse_args()

    drv = pathlib.Path(__file__).resolve().parent / "compile_wgsl_nak.py"
    root = pathlib.Path(args.cranpose_root)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, list[str]]] = [
        (label, [f"{FW}/{p}" for p in pres] + [f"{FW}/{name}"])
        for label, name, pres in FRAMEWORK_MODULES
    ]
    if args.include_demo:
        jobs.extend(DEMO_MODULES)

    tot_ok = 0
    tot_fail = 0
    tot_bytes = 0
    tot_spills = 0
    manifest = []
    pack_entries: list[tuple[int, int, bytes]] = []
    with tempfile.TemporaryDirectory(prefix="cranos_pack_src_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        for label, parts in jobs:
            exact = assemble_parts(root, parts)
            if exact is None:
                print(f"  {label:26s} SKIP (missing source part)")
                continue
            wgsl_hash = fnv1a64(exact)
            src_file = tmp_dir / f"{label.lower()}.wgsl"
            src_file.write_bytes(exact)
            cmd = [sys.executable, str(drv), "--sm", str(args.sm), "--out-dir", str(out_dir / label.lower()), str(src_file)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.stdout.strip().startswith("{"):
                d = json.loads(r.stdout)
                tot_ok += d["compiled"]
                tot_fail += d["failed"]
                mod_bytes = 0
                for s in d["shaders"]:
                    s["module"] = label
                    s["wgsl_fnv1a64"] = f"{wgsl_hash:#018x}"
                    manifest.append(s)
                    if s["ok"]:
                        sz = s["hdr_bytes"] + s["code_bytes"]
                        tot_bytes += sz
                        mod_bytes += sz
                        tot_spills += s["spills_mem"]
                        pack_entries.append((wgsl_hash, fnv1a64(s["entry"].encode("utf-8")), pathlib.Path(s["crnv"]).read_bytes()))
                errs = [f"{s['entry']}:{s['error'][:65]}" for s in d["shaders"] if not s["ok"]]
                print(f"  {label:26s} ok={d['compiled']:2d} fail={d['failed']:2d} bytes={mod_bytes:6d} {errs[:2]}")
            else:
                tot_fail += 1
                err = " | ".join(r.stderr.strip().splitlines()[-2:])[:120]
                print(f"  {label:26s} FRONTEND_ERR: {err}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    pack_msg = ""
    if args.pack:
        packed_bytes = write_crnp_pack(pathlib.Path(args.pack), args.sm, pack_entries)
        pack_msg = f" crnp_bytes={packed_bytes} entries={len(pack_entries)}"
    print(f"TOTAL sm_{args.sm}: modules={len(jobs)} ok={tot_ok} fail={tot_fail} bytes={tot_bytes} spills={tot_spills}{pack_msg}")
    return 0 if tot_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
