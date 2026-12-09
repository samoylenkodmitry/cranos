#!/usr/bin/env python3
"""Batch-compiles all 20 Cranpose framework and runtime WGSL shader modules
(matching `crates/cranpose-ui-graphics/src/framework_shaders.rs`) into NVIDIA
CRNV binaries (128-byte SPH v4 + SASS) via `wgsl2spv` (naga 31.0.1) + Mesa NAK."""

import argparse
import json
import pathlib
import subprocess
import sys

MODULES: list[tuple[str, str, list[str]]] = [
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile all 20 Cranpose WGSL modules to NVIDIA CRNV binaries.")
    ap.add_argument("cranpose_root", help="Path to Cranpose checkout")
    ap.add_argument("--out-dir", required=True, help="Output directory for compiled .crnv blobs")
    ap.add_argument("--sm", type=int, default=75, help="Target NVIDIA SM architecture (default: 75)")
    args = ap.parse_args()

    drv = pathlib.Path(__file__).resolve().parent / "compile_wgsl_nak.py"
    sh = pathlib.Path(args.cranpose_root) / "crates" / "cranpose-ui-graphics" / "shaders"
    pathlib.Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    tot_ok = 0
    tot_fail = 0
    tot_bytes = 0
    tot_spills = 0
    manifest = []
    for label, name, pres in MODULES:
        target = sh / name
        if not target.exists():
            print(f"  {label:26s} SKIP (missing {name})")
            continue
        cmd = [sys.executable, str(drv), "--sm", str(args.sm), "--out-dir", str(pathlib.Path(args.out_dir) / label.lower())]
        for p in pres:
            cmd += ["--prepend", str(sh / p)]
        cmd.append(str(target))
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.stdout.strip().startswith("{"):
            d = json.loads(r.stdout)
            tot_ok += d["compiled"]
            tot_fail += d["failed"]
            mod_bytes = 0
            for s in d["shaders"]:
                s["module"] = label
                manifest.append(s)
                if s["ok"]:
                    sz = s["hdr_bytes"] + s["code_bytes"]
                    tot_bytes += sz
                    mod_bytes += sz
                    tot_spills += s["spills_mem"]
            errs = [f"{s['entry']}:{s['error'][:65]}" for s in d["shaders"] if not s["ok"]]
            print(f"  {label:26s} ok={d['compiled']:2d} fail={d['failed']:2d} bytes={mod_bytes:6d} {errs[:2]}")
        else:
            tot_fail += 1
            err = " | ".join(r.stderr.strip().splitlines()[-2:])[:120]
            print(f"  {label:26s} FRONTEND_ERR: {err}")

    (pathlib.Path(args.out_dir) / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"TOTAL sm_{args.sm}: modules={len(MODULES)} ok={tot_ok} fail={tot_fail} bytes={tot_bytes} spills={tot_spills}")
    return 0 if tot_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
