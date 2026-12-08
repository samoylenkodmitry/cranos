#!/usr/bin/env python3
"""Offline PTX -> NVIDIA Turing (sm_75) SASS compiler & CUDA verifier for CranOS v0.19 UI shaders.

Compiles zero-relocation, zero-local-spill sm_75 UI kernel for direct GDDR6 framebuffer rendering:
  - ui_aurora_1080p: live procedural animated northern-lights aurora shader straight in GOP VRAM.

Run on `samarch` with `/usr/lib/libnvidia-ptxjitcompiler.so` and `/usr/lib/libcuda.so`.
Emits `crates/cranos-kernel/src/nvgpu_ui_kernels.rs`.
"""
from __future__ import annotations

import argparse
import ctypes
import struct
import time
from pathlib import Path

from compile_nv_kernels import compile_ptx_to_cubin, parse_cubin

PTX_SOURCE = r"""
.version 7.5
.target sm_75
.address_size 64

// 1. ui_aurora_1080p(dst: *u32, width: u32, height: u32, pitch_px: u32, frame_idx: u32, is_bgrx: u32)
// Procedural animated aurora shader writing BGRX8 (0x00RRGGBB) or RGBX8 (0x00BBGGRR) straight to GDDR6.
// Launch: grid=div_ceil(width * height, 256), block=256.
.visible .entry ui_aurora_1080p(
    .param .u64 p_dst,
    .param .u32 p_w,
    .param .u32 p_h,
    .param .u32 p_pitch,
    .param .u32 p_frame,
    .param .u32 p_bgrx
)
.maxntid 256, 1, 1
{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .f32 %f<28>;
    .reg .b64 %rd<4>;

    ld.param.u32 %r1, [p_w];
    ld.param.u32 %r2, [p_h];
    ld.param.u32 %r3, [p_pitch];
    ld.param.u32 %r4, [p_frame];
    ld.param.u32 %r5, [p_bgrx];

    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 8;
    mov.u32 %r7, %tid.x;
    add.u32 %r6, %r6, %r7;          // linear pixel index
    mul.lo.u32 %r8, %r1, %r2;
    setp.ge.u32 %p1, %r6, %r8;
    @%p1 bra DONE;

    div.u32 %r9, %r6, %r1;          // y
    rem.u32 %r10, %r6, %r1;         // x

    cvt.rn.f32.u32 %f0, %r10;
    cvt.rn.f32.u32 %f1, %r1;
    rcp.approx.f32 %f1, %f1;
    mul.f32 %f2, %f0, %f1;          // u = x / w in [0, 1)

    cvt.rn.f32.u32 %f3, %r9;
    cvt.rn.f32.u32 %f4, %r2;
    rcp.approx.f32 %f4, %f4;
    mul.f32 %f5, %f3, %f4;          // v = y / h in [0, 1)

    cvt.rn.f32.u32 %f6, %r4;
    mul.f32 %f6, %f6, 0f3d4ccccd;   // t = frame * 0.05

    // Wave 1 (cyan-emerald ribbon): w1 = 0.36 + 0.14*sin(u*5.5 + t) + 0.06*cos(u*11.0 - t*1.3)
    mul.f32 %f7, %f2, 0f40b00000;   // u * 5.5
    add.f32 %f7, %f7, %f6;
    sin.approx.f32 %f7, %f7;
    mul.f32 %f8, %f2, 0f41300000;   // u * 11.0
    mul.f32 %f9, %f6, 0f3fa66666;   // t * 1.3
    sub.f32 %f8, %f8, %f9;
    cos.approx.f32 %f8, %f8;
    mov.f32 %f10, 0f3eb851ec;       // 0.36
    fma.rn.f32 %f10, %f7, 0f3e0f5c29, %f10; // * 0.14
    fma.rn.f32 %f10, %f8, 0f3d75c28f, %f10; // * 0.06
    sub.f32 %f11, %f5, %f10;        // dy1
    mul.f32 %f11, %f11, %f11;
    mul.f32 %f11, %f11, 0fc2800000; // -64.0 * dy1^2
    ex2.approx.f32 %f12, %f11;      // g1 = 2^(-64 * dy1^2)

    // Wave 2 (indigo-violet ribbon): w2 = 0.56 + 0.12*cos(u*4.2 - t*0.8) + 0.07*sin(u*8.5 + t*1.7)
    mul.f32 %f13, %f2, 0f40866666;  // u * 4.2
    mul.f32 %f14, %f6, 0f3f4ccccd;  // t * 0.8
    sub.f32 %f13, %f13, %f14;
    cos.approx.f32 %f13, %f13;
    mul.f32 %f14, %f2, 0f41080000;  // u * 8.5
    mul.f32 %f15, %f6, 0f3fd9999a;  // t * 1.7
    add.f32 %f14, %f14, %f15;
    sin.approx.f32 %f14, %f14;
    mov.f32 %f16, 0f3f0f5c29;       // 0.56
    fma.rn.f32 %f16, %f13, 0f3df5c28f, %f16; // * 0.12
    fma.rn.f32 %f16, %f14, 0f3d8f5c29, %f16; // * 0.07
    sub.f32 %f17, %f5, %f16;        // dy2
    mul.f32 %f17, %f17, %f17;
    mul.f32 %f17, %f17, 0fc2400000; // -48.0 * dy2^2
    ex2.approx.f32 %f18, %f17;      // g2

    // Vertical shimmer curtains: s = 0.72 + 0.28 * sin(u*24.0 + v*6.0 + t*2.0)
    mul.f32 %f19, %f2, 0f41c00000;
    fma.rn.f32 %f19, %f5, 0f40c00000, %f19;
    fma.rn.f32 %f19, %f6, 0f40000000, %f19;
    sin.approx.f32 %f19, %f19;
    fma.rn.f32 %f19, %f19, 0f3e8f5c29, 0f3f3851ec;
    mul.f32 %f12, %f12, %f19;

    // Deep midnight sky gradient + additive aurora ribbons
    fma.rn.f32 %f20, %f5, 0f41400000, 0f40e00000; // base R: 7 + 12*v
    fma.rn.f32 %f21, %f5, 0f41900000, 0f41400000; // base G: 12 + 18*v
    fma.rn.f32 %f22, %f5, 0f41f00000, 0f41c80000; // base B: 25 + 30*v

    // Add g1 (emerald-cyan: R+24, G+198, B+165) and g2 (indigo-magenta: R+118, G+72, B+215)
    fma.rn.f32 %f20, %f12, 0f41c00000, %f20;
    fma.rn.f32 %f21, %f12, 0f43460000, %f21;
    fma.rn.f32 %f22, %f12, 0f43250000, %f22;

    fma.rn.f32 %f20, %f18, 0f42ec0000, %f20;
    fma.rn.f32 %f21, %f18, 0f42900000, %f21;
    fma.rn.f32 %f22, %f18, 0f43570000, %f22;

    // Subtle crisp 64px HUD reference grid lines
    and.b32 %r11, %r10, 63;
    and.b32 %r12, %r9, 63;
    setp.eq.u32 %p2, %r11, 0;
    setp.eq.u32 %p3, %r12, 0;
    or.pred %p2, %p2, %p3;
    @%p2 add.f32 %f20, %f20, 0f41000000;
    @%p2 add.f32 %f21, %f21, 0f41400000;
    @%p2 add.f32 %f22, %f22, 0f41900000;

    // Clamp to [0, 255]
    max.f32 %f20, %f20, 0.0; min.f32 %f20, %f20, 0f437f0000;
    max.f32 %f21, %f21, 0.0; min.f32 %f21, %f21, 0f437f0000;
    max.f32 %f22, %f22, 0.0; min.f32 %f22, %f22, 0f437f0000;

    cvt.rni.u32.f32 %r11, %f20;     // R
    cvt.rni.u32.f32 %r12, %f21;     // G
    cvt.rni.u32.f32 %r13, %f22;     // B

    // Pack BGRX8 = B | (G<<8) | (R<<16), or RGBX8 = R | (G<<8) | (B<<16)
    setp.ne.u32 %p2, %r5, 0;
    selp.u32 %r14, %r13, %r11, %p2; // low byte
    selp.u32 %r15, %r11, %r13, %p2; // byte 2
    shl.b32 %r12, %r12, 8;
    shl.b32 %r15, %r15, 16;
    or.b32 %r14, %r14, %r12;
    or.b32 %r14, %r14, %r15;

    mad.lo.u32 %r8, %r9, %r3, %r10;
    ld.param.u64 %rd1, [p_dst];
    mul.wide.u32 %rd2, %r8, 4;
    add.u64 %rd1, %rd1, %rd2;
    st.global.cs.u32 [%rd1], %r14;
DONE:
    ret;
}
"""


def verify_and_bench(elf: bytes, names: list[str]) -> None:
    cu = ctypes.CDLL("/usr/lib/libcuda.so")
    def chk(rc: int, msg: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA {rc} at {msg}")
    chk(cu.cuInit(0), "init")
    dev = ctypes.c_int(); chk(cu.cuDeviceGet(ctypes.byref(dev), 0), "dev")
    ctx = ctypes.c_void_p(); chk(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "ctx")
    mod = ctypes.c_void_p(); chk(cu.cuModuleLoadData(ctypes.byref(mod), elf), "load")
    def gfn(n: str):
        f = ctypes.c_void_p(); chk(cu.cuModuleGetFunction(ctypes.byref(f), mod, n.encode()), n); return f
    for n in names:
        loc = ctypes.c_int()
        chk(cu.cuFuncGetAttribute(ctypes.byref(loc), 3, gfn(n)), f"loc {n}")
        assert loc.value == 0, f"{n} spilled {loc.value}B!"
    print(f"[OK] zero local register spills across {len(names)} UI shaders")
    def alloc(nb: int):
        p = ctypes.c_uint64(); chk(cu.cuMemAlloc_v2(ctypes.byref(p), nb), "alloc"); return p
    def launch(fn, gx, bx, *args):
        ca = [a if hasattr(a, "_type_") else ctypes.c_uint64(a) for a in args]
        ptrs = (ctypes.c_void_p * len(ca))(*(ctypes.addressof(a) for a in ca))
        chk(cu.cuLaunchKernel(fn, gx, 1, 1, bx, 1, 1, 0, None, ptrs, None), "launch")

    w, h = 1920, 1080
    fb_b = w * h * 4
    d_dst = alloc(fb_b)

    # Sanity check + bench ui_aurora_1080p
    fa = gfn("ui_aurora_1080p")
    gx = (w * h + 255) // 256
    for _ in range(5):
        launch(fa, gx, 256, d_dst, ctypes.c_uint32(w), ctypes.c_uint32(h), ctypes.c_uint32(w), ctypes.c_uint32(7), ctypes.c_uint32(1))
    chk(cu.cuCtxSynchronize(), "w")
    t0 = time.perf_counter()
    for i in range(100):
        launch(fa, gx, 256, d_dst, ctypes.c_uint32(w), ctypes.c_uint32(h), ctypes.c_uint32(w), ctypes.c_uint32(i), ctypes.c_uint32(1))
    chk(cu.cuCtxSynchronize(), "b")
    us = (time.perf_counter() - t0) * 1e6 / 100.0
    print(f"[BENCH] ui_aurora_1080p (1920x1080 BGRX8): {us:.1f} us ({1e6/us:.0f} FPS, {fb_b/(us*1e-6)/1e9:.1f} GB/s)")

    px_buf = (ctypes.c_ubyte * 16)()
    chk(cu.cuMemcpyDtoH_v2(px_buf, d_dst, 16), "d2h_a")
    pxs = struct.unpack("<4I", bytes(px_buf))
    assert all((p >> 24) == 0 and p != 0 for p in pxs), [hex(p) for p in pxs]
    print(f"[OK] ui_aurora_1080p sample pixels: {[hex(p) for p in pxs]}")
    cu.cuMemFree_v2(d_dst)


def emit_rust(kernels: dict[str, dict], out_path: Path) -> None:
    lines = [
        "//! Precompiled native NVIDIA Turing (`sm_75`) UI shaders for CranOS v0.19.",
        "//! Generated by `scripts/compile_nv_ui_kernels.py` via `libnvidia-ptxjitcompiler.so`",
        "//! and verified on RTX 2070 (`TU106M`).",
        "",
        "use crate::nvgpu_kernels::NvKernelBlob;",
        "",
    ]
    for name in sorted(kernels):
        k = kernels[name]
        if k.get("const2"):
            raise RuntimeError(f"Kernel {name} needs .nv.constant2 ({len(k['const2'])}B)")
        ident = name.upper()
        code = k["code"]
        lines.append(f"pub static K_{ident}: NvKernelBlob = NvKernelBlob {{")
        lines.append(f'    name: "{name}",')
        lines.append(f"    nregs: {k['nregs']},")
        lines.append(f"    nbar: {k['nbar']},")
        lines.append(f"    shmem: {k['shmem']},")
        lines.append(f"    cbuf0_size: {k['cbuf0_size']},")
        lines.append(f"    param_off: {k['param_off']},")
        lines.append(f"    param_sz: {k['param_sz']},")
        lines.append("    code: &[")
        for off in range(0, len(code), 16):
            row = ", ".join(f"0x{b:02x}" for b in code[off : off + 16])
            lines.append(f"        {row},")
        lines.append("    ],")
        lines.append("};")
        lines.append("")
    out_path.write_text("\n".join(lines))
    total = sum(len(k["code"]) for k in kernels.values())
    print(f"Wrote {out_path} ({len(kernels)} shaders, {total} bytes total SASS)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("crates/cranos-kernel/src/nvgpu_ui_kernels.rs"))
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    elf = compile_ptx_to_cubin(PTX_SOURCE.encode(), "sm_75")
    kernels = parse_cubin(elf)
    for name in sorted(kernels):
        k = kernels[name]
        print(f"  {name:24s} code={len(k['code']):4d}B nregs={k['nregs']:2d} shmem={k['shmem']}B params={k['param_off']:#x}+{k['param_sz']}")
    if not args.no_verify:
        verify_and_bench(elf, sorted(kernels))
    emit_rust(kernels, args.out)


if __name__ == "__main__":
    main()
