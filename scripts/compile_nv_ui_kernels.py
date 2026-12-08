#!/usr/bin/env python3
"""Offline PTX -> NVIDIA Turing (sm_75) SASS compiler & CUDA verifier for CranOS v0.19 UI shaders.

Compiles zero-relocation, zero-local-spill sm_75 UI kernels for direct GDDR6 framebuffer rendering:
  - ui_aurora_1080p: live procedural animated northern-lights aurora shader straight in GOP VRAM.
  - ui_glass_blur_h: separable horizontal tent-weighted backdrop blur into GOP reserve scratch.
  - ui_glass_blur_v_tint: separable vertical blur + frosted glass tint + 1px specular border to GOP.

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

// 2. ui_glass_blur_h(src, dst, rx, ry, rw, rh, fb_w, src_pitch, radius)
// Separable horizontal tent-weighted backdrop blur (radius 1..=12) reading from GOP VRAM
// and writing tightly packed [rh x rw] pixels into the free 8 MiB slice of GOP_VRAM_RESERVE.
// Channel-order agnostic: operates identically on BGRX8 and RGBX8 byte lanes 0, 1, 2.
// Launch: grid=div_ceil(rw * rh, 256), block=256.
.visible .entry ui_glass_blur_h(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_rx,
    .param .u32 p_ry,
    .param .u32 p_rw,
    .param .u32 p_rh,
    .param .u32 p_fb_w,
    .param .u32 p_src_pitch,
    .param .u32 p_radius
)
.maxntid 256, 1, 1
{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .s32 %s<8>;
    .reg .b64 %rd<6>;

    ld.param.u32 %r1, [p_rw];
    ld.param.u32 %r2, [p_rh];
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 8;
    mov.u32 %r4, %tid.x;
    add.u32 %r3, %r3, %r4;          // linear rect pixel index
    mul.lo.u32 %r5, %r1, %r2;
    setp.ge.u32 %p1, %r3, %r5;
    @%p1 bra DONE_H;

    div.u32 %r6, %r3, %r1;          // ly
    rem.u32 %r7, %r3, %r1;          // lx

    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r8, [p_rx];
    ld.param.u32 %r9, [p_ry];
    ld.param.u32 %r10, [p_fb_w];
    ld.param.u32 %r11, [p_src_pitch];
    ld.param.u32 %r12, [p_radius];
    max.u32 %r12, %r12, 1;
    min.u32 %r12, %r12, 12;

    add.u32 %r13, %r9, %r6;         // gy = ry + ly
    mul.lo.u32 %r13, %r13, %r11;    // gy * src_pitch
    mul.wide.u32 %rd2, %r13, 4;
    add.u64 %rd1, %rd1, %rd2;       // row base ptr

    add.u32 %r14, %r8, %r7;         // gx = rx + lx
    sub.u32 %r15, %r10, 1;          // max_x = fb_w - 1
    add.u32 %r16, %r12, 1;          // w_peak = radius + 1

    mov.u32 %r17, 0;                // acc0
    mov.u32 %r18, 0;                // acc1
    mov.u32 %r19, 0;                // acc2
    neg.s32 %s1, %r12;              // k = -radius
    mov.s32 %s2, %r12;              // +radius

LOOP_H:
    setp.gt.s32 %p2, %s1, %s2;
    @%p2 bra END_H;

    add.s32 %s3, %r14, %s1;         // sx = gx + k
    max.s32 %s3, %s3, 0;
    min.s32 %s3, %s3, %r15;
    mul.wide.u32 %rd3, %s3, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.nc.u32 %r20, [%rd4];

    abs.s32 %s4, %s1;
    sub.u32 %r21, %r16, %s4;        // w = (radius + 1) - |k|

    and.b32 %r22, %r20, 0xff;
    mad.lo.u32 %r17, %r22, %r21, %r17;
    bfe.u32 %r22, %r20, 8, 8;
    mad.lo.u32 %r18, %r22, %r21, %r18;
    bfe.u32 %r22, %r20, 16, 8;
    mad.lo.u32 %r19, %r22, %r21, %r19;

    add.s32 %s1, %s1, 1;
    bra LOOP_H;

END_H:
    mul.lo.u32 %r21, %r16, %r16;    // w_sum = (radius + 1)^2
    shr.u32 %r22, %r21, 1;          // rounding half
    add.u32 %r17, %r17, %r22;
    add.u32 %r18, %r18, %r22;
    add.u32 %r19, %r19, %r22;
    div.u32 %r17, %r17, %r21;
    div.u32 %r18, %r18, %r21;
    div.u32 %r19, %r19, %r21;

    shl.b32 %r18, %r18, 8;
    shl.b32 %r19, %r19, 16;
    or.b32 %r17, %r17, %r18;
    or.b32 %r17, %r17, %r19;

    ld.param.u64 %rd5, [p_dst];
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd5, %rd5, %rd3;
    st.global.u32 [%rd5], %r17;
DONE_H:
    ret;
}

// 3. ui_glass_blur_v_tint(src, dst, rx, ry, rw, rh, dst_pitch, radius, tint_packed, alpha_u8)
// Vertical pass reading tightly packed [rh x rw] scratch, blending pre-swizzled glass tint
// (`alpha_u8` in 0..=255), adding a 1px frosted specular border, and writing straight to GOP.
// Launch: grid=div_ceil(rw * rh, 256), block=256.
.visible .entry ui_glass_blur_v_tint(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_rx,
    .param .u32 p_ry,
    .param .u32 p_rw,
    .param .u32 p_rh,
    .param .u32 p_dst_pitch,
    .param .u32 p_radius,
    .param .u32 p_tint,
    .param .u32 p_alpha
)
.maxntid 256, 1, 1
{
    .reg .pred %p<5>;
    .reg .b32 %r<28>;
    .reg .s32 %s<8>;
    .reg .b64 %rd<6>;

    ld.param.u32 %r1, [p_rw];
    ld.param.u32 %r2, [p_rh];
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 8;
    mov.u32 %r4, %tid.x;
    add.u32 %r3, %r3, %r4;
    mul.lo.u32 %r5, %r1, %r2;
    setp.ge.u32 %p1, %r3, %r5;
    @%p1 bra DONE_V;

    div.u32 %r6, %r3, %r1;          // ly
    rem.u32 %r7, %r3, %r1;          // lx

    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r12, [p_radius];
    max.u32 %r12, %r12, 1;
    min.u32 %r12, %r12, 12;
    sub.u32 %r15, %r2, 1;           // max_y = rh - 1
    add.u32 %r16, %r12, 1;          // w_peak = radius + 1

    mov.u32 %r17, 0;
    mov.u32 %r18, 0;
    mov.u32 %r19, 0;
    neg.s32 %s1, %r12;
    mov.s32 %s2, %r12;

LOOP_V:
    setp.gt.s32 %p2, %s1, %s2;
    @%p2 bra END_V;

    add.s32 %s3, %r6, %s1;          // sy = ly + k
    max.s32 %s3, %s3, 0;
    min.s32 %s3, %s3, %r15;
    mad.lo.u32 %r20, %s3, %r1, %r7; // sy * rw + lx
    mul.wide.u32 %rd3, %r20, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.nc.u32 %r20, [%rd4];

    abs.s32 %s4, %s1;
    sub.u32 %r21, %r16, %s4;

    and.b32 %r22, %r20, 0xff;
    mad.lo.u32 %r17, %r22, %r21, %r17;
    bfe.u32 %r22, %r20, 8, 8;
    mad.lo.u32 %r18, %r22, %r21, %r18;
    bfe.u32 %r22, %r20, 16, 8;
    mad.lo.u32 %r19, %r22, %r21, %r19;

    add.s32 %s1, %s1, 1;
    bra LOOP_V;

END_V:
    mul.lo.u32 %r21, %r16, %r16;
    shr.u32 %r22, %r21, 1;
    add.u32 %r17, %r17, %r22;
    add.u32 %r18, %r18, %r22;
    add.u32 %r19, %r19, %r22;
    div.u32 %r17, %r17, %r21;
    div.u32 %r18, %r18, %r21;
    div.u32 %r19, %r19, %r21;

    // Alpha blend with pre-swizzled glass tint: (blur*(255-a) + tint*a + 127) / 255
    ld.param.u32 %r23, [p_tint];
    ld.param.u32 %r24, [p_alpha];
    min.u32 %r24, %r24, 255;
    sub.u32 %r25, 255, %r24;

    and.b32 %r26, %r23, 0xff;
    mul.lo.u32 %r17, %r17, %r25;
    mad.lo.u32 %r17, %r26, %r24, %r17;
    add.u32 %r17, %r17, 127;
    div.u32 %r17, %r17, 255;

    bfe.u32 %r26, %r23, 8, 8;
    mul.lo.u32 %r18, %r18, %r25;
    mad.lo.u32 %r18, %r26, %r24, %r18;
    add.u32 %r18, %r18, 127;
    div.u32 %r18, %r18, 255;

    bfe.u32 %r26, %r23, 16, 8;
    mul.lo.u32 %r19, %r19, %r25;
    mad.lo.u32 %r19, %r26, %r24, %r19;
    add.u32 %r19, %r19, 127;
    div.u32 %r19, %r19, 255;

    // Subtle 1px liquid-glass rim specular highlight (+32 top edge, +16 side/bottom edge)
    mov.u32 %r27, 0;
    setp.eq.u32 %p2, %r6, 0;
    sub.u32 %r26, %r1, 1;
    setp.eq.u32 %p3, %r7, 0;
    setp.eq.u32 %p4, %r7, %r26;
    or.pred %p3, %p3, %p4;
    setp.eq.u32 %p4, %r6, %r15;
    or.pred %p3, %p3, %p4;
    @%p3 mov.u32 %r27, 16;
    @%p2 mov.u32 %r27, 32;

    add.u32 %r17, %r17, %r27; min.u32 %r17, %r17, 255;
    add.u32 %r18, %r18, %r27; min.u32 %r18, %r18, 255;
    add.u32 %r19, %r19, %r27; min.u32 %r19, %r19, 255;

    shl.b32 %r18, %r18, 8;
    shl.b32 %r19, %r19, 16;
    or.b32 %r17, %r17, %r18;
    or.b32 %r17, %r17, %r19;

    ld.param.u32 %r8, [p_rx];
    ld.param.u32 %r9, [p_ry];
    ld.param.u32 %r11, [p_dst_pitch];
    add.u32 %r8, %r8, %r7;          // gx
    add.u32 %r9, %r9, %r6;          // gy
    mad.lo.u32 %r20, %r9, %r11, %r8;
    ld.param.u64 %rd5, [p_dst];
    mul.wide.u32 %rd3, %r20, 4;
    add.u64 %rd5, %rd5, %rd3;
    st.global.cs.u32 [%rd5], %r17;
DONE_V:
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

    # Verify & bench separable backdrop glass blur (800x500 panel, radius=8, BGRX8)
    d_scr = alloc(800 * 500 * 4)
    fh = gfn("ui_glass_blur_h")
    fv = gfn("ui_glass_blur_v_tint")
    rx, ry, rw, rh, rad = 160, 120, 800, 500, 8
    gxr = (rw * rh + 255) // 256
    tint = 0x00243044  # subtle cool slate glass tint in BGRX8
    alpha = 72
    for _ in range(5):
        launch(fh, gxr, 256, d_dst, d_scr, ctypes.c_uint32(rx), ctypes.c_uint32(ry), ctypes.c_uint32(rw), ctypes.c_uint32(rh), ctypes.c_uint32(w), ctypes.c_uint32(w), ctypes.c_uint32(rad))
        launch(fv, gxr, 256, d_scr, d_dst, ctypes.c_uint32(rx), ctypes.c_uint32(ry), ctypes.c_uint32(rw), ctypes.c_uint32(rh), ctypes.c_uint32(w), ctypes.c_uint32(rad), ctypes.c_uint32(tint), ctypes.c_uint32(alpha))
    chk(cu.cuCtxSynchronize(), "bw")
    t1 = time.perf_counter()
    for _ in range(100):
        launch(fh, gxr, 256, d_dst, d_scr, ctypes.c_uint32(rx), ctypes.c_uint32(ry), ctypes.c_uint32(rw), ctypes.c_uint32(rh), ctypes.c_uint32(w), ctypes.c_uint32(w), ctypes.c_uint32(rad))
        launch(fv, gxr, 256, d_scr, d_dst, ctypes.c_uint32(rx), ctypes.c_uint32(ry), ctypes.c_uint32(rw), ctypes.c_uint32(rh), ctypes.c_uint32(w), ctypes.c_uint32(rad), ctypes.c_uint32(tint), ctypes.c_uint32(alpha))
    chk(cu.cuCtxSynchronize(), "bb")
    bus = (time.perf_counter() - t1) * 1e6 / 100.0
    print(f"[BENCH] ui_glass_blur 800x500 r={rad} (H+V+tint+rim): {bus:.1f} us ({1e6/bus:.0f} FPS)")

    # Exact constant-color sanity check: solid 0x00204060 blurred + alpha=128 tint 0x00604020 -> 0x00404040
    solid_n = 16 * 16
    solid_in = (ctypes.c_uint32 * solid_n)(*([0x00204060] * solid_n))
    chk(cu.cuMemcpyHtoD_v2(d_dst, solid_in, solid_n * 4), "h2d_solid")
    launch(fh, 1, 256, d_dst, d_scr, ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(16), ctypes.c_uint32(16), ctypes.c_uint32(16), ctypes.c_uint32(16), ctypes.c_uint32(4))
    launch(fv, 1, 256, d_scr, d_dst, ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(16), ctypes.c_uint32(16), ctypes.c_uint32(16), ctypes.c_uint32(4), ctypes.c_uint32(0x00604020), ctypes.c_uint32(128))
    chk(cu.cuCtxSynchronize(), "solid_sync")
    solid_out = (ctypes.c_uint32 * solid_n)()
    chk(cu.cuMemcpyDtoH_v2(solid_out, d_dst, solid_n * 4), "d2h_solid")
    mid = solid_out[8 * 16 + 8]
    top = solid_out[0 * 16 + 8]
    assert mid == 0x00404040, f"expected interior 0x00404040, got {mid:#010x}"
    assert top == 0x00606060, f"expected top specular 0x00606060, got {top:#010x}"
    print(f"[OK] ui_glass_blur exact math check: interior={mid:#010x} top_rim={top:#010x}")

    cu.cuMemFree_v2(d_scr)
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
