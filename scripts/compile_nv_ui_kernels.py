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

// 4. ui_composite_rect(dst, dst_pitch_px, src, src_pitch_px, dst_x, dst_y, src_x, src_y, w, h, flags)
// Bit-exact GPU implementation of `cranos_runtime::compositor::composite_layer_rgba`.
// flags: bit 0 = translucent SrcOver blend, bit 1 = swap R/B channels (RGBA<->BGRA),
// 4. ui_composite_rect(...)
// Direct in-VRAM SrcOver (premultiplied or straight-alpha) / opaque copy with optional R/B swizzle.
// flags: bit 0 = translucent (SrcOver), bit 1 = swap_rb (RGBA <-> BGRA),
//        bit 2 = straight_alpha (0 = premultiplied, 1 = straight unpremultiplied RGBA),
//        bits 8..15 = opacity_u8 (0..=255).
// Launch: grid=div_ceil(w * h, 256), block=256.
.visible .entry ui_composite_rect(
    .param .u64 p_dst,
    .param .u32 p_dst_pitch,
    .param .u64 p_src,
    .param .u32 p_src_pitch,
    .param .u32 p_dst_x,
    .param .u32 p_dst_y,
    .param .u32 p_src_x,
    .param .u32 p_src_y,
    .param .u32 p_w,
    .param .u32 p_h,
    .param .u32 p_flags
)
.maxntid 256, 1, 1
{
    .reg .pred %p<7>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<6>;

    ld.param.u32 %r1, [p_w];
    ld.param.u32 %r2, [p_h];
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 8;
    mov.u32 %r4, %tid.x;
    add.u32 %r3, %r3, %r4;
    mul.lo.u32 %r5, %r1, %r2;
    setp.ge.u32 %p1, %r3, %r5;
    @%p1 bra DONE_COMP;

    ld.param.u32 %r6, [p_flags];
    bfe.u32 %r7, %r6, 8, 8;         // opacity_u8
    setp.eq.u32 %p1, %r7, 0;
    @%p1 bra DONE_COMP;

    div.u32 %r8, %r3, %r1;          // ly
    rem.u32 %r9, %r3, %r1;          // lx

    ld.param.u32 %r10, [p_src_x];
    ld.param.u32 %r11, [p_src_y];
    ld.param.u32 %r12, [p_src_pitch];
    add.u32 %r10, %r10, %r9;        // sx
    add.u32 %r11, %r11, %r8;        // sy
    mad.lo.u32 %r13, %r11, %r12, %r10;
    ld.param.u64 %rd1, [p_src];
    mul.wide.u32 %rd2, %r13, 4;
    add.u64 %rd1, %rd1, %rd2;
    ld.global.nc.u32 %r14, [%rd1];

    and.b32 %r15, %r14, 0xff;       // c0
    bfe.u32 %r16, %r14, 8, 8;       // c1
    bfe.u32 %r17, %r14, 16, 8;      // c2
    bfe.u32 %r18, %r14, 24, 8;      // c3 (alpha)

    // Optional R/B channel swap (bit 1)
    and.b32 %r19, %r6, 2;
    setp.ne.u32 %p2, %r19, 0;
    selp.u32 %r20, %r17, %r15, %p2; // new c0
    selp.u32 %r21, %r15, %r17, %p2; // new c2
    mov.u32 %r15, %r20;
    mov.u32 %r17, %r21;

    // blend = ((flags & 1) != 0) || (opacity < 255)
    and.b32 %r19, %r6, 1;
    setp.ne.u32 %p2, %r19, 0;
    setp.lt.u32 %p3, %r7, 255;
    or.pred %p4, %p2, %p3;          // blend

    // Compute dst pointer once
    ld.param.u32 %r22, [p_dst_x];
    ld.param.u32 %r23, [p_dst_y];
    ld.param.u32 %r24, [p_dst_pitch];
    add.u32 %r22, %r22, %r9;        // dx
    add.u32 %r23, %r23, %r8;        // dy
    mad.lo.u32 %r25, %r23, %r24, %r22;
    ld.param.u64 %rd3, [p_dst];
    mul.wide.u32 %rd4, %r25, 4;
    add.u64 %rd3, %rd3, %rd4;

    @!%p4 bra STORE_DIRECT;

    // bit 2 = straight_alpha (unpremultiplied RGBA from PixelsRenderer)
    and.b32 %r19, %r6, 4;
    setp.ne.u32 %p6, %r19, 0;
    @%p6 bra STRAIGHT_ALPHA;

    // Scale premultiplied channels by opacity when op < 255
    @!%p3 bra CHECK_ALPHA_PREMUL;
    mad.lo.u32 %r15, %r15, %r7, 127; div.u32 %r15, %r15, 255;
    mad.lo.u32 %r16, %r16, %r7, 127; div.u32 %r16, %r16, 255;
    mad.lo.u32 %r17, %r17, %r7, 127; div.u32 %r17, %r17, 255;
    mad.lo.u32 %r18, %r18, %r7, 127; div.u32 %r18, %r18, 255;

CHECK_ALPHA_PREMUL:
    setp.eq.u32 %p5, %r18, 0;
    @%p5 bra DONE_COMP;
    setp.eq.u32 %p5, %r18, 255;
    @%p5 bra STORE_DIRECT;

    // Premultiplied SrcOver: min(255, sc + (dc * (255 - sa) + 127) / 255)
    ld.global.u32 %r26, [%rd3];
    sub.u32 %r27, 255, %r18;        // inv

    and.b32 %r28, %r26, 0xff;
    mad.lo.u32 %r28, %r28, %r27, 127; div.u32 %r28, %r28, 255;
    add.u32 %r15, %r15, %r28; min.u32 %r15, %r15, 255;

    bfe.u32 %r28, %r26, 8, 8;
    mad.lo.u32 %r28, %r28, %r27, 127; div.u32 %r28, %r28, 255;
    add.u32 %r16, %r16, %r28; min.u32 %r16, %r16, 255;

    bfe.u32 %r28, %r26, 16, 8;
    mad.lo.u32 %r28, %r28, %r27, 127; div.u32 %r28, %r28, 255;
    add.u32 %r17, %r17, %r28; min.u32 %r17, %r17, 255;

    bfe.u32 %r28, %r26, 24, 8;
    mad.lo.u32 %r28, %r28, %r27, 127; div.u32 %r28, %r28, 255;
    add.u32 %r18, %r18, %r28; min.u32 %r18, %r18, 255;
    bra STORE_DIRECT;

STRAIGHT_ALPHA:
    // Scale ONLY alpha by opacity when op < 255
    @!%p3 bra CHECK_ALPHA_STRAIGHT;
    mad.lo.u32 %r18, %r18, %r7, 127; div.u32 %r18, %r18, 255;

CHECK_ALPHA_STRAIGHT:
    setp.eq.u32 %p5, %r18, 0;
    @%p5 bra DONE_COMP;
    setp.eq.u32 %p5, %r18, 255;
    @%p5 bra STORE_DIRECT;

    // Straight-alpha SrcOver matching `fb/blend.rs::blend_rgba_px`:
    // out_c = (src_c * sa + dst_c * (255 - sa) + 127) / 255
    ld.global.u32 %r26, [%rd3];
    sub.u32 %r27, 255, %r18;        // inv

    and.b32 %r28, %r26, 0xff;
    mul.lo.u32 %r15, %r15, %r18;
    mad.lo.u32 %r15, %r28, %r27, %r15;
    add.u32 %r15, %r15, 127; div.u32 %r15, %r15, 255;

    bfe.u32 %r28, %r26, 8, 8;
    mul.lo.u32 %r16, %r16, %r18;
    mad.lo.u32 %r16, %r28, %r27, %r16;
    add.u32 %r16, %r16, 127; div.u32 %r16, %r16, 255;

    bfe.u32 %r28, %r26, 16, 8;
    mul.lo.u32 %r17, %r17, %r18;
    mad.lo.u32 %r17, %r28, %r27, %r17;
    add.u32 %r17, %r17, 127; div.u32 %r17, %r17, 255;

    bfe.u32 %r28, %r26, 24, 8;
    mad.lo.u32 %r28, %r28, %r27, 127; div.u32 %r28, %r28, 255;
    add.u32 %r18, %r18, %r28; min.u32 %r18, %r18, 255;

STORE_DIRECT:
    shl.b32 %r16, %r16, 8;
    shl.b32 %r17, %r17, 16;
    shl.b32 %r18, %r18, 24;
    or.b32 %r15, %r15, %r16;
    or.b32 %r15, %r15, %r17;
    or.b32 %r15, %r15, %r18;
    st.global.u32 [%rd3], %r15;
DONE_COMP:
    ret;
}

// 5. ui_frost_box_h(src, src_pitch, dst, dst_pitch, rx, ry, vw, hh, bound_x0, bound_x1, radius)
// Bit-exact horizontal box average matching `cranos_runtime::compositor::frost_backdrop_rgba`.
// Launch: grid=div_ceil(vw * hh, 256), block=256.
.visible .entry ui_frost_box_h(
    .param .u64 p_src,
    .param .u32 p_src_pitch,
    .param .u64 p_dst,
    .param .u32 p_dst_pitch,
    .param .u32 p_rx,
    .param .u32 p_ry,
    .param .u32 p_vw,
    .param .u32 p_hh,
    .param .u32 p_bx0,
    .param .u32 p_bx1,
    .param .u32 p_radius
)
.maxntid 256, 1, 1
{
    .reg .pred %p<4>;
    .reg .b32 %r<28>;
    .reg .s32 %s<8>;
    .reg .b64 %rd<6>;

    ld.param.u32 %r1, [p_vw];
    ld.param.u32 %r2, [p_hh];
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 8;
    mov.u32 %r4, %tid.x;
    add.u32 %r3, %r3, %r4;
    mul.lo.u32 %r5, %r1, %r2;
    setp.ge.u32 %p1, %r3, %r5;
    @%p1 bra DONE_FH;

    div.u32 %r6, %r3, %r1;          // hrow
    rem.u32 %r7, %r3, %r1;          // col

    ld.param.u32 %r8, [p_rx];
    ld.param.u32 %r9, [p_ry];
    ld.param.u32 %r10, [p_src_pitch];
    ld.param.u32 %r11, [p_bx0];
    ld.param.u32 %r12, [p_bx1];
    ld.param.u32 %r13, [p_radius];

    add.u32 %r14, %r8, %r7;         // gx = rx + col
    add.u32 %r15, %r9, %r6;         // gy = ry + hrow

    sub.s32 %s1, %r14, %r13;        // x0 = max(bx0, gx - r)
    max.s32 %s1, %s1, %r11;
    add.s32 %s2, %r14, %r13;
    add.s32 %s2, %s2, 1;
    min.s32 %s2, %s2, %r12;         // x1 = min(bx1, gx + r + 1)
    sub.u32 %r16, %s2, %s1;         // cnt

    ld.param.u64 %rd1, [p_src];
    mul.lo.u32 %r17, %r15, %r10;
    mul.wide.u32 %rd2, %r17, 4;
    add.u64 %rd1, %rd1, %rd2;       // row base

    mov.u32 %r18, 0;                // acc0
    mov.u32 %r19, 0;                // acc1
    mov.u32 %r20, 0;                // acc2
    mov.u32 %r21, 0;                // acc3

LOOP_FH:
    setp.ge.s32 %p2, %s1, %s2;
    @%p2 bra END_FH;
    mul.wide.u32 %rd3, %s1, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.nc.u32 %r22, [%rd4];
    and.b32 %r23, %r22, 0xff; add.u32 %r18, %r18, %r23;
    bfe.u32 %r23, %r22, 8, 8; add.u32 %r19, %r19, %r23;
    bfe.u32 %r23, %r22, 16, 8; add.u32 %r20, %r20, %r23;
    bfe.u32 %r23, %r22, 24, 8; add.u32 %r21, %r21, %r23;
    add.s32 %s1, %s1, 1;
    bra LOOP_FH;

END_FH:
    shr.u32 %r24, %r16, 1;          // half
    add.u32 %r18, %r18, %r24; div.u32 %r18, %r18, %r16;
    add.u32 %r19, %r19, %r24; div.u32 %r19, %r19, %r16;
    add.u32 %r20, %r20, %r24; div.u32 %r20, %r20, %r16;
    add.u32 %r21, %r21, %r24; div.u32 %r21, %r21, %r16;

    shl.b32 %r19, %r19, 8;
    shl.b32 %r20, %r20, 16;
    shl.b32 %r21, %r21, 24;
    or.b32 %r18, %r18, %r19;
    or.b32 %r18, %r18, %r20;
    or.b32 %r18, %r18, %r21;

    ld.param.u32 %r25, [p_dst_pitch];
    mad.lo.u32 %r26, %r6, %r25, %r7;
    ld.param.u64 %rd5, [p_dst];
    mul.wide.u32 %rd3, %r26, 4;
    add.u64 %rd5, %rd5, %rd3;
    st.global.u32 [%rd5], %r18;
DONE_FH:
    ret;
}

// 6. ui_frost_box_v_masked(hsrc, hsrc_pitch, mask, mask_pitch, dst, dst_pitch,
//                          dst_x, dst_y, mask_x, mask_y, vw, vh, hy0, by0, by1, radius, opacity)
// Bit-exact vertical box average written ONLY where mask effective alpha is in 1..=254.
// Launch: grid=div_ceil(vw * vh, 256), block=256.
.visible .entry ui_frost_box_v_masked(
    .param .u64 p_hsrc,
    .param .u32 p_hsrc_pitch,
    .param .u64 p_mask,
    .param .u32 p_mask_pitch,
    .param .u64 p_dst,
    .param .u32 p_dst_pitch,
    .param .u32 p_dst_x,
    .param .u32 p_dst_y,
    .param .u32 p_mask_x,
    .param .u32 p_mask_y,
    .param .u32 p_vw,
    .param .u32 p_vh,
    .param .u32 p_hy0,
    .param .u32 p_by0,
    .param .u32 p_by1,
    .param .u32 p_radius,
    .param .u32 p_opacity
)
.maxntid 256, 1, 1
{
    .reg .pred %p<5>;
    .reg .b32 %r<32>;
    .reg .s32 %s<8>;
    .reg .b64 %rd<6>;

    ld.param.u32 %r1, [p_vw];
    ld.param.u32 %r2, [p_vh];
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 8;
    mov.u32 %r4, %tid.x;
    add.u32 %r3, %r3, %r4;
    mul.lo.u32 %r5, %r1, %r2;
    setp.ge.u32 %p1, %r3, %r5;
    @%p1 bra DONE_FV;

    div.u32 %r6, %r3, %r1;          // row
    rem.u32 %r7, %r3, %r1;          // col

    // Check translucent alpha mask first: skip opaque (255) & transparent (0) pixels!
    ld.param.u32 %r8, [p_mask_x];
    ld.param.u32 %r9, [p_mask_y];
    ld.param.u32 %r10, [p_mask_pitch];
    add.u32 %r8, %r8, %r7;
    add.u32 %r9, %r9, %r6;
    mad.lo.u32 %r11, %r9, %r10, %r8;
    ld.param.u64 %rd1, [p_mask];
    mul.wide.u32 %rd2, %r11, 4;
    add.u64 %rd1, %rd1, %rd2;
    ld.global.nc.u32 %r12, [%rd1];
    bfe.u32 %r12, %r12, 24, 8;      // raw_a

    ld.param.u32 %r13, [p_opacity];
    setp.lt.u32 %p2, %r13, 255;
    @!%p2 bra CHECK_EFF_A;
    mad.lo.u32 %r12, %r12, %r13, 127;
    div.u32 %r12, %r12, 255;

CHECK_EFF_A:
    setp.eq.u32 %p3, %r12, 0;
    setp.eq.u32 %p4, %r12, 255;
    or.pred %p3, %p3, %p4;
    @%p3 bra DONE_FV;

    ld.param.u32 %r14, [p_dst_y];
    add.u32 %r14, %r14, %r6;        // gy = dst_y + row
    ld.param.u32 %r15, [p_radius];
    ld.param.u32 %r16, [p_by0];
    ld.param.u32 %r17, [p_by1];
    ld.param.u32 %r27, [p_hy0];

    sub.s32 %s1, %r14, %r15;
    max.s32 %s1, %s1, %r16;
    add.s32 %s2, %r14, %r15;
    add.s32 %s2, %s2, 1;
    min.s32 %s2, %s2, %r17;
    sub.s32 %s1, %s1, %r27;         // vy0 = y0 - hy0
    sub.s32 %s2, %s2, %r27;         // vy1 = y1 - hy0
    sub.u32 %r18, %s2, %s1;         // cnt

    ld.param.u64 %rd3, [p_hsrc];
    ld.param.u32 %r19, [p_hsrc_pitch];
    mov.u32 %r20, 0;                // acc0
    mov.u32 %r21, 0;                // acc1
    mov.u32 %r22, 0;                // acc2
    mov.u32 %r23, 0;                // acc3

LOOP_FV:
    setp.ge.s32 %p2, %s1, %s2;
    @%p2 bra END_FV;
    mad.lo.u32 %r24, %s1, %r19, %r7;
    mul.wide.u32 %rd4, %r24, 4;
    add.u64 %rd5, %rd3, %rd4;
    ld.global.nc.u32 %r25, [%rd5];
    and.b32 %r26, %r25, 0xff; add.u32 %r20, %r20, %r26;
    bfe.u32 %r26, %r25, 8, 8; add.u32 %r21, %r21, %r26;
    bfe.u32 %r26, %r25, 16, 8; add.u32 %r22, %r22, %r26;
    bfe.u32 %r26, %r25, 24, 8; add.u32 %r23, %r23, %r26;
    add.s32 %s1, %s1, 1;
    bra LOOP_FV;

END_FV:
    shr.u32 %r26, %r18, 1;          // half
    add.u32 %r20, %r20, %r26; div.u32 %r20, %r20, %r18;
    add.u32 %r21, %r21, %r26; div.u32 %r21, %r21, %r18;
    add.u32 %r22, %r22, %r26; div.u32 %r22, %r22, %r18;
    add.u32 %r23, %r23, %r26; div.u32 %r23, %r23, %r18;

    shl.b32 %r21, %r21, 8;
    shl.b32 %r22, %r22, 16;
    shl.b32 %r23, %r23, 24;
    or.b32 %r20, %r20, %r21;
    or.b32 %r20, %r20, %r22;
    or.b32 %r20, %r20, %r23;

    ld.param.u32 %r28, [p_dst_x];
    ld.param.u32 %r29, [p_dst_pitch];
    add.u32 %r28, %r28, %r7;        // gx = dst_x + col
    mad.lo.u32 %r30, %r14, %r29, %r28;
    ld.param.u64 %rd1, [p_dst];
    mul.wide.u32 %rd2, %r30, 4;
    add.u64 %rd1, %rd1, %rd2;
    st.global.u32 [%rd1], %r20;
DONE_FV:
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

    # Verify ui_composite_rect exact premultiplied SrcOver + R/B swizzle + opacity math
    fc = gfn("ui_composite_rect")
    d_csrc = alloc(16 * 16 * 4)
    d_cdst = alloc(16 * 16 * 4)
    # dst = [20, 40, 60, 255] (0xff3c2814), src RGBA = [100, 140, 150, 160] (0xa0968c64)
    # flags = blend(1) | swap_rb(2) | (op=220 << 8):
    # swapped src = [150, 140, 100, 160]; scaled by 220/255 ->
    #   s0 = (150*220+127)//255 = 129, s1 = (140*220+127)//255 = 121,
    #   s2 = (100*220+127)//255 = 86,  sa = (160*220+127)//255 = 138, inv = 117
    # out:
    #   o0 = 129 + (20*117+127)//255 = 138
    #   o1 = 121 + (40*117+127)//255 = 139
    #   o2 = 86  + (60*117+127)//255 = 114
    #   o3 = 138 + (255*117+127)//255 = 255
    cdst_in = (ctypes.c_uint32 * (16 * 16))(*([0xFF3C2814] * (16 * 16)))
    csrc_in = (ctypes.c_uint32 * (16 * 16))(*([0xA0968C64] * (16 * 16)))
    chk(cu.cuMemcpyHtoD_v2(d_cdst, cdst_in, 16 * 16 * 4), "h2d_cdst")
    chk(cu.cuMemcpyHtoD_v2(d_csrc, csrc_in, 16 * 16 * 4), "h2d_csrc")
    flags = 1 | 2 | (220 << 8)
    launch(
        fc, 1, 256,
        d_cdst, ctypes.c_uint32(16), d_csrc, ctypes.c_uint32(16),
        ctypes.c_uint32(2), ctypes.c_uint32(3), ctypes.c_uint32(0), ctypes.c_uint32(0),
        ctypes.c_uint32(8), ctypes.c_uint32(8), ctypes.c_uint32(flags),
    )
    chk(cu.cuCtxSynchronize(), "comp_sync")
    cdst_out = (ctypes.c_uint32 * (16 * 16))()
    chk(cu.cuMemcpyDtoH_v2(cdst_out, d_cdst, 16 * 16 * 4), "d2h_cdst")
    exp_px = 138 | (139 << 8) | (114 << 16) | (255 << 24)
    assert cdst_out[3 * 16 + 2] == exp_px, f"expected {exp_px:#010x}, got {cdst_out[3*16+2]:#010x}"
    assert cdst_out[0] == 0xFF3C2814, "outside clipped rect must remain untouched"
    print(f"[OK] ui_composite_rect bit-exact premul SrcOver+swap_rb+opacity verified: {cdst_out[3*16+2]:#010x}")

    # Verify straight-alpha SrcOver (flags bit 2 = 4) matching `fb/blend.rs::blend_rgba_px`,
    # including low-alpha anti-aliased rounded corner (a=15, src=200 over dst=10 -> 21, never 209!)
    sa_dst_in = (ctypes.c_uint32 * (16 * 16))(*([0xFF3C2814] * (16 * 16)))
    sa_src_in = (ctypes.c_uint32 * (16 * 16))(*([0x80968C64] * (16 * 16)))
    sa_dst_in[4 * 16 + 3] = 0xFF0A0A0A
    sa_src_in[1 * 16 + 1] = 0x0FC8C8C8  # a=15, RGB=200
    chk(cu.cuMemcpyHtoD_v2(d_cdst, sa_dst_in, 16 * 16 * 4), "h2d_sadst")
    chk(cu.cuMemcpyHtoD_v2(d_csrc, sa_src_in, 16 * 16 * 4), "h2d_sasrc")
    sa_flags = 1 | 2 | 4 | (255 << 8)
    launch(
        fc, 1, 256,
        d_cdst, ctypes.c_uint32(16), d_csrc, ctypes.c_uint32(16),
        ctypes.c_uint32(2), ctypes.c_uint32(3), ctypes.c_uint32(0), ctypes.c_uint32(0),
        ctypes.c_uint32(8), ctypes.c_uint32(8), ctypes.c_uint32(sa_flags),
    )
    chk(cu.cuCtxSynchronize(), "sa_comp_sync")
    chk(cu.cuMemcpyDtoH_v2(cdst_out, d_cdst, 16 * 16 * 4), "d2h_sadst")
    # dst=[20,40,60], swapped src=[150,140,100], a=128, inv=127 -> [85, 90, 80, 255]
    exp_sa = 85 | (90 << 8) | (80 << 16) | (255 << 24)
    exp_aa = 21 | (21 << 8) | (21 << 16) | (255 << 24)
    assert cdst_out[3 * 16 + 2] == exp_sa, f"straight-alpha expected {exp_sa:#010x}, got {cdst_out[3*16+2]:#010x}"
    assert cdst_out[4 * 16 + 3] == exp_aa, f"AA corner expected {exp_aa:#010x}, got {cdst_out[4*16+3]:#010x}"
    print(f"[OK] ui_composite_rect bit-exact straight-alpha verified: mid={cdst_out[3*16+2]:#010x} aa={cdst_out[4*16+3]:#010x}")

    # Verify ui_frost_box_h + ui_frost_box_v_masked on 1-pixel impulse outside glass edge
    ffh = gfn("ui_frost_box_h")
    ffv = gfn("ui_frost_box_v_masked")
    f_in = (ctypes.c_uint32 * (16 * 16))(*([0xFF000000] * (16 * 16)))
    f_in[8 * 16 + 7] = 0xFF0000FF  # impulse at (7, 8) just outside glass edge x=8!
    f_mask = (ctypes.c_uint32 * (16 * 16))(*([0x80202020] * (16 * 16)))  # translucent alpha=128
    chk(cu.cuMemcpyHtoD_v2(d_cdst, f_in, 16 * 16 * 4), "h2d_frost_in")
    chk(cu.cuMemcpyHtoD_v2(d_csrc, f_mask, 16 * 16 * 4), "h2d_frost_mask")
    launch(
        ffh, 1, 256,
        d_cdst, ctypes.c_uint32(16), d_scr, ctypes.c_uint32(8),
        ctypes.c_uint32(8), ctypes.c_uint32(4), ctypes.c_uint32(8), ctypes.c_uint32(9),
        ctypes.c_uint32(0), ctypes.c_uint32(16), ctypes.c_uint32(2),
    )
    launch(
        ffv, 1, 256,
        d_scr, ctypes.c_uint32(8), d_csrc, ctypes.c_uint32(16), d_cdst, ctypes.c_uint32(16),
        ctypes.c_uint32(8), ctypes.c_uint32(6), ctypes.c_uint32(0), ctypes.c_uint32(0),
        ctypes.c_uint32(8), ctypes.c_uint32(5), ctypes.c_uint32(4),
        ctypes.c_uint32(0), ctypes.c_uint32(16), ctypes.c_uint32(2), ctypes.c_uint32(255),
    )
    chk(cu.cuCtxSynchronize(), "frost_sync")
    f_out = (ctypes.c_uint32 * (16 * 16))()
    chk(cu.cuMemcpyDtoH_v2(f_out, d_cdst, 16 * 16 * 4), "d2h_frost")
    # At (8, 8): H avg of [6,7,8,9,10] = (255 + 2) // 5 = 51; V avg of 5 rows with 1 non-zero = (51 + 2) // 5 = 10
    assert (f_out[8 * 16 + 8] & 0xFF) == 10, f"expected frost channel=10 at (8,8), got {f_out[8*16+8]:#010x}"
    print(f"[OK] ui_frost_box_h + ui_frost_box_v_masked bit-exact edge impulse verified: {f_out[8*16+8]:#010x}")

    # Bench 1920x1080 full-screen ui_composite_rect
    d_fs_src = alloc(fb_b)
    for _ in range(5):
        launch(fc, gx, 256, d_dst, ctypes.c_uint32(w), d_fs_src, ctypes.c_uint32(w),
               ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0),
               ctypes.c_uint32(w), ctypes.c_uint32(h), ctypes.c_uint32(1 | (255 << 8)))
    chk(cu.cuCtxSynchronize(), "cw")
    tc = time.perf_counter()
    for _ in range(100):
        launch(fc, gx, 256, d_dst, ctypes.c_uint32(w), d_fs_src, ctypes.c_uint32(w),
               ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0),
               ctypes.c_uint32(w), ctypes.c_uint32(h), ctypes.c_uint32(1 | (255 << 8)))
    chk(cu.cuCtxSynchronize(), "cb")
    cus = (time.perf_counter() - tc) * 1e6 / 100.0
    print(f"[BENCH] ui_composite_rect 1920x1080 SrcOver: {cus:.1f} us ({1e6/cus:.0f} FPS)")

    cu.cuMemFree_v2(d_fs_src)
    cu.cuMemFree_v2(d_csrc)
    cu.cuMemFree_v2(d_cdst)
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
