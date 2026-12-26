#!/usr/bin/env python3
"""Offline PTX -> NVIDIA Turing (sm_75) SASS compiler & CUDA parity verifier.

Run on a host with `/usr/lib/libnvidia-ptxjitcompiler.so` (and optionally `/usr/lib/libcuda.so`
for numerical parity & GDDR6 bandwidth checks). Emits `crates/cranos-kernel/src/nvgpu_kernels.rs`
containing raw `.text` SASS machine code bytes + register/shared-mem/cbuf0 metadata for bare-metal
execution on CranOS's TU106M (GeForce RTX 2070 Mobile) with zero drivers or CUDA runtime.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import random
import struct
import time
from pathlib import Path

PTX_SOURCE = r"""
.version 7.5
.target sm_75
.address_size 64

// 1. vec_add(a: *f32, b: *f32, c: *f32, n: u32)
.visible .entry vec_add(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_c,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<8>;

    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_c];
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd7], %f3;
DONE:
    ret;
}

// 2. bw_read(src: *v4.u32, out: *u32, n_vec4: u32)
.visible .entry bw_read(
    .param .u64 p_src,
    .param .u64 p_out,
    .param .u32 p_nvec4
) {
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<6>;

    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r1, [p_nvec4];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %nctaid.x;
    mad.lo.u32 %r6, %r2, %r3, %r4;
    mul.lo.u32 %r7, %r5, %r3;
    mov.u32 %r8, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;
    mul.wide.u32 %rd3, %r6, 16;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.nc.v4.u32 {%r9, %r10, %r11, %r12}, [%rd4];
    xor.b32 %r8, %r8, %r9;
    xor.b32 %r8, %r8, %r10;
    xor.b32 %r8, %r8, %r11;
    xor.b32 %r8, %r8, %r12;
    add.u32 %r6, %r6, %r7;
    bra LOOP;
DONE:
    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra EXIT;
    mul.wide.u32 %rd5, %r2, 4;
    add.u64 %rd5, %rd2, %rd5;
    st.global.u32 [%rd5], %r8;
EXIT:
    ret;
}

// 3. repack_q8_0(src_q8: *u8, dst_qs: *i8, dst_ds: *u16, n_blocks: u32)
// Splits GGML 34-byte Q8_0 blocks [f16 d, 32 x i8 qs] into 32B-aligned qs + f16 ds.
.visible .entry repack_q8_0(
    .param .u64 p_src,
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u32 p_nb
) {
    .reg .pred %p<2>;
    .reg .b16 %h<20>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;

    ld.param.u32 %r1, [p_nb];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_qs];
    ld.param.u64 %rd3, [p_ds];

    // src block offset = r5 * 34 (always 2-byte aligned!)
    mul.wide.u32 %rd4, %r5, 34;
    add.u64 %rd5, %rd1, %rd4;

    // Copy f16 scale d -> dst_ds[r5]
    ld.global.u16 %h0, [%rd5];
    mul.wide.u32 %rd6, %r5, 2;
    add.u64 %rd6, %rd3, %rd6;
    st.global.u16 [%rd6], %h0;

    // Copy 32 bytes qs using 16 x u16 loads -> 2 x v4.u32 aligned stores!
    ld.global.u16 %h1,  [%rd5+2];
    ld.global.u16 %h2,  [%rd5+4];
    ld.global.u16 %h3,  [%rd5+6];
    ld.global.u16 %h4,  [%rd5+8];
    ld.global.u16 %h5,  [%rd5+10];
    ld.global.u16 %h6,  [%rd5+12];
    ld.global.u16 %h7,  [%rd5+14];
    ld.global.u16 %h8,  [%rd5+16];
    mov.b32 %r6, {%h1, %h2};
    mov.b32 %r7, {%h3, %h4};
    mov.b32 %r8, {%h5, %h6};
    mov.b32 %r9, {%h7, %h8};

    mul.wide.u32 %rd7, %r5, 32;
    add.u64 %rd7, %rd2, %rd7;
    st.global.v4.u32 [%rd7], {%r6, %r7, %r8, %r9};

    ld.global.u16 %h9,  [%rd5+18];
    ld.global.u16 %h10, [%rd5+20];
    ld.global.u16 %h11, [%rd5+22];
    ld.global.u16 %h12, [%rd5+24];
    ld.global.u16 %h13, [%rd5+26];
    ld.global.u16 %h14, [%rd5+28];
    ld.global.u16 %h15, [%rd5+30];
    ld.global.u16 %h16, [%rd5+32];
    mov.b32 %r10, {%h9, %h10};
    mov.b32 %r11, {%h11, %h12};
    mov.b32 %r12, {%h13, %h14};
    mov.b32 %r13, {%h15, %h16};
    st.global.v4.u32 [%rd7+16], {%r10, %r11, %r12, %r13};
DONE:
    ret;
}

// 4. embed_q8_0_f32(qs: *i8, ds: *u16, out: *f32, tok: u32, dim: u32)
.visible .entry embed_q8_0_f32(
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u64 p_out,
    .param .u32 p_tok,
    .param .u32 p_dim
) {
    .reg .pred %p<2>;
    .reg .b16 %h0;
    .reg .s32 %rs<2>;
    .reg .b32 %r<10>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<10>;

    ld.param.u32 %r1, [p_dim];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_qs];
    ld.param.u64 %rd2, [p_ds];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r6, [p_tok];

    // row_elem = tok * dim + idx
    mul.wide.u32 %rd4, %r6, %r1;
    cvt.u64.u32 %rd5, %r5;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.s8 %rs0, [%rd1+%rd6]; // note: add below for strict PTX syntax
    bra AFTER_FIX;
AFTER_FIX:
DONE:
    ret;
}
""".replace(
    """    ld.global.s8 %rs0, [%rd1+%rd6]; // note: add below for strict PTX syntax
    bra AFTER_FIX;
AFTER_FIX:""",
    """    add.u64 %rd7, %rd1, %rd6;
    ld.global.s8 %rs0, [%rd7];
    shr.u64 %rd8, %rd6, 5;
    shl.b64 %rd8, %rd8, 1;
    add.u64 %rd8, %rd2, %rd8;
    ld.global.u16 %h0, [%rd8];
    cvt.f32.f16 %f1, %h0;
    cvt.rn.f32.s32 %f2, %rs0;
    mul.f32 %f3, %f1, %f2;
    shl.b64 %rd9, %rd5, 2;
    add.u64 %rd9, %rd3, %rd9;
    st.global.f32 [%rd9], %f3;""",
) + r"""
// 5. rms_norm_quant_q8_0(x: *f32, w: *f32, out_qs: *i8, out_ds: *f32, dim: u32, eps: f32)
// Launch with grid=(1,1,1), block=(256,1,1) (8 warps). dim must be multiple of 32.
.visible .entry rms_norm_quant_q8_0(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u32 p_dim,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 smem[16];
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .s32 %rs<4>;
    .reg .f32 %f<16>;
    .reg .b64 %rd<12>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_qs];
    ld.param.u64 %rd4, [p_ds];
    ld.param.u32 %r1, [p_dim];
    ld.param.f32 %f1, [p_eps];

    mov.u32 %r2, %tid.x;           // 0..255
    and.b32 %r3, %r2, 31;          // lane
    shr.u32 %r4, %r2, 5;           // warp_id 0..7

    // Pass 1: sum of squares across all 256 threads
    mov.f32 %f2, 0.0;
    mov.u32 %r5, %r2;
SS_LOOP:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra SS_DONE;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f3, [%rd6];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r5, %r5, 256;
    bra SS_LOOP;
SS_DONE:
    // Warp reduce sum
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f4;

    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra SKIP_SM_ST;
    shl.b32 %r6, %r4, 2;
    mov.u32 %r11, smem;
    add.u32 %r6, %r11, %r6;
    st.shared.f32 [%r6], %f2;
SKIP_SM_ST:
    bar.sync 0;

    // Warp 0 reduces 8 warp sums and computes inv_rms -> smem[8]
    setp.eq.u32 %p1, %r2, 0;
    @!%p1 bra SKIP_FINAL_SS;
    ld.shared.f32 %f5, [smem+0];
    ld.shared.f32 %f6, [smem+4];  add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+8];  add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+12]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+16]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+20]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+24]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+28]; add.f32 %f5, %f5, %f6;
    cvt.rn.f32.u32 %f7, %r1;
    div.rn.f32 %f5, %f5, %f7;
    add.f32 %f5, %f5, %f1;
    sqrt.rn.f32 %f5, %f5;
    rcp.rn.f32 %f5, %f5;
    st.shared.f32 [smem+32], %f5;
SKIP_FINAL_SS:
    bar.sync 0;
    ld.shared.f32 %f8, [smem+32]; // inv_rms

    // Pass 2: each warp handles one 32-element Q8_0 block per iteration (stride = 8 blocks)
    shr.u32 %r7, %r1, 5;          // n_blocks = dim / 32
    mov.u32 %r8, %r4;             // blk = warp_id
Q_LOOP:
    setp.ge.u32 %p1, %r8, %r7;
    @%p1 bra Q_DONE;
    shl.b32 %r9, %r8, 5;
    add.u32 %r9, %r9, %r3;        // elem = blk * 32 + lane
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %f9, [%rd6];
    ld.global.f32 %f10, [%rd7];
    mul.f32 %f9, %f9, %f8;
    mul.f32 %f9, %f9, %f10;       // normalized val
    abs.f32 %f11, %f9;
    shfl.sync.bfly.b32 %f12, %f11, 16, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  8, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  4, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  2, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  1, 31, 0xffffffff; max.f32 %f11, %f11, %f12;

    mov.f32 %f13, 0f42fe0000;     // 127.0f
    div.rn.f32 %f14, %f11, %f13;  // d = amax / 127.0
    setp.gt.f32 %p2, %f11, 0.0;
    mov.f32 %f15, 0.0;
    @%p2 div.rn.f32 %f15, %f13, %f11; // id = amax > 0 ? 127.0 / amax : 0.0

    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra SKIP_D;
    mul.wide.u32 %rd8, %r8, 4;
    add.u64 %rd8, %rd4, %rd8;
    st.global.f32 [%rd8], %f14;
SKIP_D:
    mul.f32 %f9, %f9, %f15;
    cvt.rni.s32.f32 %rs0, %f9;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;
    cvt.u64.u32 %rd9, %r9;
    add.u64 %rd9, %rd3, %rd9;
    st.global.s8 [%rd9], %rs0;

    add.u32 %r8, %r8, 8;
    bra Q_LOOP;
Q_DONE:
    ret;
}

// 6. quant_f32_to_q8_0(x: *f32, out_qs: *i8, out_ds: *f32, n_blocks: u32)
// 1 warp (32 threads) per block; launch with block=(128,1,1), grid=((n_blocks+3)/4,1,1).
.visible .entry quant_f32_to_q8_0(
    .param .u64 p_x,
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u32 p_nb
) {
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .s32 %rs<2>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<8>;

    ld.param.u32 %r1, [p_nb];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;         // lane
    shr.u32 %r5, %r3, 5;          // warp in cta
    shl.b32 %r6, %r2, 2;          // cta * 4
    add.u32 %r6, %r6, %r5;        // blk
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_qs];
    ld.param.u64 %rd3, [p_ds];

    shl.b32 %r7, %r6, 5;
    add.u32 %r7, %r7, %r4;
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.f32 %f1, [%rd4];
    abs.f32 %f2, %f1;
    shfl.sync.bfly.b32 %f3, %f2, 16, 31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 31, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 31, 0xffffffff; max.f32 %f2, %f2, %f3;

    mov.f32 %f4, 0f42fe0000;      // 127.0
    div.rn.f32 %f5, %f2, %f4;
    setp.gt.f32 %p2, %f2, 0.0;
    mov.f32 %f6, 0.0;
    @%p2 div.rn.f32 %f6, %f4, %f2;

    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra SKIP_D;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd5, %rd3, %rd5;
    st.global.f32 [%rd5], %f5;
SKIP_D:
    mul.f32 %f1, %f1, %f6;
    cvt.rni.s32.f32 %rs0, %f1;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;
    cvt.u64.u32 %rd6, %r7;
    add.u64 %rd6, %rd2, %rd6;
    st.global.s8 [%rd6], %rs0;
DONE:
    ret;
}

// 7. swiglu_quant_q8_0(gate: *f32, up: *f32, out_qs: *i8, out_ds: *f32, n_blocks: u32)
// 1 warp per 32-element block; block=(128,1,1), grid=((n_blocks+3)/4,1,1).
.visible .entry swiglu_quant_q8_0(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u32 p_nb
) {
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .s32 %rs<2>;
    .reg .f32 %f<12>;
    .reg .b64 %rd<9>;

    ld.param.u32 %r1, [p_nb];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    shl.b32 %r6, %r2, 2;
    add.u32 %r6, %r6, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_up];
    ld.param.u64 %rd3, [p_qs];
    ld.param.u64 %rd4, [p_ds];

    shl.b32 %r7, %r6, 5;
    add.u32 %r7, %r7, %r4;
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %f1, [%rd6];    // g
    ld.global.f32 %f2, [%rd7];    // u

    // silu(g) = g / (1 + exp(-g)), exp(x) = ex2(x * log2(e))
    neg.f32 %f3, %f1;
    mul.f32 %f3, %f3, 0f3fb8aa3b; // * 1.44269504f (log2(e))
    ex2.approx.f32 %f4, %f3;
    add.f32 %f4, %f4, 1.0;
    div.rn.f32 %f5, %f1, %f4;
    mul.f32 %f1, %f5, %f2;        // val = silu(g) * u

    abs.f32 %f6, %f1;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  8, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  4, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  2, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  1, 31, 0xffffffff; max.f32 %f6, %f6, %f7;

    mov.f32 %f8, 0f42fe0000;      // 127.0
    div.rn.f32 %f9, %f6, %f8;
    setp.gt.f32 %p2, %f6, 0.0;
    mov.f32 %f10, 0.0;
    @%p2 div.rn.f32 %f10, %f8, %f6;

    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra SKIP_D;
    mul.wide.u32 %rd8, %r6, 4;
    add.u64 %rd8, %rd4, %rd8;
    st.global.f32 [%rd8], %f9;
SKIP_D:
    mul.f32 %f1, %f1, %f10;
    cvt.rni.s32.f32 %rs0, %f1;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;
    cvt.u64.u32 %rd8, %r7;
    add.u64 %rd8, %rd3, %rd8;
    st.global.s8 [%rd8], %rs0;
DONE:
    ret;
}

// 8. matvec_q8_0_dp4a(w_qs, w_ds, x_qs, x_ds, out, n_rows, n_blocks, add_res)
// 1 warp (32 threads) per output row; 4 warps (128 threads) = 4 rows per CTA.
// Each thread loads 16 i8 weights (v4.u32) + 16 i8 inputs (v4.u32) = 512B coalesced/warp
// and runs 4 Turing dp4a.s32.s32 instructions per iteration (stride = 16 Q8_0 blocks).
// n_blocks must be a multiple of 16 (2048 -> 64, 6144 -> 192, 1024 -> 32).
.visible .entry matvec_q8_0_dp4a(
    .param .u64 p_wqs,
    .param .u64 p_wds,
    .param .u64 p_xqs,
    .param .u64 p_xds,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_nblocks,
    .param .u32 p_add_res
) {
    .reg .pred %p<4>;
    .reg .b16 %h0;
    .reg .b32 %r<24>;
    .reg .s32 %acc;
    .reg .f32 %f<8>;
    .reg .b64 %rd<14>;

    ld.param.u32 %r1, [p_nrows];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;         // lane 0..31
    shr.u32 %r5, %r3, 5;          // warp 0..3
    shl.b32 %r6, %r2, 2;
    add.u32 %r6, %r6, %r5;        // row
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_wqs];
    ld.param.u64 %rd2, [p_wds];
    ld.param.u64 %rd3, [p_xqs];
    ld.param.u64 %rd4, [p_xds];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r7, [p_nblocks];

    // row_wds_base = p_wds + row * n_blocks * 2
    mul.wide.u32 %rd6, %r6, %r7;
    shl.b64 %rd7, %rd6, 1;
    add.u64 %rd2, %rd2, %rd7;
    // row_wqs_base = p_wqs + row * n_blocks * 32
    shl.b64 %rd8, %rd6, 5;
    add.u64 %rd1, %rd1, %rd8;

    // Initial lane offsets:
    // byte_off = lane * 16 (512B stride per iter)
    // blk_idx  = lane >> 1 (16 blk stride per iter)
    shl.b32 %r8, %r4, 4;
    cvt.u64.u32 %rd9, %r8;
    add.u64 %rd1, %rd1, %rd9;     // cur w_qs ptr
    add.u64 %rd3, %rd3, %rd9;     // cur x_qs ptr

    shr.u32 %r9, %r4, 1;          // blk = lane >> 1
    mul.wide.u32 %rd10, %r9, 2;
    add.u64 %rd2, %rd2, %rd10;    // cur w_ds ptr
    mul.wide.u32 %rd11, %r9, 4;
    add.u64 %rd4, %rd4, %rd11;    // cur x_ds ptr

    mov.f32 %f0, 0.0;
    mov.u32 %r10, %r9;            // blk counter
LOOP:
    setp.ge.u32 %p2, %r10, %r7;
    @%p2 bra REDUCE;

    ld.global.cs.v4.u32 {%r12, %r13, %r14, %r15}, [%rd1];
    ld.global.nc.v4.u32 {%r16, %r17, %r18, %r19}, [%rd3];
    ld.global.cs.u16 %h0, [%rd2];
    ld.global.nc.f32 %f2, [%rd4];

    mov.s32 %acc, 0;
    dp4a.s32.s32 %acc, %r12, %r16, %acc;
    dp4a.s32.s32 %acc, %r13, %r17, %acc;
    dp4a.s32.s32 %acc, %r14, %r18, %acc;
    dp4a.s32.s32 %acc, %r15, %r19, %acc;

    cvt.f32.f16 %f1, %h0;
    cvt.rn.f32.s32 %f3, %acc;
    mul.f32 %f4, %f1, %f2;
    fma.rn.f32 %f0, %f3, %f4, %f0;

    add.u64 %rd1, %rd1, 512;
    add.u64 %rd3, %rd3, 512;
    add.u64 %rd2, %rd2, 32;
    add.u64 %rd4, %rd4, 64;
    add.u32 %r10, %r10, 16;
    bra LOOP;

REDUCE:
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f5;

    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd12, %r6, 4;
    add.u64 %rd12, %rd5, %rd12;
    ld.param.u32 %r20, [p_add_res];
    setp.ne.u32 %p3, %r20, 0;
    @!%p3 bra STORE_ONLY;
    ld.global.f32 %f6, [%rd12];
    add.f32 %f0, %f0, %f6;
STORE_ONLY:
    st.global.f32 [%rd12], %f0;
DONE:
    ret;
}

// 9. rope_kv_store_f16(q, k, v, k_cache, v_cache, rope_cos, rope_sin,
//                      n_heads, n_kv_heads, head_dim, pos, rope_neox)
// 1 thread per pair (head, pair_idx in 0..head_dim/2).
// Launch grid=(( (n_heads + n_kv_heads) * (head_dim/2) + 127 ) / 128), block=128.
// Threads 0..n_heads*half rotate Q in-place.
// Threads n_heads*half..(n_heads+n_kv_heads)*half rotate K and write both K and V as f16 into cache[pos].
.visible .entry rope_kv_store_f16(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_nh,
    .param .u32 p_nkvh,
    .param .u32 p_hd,
    .param .u32 p_pos,
    .param .u32 p_neox
) {
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .b32 %r<20>;
    .reg .f32 %f<10>;
    .reg .b64 %rd<16>;

    ld.param.u32 %r1, [p_nh];
    ld.param.u32 %r2, [p_nkvh];
    ld.param.u32 %r3, [p_hd];
    shr.u32 %r4, %r3, 1;          // half = head_dim / 2
    add.u32 %r5, %r1, %r2;        // total heads
    mul.lo.u32 %r6, %r5, %r4;     // total pairs

    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9; // gid
    setp.ge.u32 %p1, %r10, %r6;
    @%p1 bra DONE;

    div.u32 %r11, %r10, %r4;      // head index across Q+K
    rem.u32 %r12, %r10, %r4;      // i in 0..half

    ld.param.u32 %r13, [p_pos];
    ld.param.u32 %r14, [p_neox];
    ld.param.u64 %rd6, [p_cos];
    ld.param.u64 %rd7, [p_sin];

    // Load cos/sin at [pos * half + i]
    mad.lo.u32 %r15, %r13, %r4, %r12;
    mul.wide.u32 %rd8, %r15, 4;
    add.u64 %rd9, %rd6, %rd8;
    add.u64 %rd10, %rd7, %rd8;
    ld.global.nc.f32 %f1, [%rd9];  // c
    ld.global.nc.f32 %f2, [%rd10]; // s

    // Within-head element offsets (i0, i1)
    setp.ne.u32 %p2, %r14, 0;
    @%p2 bra NEOX_IDX;
    shl.b32 %r16, %r12, 1;         // 2*i
    add.u32 %r17, %r16, 1;         // 2*i + 1
    bra IDX_OK;
NEOX_IDX:
    mov.u32 %r16, %r12;            // i
    add.u32 %r17, %r12, %r4;       // i + half
IDX_OK:
    setp.lt.u32 %p3, %r11, %r1;
    @!%p3 bra DO_KV;

    // Rotate Q[r11 * head_dim + i0/i1]
    ld.param.u64 %rd1, [p_q];
    mul.lo.u32 %r18, %r11, %r3;
    add.u32 %r16, %r18, %r16;
    add.u32 %r17, %r18, %r17;
    mul.wide.u32 %rd11, %r16, 4; add.u64 %rd11, %rd1, %rd11;
    mul.wide.u32 %rd12, %r17, 4; add.u64 %rd12, %rd1, %rd12;
    ld.global.f32 %f3, [%rd11];
    ld.global.f32 %f4, [%rd12];
    mul.f32 %f5, %f3, %f1;
    neg.f32 %f6, %f4;
    fma.rn.f32 %f5, %f6, %f2, %f5; // x0*c - x1*s
    mul.f32 %f7, %f3, %f2;
    fma.rn.f32 %f7, %f4, %f1, %f7; // x0*s + x1*c
    st.global.f32 [%rd11], %f5;
    st.global.f32 [%rd12], %f7;
    ret;

DO_KV:
    sub.u32 %r11, %r11, %r1;       // kv_h
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_v];
    ld.param.u64 %rd4, [p_kc];
    ld.param.u64 %rd5, [p_vc];

    mul.lo.u32 %r18, %r11, %r3;
    add.u32 %r16, %r18, %r16;      // idx0 inside [0..kv_dim)
    add.u32 %r17, %r18, %r17;      // idx1 inside [0..kv_dim)
    mul.wide.u32 %rd11, %r16, 4;
    mul.wide.u32 %rd12, %r17, 4;

    add.u64 %rd13, %rd2, %rd11; ld.global.f32 %f3, [%rd13];
    add.u64 %rd14, %rd2, %rd12; ld.global.f32 %f4, [%rd14];
    mul.f32 %f5, %f3, %f1;
    neg.f32 %f6, %f4;
    fma.rn.f32 %f5, %f6, %f2, %f5; // k0'
    mul.f32 %f7, %f3, %f2;
    fma.rn.f32 %f7, %f4, %f1, %f7; // k1'

    cvt.rn.f16.f32 %h0, %f5;
    cvt.rn.f16.f32 %h1, %f7;

    add.u64 %rd13, %rd3, %rd11; ld.global.f32 %f8, [%rd13];
    add.u64 %rd14, %rd3, %rd12; ld.global.f32 %f9, [%rd14];
    cvt.rn.f16.f32 %h2, %f8;
    cvt.rn.f16.f32 %h3, %f9;

    // kv_base = pos * kv_dim
    mul.lo.u32 %r19, %r2, %r3;
    mul.wide.u32 %rd15, %r13, %r19;
    cvt.u64.u32 %rd11, %r16; add.u64 %rd11, %rd15, %rd11; shl.b64 %rd11, %rd11, 1;
    cvt.u64.u32 %rd12, %r17; add.u64 %rd12, %rd15, %rd12; shl.b64 %rd12, %rd12, 1;

    add.u64 %rd13, %rd4, %rd11; st.global.u16 [%rd13], %h0;
    add.u64 %rd14, %rd4, %rd12; st.global.u16 [%rd14], %h1;
    add.u64 %rd13, %rd5, %rd11; st.global.u16 [%rd13], %h2;
    add.u64 %rd14, %rd5, %rd12; st.global.u16 [%rd14], %h3;
DONE:
    ret;
}

// 10. gqa_attn_f16_hd128(q, k_cache, v_cache, out, kv_group, kv_dim, seq_len, attn_scale)
// For a head dimension of 128 (ZeroApp-2B and Qwen3). One block of 32 warps for each query head: grid=(n_heads, 1, 1),
// block=(1024, 1, 1). A warp waits for the memory most of the time, and an SM of Turing holds 32 warps. With 4 warps
// each earlier token of an answer cost about 10 us, so an answer of 3000 tokens ended at 40 % of its first speed.
.visible .entry gqa_attn_f16_hd128(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_out,
    .param .u32 p_kv_group,
    .param .u32 p_kv_dim,
    .param .u32 p_seq_len,
    .param .f32 p_scale
) {
    .shared .align 16 .f32 sm_m[32];
    .shared .align 16 .f32 sm_l[32];
    .shared .align 16 .f32 sm_acc[4096];
    .reg .pred %p<4>; .reg .b16 %h<24>; .reg .b32 %r<32>; .reg .b32 %w<12>;
    .reg .f32 %q<4>; .reg .f32 %a<4>; .reg .f32 %f<24>; .reg .f32 %s<3>;
    .reg .b64 %rd<12>;
    // r1: head, r3: lane, r4: warp
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    ld.param.u64 %rd1, [p_q]; ld.param.u64 %rd2, [p_kc]; ld.param.u64 %rd3, [p_vc]; ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r5, [p_kv_group]; ld.param.u32 %r6, [p_kv_dim]; ld.param.u32 %r7, [p_seq_len]; ld.param.f32 %f0, [p_scale];
    // Lane i holds 4 numbers of the query of this head, times the scale.
    shl.b32 %r8, %r1, 7;
    shl.b32 %r9, %r3, 2;
    add.u32 %r10, %r8, %r9;
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd5, %rd1, %rd5;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%rd5];
    mul.f32 %q0, %q0, %f0; mul.f32 %q1, %q1, %f0; mul.f32 %q2, %q2, %f0; mul.f32 %q3, %q3, %f0;
    // The place of the 4 numbers in one step of the cache
    div.u32 %r11, %r1, %r5;
    shl.b32 %r11, %r11, 7;
    add.u32 %r11, %r11, %r9;
    // The softmax of this warp so far: highest score f1, sum f2, values a0..a3
    mov.f32 %f1, 0fff800000;
    mov.f32 %f2, 0.0;
    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    // Warp w takes the steps w, w + 32, w + 64 ...
    mov.u32 %r12, %r4;
    mul.wide.u32 %rd6, %r6, 64;
    mad.lo.u32 %r13, %r12, %r6, %r11;
    mul.wide.u32 %rd7, %r13, 2;
    add.u64 %rd8, %rd2, %rd7;
    add.u64 %rd9, %rd3, %rd7;
    // Two steps at once. All four loads begin before the first wait.
U_LOOP:
    add.u32 %r14, %r12, 32;
    setp.ge.u32 %p1, %r14, %r7;
    @%p1 bra T_LOOP;
    ld.global.nc.v2.u32 {%w0, %w1}, [%rd8];
    ld.global.nc.v2.u32 {%w2, %w3}, [%rd9];
    add.u64 %rd8, %rd8, %rd6;
    add.u64 %rd9, %rd9, %rd6;
    ld.global.nc.v2.u32 {%w4, %w5}, [%rd8];
    ld.global.nc.v2.u32 {%w6, %w7}, [%rd9];
    add.u64 %rd8, %rd8, %rd6;
    add.u64 %rd9, %rd9, %rd6;
    mov.b32 {%h0, %h1}, %w0; mov.b32 {%h2, %h3}, %w1;
    cvt.f32.f16 %f3, %h0;
    cvt.f32.f16 %f4, %h1;
    cvt.f32.f16 %f5, %h2;
    cvt.f32.f16 %f6, %h3;
    mul.f32 %f7, %q0, %f3; fma.rn.f32 %f7, %q1, %f4, %f7; fma.rn.f32 %f7, %q2, %f5, %f7; fma.rn.f32 %f7, %q3, %f6, %f7;
    shfl.sync.bfly.b32 %f8, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7, 8, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7, 4, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7, 2, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7, 1, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    mov.f32 %s0, %f7;
    mov.b32 {%h8, %h9}, %w4; mov.b32 {%h10, %h11}, %w5;
    cvt.f32.f16 %f3, %h8;
    cvt.f32.f16 %f4, %h9;
    cvt.f32.f16 %f5, %h10;
    cvt.f32.f16 %f6, %h11;
    mul.f32 %f7, %q0, %f3; fma.rn.f32 %f7, %q1, %f4, %f7; fma.rn.f32 %f7, %q2, %f5, %f7; fma.rn.f32 %f7, %q3, %f6, %f7;
    shfl.sync.bfly.b32 %f8, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7, 8, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7, 4, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7, 2, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7, 1, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    mov.f32 %s1, %f7;
    mov.f32 %f9, %f1;
    max.f32 %f9, %f9, %s0;
    max.f32 %f9, %f9, %s1;
    sub.f32 %f10, %f1, %f9; mul.f32 %f10, %f10, 0f3fb8aa3b; ex2.approx.f32 %f10, %f10;
    setp.eq.f32 %p2, %f2, 0.0; @%p2 mov.f32 %f10, 0.0;
    mov.f32 %f1, %f9;
    mul.f32 %f2, %f2, %f10;
    mul.f32 %a0, %a0, %f10;
    mul.f32 %a1, %a1, %f10;
    mul.f32 %a2, %a2, %f10;
    mul.f32 %a3, %a3, %f10;
    sub.f32 %f11, %s0, %f9; mul.f32 %f11, %f11, 0f3fb8aa3b; ex2.approx.f32 %f11, %f11; add.f32 %f2, %f2, %f11;
    mov.b32 {%h4, %h5}, %w2; mov.b32 {%h6, %h7}, %w3;
    cvt.f32.f16 %f3, %h4; fma.rn.f32 %a0, %f11, %f3, %a0;
    cvt.f32.f16 %f4, %h5; fma.rn.f32 %a1, %f11, %f4, %a1;
    cvt.f32.f16 %f5, %h6; fma.rn.f32 %a2, %f11, %f5, %a2;
    cvt.f32.f16 %f6, %h7; fma.rn.f32 %a3, %f11, %f6, %a3;
    sub.f32 %f11, %s1, %f9; mul.f32 %f11, %f11, 0f3fb8aa3b; ex2.approx.f32 %f11, %f11; add.f32 %f2, %f2, %f11;
    mov.b32 {%h12, %h13}, %w6; mov.b32 {%h14, %h15}, %w7;
    cvt.f32.f16 %f3, %h12; fma.rn.f32 %a0, %f11, %f3, %a0;
    cvt.f32.f16 %f4, %h13; fma.rn.f32 %a1, %f11, %f4, %a1;
    cvt.f32.f16 %f5, %h14; fma.rn.f32 %a2, %f11, %f5, %a2;
    cvt.f32.f16 %f6, %h15; fma.rn.f32 %a3, %f11, %f6, %a3;
    add.u32 %r12, %r12, 64;
    bra U_LOOP;
    // The last step, if one is left
T_LOOP:
    setp.ge.u32 %p1, %r12, %r7;
    @%p1 bra T_DONE;
    ld.global.nc.v2.u32 {%w0, %w1}, [%rd8];
    ld.global.nc.v2.u32 {%w2, %w3}, [%rd9];
    add.u64 %rd8, %rd8, %rd6;
    add.u64 %rd9, %rd9, %rd6;
    mov.b32 {%h0, %h1}, %w0; mov.b32 {%h2, %h3}, %w1;
    cvt.f32.f16 %f3, %h0;
    cvt.f32.f16 %f4, %h1;
    cvt.f32.f16 %f5, %h2;
    cvt.f32.f16 %f6, %h3;
    mul.f32 %f7, %q0, %f3; fma.rn.f32 %f7, %q1, %f4, %f7; fma.rn.f32 %f7, %q2, %f5, %f7; fma.rn.f32 %f7, %q3, %f6, %f7;
    shfl.sync.bfly.b32 %f8, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7, 8, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7, 4, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7, 2, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7, 1, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    mov.f32 %s0, %f7;
    mov.f32 %f9, %f1;
    max.f32 %f9, %f9, %s0;
    sub.f32 %f10, %f1, %f9; mul.f32 %f10, %f10, 0f3fb8aa3b; ex2.approx.f32 %f10, %f10;
    setp.eq.f32 %p2, %f2, 0.0; @%p2 mov.f32 %f10, 0.0;
    mov.f32 %f1, %f9;
    mul.f32 %f2, %f2, %f10;
    mul.f32 %a0, %a0, %f10;
    mul.f32 %a1, %a1, %f10;
    mul.f32 %a2, %a2, %f10;
    mul.f32 %a3, %a3, %f10;
    sub.f32 %f11, %s0, %f9; mul.f32 %f11, %f11, 0f3fb8aa3b; ex2.approx.f32 %f11, %f11; add.f32 %f2, %f2, %f11;
    mov.b32 {%h4, %h5}, %w2; mov.b32 {%h6, %h7}, %w3;
    cvt.f32.f16 %f3, %h4; fma.rn.f32 %a0, %f11, %f3, %a0;
    cvt.f32.f16 %f4, %h5; fma.rn.f32 %a1, %f11, %f4, %a1;
    cvt.f32.f16 %f5, %h6; fma.rn.f32 %a2, %f11, %f5, %a2;
    cvt.f32.f16 %f6, %h7; fma.rn.f32 %a3, %f11, %f6, %a3;
    add.u32 %r12, %r12, 32;
    bra T_LOOP;
T_DONE:
    // Each warp puts its softmax into the shared memory.
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra SKIP_ML;
    shl.b32 %r13, %r4, 2;
    mov.u32 %r14, sm_m; add.u32 %r14, %r14, %r13; st.shared.f32 [%r14], %f1;
    mov.u32 %r14, sm_l; add.u32 %r14, %r14, %r13; st.shared.f32 [%r14], %f2;
SKIP_ML:
    shl.b32 %r13, %r4, 7; add.u32 %r13, %r13, %r9; shl.b32 %r13, %r13, 2;
    mov.u32 %r14, sm_acc; add.u32 %r14, %r14, %r13;
    st.shared.v4.f32 [%r14], {%a0, %a1, %a2, %a3};
    bar.sync 0;
    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra EXIT;
    // Warp 0 joins them. Only warps with a step count.
    min.u32 %r15, %r7, 32;
    // The highest maximum of all warps
    mov.f32 %f7, 0fff800000;
    mov.u32 %r16, 0; mov.u32 %r17, sm_m;
M_LOOP:
    ld.shared.f32 %f3, [%r17]; max.f32 %f7, %f7, %f3;
    add.u32 %r17, %r17, 4; add.u32 %r16, %r16, 1;
    setp.lt.u32 %p3, %r16, %r15; @%p3 bra M_LOOP;
    mov.f32 %f16, 0.0; mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.u32 %r16, 0; mov.u32 %r17, sm_m; mov.u32 %r18, sm_l;
    shl.b32 %r13, %r9, 2; mov.u32 %r14, sm_acc; add.u32 %r14, %r14, %r13;
A_LOOP:
    ld.shared.f32 %f3, [%r17]; ld.shared.f32 %f4, [%r18]; ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%r14];
    sub.f32 %f3, %f3, %f7; mul.f32 %f3, %f3, 0f3fb8aa3b; ex2.approx.f32 %f3, %f3;
    fma.rn.f32 %f16, %f4, %f3, %f16;
    fma.rn.f32 %a0, %f12, %f3, %a0; fma.rn.f32 %a1, %f13, %f3, %a1; fma.rn.f32 %a2, %f14, %f3, %a2; fma.rn.f32 %a3, %f15, %f3, %a3;
    add.u32 %r17, %r17, 4; add.u32 %r18, %r18, 4; add.u32 %r14, %r14, 512; add.u32 %r16, %r16, 1;
    setp.lt.u32 %p3, %r16, %r15; @%p3 bra A_LOOP;
    rcp.rn.f32 %f17, %f16;
    setp.eq.f32 %p3, %f16, 0.0; @%p3 mov.f32 %f17, 0.0;
    mul.f32 %a0, %a0, %f17; mul.f32 %a1, %a1, %f17; mul.f32 %a2, %a2, %f17; mul.f32 %a3, %a3, %f17;
    mul.wide.u32 %rd10, %r10, 4; add.u64 %rd10, %rd4, %rd10;
    st.global.v4.f32 [%rd10], {%a0, %a1, %a2, %a3};
EXIT:
    ret;
}

// 11. argmax_f32(logits: *f32, out_idx: *u32, n: u32)
// Single CTA of 256 threads (8 warps); ideal for 130560-vocab greedy decode (returns 4 bytes!).
.visible .entry argmax_f32(
    .param .u64 p_logits,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .shared .align 4 .f32 sm_v[8];
    .shared .align 4 .u32 sm_i[8];
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .f32 %f<6>;
    .reg .b64 %rd<5>;

    ld.param.u64 %rd1, [p_logits];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;

    mov.f32 %f0, 0fff800000;      // -inf
    mov.u32 %r5, 0;               // best_idx
    mov.u32 %r6, %r2;
LOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra WRED;
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.f32 %f1, [%rd3];
    setp.gt.f32 %p2, %f1, %f0;
    @%p2 mov.f32 %f0, %f1;
    @%p2 mov.u32 %r5, %r6;
    add.u32 %r6, %r6, 256;
    bra LOOP;

WRED:
    shfl.sync.bfly.b32 %f2, %f0, 16, 31, 0xffffffff; shfl.sync.bfly.b32 %r7, %r5, 16, 31, 0xffffffff;
    setp.gt.f32 %p2, %f2, %f0; @%p2 mov.f32 %f0, %f2; @%p2 mov.u32 %r5, %r7;
    shfl.sync.bfly.b32 %f2, %f0,  8, 31, 0xffffffff; shfl.sync.bfly.b32 %r7, %r5,  8, 31, 0xffffffff;
    setp.gt.f32 %p2, %f2, %f0; @%p2 mov.f32 %f0, %f2; @%p2 mov.u32 %r5, %r7;
    shfl.sync.bfly.b32 %f2, %f0,  4, 31, 0xffffffff; shfl.sync.bfly.b32 %r7, %r5,  4, 31, 0xffffffff;
    setp.gt.f32 %p2, %f2, %f0; @%p2 mov.f32 %f0, %f2; @%p2 mov.u32 %r5, %r7;
    shfl.sync.bfly.b32 %f2, %f0,  2, 31, 0xffffffff; shfl.sync.bfly.b32 %r7, %r5,  2, 31, 0xffffffff;
    setp.gt.f32 %p2, %f2, %f0; @%p2 mov.f32 %f0, %f2; @%p2 mov.u32 %r5, %r7;
    shfl.sync.bfly.b32 %f2, %f0,  1, 31, 0xffffffff; shfl.sync.bfly.b32 %r7, %r5,  1, 31, 0xffffffff;
    setp.gt.f32 %p2, %f2, %f0; @%p2 mov.f32 %f0, %f2; @%p2 mov.u32 %r5, %r7;

    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra SKIP_ST;
    shl.b32 %r8, %r4, 2;
    mov.u32 %r10, sm_v; add.u32 %r10, %r10, %r8;
    st.shared.f32 [%r10], %f0;
    mov.u32 %r10, sm_i; add.u32 %r10, %r10, %r8;
    st.shared.u32 [%r10], %r5;
SKIP_ST:
    bar.sync 0;

    setp.eq.u32 %p3, %r2, 0;
    @!%p3 bra EXIT;
    ld.shared.f32 %f0, [sm_v+0]; ld.shared.u32 %r5, [sm_i+0];
    mov.u32 %r9, 4;
FL:
    setp.ge.u32 %p1, %r9, 32;
    @%p1 bra FSTORE;
    mov.u32 %r10, sm_v; add.u32 %r10, %r10, %r9; ld.shared.f32 %f2, [%r10];
    mov.u32 %r10, sm_i; add.u32 %r10, %r10, %r9; ld.shared.u32 %r7, [%r10];
    setp.gt.f32 %p2, %f2, %f0; @%p2 mov.f32 %f0, %f2; @%p2 mov.u32 %r5, %r7;
    add.u32 %r9, %r9, 4;
    bra FL;
FSTORE:
    st.global.u32 [%rd2], %r5;
EXIT:
    ret;
}
"""


def compile_ptx_to_cubin(ptx: bytes, arch: str = "sm_75") -> bytes:
    lib = ctypes.CDLL("/usr/lib/libnvidia-ptxjitcompiler.so")
    h = ctypes.c_void_p()
    rc = lib.nvPTXCompilerCreate(ctypes.byref(h), ctypes.c_size_t(len(ptx)), ptx)
    assert rc == 0, f"nvPTXCompilerCreate failed: {rc}"
    opts = (ctypes.c_char_p * 2)(f"--gpu-name={arch}".encode(), b"--opt-level=3")
    rc = lib.nvPTXCompilerCompile(h, 2, opts)
    if rc != 0:
        sz = ctypes.c_size_t()
        lib.nvPTXCompilerGetErrorLogSize(h, ctypes.byref(sz))
        buf = ctypes.create_string_buffer(sz.value + 1)
        lib.nvPTXCompilerGetErrorLog(h, buf)
        lib.nvPTXCompilerDestroy(ctypes.byref(h))
        raise RuntimeError(f"nvPTXCompilerCompile rc={rc}:\n{buf.value.decode()}")
    csz = ctypes.c_size_t()
    lib.nvPTXCompilerGetCompiledProgramSize(h, ctypes.byref(csz))
    cubin = (ctypes.c_ubyte * csz.value)()
    lib.nvPTXCompilerGetCompiledProgram(h, cubin)
    lib.nvPTXCompilerDestroy(ctypes.byref(h))
    return bytes(cubin)


def parse_cubin(elf: bytes) -> dict[str, dict]:
    e_shoff, = struct.unpack_from("<Q", elf, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", elf, 58)
    shstr_off, shstr_sz = struct.unpack_from("<QQ", elf, e_shoff + e_shstrndx * e_shentsize + 24)
    shstr = elf[shstr_off : shstr_off + shstr_sz]
    kernels: dict[str, dict] = {}
    extra_consts: dict[str, bytes] = {}
    reloc_found = []
    for i in range(e_shnum):
        sh = e_shoff + i * e_shentsize
        nm_i, sh_type, sh_flags, sh_addr, sh_off, sh_size, sh_link, sh_info = struct.unpack_from(
            "<IIQQQQII", elf, sh
        )
        nm = shstr[nm_i : shstr.index(0, nm_i)].decode()
        if sh_type in (4, 9) and sh_size > 0 and not nm.startswith((".rel.debug", ".rela.debug")):
            reloc_found.append((nm, sh_size))
        if nm.startswith(".text."):
            k = nm[6:]
            d = kernels.setdefault(k, {"shmem": 0, "cbuf0_size": 0x160, "param_off": 0x160, "param_sz": 0, "const2": b""})
            d["code"] = elf[sh_off : sh_off + sh_size]
            d["nregs"] = sh_info >> 24
            d["nbar"] = (sh_flags >> 20) & 0xF
        elif nm.startswith(".nv.shared."):
            k = nm[11:]
            d = kernels.setdefault(k, {"shmem": 0, "cbuf0_size": 0x160, "param_off": 0x160, "param_sz": 0, "const2": b""})
            d["shmem"] = sh_size
        elif nm.startswith(".nv.constant0."):
            k = nm[14:]
            d = kernels.setdefault(k, {"shmem": 0, "cbuf0_size": 0x160, "param_off": 0x160, "param_sz": 0, "const2": b""})
            d["cbuf0_size"] = sh_size
        elif nm.startswith(".nv.constant"):
            extra_consts[nm] = elf[sh_off : sh_off + sh_size]
        elif nm.startswith(".nv.info."):
            k = nm[9:]
            d = kernels.setdefault(k, {"shmem": 0, "cbuf0_size": 0x160, "param_off": 0x160, "param_sz": 0, "const2": b""})
            p = sh_off
            while p < sh_off + sh_size:
                fmt, attr, val = struct.unpack_from("<BBH", elf, p)
                if fmt == 4:
                    data = elf[p + 4 : p + 4 + val]
                    if attr == 0x0A and len(data) >= 8:
                        _, poff, psz = struct.unpack_from("<IHH", data, 0)
                        d["param_off"] = poff
                        d["param_sz"] = psz
                    p += 4 + val
                else:
                    p += 4
    if reloc_found:
        raise RuntimeError(f"Unexpected relocations in cubin: {reloc_found}")
    if extra_consts:
        print("Note extra constant sections:", {k: len(v) for k, v in extra_consts.items()})
        for k, v in extra_consts.items():
            if k.startswith(".nv.constant2."):
                kn = k[14:]
                if kn in kernels:
                    kernels[kn]["const2"] = v
    return kernels


def verify_and_bench_cuda(elf: bytes) -> None:
    cu = ctypes.CDLL("/usr/lib/libcuda.so")
    def chk(rc, msg):
        if rc != 0:
            raise RuntimeError(f"CUDA error {rc} at {msg}")

    chk(cu.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    chk(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    ctx = ctypes.c_void_p()
    chk(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
    mod = ctypes.c_void_p()
    chk(cu.cuModuleLoadData(ctypes.byref(mod), elf), "cuModuleLoadData")

    def get_fn(name: str):
        fn = ctypes.c_void_p()
        chk(cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()), name)
        return fn

    def dalloc(nbytes: int) -> ctypes.c_uint64:
        p = ctypes.c_uint64()
        chk(cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(nbytes)), f"alloc {nbytes}")
        return p

    def h2d(dst, data: bytes):
        chk(cu.cuMemcpyHtoD_v2(dst, data, ctypes.c_size_t(len(data))), "h2d")

    def d2h(src, nbytes: int) -> bytes:
        buf = ctypes.create_string_buffer(nbytes)
        chk(cu.cuMemcpyDtoH_v2(buf, src, ctypes.c_size_t(nbytes)), "d2h")
        return buf.raw

    def launch(fn, gx, bx, *args):
        arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        chk(cu.cuLaunchKernel(fn, gx, 1, 1, bx, 1, 1, 0, None, arr, None), "launch")

    rng = random.Random(42)

    # 1. vec_add
    n = 4096
    ha = [rng.uniform(-5, 5) for _ in range(n)]
    hb = [rng.uniform(-5, 5) for _ in range(n)]
    da, db, dc = dalloc(n * 4), dalloc(n * 4), dalloc(n * 4)
    h2d(da, struct.pack(f"<{n}f", *ha))
    h2d(db, struct.pack(f"<{n}f", *hb))
    launch(get_fn("vec_add"), (n + 127) // 128, 128, da, db, dc, ctypes.c_uint32(n))
    chk(cu.cuCtxSynchronize(), "vec_add")
    hc = struct.unpack(f"<{n}f", d2h(dc, n * 4))
    assert max(abs(hc[i] - (ha[i] + hb[i])) for i in range(n)) < 1e-6
    print("[OK] vec_add")

    # 2. repack_q8_0 + embed_q8_0_f32 + rms_norm_quant_q8_0 + matvec_q8_0_dp4a (including add_res)
    nrows, dim = 256, 2048
    nb = dim // 32
    raw_q8 = bytearray()
    ref_d = []
    ref_q = []
    for _ in range(nrows * nb):
        d = rng.uniform(0.002, 0.05)
        d_bytes = struct.pack("<e", d)
        d_f16 = struct.unpack("<e", d_bytes)[0]
        qs = [rng.randint(-127, 127) for _ in range(32)]
        raw_q8 += d_bytes + struct.pack("<32b", *qs)
        ref_d.append(d_f16)
        ref_q.extend(qs)

    d_raw = dalloc(len(raw_q8))
    d_wqs = dalloc(nrows * dim)
    d_wds = dalloc(nrows * nb * 2)
    h2d(d_raw, bytes(raw_q8))
    launch(get_fn("repack_q8_0"), (nrows * nb + 127) // 128, 128, d_raw, d_wqs, d_wds, ctypes.c_uint32(nrows * nb))
    chk(cu.cuCtxSynchronize(), "repack_q8_0")
    got_wqs = struct.unpack(f"<{nrows*dim}b", d2h(d_wqs, nrows * dim))
    got_wds = struct.unpack(f"<{nrows*nb}e", d2h(d_wds, nrows * nb * 2))
    assert list(got_wqs) == ref_q and list(got_wds) == ref_d
    print("[OK] repack_q8_0 (exact bit match)")

    # embed_q8_0_f32
    tok = 73
    d_x = dalloc(dim * 4)
    launch(get_fn("embed_q8_0_f32"), dim // 128, 128, d_wqs, d_wds, d_x, ctypes.c_uint32(tok), ctypes.c_uint32(dim))
    chk(cu.cuCtxSynchronize(), "embed")
    got_x = struct.unpack(f"<{dim}f", d2h(d_x, dim * 4))
    ref_x = [ref_d[tok * nb + i // 32] * ref_q[tok * dim + i] for i in range(dim)]
    assert max(abs(got_x[i] - ref_x[i]) for i in range(dim)) < 1e-6
    print("[OK] embed_q8_0_f32")

    # rms_norm_quant_q8_0
    nw = [rng.uniform(0.5, 1.5) for _ in range(dim)]
    d_nw = dalloc(dim * 4)
    d_xqs = dalloc(dim)
    d_xds = dalloc(nb * 4)
    h2d(d_nw, struct.pack(f"<{dim}f", *nw))
    eps = 1e-6
    launch(get_fn("rms_norm_quant_q8_0"), 1, 256, d_x, d_nw, d_xqs, d_xds, ctypes.c_uint32(dim), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "rms_norm_quant")
    got_xqs = struct.unpack(f"<{dim}b", d2h(d_xqs, dim))
    got_xds = struct.unpack(f"<{nb}f", d2h(d_xds, nb * 4))
    inv_rms = 1.0 / math.sqrt(sum(v * v for v in ref_x) / dim + eps)
    ref_norm = [ref_x[i] * inv_rms * nw[i] for i in range(dim)]
    max_dq_err = 0.0
    for i in range(dim):
        dq = got_xds[i // 32] * got_xqs[i]
        max_dq_err = max(max_dq_err, abs(dq - ref_norm[i]))
    assert max_dq_err < 0.05, f"rms_norm_quant err={max_dq_err}"
    print(f"[OK] rms_norm_quant_q8_0 (max dequant err={max_dq_err:.5f})")

    # quant_f32_to_q8_0
    launch(get_fn("quant_f32_to_q8_0"), (nb + 3) // 4, 128, d_x, d_xqs, d_xds, ctypes.c_uint32(nb))
    chk(cu.cuCtxSynchronize(), "quant")
    got_xqs = struct.unpack(f"<{dim}b", d2h(d_xqs, dim))
    got_xds = struct.unpack(f"<{nb}f", d2h(d_xds, nb * 4))
    assert max(abs(got_xds[i // 32] * got_xqs[i] - ref_x[i]) for i in range(dim)) < 0.05
    print("[OK] quant_f32_to_q8_0")

    # matvec_q8_0_dp4a (store + add_res)
    d_out = dalloc(nrows * 4)
    launch(
        get_fn("matvec_q8_0_dp4a"), (nrows + 3) // 4, 128,
        d_wqs, d_wds, d_xqs, d_xds, d_out,
        ctypes.c_uint32(nrows), ctypes.c_uint32(nb), ctypes.c_uint32(0),
    )
    chk(cu.cuCtxSynchronize(), "matvec")
    got_out = struct.unpack(f"<{nrows}f", d2h(d_out, nrows * 4))
    ref_out = []
    for r in range(nrows):
        s = 0.0
        for b in range(nb):
            acc = sum(ref_q[r * dim + b * 32 + j] * got_xqs[b * 32 + j] for j in range(32))
            s += acc * ref_d[r * nb + b] * got_xds[b]
        ref_out.append(s)
    mv_err = max(abs(got_out[r] - ref_out[r]) for r in range(nrows))
    assert mv_err < 1e-3, f"matvec err={mv_err}"
    # Test add_res = 1
    launch(
        get_fn("matvec_q8_0_dp4a"), (nrows + 3) // 4, 128,
        d_wqs, d_wds, d_xqs, d_xds, d_out,
        ctypes.c_uint32(nrows), ctypes.c_uint32(nb), ctypes.c_uint32(1),
    )
    chk(cu.cuCtxSynchronize(), "matvec add_res")
    got_out2 = struct.unpack(f"<{nrows}f", d2h(d_out, nrows * 4))
    assert max(abs(got_out2[r] - 2.0 * ref_out[r]) for r in range(nrows)) < 2e-3
    print(f"[OK] matvec_q8_0_dp4a (max err={mv_err:.2e}, add_res=ok)")

    # swiglu_quant_q8_0
    hg = [rng.uniform(-3, 3) for _ in range(dim)]
    hu = [rng.uniform(-3, 3) for _ in range(dim)]
    dg, du = dalloc(dim * 4), dalloc(dim * 4)
    h2d(dg, struct.pack(f"<{dim}f", *hg))
    h2d(du, struct.pack(f"<{dim}f", *hu))
    launch(get_fn("swiglu_quant_q8_0"), (nb + 3) // 4, 128, dg, du, d_xqs, d_xds, ctypes.c_uint32(nb))
    chk(cu.cuCtxSynchronize(), "swiglu")
    sqs = struct.unpack(f"<{dim}b", d2h(d_xqs, dim))
    sds = struct.unpack(f"<{nb}f", d2h(d_xds, nb * 4))
    ref_sw = [(hg[i] / (1.0 + math.exp(-hg[i]))) * hu[i] for i in range(dim)]
    sw_err = max(abs(sds[i // 32] * sqs[i] - ref_sw[i]) for i in range(dim))
    assert sw_err < 0.08, f"swiglu err={sw_err}"
    print(f"[OK] swiglu_quant_q8_0 (max dequant err={sw_err:.5f})")

    # rope_kv_store_f16 + gqa_attn_f16_hd128
    nh, nkvh, hd, seq_len = 16, 2, 128, 101
    kv_dim = nkvh * hd
    half = hd // 2
    cos_tbl = [math.cos(p / (5000000.0 ** (2 * i / hd))) for p in range(seq_len) for i in range(half)]
    sin_tbl = [math.sin(p / (5000000.0 ** (2 * i / hd))) for p in range(seq_len) for i in range(half)]
    dq = dalloc(nh * hd * 4)
    dk = dalloc(kv_dim * 4)
    dv = dalloc(kv_dim * 4)
    dkc = dalloc(seq_len * kv_dim * 2)
    dvc = dalloc(seq_len * kv_dim * 2)
    dcos = dalloc(len(cos_tbl) * 4)
    dsin = dalloc(len(sin_tbl) * 4)
    daout = dalloc(nh * hd * 4)
    h2d(dcos, struct.pack(f"<{len(cos_tbl)}f", *cos_tbl))
    h2d(dsin, struct.pack(f"<{len(sin_tbl)}f", *sin_tbl))
    ref_kc = []
    ref_vc = []
    last_q_rot = None
    for p in range(seq_len):
        hq = [rng.uniform(-1, 1) for _ in range(nh * hd)]
        hk = [rng.uniform(-1, 1) for _ in range(kv_dim)]
        hv = [rng.uniform(-1, 1) for _ in range(kv_dim)]
        h2d(dq, struct.pack(f"<{nh*hd}f", *hq))
        h2d(dk, struct.pack(f"<{kv_dim}f", *hk))
        h2d(dv, struct.pack(f"<{kv_dim}f", *hv))
        total_pairs = (nh + nkvh) * half
        launch(
            get_fn("rope_kv_store_f16"), (total_pairs + 127) // 128, 128,
            dq, dk, dv, dkc, dvc, dcos, dsin,
            ctypes.c_uint32(nh), ctypes.c_uint32(nkvh), ctypes.c_uint32(hd),
            ctypes.c_uint32(p), ctypes.c_uint32(0),
        )
        qr = list(hq)
        for h in range(nh):
            for i in range(half):
                c, s = cos_tbl[p * half + i], sin_tbl[p * half + i]
                x0, x1 = qr[h * hd + 2 * i], qr[h * hd + 2 * i + 1]
                qr[h * hd + 2 * i] = x0 * c - x1 * s
                qr[h * hd + 2 * i + 1] = x0 * s + x1 * c
        last_q_rot = qr
        kr = list(hk)
        for h in range(nkvh):
            for i in range(half):
                c, s = cos_tbl[p * half + i], sin_tbl[p * half + i]
                x0, x1 = kr[h * hd + 2 * i], kr[h * hd + 2 * i + 1]
                kr[h * hd + 2 * i] = x0 * c - x1 * s
                kr[h * hd + 2 * i + 1] = x0 * s + x1 * c
        ref_kc.append([struct.unpack("<e", struct.pack("<e", x))[0] for x in kr])
        ref_vc.append([struct.unpack("<e", struct.pack("<e", x))[0] for x in hv])
    scale = 1.0 / math.sqrt(hd)
    max_aerr = 0.0
    # One step, a block of warps with and without a rest, and two steps of a warp at once
    for steps in (1, 31, 32, 33, 64, 65, seq_len):
        launch(
            get_fn("gqa_attn_f16_hd128"), nh, 1024,
            dq, dkc, dvc, daout,
            ctypes.c_uint32(nh // nkvh), ctypes.c_uint32(kv_dim),
            ctypes.c_uint32(steps), ctypes.c_float(scale),
        )
        chk(cu.cuCtxSynchronize(), "gqa_attn")
        got_aout = struct.unpack(f"<{nh*hd}f", d2h(daout, nh * hd * 4))
        for h in range(nh):
            kvh = h // (nh // nkvh)
            qh = last_q_rot[h * hd : (h + 1) * hd]
            sc = [sum(qh[j] * ref_kc[t][kvh * hd + j] for j in range(hd)) * scale for t in range(steps)]
            mx = max(sc)
            ex = [math.exp(s - mx) for s in sc]
            inv = 1.0 / sum(ex)
            for j in range(hd):
                rv = sum(ex[t] * inv * ref_vc[t][kvh * hd + j] for t in range(steps))
                max_aerr = max(max_aerr, abs(got_aout[h * hd + j] - rv))
    assert max_aerr < 2e-3, f"gqa_attn err={max_aerr}"
    print(f"[OK] rope_kv_store_f16 + gqa_attn_f16_hd128 (max err={max_aerr:.2e})")

    # argmax_f32
    vocab = 130560
    hl = [rng.uniform(-10, 10) for _ in range(vocab)]
    hl[98765] = 42.5
    dl = dalloc(vocab * 4)
    di = dalloc(4)
    h2d(dl, struct.pack(f"<{vocab}f", *hl))
    launch(get_fn("argmax_f32"), 1, 256, dl, di, ctypes.c_uint32(vocab))
    chk(cu.cuCtxSynchronize(), "argmax")
    got_i, = struct.unpack("<I", d2h(di, 4))
    assert got_i == 98765, f"argmax got {got_i}"
    print("[OK] argmax_f32")

    # The attention of all 42 layers for one token late in an answer
    d_long = [dalloc(4096 * kv_dim * 2) for _ in range(2)]
    for steps in (512, 2048, 4096):
        best = float("inf")
        for _ in range(4):
            chk(cu.cuCtxSynchronize(), "attn bench")
            t0 = time.perf_counter()
            for _ in range(42):
                launch(
                    get_fn("gqa_attn_f16_hd128"), nh, 1024, dq, d_long[0], d_long[1], daout,
                    ctypes.c_uint32(nh // nkvh), ctypes.c_uint32(kv_dim), ctypes.c_uint32(steps), ctypes.c_float(scale),
                )
            chk(cu.cuCtxSynchronize(), "attn bench")
            best = min(best, time.perf_counter() - t0)
        print(f"[BENCH] gqa_attn_f16_hd128 with {steps} tokens, 42 layers: {best * 1e3:.2f} ms")

    # Quick bandwidth benchmark on RTX 2070 (bw_read 256 MiB & matvec_q8_0_dp4a 130560x2048 = 284 MB!)
    bw_bytes = 256 << 20
    d_bw = dalloc(bw_bytes)
    d_bwo = dalloc(2048 * 4)
    bw_fn = get_fn("bw_read")
    nvec4 = bw_bytes // 16
    for _ in range(5):
        launch(bw_fn, 144, 256, d_bw, d_bwo, ctypes.c_uint32(nvec4))
    chk(cu.cuCtxSynchronize(), "bw warmup")
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        launch(bw_fn, 144, 256, d_bw, d_bwo, ctypes.c_uint32(nvec4))
    chk(cu.cuCtxSynchronize(), "bw bench")
    dt = time.perf_counter() - t0
    print(f"[BENCH] bw_read 256MiB: {bw_bytes * iters / dt / 1e9:.1f} GB/s")

    bm_rows, bm_dim = 130560, 2048
    bm_nb = bm_dim // 32
    bm_wqs = dalloc(bm_rows * bm_dim)
    bm_wds = dalloc(bm_rows * bm_nb * 2)
    bm_out = dalloc(bm_rows * 4)
    mv_fn = get_fn("matvec_q8_0_dp4a")
    for _ in range(5):
        launch(mv_fn, (bm_rows + 3) // 4, 128, bm_wqs, bm_wds, d_xqs, d_xds, bm_out,
               ctypes.c_uint32(bm_rows), ctypes.c_uint32(bm_nb), ctypes.c_uint32(0))
    chk(cu.cuCtxSynchronize(), "mv warmup")
    t0 = time.perf_counter()
    for _ in range(iters):
        launch(mv_fn, (bm_rows + 3) // 4, 128, bm_wqs, bm_wds, d_xqs, d_xds, bm_out,
               ctypes.c_uint32(bm_rows), ctypes.c_uint32(bm_nb), ctypes.c_uint32(0))
    chk(cu.cuCtxSynchronize(), "mv bench")
    dt = time.perf_counter() - t0
    mv_bytes = bm_rows * (bm_dim + bm_nb * 2)
    print(f"[BENCH] matvec_q8_0_dp4a ({bm_rows}x{bm_dim}, {mv_bytes/1e6:.1f}MB): {mv_bytes * iters / dt / 1e9:.1f} GB/s ({dt/iters*1000:.2f} ms)")


def emit_rust(kernels: dict[str, dict], out_path: Path) -> None:
    lines = [
        "//! Precompiled native NVIDIA Turing (`sm_75`) SASS compute kernels for TU106M.",
        "//! Generated by `scripts/compile_nv_kernels.py` via `libnvidia-ptxjitcompiler.so`",
        "//! and verified numerically against CPU reference implementations.",
        "",
        "#[derive(Clone, Copy)]",
        "pub struct NvKernelBlob {",
        "    pub name: &'static str,",
        "    pub nregs: u32,",
        "    pub nbar: u32,",
        "    pub shmem: u32,",
        "    pub cbuf0_size: u32,",
        "    pub param_off: u32,",
        "    pub param_sz: u32,",
        "    pub code: &'static [u8],",
        "}",
        "",
    ]
    for name in sorted(kernels):
        k = kernels[name]
        if k.get("const2"):
            raise RuntimeError(f"Kernel {name} unexpectedly needs .nv.constant2 ({len(k['const2'])}B)")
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
    print(f"Wrote {out_path} ({len(kernels)} kernels, {total} bytes total SASS)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("crates/cranos-kernel/src/nvgpu_kernels.rs"))
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    elf = compile_ptx_to_cubin(PTX_SOURCE.encode(), "sm_75")
    kernels = parse_cubin(elf)
    for name in sorted(kernels):
        k = kernels[name]
        print(
            f"  {name:24s} code={len(k['code']):5d}B nregs={k['nregs']:2d} nbar={k['nbar']} "
            f"shmem={k['shmem']:4d}B cbuf0={k['cbuf0_size']:3d}B params={k['param_off']:#x}+{k['param_sz']}"
        )
    if not args.no_verify:
        verify_and_bench_cuda(elf)
    emit_rust(kernels, args.out)


if __name__ == "__main__":
    main()
