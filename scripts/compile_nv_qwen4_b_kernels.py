#!/usr/bin/env python3
"""Offline PTX -> NVIDIA Turing (sm_75) SASS compiler & CUDA verifier for CranOS v0.14 batched kernels.

Provides B=1..=8 batched Qwen4Exp (hyper-connections, rollback-safe PLE/DeltaNet/indexer,
8-warp split-K QSA attention, batched top-K sparse selector, router, argmax) and DFlash2
helper kernels (fused RMSNorm+Q8_0+dsum, full NeoX RoPE + ring KV inject).

Run on `samarch` with `/usr/lib/libnvidia-ptxjitcompiler.so` and `/usr/lib/libcuda.so`.
Emits `crates/cranos-kernel/src/nvgpu_qwen4_b_kernels.rs`.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import random
import struct
import time
from pathlib import Path

from compile_nv_kernels import compile_ptx_to_cubin, parse_cubin

PTX_SOURCE = r"""
.version 7.5
.target sm_75
.address_size 64

// 1. q4_init_hc_b(emb, res_hc, dim, b_tok)
// Broadcasts emb[t, 0..dim] -> res_hc[t, 0..4, 0..dim].
// Launch: grid=div_ceil(b_tok * dim, 128), block=128.
.visible .entry q4_init_hc_b(
    .param .u64 p_emb,
    .param .u64 p_res,
    .param .u32 p_dim,
    .param .u32 p_btok
) {
    .reg .pred %p<2>;
    .reg .b32 %r<9>;
    .reg .f32 %f0;
    .reg .b64 %rd<7>;

    ld.param.u32 %r1, [p_dim];
    ld.param.u32 %r2, [p_btok];
    mul.lo.u32 %r3, %r1, %r2;
    mov.u32 %r4, %ctaid.x; mov.u32 %r5, %ntid.x; mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra DONE;

    div.u32 %r4, %r7, %r1;         // t
    rem.u32 %r5, %r7, %r1;         // i
    ld.param.u64 %rd1, [p_emb];
    mul.wide.u32 %rd3, %r7, 4; add.u64 %rd1, %rd1, %rd3;
    ld.global.nc.f32 %f0, [%rd1];

    shl.b32 %r8, %r1, 2;           // 4 * dim
    mad.lo.u32 %r6, %r4, %r8, %r5; // t*4*dim + i
    ld.param.u64 %rd2, [p_res];
    mul.wide.u32 %rd4, %r6, 4; add.u64 %rd2, %rd2, %rd4;
    mul.wide.u32 %rd5, %r1, 4;     // dim * 4
    st.global.f32 [%rd2], %f0; add.u64 %rd2, %rd2, %rd5;
    st.global.f32 [%rd2], %f0; add.u64 %rd2, %rd2, %rd5;
    st.global.f32 [%rd2], %f0; add.u64 %rd2, %rd2, %rd5;
    st.global.f32 [%rd2], %f0;
DONE:
    ret;
}

// 2. q4_hc_norm_quant_b(res_hc, w_norm, out_xn, out_qs, out_ds, out_dsum, dim, b_tok, eps)
// Per-stream RMSNorm over [b_tok, 4, dim] -> f32 out_xn + Q8_0 (out_qs, out_ds) + optional out_dsum.
// Launch: grid=(b_tok * 4), block=256.
.visible .entry q4_hc_norm_quant_b(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_xn,
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u64 p_dsum,
    .param .u32 p_dim,
    .param .u32 p_btok,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 smem[16];
    .reg .pred %p<5>;
    .reg .b32 %r<16>, %smp;
    .reg .s32 %s0, %s1, %s2;
    .reg .f32 %f<16>;
    .reg .b64 %rd<14>;

    ld.param.u32 %r1, [p_dim];
    mov.u32 %r10, %ctaid.x;        // t*4 + s
    ld.param.u32 %r11, [p_btok];
    shl.b32 %r11, %r11, 2;
    setp.ge.u32 %p1, %r10, %r11;
    @%p1 bra DONE;
    and.b32 %r14, %r10, 3;         // s in 0..3

    mul.lo.u32 %r12, %r10, %r1;    // global elem base (t*4+s)*dim
    mul.lo.u32 %r15, %r14, %r1;    // weight elem base s*dim
    mul.wide.u32 %rd10, %r12, 4;
    mul.wide.u32 %rd12, %r15, 4;

    ld.param.u64 %rd1, [p_x];   add.u64 %rd1, %rd1, %rd10;
    ld.param.u64 %rd2, [p_w];   add.u64 %rd2, %rd2, %rd12;
    ld.param.u64 %rd11, [p_xn]; add.u64 %rd11, %rd11, %rd10;
    ld.param.u64 %rd3, [p_qs];  cvt.u64.u32 %rd5, %r12; add.u64 %rd3, %rd3, %rd5;
    shr.u32 %r13, %r12, 5; mul.wide.u32 %rd5, %r13, 4;
    ld.param.u64 %rd4, [p_ds];  add.u64 %rd4, %rd4, %rd5;
    ld.param.u64 %rd13, [p_dsum];
    setp.ne.u64 %p4, %rd13, 0;
    @%p4 add.u64 %rd13, %rd13, %rd5;
    ld.param.f32 %f1, [p_eps];

    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;

    mov.f32 %f2, 0.0;
    mov.u32 %r5, %r2;
SS_L:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra SS_D;
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f3, [%rd6];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r5, %r5, 256;
    bra SS_L;
SS_D:
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra SK_S;
    shl.b32 %r6, %r4, 2; mov.u32 %smp, smem; add.u32 %smp, %smp, %r6;
    st.shared.f32 [%smp], %f2;
SK_S:
    bar.sync 0;
    setp.eq.u32 %p1, %r2, 0;
    @!%p1 bra SK_R;
    ld.shared.f32 %f5, [smem+0];
    ld.shared.f32 %f6, [smem+4];  add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+8];  add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+12]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+16]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+20]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+24]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+28]; add.f32 %f5, %f5, %f6;
    cvt.rn.f32.u32 %f7, %r1;
    div.rn.f32 %f5, %f5, %f7; add.f32 %f5, %f5, %f1;
    sqrt.rn.f32 %f5, %f5; rcp.rn.f32 %f5, %f5;
    st.shared.f32 [smem+32], %f5;
SK_R:
    bar.sync 0;
    ld.shared.f32 %f8, [smem+32];

    shr.u32 %r7, %r1, 5;           // n_blocks per stream
    mov.u32 %r8, %r4;
QL:
    setp.ge.u32 %p1, %r8, %r7;
    @%p1 bra DONE;
    shl.b32 %r9, %r8, 5; add.u32 %r9, %r9, %r3;
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f9, [%rd6];
    add.u64 %rd7, %rd2, %rd5; ld.global.nc.f32 %f10, [%rd7];
    mul.f32 %f9, %f9, %f8; mul.f32 %f9, %f9, %f10;
    add.u64 %rd8, %rd11, %rd5; st.global.f32 [%rd8], %f9;

    abs.f32 %f11, %f9;
    shfl.sync.bfly.b32 %f12, %f11, 16, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  8, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  4, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  2, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  1, 31, 0xffffffff; max.f32 %f11, %f11, %f12;

    mov.f32 %f13, 0f42fe0000;
    div.rn.f32 %f14, %f11, %f13;
    setp.gt.f32 %p2, %f11, 0.0;
    mov.f32 %f15, 0.0;
    @%p2 div.rn.f32 %f15, %f13, %f11;

    mul.f32 %f9, %f9, %f15;
    cvt.rni.s32.f32 %s0, %f9;
    max.s32 %s0, %s0, -127; min.s32 %s0, %s0, 127;
    cvt.u64.u32 %rd9, %r9; add.u64 %rd9, %rd3, %rd9;
    st.global.s8 [%rd9], %s0;

    @%p4 mov.s32 %s1, %s0;
    @%p4 shfl.sync.bfly.b32 %s2, %s1, 16, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  8, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  4, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  2, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  1, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;

    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra QN;
    mul.wide.u32 %rd9, %r8, 4;
    add.u64 %rd6, %rd4, %rd9; st.global.f32 [%rd6], %f14;
    @!%p4 bra QN;
    cvt.rn.f32.s32 %f12, %s1; mul.f32 %f12, %f12, %f14;
    add.u64 %rd6, %rd13, %rd9; st.global.f32 [%rd6], %f12;
QN:
    add.u32 %r8, %r8, 8;
    bra QL;
DONE:
    ret;
}

// 3. q4_hc_lo_silu_quant_b(hc_lo, out_f32, out_qs, out_ds, out_dsum, lr, stride, b_tok, scale)
// Reads strided hc_lo[t*stride + 0..lr] (stride=260 or 256), writes silu(x*scale) to optional
// out_f32 + Q8_0 (out_qs, out_ds) + optional out_dsum (contiguous [b_tok, lr]).
// Launch: grid=div_ceil(b_tok * (lr / 32), 4), block=128.
.visible .entry q4_hc_lo_silu_quant_b(
    .param .u64 p_x,
    .param .u64 p_of32,
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u64 p_dsum,
    .param .u32 p_lr,
    .param .u32 p_stride,
    .param .u32 p_btok,
    .param .f32 p_scale
) {
    .reg .pred %p<5>;
    .reg .b32 %r<14>;
    .reg .s32 %s0, %s1, %s2;
    .reg .f32 %f<11>;
    .reg .b64 %rd<10>;

    ld.param.u32 %r1, [p_lr];
    ld.param.u32 %r2, [p_stride];
    ld.param.u32 %r3, [p_btok];
    shr.u32 %r4, %r1, 5;           // bpr = lr / 32
    mul.lo.u32 %r5, %r4, %r3;      // total blocks
    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;          // lane
    shr.u32 %r8, %r6, 5;           // warp
    mov.u32 %r9, %ctaid.x; shl.b32 %r9, %r9, 2; add.u32 %r9, %r9, %r8; // gblk
    setp.ge.u32 %p1, %r9, %r5;
    @%p1 bra DONE;

    div.u32 %r10, %r9, %r4;        // t
    rem.u32 %r11, %r9, %r4;        // blk in row
    shl.b32 %r12, %r11, 5; add.u32 %r12, %r12, %r7; // col
    mad.lo.u32 %r13, %r10, %r2, %r12; // t * stride + col

    ld.param.u64 %rd1, [p_x];
    mul.wide.u32 %rd5, %r13, 4; add.u64 %rd1, %rd1, %rd5;
    ld.global.nc.f32 %f1, [%rd1];
    ld.param.f32 %f0, [p_scale];
    mul.f32 %f1, %f1, %f0;
    neg.f32 %f2, %f1; mul.f32 %f2, %f2, 0f3fb8aa3b; ex2.approx.f32 %f3, %f2;
    add.f32 %f3, %f3, 1.0; div.rn.f32 %f1, %f1, %f3;

    shl.b32 %r13, %r9, 5; add.u32 %r13, %r13, %r7; // contiguous elem idx
    ld.param.u64 %rd2, [p_of32];
    setp.ne.u64 %p4, %rd2, 0;
    @!%p4 bra NO_F32;
    mul.wide.u32 %rd6, %r13, 4; add.u64 %rd2, %rd2, %rd6;
    st.global.f32 [%rd2], %f1;
NO_F32:
    abs.f32 %f4, %f1;
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; max.f32 %f4, %f4, %f5;

    mov.f32 %f6, 0f42fe0000;
    div.rn.f32 %f7, %f4, %f6;
    setp.gt.f32 %p2, %f4, 0.0;
    mov.f32 %f8, 0.0;
    @%p2 div.rn.f32 %f8, %f6, %f4;

    mul.f32 %f1, %f1, %f8;
    cvt.rni.s32.f32 %s0, %f1;
    max.s32 %s0, %s0, -127; min.s32 %s0, %s0, 127;
    ld.param.u64 %rd3, [p_qs];
    cvt.u64.u32 %rd7, %r13; add.u64 %rd3, %rd3, %rd7;
    st.global.s8 [%rd3], %s0;

    ld.param.u64 %rd8, [p_dsum];
    setp.ne.u64 %p4, %rd8, 0;
    @%p4 mov.s32 %s1, %s0;
    @%p4 shfl.sync.bfly.b32 %s2, %s1, 16, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  8, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  4, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  2, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  1, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;

    setp.eq.u32 %p3, %r7, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd9, %r9, 4;
    ld.param.u64 %rd4, [p_ds]; add.u64 %rd4, %rd4, %rd9; st.global.f32 [%rd4], %f7;
    @!%p4 bra DONE;
    cvt.rn.f32.s32 %f9, %s1; mul.f32 %f9, %f9, %f7;
    add.u64 %rd8, %rd8, %rd9; st.global.f32 [%rd8], %f9;
DONE:
    ret;
}

// 4. q4_hc_pre_mix_quant_b(xn, gate, out_cur, out_qs, out_ds, out_dsum, out_tap, tap_stride, dim, b_tok)
// cur[t,i] = 0.25 * sum_{s=0..3} xn[t,s,i] * sigmoid(gate[t,s,i]).
// Writes f32 out_cur, optional strided out_tap[t*tap_stride + i] (cur_sys OR DFlash2 attn_mix.cur!),
// plus Q8_0 (out_qs, out_ds) + optional out_dsum.
// Launch: grid=div_ceil(b_tok * (dim / 32), 4), block=128.
.visible .entry q4_hc_pre_mix_quant_b(
    .param .u64 p_xn,
    .param .u64 p_gate,
    .param .u64 p_cur,
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u64 p_dsum,
    .param .u64 p_tap,
    .param .u32 p_tstride,
    .param .u32 p_dim,
    .param .u32 p_btok
) {
    .reg .pred %p<5>;
    .reg .b32 %r<15>;
    .reg .s32 %s0, %s1, %s2;
    .reg .f32 %f<11>;
    .reg .b64 %rd<13>;

    ld.param.u32 %r1, [p_dim];
    ld.param.u32 %r2, [p_btok];
    shr.u32 %r3, %r1, 5;           // bpr = dim / 32
    mul.lo.u32 %r4, %r3, %r2;      // total blocks
    mov.u32 %r5, %tid.x;
    and.b32 %r6, %r5, 31;          // lane
    shr.u32 %r7, %r5, 5;           // warp
    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r7; // gblk
    setp.ge.u32 %p1, %r8, %r4;
    @%p1 bra DONE;

    div.u32 %r9, %r8, %r3;         // t
    rem.u32 %r10, %r8, %r3;        // blk in tok
    shl.b32 %r11, %r10, 5; add.u32 %r11, %r11, %r6; // i in 0..dim-1
    shl.b32 %r12, %r1, 2;          // 4 * dim
    mad.lo.u32 %r13, %r9, %r12, %r11; // t*4*dim + i
    mul.wide.u32 %rd7, %r13, 4;
    mul.wide.u32 %rd8, %r1, 4;

    ld.param.u64 %rd1, [p_xn];   add.u64 %rd1, %rd1, %rd7;
    ld.param.u64 %rd2, [p_gate]; add.u64 %rd2, %rd2, %rd7;

    mov.f32 %f0, 0.0;
    ld.global.f32 %f1, [%rd1]; ld.global.f32 %f2, [%rd2];
    neg.f32 %f2, %f2; mul.f32 %f2, %f2, 0f3fb8aa3b; ex2.approx.f32 %f2, %f2; add.f32 %f2, %f2, 1.0; rcp.rn.f32 %f2, %f2;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u64 %rd1, %rd1, %rd8; add.u64 %rd2, %rd2, %rd8;
    ld.global.f32 %f1, [%rd1]; ld.global.f32 %f2, [%rd2];
    neg.f32 %f2, %f2; mul.f32 %f2, %f2, 0f3fb8aa3b; ex2.approx.f32 %f2, %f2; add.f32 %f2, %f2, 1.0; rcp.rn.f32 %f2, %f2;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u64 %rd1, %rd1, %rd8; add.u64 %rd2, %rd2, %rd8;
    ld.global.f32 %f1, [%rd1]; ld.global.f32 %f2, [%rd2];
    neg.f32 %f2, %f2; mul.f32 %f2, %f2, 0f3fb8aa3b; ex2.approx.f32 %f2, %f2; add.f32 %f2, %f2, 1.0; rcp.rn.f32 %f2, %f2;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u64 %rd1, %rd1, %rd8; add.u64 %rd2, %rd2, %rd8;
    ld.global.f32 %f1, [%rd1]; ld.global.f32 %f2, [%rd2];
    neg.f32 %f2, %f2; mul.f32 %f2, %f2, 0f3fb8aa3b; ex2.approx.f32 %f2, %f2; add.f32 %f2, %f2, 1.0; rcp.rn.f32 %f2, %f2;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    mul.f32 %f0, %f0, 0f3e800000;

    shl.b32 %r14, %r8, 5; add.u32 %r14, %r14, %r6; // t*dim + i
    mul.wide.u32 %rd9, %r14, 4;
    ld.param.u64 %rd3, [p_cur]; add.u64 %rd3, %rd3, %rd9; st.global.f32 [%rd3], %f0;

    ld.param.u64 %rd6, [p_tap];
    setp.ne.u64 %p4, %rd6, 0;
    @!%p4 bra NO_TAP;
    ld.param.u32 %r12, [p_tstride];
    mad.lo.u32 %r13, %r9, %r12, %r11;
    mul.wide.u32 %rd10, %r13, 4; add.u64 %rd6, %rd6, %rd10;
    st.global.f32 [%rd6], %f0;
NO_TAP:
    abs.f32 %f4, %f0;
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; max.f32 %f4, %f4, %f5;

    mov.f32 %f6, 0f42fe0000;
    div.rn.f32 %f7, %f4, %f6;
    setp.gt.f32 %p2, %f4, 0.0;
    mov.f32 %f8, 0.0;
    @%p2 div.rn.f32 %f8, %f6, %f4;

    mul.f32 %f0, %f0, %f8;
    cvt.rni.s32.f32 %s0, %f0;
    max.s32 %s0, %s0, -127; min.s32 %s0, %s0, 127;
    ld.param.u64 %rd4, [p_qs]; cvt.u64.u32 %rd11, %r14; add.u64 %rd4, %rd4, %rd11;
    st.global.s8 [%rd4], %s0;

    ld.param.u64 %rd12, [p_dsum];
    setp.ne.u64 %p4, %rd12, 0;
    @%p4 mov.s32 %s1, %s0;
    @%p4 shfl.sync.bfly.b32 %s2, %s1, 16, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  8, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  4, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  2, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  1, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;

    setp.eq.u32 %p3, %r6, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd10, %r8, 4;
    ld.param.u64 %rd5, [p_ds]; add.u64 %rd5, %rd5, %rd10; st.global.f32 [%rd5], %f7;
    @!%p4 bra DONE;
    cvt.rn.f32.s32 %f9, %s1; mul.f32 %f9, %f9, %f7;
    add.u64 %rd12, %rd12, %rd10; st.global.f32 [%rd12], %f9;
DONE:
    ret;
}

// 5. q4_hc_combine_b(res_hc, bout, hc_lo, lo_stride, lo_off, iscale, extra, egate, dim, b_tok)
// b = bout[t,i] + (extra ? extra[t,i] * sigmoid(egate[t]) : 0)
// res_hc[t,s,i] += b * 2.0 * sigmoid(hc_lo[t*lo_stride + lo_off + s] * iscale) for s=0..3.
// Launch: grid=div_ceil(b_tok * dim, 128), block=128.
.visible .entry q4_hc_combine_b(
    .param .u64 p_res,
    .param .u64 p_bout,
    .param .u64 p_lo,
    .param .u32 p_lostr,
    .param .u32 p_looff,
    .param .f32 p_iscale,
    .param .u64 p_extra,
    .param .u64 p_egate,
    .param .u32 p_dim,
    .param .u32 p_btok
) {
    .reg .pred %p<3>;
    .reg .b32 %r<12>;
    .reg .f32 %f<7>;
    .reg .b64 %rd<9>;

    ld.param.u32 %r1, [p_dim];
    ld.param.u32 %r2, [p_btok];
    mul.lo.u32 %r3, %r1, %r2;
    mov.u32 %r4, %ctaid.x; mov.u32 %r5, %ntid.x; mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6; // t*dim + i
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra DONE;

    div.u32 %r8, %r7, %r1;         // t
    rem.u32 %r9, %r7, %r1;         // i

    mul.wide.u32 %rd6, %r7, 4;
    ld.param.u64 %rd2, [p_bout]; add.u64 %rd2, %rd2, %rd6;
    ld.global.f32 %f1, [%rd2];

    ld.param.u64 %rd4, [p_extra];
    setp.ne.u64 %p2, %rd4, 0;
    @!%p2 bra NO_EX;
    add.u64 %rd4, %rd4, %rd6; ld.global.f32 %f2, [%rd4];
    ld.param.u64 %rd5, [p_egate];
    mul.wide.u32 %rd8, %r8, 4; add.u64 %rd5, %rd5, %rd8;
    ld.global.nc.f32 %f3, [%rd5];
    neg.f32 %f3, %f3; mul.f32 %f3, %f3, 0f3fb8aa3b; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.rn.f32 %f3, %f3;
    fma.rn.f32 %f1, %f2, %f3, %f1;
NO_EX:
    ld.param.u32 %r10, [p_lostr];
    ld.param.u32 %r11, [p_looff];
    mad.lo.u32 %r10, %r8, %r10, %r11;
    mul.wide.u32 %rd8, %r10, 4;
    ld.param.u64 %rd3, [p_lo]; add.u64 %rd3, %rd3, %rd8;
    ld.param.f32 %f0, [p_iscale];

    shl.b32 %r10, %r1, 2;
    mad.lo.u32 %r10, %r8, %r10, %r9;
    mul.wide.u32 %rd8, %r10, 4;
    ld.param.u64 %rd1, [p_res]; add.u64 %rd1, %rd1, %rd8;
    mul.wide.u32 %rd7, %r1, 4;

    ld.global.nc.f32 %f4, [%rd3+0]; mul.f32 %f4, %f4, %f0;
    neg.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.rn.f32 %f4, %f4; mul.f32 %f4, %f4, 2.0;
    ld.global.f32 %f5, [%rd1]; fma.rn.f32 %f5, %f1, %f4, %f5; st.global.f32 [%rd1], %f5;
    add.u64 %rd1, %rd1, %rd7;
    ld.global.nc.f32 %f4, [%rd3+4]; mul.f32 %f4, %f4, %f0;
    neg.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.rn.f32 %f4, %f4; mul.f32 %f4, %f4, 2.0;
    ld.global.f32 %f5, [%rd1]; fma.rn.f32 %f5, %f1, %f4, %f5; st.global.f32 [%rd1], %f5;
    add.u64 %rd1, %rd1, %rd7;
    ld.global.nc.f32 %f4, [%rd3+8]; mul.f32 %f4, %f4, %f0;
    neg.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.rn.f32 %f4, %f4; mul.f32 %f4, %f4, 2.0;
    ld.global.f32 %f5, [%rd1]; fma.rn.f32 %f5, %f1, %f4, %f5; st.global.f32 [%rd1], %f5;
    add.u64 %rd1, %rd1, %rd7;
    ld.global.nc.f32 %f4, [%rd3+12]; mul.f32 %f4, %f4, %f0;
    neg.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.rn.f32 %f4, %f4; mul.f32 %f4, %f4, 2.0;
    ld.global.f32 %f5, [%rd1]; fma.rn.f32 %f5, %f1, %f4, %f5; st.global.f32 [%rd1], %f5;
DONE:
    ret;
}

// 5b. q4_hc_combine_norm_quant_b(res_hc, bout, miss, hc_lo, lo_stride, lo_off, iscale,
//     extra, egate, w_norm, out_xn, out_qs, out_ds, out_dsum, dim, b_tok, out_tok0, eps)
// Fuses optional CPU-miss add + HC residual combine + next per-stream RMSNorm + Q8_0 + dsum.
// Keeps updated res_hc[t, s, 0..dim] in bank-conflict-free shared memory when dim <= 2048.
// Launch: grid=(b_tok * 4), block=256.
.visible .entry q4_hc_combine_norm_quant_b(
    .param .u64 p_res,
    .param .u64 p_bout,
    .param .u64 p_miss,
    .param .u64 p_lo,
    .param .u32 p_lostr,
    .param .u32 p_looff,
    .param .f32 p_iscale,
    .param .u64 p_extra,
    .param .u64 p_egate,
    .param .u64 p_w,
    .param .u64 p_xn,
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u64 p_dsum,
    .param .u32 p_dim,
    .param .u32 p_btok,
    .param .u32 p_out_tok0,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 smem_r[16];
    .shared .align 16 .f32 smem_v[2048];
    .reg .pred %p<8>;
    .reg .b32 %r<20>, %smp;
    .reg .s32 %s0, %s1, %s2;
    .reg .f32 %f<18>;
    .reg .b64 %rd<18>;

    ld.param.u32 %r1, [p_dim];
    mov.u32 %r10, %ctaid.x;        // t*4 + s
    ld.param.u32 %r11, [p_btok];
    shl.b32 %r11, %r11, 2;
    setp.ge.u32 %p1, %r10, %r11;
    @%p1 bra DONE;
    shr.u32 %r16, %r10, 2;         // t
    and.b32 %r14, %r10, 3;         // s in 0..3
    ld.param.u32 %r17, [p_out_tok0];
    setp.ge.u32 %p7, %r16, %r17;   // emit norm/quant for t >= out_tok0
    setp.le.u32 %p6, %r1, 2048;    // cache updated stream in smem_v

    // Per-CTA scalar stream weight alpha_s = 2 * sigmoid(hc_lo[t*lo_stride + lo_off + s] * iscale).
    ld.param.u32 %r18, [p_lostr];
    ld.param.u32 %r19, [p_looff];
    mad.lo.u32 %r18, %r16, %r18, %r19;
    add.u32 %r18, %r18, %r14;
    mul.wide.u32 %rd5, %r18, 4;
    ld.param.u64 %rd6, [p_lo]; add.u64 %rd6, %rd6, %rd5;
    ld.global.nc.f32 %f16, [%rd6];
    ld.param.f32 %f0, [p_iscale];
    mul.f32 %f16, %f16, %f0;
    neg.f32 %f16, %f16; mul.f32 %f16, %f16, 0f3fb8aa3b;
    ex2.approx.f32 %f16, %f16; add.f32 %f16, %f16, 1.0;
    rcp.rn.f32 %f16, %f16; mul.f32 %f16, %f16, 2.0;

    mul.lo.u32 %r18, %r16, %r1;    // t * dim
    mul.wide.u32 %rd5, %r18, 4;
    ld.param.u64 %rd14, [p_bout]; add.u64 %rd14, %rd14, %rd5;
    ld.param.u64 %rd15, [p_miss];
    setp.ne.u64 %p2, %rd15, 0;
    @%p2 add.u64 %rd15, %rd15, %rd5;
    ld.param.u64 %rd16, [p_extra];
    setp.ne.u64 %p5, %rd16, 0;
    mov.f32 %f17, 0.0;
    @!%p5 bra NO_EG;
    add.u64 %rd16, %rd16, %rd5;
    mul.wide.u32 %rd6, %r16, 4;
    ld.param.u64 %rd17, [p_egate]; add.u64 %rd17, %rd17, %rd6;
    ld.global.nc.f32 %f17, [%rd17];
    neg.f32 %f17, %f17; mul.f32 %f17, %f17, 0f3fb8aa3b;
    ex2.approx.f32 %f17, %f17; add.f32 %f17, %f17, 1.0;
    rcp.rn.f32 %f17, %f17;
NO_EG:
    mul.lo.u32 %r12, %r10, %r1;    // (t*4 + s) * dim
    mul.wide.u32 %rd10, %r12, 4;
    ld.param.u64 %rd1, [p_res]; add.u64 %rd1, %rd1, %rd10;

    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;          // lane
    shr.u32 %r4, %r2, 5;           // warp 0..7
    shr.u32 %r7, %r1, 5;           // n_blocks per stream

    mov.f32 %f2, 0.0;
    mov.u32 %r8, %r4;
SS_L:
    setp.ge.u32 %p1, %r8, %r7;
    @%p1 bra SS_D;
    shl.b32 %r9, %r8, 5; add.u32 %r9, %r9, %r3;
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd14, %rd5; ld.global.nc.f32 %f3, [%rd6];
    @%p2 add.u64 %rd7, %rd15, %rd5;
    @%p2 ld.global.nc.f32 %f4, [%rd7];
    @%p2 add.f32 %f3, %f3, %f4;
    @%p5 add.u64 %rd8, %rd16, %rd5;
    @%p5 ld.global.nc.f32 %f4, [%rd8];
    @%p5 fma.rn.f32 %f3, %f4, %f17, %f3;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f5, [%rd6];
    fma.rn.f32 %f3, %f3, %f16, %f5;
    st.global.f32 [%rd6], %f3;
    @!%p7 bra SS_N;
    @%p6 shl.b32 %r6, %r9, 2;
    @%p6 mov.u32 %smp, smem_v;
    @%p6 add.u32 %smp, %smp, %r6;
    @%p6 st.shared.f32 [%smp], %f3;
    fma.rn.f32 %f2, %f3, %f3, %f2;
SS_N:
    add.u32 %r8, %r8, 8;
    bra SS_L;
SS_D:
    @!%p7 bra DONE;
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra SK_S;
    shl.b32 %r6, %r4, 2; mov.u32 %smp, smem_r; add.u32 %smp, %smp, %r6;
    st.shared.f32 [%smp], %f2;
SK_S:
    bar.sync 0;
    setp.eq.u32 %p1, %r2, 0;
    @!%p1 bra SK_R;
    ld.param.f32 %f1, [p_eps];
    ld.shared.f32 %f5, [smem_r+0];
    ld.shared.f32 %f6, [smem_r+4];  add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem_r+8];  add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem_r+12]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem_r+16]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem_r+20]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem_r+24]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem_r+28]; add.f32 %f5, %f5, %f6;
    cvt.rn.f32.u32 %f7, %r1;
    div.rn.f32 %f5, %f5, %f7; add.f32 %f5, %f5, %f1;
    sqrt.rn.f32 %f5, %f5; rcp.rn.f32 %f5, %f5;
    st.shared.f32 [smem_r+32], %f5;
SK_R:
    bar.sync 0;
    ld.shared.f32 %f8, [smem_r+32];

    sub.u32 %r18, %r16, %r17;      // out_t = t - out_tok0
    shl.b32 %r18, %r18, 2; add.u32 %r18, %r18, %r14;
    mul.lo.u32 %r12, %r18, %r1;    // (out_t*4 + s) * dim
    mul.wide.u32 %rd10, %r12, 4;
    mul.lo.u32 %r15, %r14, %r1;    // s * dim
    mul.wide.u32 %rd12, %r15, 4;
    ld.param.u64 %rd2, [p_w];   add.u64 %rd2, %rd2, %rd12;
    ld.param.u64 %rd11, [p_xn]; add.u64 %rd11, %rd11, %rd10;
    ld.param.u64 %rd3, [p_qs];  cvt.u64.u32 %rd5, %r12; add.u64 %rd3, %rd3, %rd5;
    shr.u32 %r13, %r12, 5; mul.wide.u32 %rd5, %r13, 4;
    ld.param.u64 %rd4, [p_ds];  add.u64 %rd4, %rd4, %rd5;
    ld.param.u64 %rd13, [p_dsum];
    setp.ne.u64 %p4, %rd13, 0;
    @%p4 add.u64 %rd13, %rd13, %rd5;

    mov.u32 %r8, %r4;
QL:
    setp.ge.u32 %p1, %r8, %r7;
    @%p1 bra DONE;
    shl.b32 %r9, %r8, 5; add.u32 %r9, %r9, %r3;
    mul.wide.u32 %rd5, %r9, 4;
    @%p6 shl.b32 %r6, %r9, 2;
    @%p6 mov.u32 %smp, smem_v;
    @%p6 add.u32 %smp, %smp, %r6;
    @%p6 ld.shared.f32 %f9, [%smp];
    @!%p6 add.u64 %rd6, %rd1, %rd5;
    @!%p6 ld.global.f32 %f9, [%rd6];
    add.u64 %rd7, %rd2, %rd5; ld.global.nc.f32 %f10, [%rd7];
    mul.f32 %f9, %f9, %f8; mul.f32 %f9, %f9, %f10;
    add.u64 %rd8, %rd11, %rd5; st.global.f32 [%rd8], %f9;

    abs.f32 %f11, %f9;
    shfl.sync.bfly.b32 %f12, %f11, 16, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  8, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  4, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  2, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  1, 31, 0xffffffff; max.f32 %f11, %f11, %f12;

    mov.f32 %f13, 0f42fe0000;
    div.rn.f32 %f14, %f11, %f13;
    setp.gt.f32 %p2, %f11, 0.0;
    mov.f32 %f15, 0.0;
    @%p2 div.rn.f32 %f15, %f13, %f11;

    mul.f32 %f9, %f9, %f15;
    cvt.rni.s32.f32 %s0, %f9;
    max.s32 %s0, %s0, -127; min.s32 %s0, %s0, 127;
    cvt.u64.u32 %rd9, %r9; add.u64 %rd9, %rd3, %rd9;
    st.global.s8 [%rd9], %s0;

    @%p4 mov.s32 %s1, %s0;
    @%p4 shfl.sync.bfly.b32 %s2, %s1, 16, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  8, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  4, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  2, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  1, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;

    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra QN;
    mul.wide.u32 %rd9, %r8, 4;
    add.u64 %rd6, %rd4, %rd9; st.global.f32 [%rd6], %f14;
    @!%p4 bra QN;
    cvt.rn.f32.s32 %f12, %s1; mul.f32 %f12, %f12, %f14;
    add.u64 %rd6, %rd13, %rd9; st.global.f32 [%rd6], %f12;
QN:
    add.u32 %r8, %r8, 8;
    bra QL;
DONE:
    ret;
}

// 6. q4_ple_gate_conv_add_b(res_hc, key, val, w_nk, w_nq, w_nc, w_conv, hist, tmp_norm, hpos, dim, b_tok, commit_n, eps)
// Rollback-safe batched layer-1 PLE (k=4, dil=3, hist=9, b_tok <= 8).
// Always stores normed[t] into tmp_norm[t, s, i] and reads t-3/t-6 from tmp_norm when in-batch!
// Writes hist[(hpos+t)%9] ONLY for t < commit_n. If p_res == 0: fast commit-only copy tmp_norm -> hist!
// Launch: grid=(4), block=256.
.visible .entry q4_ple_gate_conv_add_b(
    .param .u64 p_res,
    .param .u64 p_key,
    .param .u64 p_val,
    .param .u64 p_wnk,
    .param .u64 p_wnq,
    .param .u64 p_wnc,
    .param .u64 p_wconv,
    .param .u64 p_hist,
    .param .u64 p_tmp,
    .param .u32 p_hpos,
    .param .u32 p_dim,
    .param .u32 p_btok,
    .param .u32 p_commit,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm_a[8];
    .shared .align 4 .f32 sm_b[8];
    .shared .align 4 .f32 sm_sc[4];
    .reg .pred %p<6>;
    .reg .b32 %r<22>, %smp, %t;
    .reg .f32 %f<20>;
    .reg .b64 %rd<20>;

    ld.param.u32 %r1, [p_dim];     // 2048
    shl.b32 %r12, %r1, 2;          // hc_dim = 8192
    mov.u32 %r2, %ctaid.x;         // stream s
    mul.lo.u32 %r3, %r2, %r1;      // s * dim
    mul.wide.u32 %rd10, %r3, 4;
    mov.u32 %r4, %tid.x;           // 0..255
    and.b32 %r5, %r4, 31;
    shr.u32 %r6, %r4, 5;

    ld.param.u64 %rd8, [p_hist];
    ld.param.u64 %rd16, [p_tmp];
    ld.param.u32 %r15, [p_hpos];
    ld.param.u32 %r16, [p_btok];
    ld.param.u32 %r17, [p_commit];
    ld.param.u64 %rd17, [p_res];
    setp.eq.u64 %p0, %rd17, 0;
    @!%p0 bra FULL_PLE;

    // Fast commit-only: copy tmp_norm[t, s, i] -> hist[(hpos+t)%9, s, i] for t in 0..commit_n
    mov.u32 %t, 0;
CO_T:
    setp.ge.u32 %p1, %t, %r17;
    @%p1 bra DONE;
    add.u32 %r10, %r15, %t; rem.u32 %r10, %r10, 9;
    mad.lo.u32 %r10, %r10, %r12, %r3;
    mad.lo.u32 %r11, %t, %r12, %r3;
    mul.wide.u32 %rd12, %r10, 4; add.u64 %rd12, %rd8, %rd12;
    mul.wide.u32 %rd13, %r11, 4; add.u64 %rd13, %rd16, %rd13;
    mov.u32 %r7, %r4;
CO_I:
    setp.ge.u32 %p2, %r7, %r1; @%p2 bra CO_TN;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd14, %rd13, %rd9; ld.global.nc.f32 %f3, [%rd14];
    add.u64 %rd14, %rd12, %rd9; st.global.f32 [%rd14], %f3;
    add.u32 %r7, %r7, 256; bra CO_I;
CO_TN:
    add.u32 %t, %t, 1; bra CO_T;

FULL_PLE:
    ld.param.u64 %rd4, [p_wnk]; add.u64 %rd4, %rd4, %rd10;
    ld.param.u64 %rd5, [p_wnq]; add.u64 %rd5, %rd5, %rd10;
    ld.param.u64 %rd6, [p_wnc]; add.u64 %rd6, %rd6, %rd10;
    ld.param.u64 %rd7, [p_wconv];
    ld.param.f32 %f0, [p_eps];
    ld.param.u64 %rd18, [p_key];
    ld.param.u64 %rd19, [p_val];

    mov.u32 %t, 0;
T_LOOP:
    setp.ge.u32 %p1, %t, %r16;
    @%p1 bra DONE;
    mad.lo.u32 %r18, %t, %r12, %r3;
    mul.wide.u32 %rd11, %r18, 4;
    add.u64 %rd1, %rd17, %rd11;    // res[t, s]
    add.u64 %rd2, %rd18, %rd11;    // key[t, s]
    mul.lo.u32 %r19, %t, %r1; mul.wide.u32 %rd9, %r19, 4;
    add.u64 %rd3, %rd19, %rd9;     // val[t]

    // Pass 1: ss_key, ss_query
    mov.f32 %f1, 0.0; mov.f32 %f2, 0.0;
    mov.u32 %r7, %r4;
P1:
    setp.ge.u32 %p2, %r7, %r1; @%p2 bra P1_D;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd11, %rd2, %rd9; ld.global.f32 %f3, [%rd11];
    add.u64 %rd11, %rd1, %rd9; ld.global.f32 %f4, [%rd11];
    fma.rn.f32 %f1, %f3, %f3, %f1;
    fma.rn.f32 %f2, %f4, %f4, %f2;
    add.u32 %r7, %r7, 256; bra P1;
P1_D:
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra P1_B;
    shl.b32 %r8, %r6, 2;
    mov.u32 %smp, sm_a; add.u32 %smp, %smp, %r8; st.shared.f32 [%smp], %f1;
    mov.u32 %smp, sm_b; add.u32 %smp, %smp, %r8; st.shared.f32 [%smp], %f2;
P1_B:
    bar.sync 0;
    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra P1_B2;
    mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.u32 %r8, 0;
R1:
    setp.ge.u32 %p3, %r8, 32; @%p3 bra R1_E;
    mov.u32 %smp, sm_a; add.u32 %smp, %smp, %r8; ld.shared.f32 %f3, [%smp]; add.f32 %f1, %f1, %f3;
    mov.u32 %smp, sm_b; add.u32 %smp, %smp, %r8; ld.shared.f32 %f4, [%smp]; add.f32 %f2, %f2, %f4;
    add.u32 %r8, %r8, 4; bra R1;
R1_E:
    cvt.rn.f32.u32 %f6, %r1;
    div.rn.f32 %f1, %f1, %f6; add.f32 %f1, %f1, %f0; sqrt.rn.f32 %f1, %f1; rcp.rn.f32 %f1, %f1;
    div.rn.f32 %f2, %f2, %f6; add.f32 %f2, %f2, %f0; sqrt.rn.f32 %f2, %f2; rcp.rn.f32 %f2, %f2;
    st.shared.f32 [sm_sc+0], %f1; st.shared.f32 [sm_sc+4], %f2;
P1_B2:
    bar.sync 0;
    ld.shared.f32 %f10, [sm_sc+0];
    ld.shared.f32 %f11, [sm_sc+4];

    // Pass 2: dot(norm_k, norm_q) + ss_val
    mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.u32 %r7, %r4;
P2:
    setp.ge.u32 %p2, %r7, %r1; @%p2 bra P2_D;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd11, %rd2, %rd9; ld.global.f32 %f3, [%rd11];
    add.u64 %rd11, %rd4, %rd9; ld.global.nc.f32 %f4, [%rd11];
    mul.f32 %f3, %f3, %f10; mul.f32 %f3, %f3, %f4;
    add.u64 %rd11, %rd1, %rd9; ld.global.f32 %f5, [%rd11];
    add.u64 %rd11, %rd5, %rd9; ld.global.nc.f32 %f6, [%rd11];
    mul.f32 %f5, %f5, %f11; mul.f32 %f5, %f5, %f6;
    fma.rn.f32 %f1, %f3, %f5, %f1;
    add.u64 %rd11, %rd3, %rd9; ld.global.nc.f32 %f7, [%rd11];
    fma.rn.f32 %f2, %f7, %f7, %f2;
    add.u32 %r7, %r7, 256; bra P2;
P2_D:
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra P2_B;
    shl.b32 %r8, %r6, 2;
    mov.u32 %smp, sm_a; add.u32 %smp, %smp, %r8; st.shared.f32 [%smp], %f1;
    mov.u32 %smp, sm_b; add.u32 %smp, %smp, %r8; st.shared.f32 [%smp], %f2;
P2_B:
    bar.sync 0;
    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra P2_B2;
    mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.u32 %r8, 0;
R2:
    setp.ge.u32 %p3, %r8, 32; @%p3 bra R2_E;
    mov.u32 %smp, sm_a; add.u32 %smp, %smp, %r8; ld.shared.f32 %f3, [%smp]; add.f32 %f1, %f1, %f3;
    mov.u32 %smp, sm_b; add.u32 %smp, %smp, %r8; ld.shared.f32 %f4, [%smp]; add.f32 %f2, %f2, %f4;
    add.u32 %r8, %r8, 4; bra R2;
R2_E:
    cvt.rn.f32.u32 %f6, %r1; sqrt.rn.f32 %f7, %f6;
    div.rn.f32 %f1, %f1, %f7;
    abs.f32 %f8, %f1; max.f32 %f8, %f8, 0f358637bd; sqrt.rn.f32 %f8, %f8;
    mov.f32 %f9, 0.0;
    setp.gt.f32 %p3, %f1, 0.0; @%p3 mov.f32 %f9, 1.0;
    setp.lt.f32 %p4, %f1, 0.0; @%p4 mov.f32 %f9, -1.0;
    mul.f32 %f8, %f8, %f9;
    neg.f32 %f8, %f8; mul.f32 %f8, %f8, 0f3fb8aa3b; ex2.approx.f32 %f8, %f8; add.f32 %f8, %f8, 1.0; rcp.rn.f32 %f8, %f8;
    mul.f32 %f9, %f8, %f8; div.rn.f32 %f2, %f2, %f6; fma.rn.f32 %f2, %f2, %f9, %f0;
    sqrt.rn.f32 %f2, %f2; rcp.rn.f32 %f2, %f2;
    st.shared.f32 [sm_sc+8], %f8; st.shared.f32 [sm_sc+12], %f2;
P2_B2:
    bar.sync 0;
    ld.shared.f32 %f12, [sm_sc+8];
    ld.shared.f32 %f13, [sm_sc+12];

    // tap0 (t-9) -> hist[(hpos+t)%9]; tap1 (t-6) -> t>=6 ? tmp[t-6] : hist[(hpos+t+3)%9];
    // tap2 (t-3) -> t>=3 ? tmp[t-3] : hist[(hpos+t+6)%9]
    add.u32 %r10, %r15, %t; rem.u32 %r10, %r10, 9;
    mad.lo.u32 %r20, %r10, %r12, %r3;
    mul.wide.u32 %rd12, %r20, 4; add.u64 %rd12, %rd8, %rd12; // tap0 + optional commit slot

    setp.ge.u32 %p4, %t, 6;
    @%p4 sub.u32 %r11, %t, 6;
    @!%p4 add.u32 %r11, %r10, 3;
    @!%p4 rem.u32 %r11, %r11, 9;
    mad.lo.u32 %r20, %r11, %r12, %r3;
    mul.wide.u32 %rd13, %r20, 4;
    @%p4 add.u64 %rd13, %rd16, %rd13;
    @!%p4 add.u64 %rd13, %rd8, %rd13;

    setp.ge.u32 %p4, %t, 3;
    @%p4 sub.u32 %r13, %t, 3;
    @!%p4 add.u32 %r13, %r10, 6;
    @!%p4 rem.u32 %r13, %r13, 9;
    mad.lo.u32 %r20, %r13, %r12, %r3;
    mul.wide.u32 %rd14, %r20, 4;
    @%p4 add.u64 %rd14, %rd16, %rd14;
    @!%p4 add.u64 %rd14, %rd8, %rd14;

    setp.lt.u32 %p5, %t, %r17;     // commit this frame to hist?
    mul.wide.u32 %rd15, %r18, 4; add.u64 %rd15, %rd16, %rd15; // tmp[t, s]

    mov.u32 %r7, %r4;
P3:
    setp.ge.u32 %p2, %r7, %r1; @%p2 bra T_NEXT;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd11, %rd3, %rd9; ld.global.nc.f32 %f3, [%rd11];
    mul.f32 %f3, %f3, %f12;
    add.u64 %rd11, %rd6, %rd9; ld.global.nc.f32 %f4, [%rd11];
    mul.f32 %f5, %f3, %f13; mul.f32 %f5, %f5, %f4; // normed

    add.u64 %rd11, %rd15, %rd9; st.global.f32 [%rd11], %f5;

    add.u64 %rd11, %rd12, %rd9; ld.global.f32 %f6, [%rd11];
    @%p5 st.global.f32 [%rd11], %f5;
    add.u64 %rd11, %rd13, %rd9; ld.global.f32 %f7, [%rd11];
    add.u64 %rd11, %rd14, %rd9; ld.global.f32 %f8, [%rd11];

    add.u32 %r14, %r3, %r7;
    mul.wide.u32 %rd11, %r14, 16; add.u64 %rd11, %rd7, %rd11;
    ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd11];

    mul.f32 %f9, %f14, %f6;
    fma.rn.f32 %f9, %f15, %f7, %f9;
    fma.rn.f32 %f9, %f16, %f8, %f9;
    fma.rn.f32 %f9, %f17, %f5, %f9;
    neg.f32 %f18, %f9; mul.f32 %f18, %f18, 0f3fb8aa3b; ex2.approx.f32 %f18, %f18; add.f32 %f18, %f18, 1.0; div.rn.f32 %f9, %f9, %f18;

    add.u64 %rd11, %rd1, %rd9; ld.global.f32 %f19, [%rd11];
    add.f32 %f19, %f19, %f3; add.f32 %f19, %f19, %f9;
    st.global.f32 [%rd11], %f19;
    add.u32 %r7, %r7, 256; bra P3;
T_NEXT:
    bar.sync 0;
    add.u32 %t, %t, 1;
    bra T_LOOP;
DONE:
    ret;
}

// 7. q4_gdn_conv_silu_b(qkvz, cstate, cw, out_conv, out_z, conv_dim, z_dim, b_tok, commit_n, eps)
// Rollback-safe batched depthwise conv1d (d_conv=4, hist=3) + SiLU + fused in-register L2 norm on
// Q/K heads 0..31 (ch < 4096) + contiguous z extraction!
// If out_conv == 0: fast commit-only mode (shifts cstate through commit_n tokens).
// Launch: grid=div_ceil(conv_dim, 128), block=128.
.visible .entry q4_gdn_conv_silu_b(
    .param .u64 p_qkvz,
    .param .u64 p_cs,
    .param .u64 p_cw,
    .param .u64 p_oconv,
    .param .u64 p_oz,
    .param .u32 p_cdim,
    .param .u32 p_zdim,
    .param .u32 p_btok,
    .param .u32 p_commit,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm_ss[4];
    .reg .pred %p<7>;
    .reg .b32 %r<14>, %smp;
    .reg .f32 %f<15>;
    .reg .b64 %rd<14>;

    ld.param.u32 %r1, [p_cdim];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4; // ch
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    ld.param.u32 %r6, [p_zdim];
    add.u32 %r7, %r1, %r6;         // qkvz row stride = conv_dim + z_dim
    ld.param.u32 %r8, [p_btok];
    ld.param.u32 %r9, [p_commit];

    ld.param.u64 %rd1, [p_qkvz];
    ld.param.u64 %rd2, [p_cs];
    ld.param.u64 %rd4, [p_oconv];
    ld.param.u64 %rd5, [p_oz];
    setp.ne.u64 %p0, %rd4, 0;      // want_out
    setp.ne.u64 %p3, %rd5, 0;
    setp.lt.u32 %p4, %r5, %r6;
    and.pred %p3, %p3, %p4;        // copy_z

    mul.wide.u32 %rd7, %r5, 12; add.u64 %rd7, %rd2, %rd7;
    ld.global.f32 %f1, [%rd7+0];
    ld.global.f32 %f2, [%rd7+4];
    ld.global.f32 %f3, [%rd7+8];

    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd1, %rd1, %rd6;      // &qkvz[0, ch]
    mul.wide.u32 %rd9, %r7, 4;     // qkvz row stride bytes
    mul.wide.u32 %rd10, %r1, 4;    // conv_dim bytes
    mul.wide.u32 %rd11, %r6, 4;    // z_dim bytes

    @!%p0 bra COMMIT_ONLY;
    ld.param.u64 %rd3, [p_cw];
    mul.wide.u32 %rd8, %r5, 16; add.u64 %rd8, %rd3, %rd8;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd8];
    add.u64 %rd4, %rd4, %rd6;
    @%p3 add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd12, %rd1, %rd10;    // &qkvz[0, conv_dim + ch]
    and.b32 %r12, %r4, 31;
    shr.u32 %r13, %r4, 5;
    shl.b32 %r13, %r13, 2; mov.u32 %smp, sm_ss; add.u32 %smp, %smp, %r13;
    setp.eq.u32 %p6, %r12, 0;
    setp.lt.u32 %p5, %r2, 32;      // uniform: Q (0..15) + K (16..31) heads
    add.u32 %r13, %r2, 1; shl.b32 %r13, %r13, 7;
    setp.le.u32 %p1, %r13, %r1;    // uniform: full 128-thread CTA
    and.pred %p5, %p5, %p1;
    ld.param.f32 %f14, [p_eps];

    mov.u32 %r10, 0;
FL:
    setp.ge.u32 %p2, %r10, %r8;
    @%p2 bra DONE;
    ld.global.nc.f32 %f0, [%rd1];
    mul.f32 %f8, %f1, %f4;
    fma.rn.f32 %f8, %f2, %f5, %f8;
    fma.rn.f32 %f8, %f3, %f6, %f8;
    fma.rn.f32 %f8, %f0, %f7, %f8;
    neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3fb8aa3b; ex2.approx.f32 %f9, %f9;
    add.f32 %f9, %f9, 1.0; div.rn.f32 %f10, %f8, %f9;
    @!%p5 bra NO_L2;
    mul.f32 %f12, %f10, %f10;
    shfl.sync.bfly.b32 %f13, %f12, 16, 31, 0xffffffff; add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12,  8, 31, 0xffffffff; add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12,  4, 31, 0xffffffff; add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12,  2, 31, 0xffffffff; add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12,  1, 31, 0xffffffff; add.f32 %f12, %f12, %f13;
    @%p6 st.shared.f32 [%smp], %f12;
    bar.sync 0;
    ld.shared.f32 %f12, [sm_ss+0];
    ld.shared.f32 %f13, [sm_ss+4];  add.f32 %f12, %f12, %f13;
    ld.shared.f32 %f13, [sm_ss+8];  add.f32 %f12, %f12, %f13;
    ld.shared.f32 %f13, [sm_ss+12]; add.f32 %f12, %f12, %f13;
    bar.sync 0;
    add.f32 %f12, %f12, %f14; sqrt.rn.f32 %f12, %f12; rcp.rn.f32 %f12, %f12;
    mul.f32 %f10, %f10, %f12;
NO_L2:
    st.global.f32 [%rd4], %f10;

    mov.f32 %f1, %f2; mov.f32 %f2, %f3; mov.f32 %f3, %f0;
    add.u32 %r11, %r10, 1;
    setp.eq.u32 %p2, %r11, %r9;
    @%p2 st.global.f32 [%rd7+0], %f1;
    @%p2 st.global.f32 [%rd7+4], %f2;
    @%p2 st.global.f32 [%rd7+8], %f3;

    @%p3 ld.global.nc.f32 %f11, [%rd12];
    @%p3 st.global.f32 [%rd5], %f11;
    @%p3 add.u64 %rd12, %rd12, %rd9;
    @%p3 add.u64 %rd5, %rd5, %rd11;

    add.u64 %rd1, %rd1, %rd9;
    add.u64 %rd4, %rd4, %rd10;
    add.u32 %r10, %r10, 1;
    bra FL;

COMMIT_ONLY:
    setp.eq.u32 %p2, %r9, 0;
    @%p2 bra DONE;
    mov.u32 %r10, 0;
CL:
    setp.ge.u32 %p2, %r10, %r9;
    @%p2 bra CST;
    ld.global.nc.f32 %f0, [%rd1];
    mov.f32 %f1, %f2; mov.f32 %f2, %f3; mov.f32 %f3, %f0;
    add.u64 %rd1, %rd1, %rd9;
    add.u32 %r10, %r10, 1;
    bra CL;
CST:
    st.global.f32 [%rd7+0], %f1;
    st.global.f32 [%rd7+4], %f2;
    st.global.f32 [%rd7+8], %f3;
DONE:
    ret;
}

// 9. q4_qsa_norm_rope_kv_b(q_full, k, v, qn, kn, q_out, kc, vc, cos, sin, pos0, b_tok, eps)
// Batched QSA RMSNorm + partial NeoX RoPE (rope_dim=64, head_dim=256) + F16 KV write.
// Launch: grid=(b_tok * 18), block=256.
.visible .entry q4_qsa_norm_rope_kv_b(
    .param .u64 p_qfull,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_qn,
    .param .u64 p_kn,
    .param .u64 p_qout,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_pos0,
    .param .u32 p_btok,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm_v[256];
    .shared .align 4 .f32 sm_ss[8];
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<13>, %smp;
    .reg .f32 %f<10>;
    .reg .b64 %rd<8>;

    mov.u32 %r10, %ctaid.x;
    div.u32 %r11, %r10, 18;        // t
    ld.param.u32 %r12, [p_btok];
    setp.ge.u32 %p1, %r11, %r12;
    @%p1 bra EXIT;
    rem.u32 %r1, %r10, 18;         // h 0..17
    mov.u32 %r2, %tid.x;           // 0..255
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    ld.param.u32 %r12, [p_pos0];
    add.u32 %r12, %r12, %r11;      // pos = pos0 + t

    setp.lt.u32 %p1, %r1, 16;
    @%p1 bra LD_Q;
    sub.u32 %r5, %r1, 16;          // kh 0..1
    shl.b32 %r6, %r5, 8; add.u32 %r6, %r6, %r2; // kh*256 + tid
    mul.lo.u32 %r9, %r11, 9216; add.u32 %r9, %r9, %r6; // fused [q(8192); k(512); v(512)]
    mul.wide.u32 %rd2, %r9, 4;
    ld.param.u64 %rd1, [p_k]; add.u64 %rd1, %rd1, %rd2;
    ld.global.f32 %f0, [%rd1];
    ld.param.u64 %rd3, [p_kn];
    bra DO_NORM;
LD_Q:
    mul.lo.u32 %r9, %r11, 9216;    // t * 9216 (fused QKV stride)
    shl.b32 %r6, %r1, 9; add.u32 %r9, %r9, %r6; add.u32 %r9, %r9, %r2;
    mul.wide.u32 %rd2, %r9, 4;
    ld.param.u64 %rd1, [p_qfull]; add.u64 %rd1, %rd1, %rd2;
    ld.global.f32 %f0, [%rd1];
    ld.param.u64 %rd3, [p_qn];
DO_NORM:
    mul.f32 %f1, %f0, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra NB1;
    shl.b32 %r7, %r4, 2; mov.u32 %smp, sm_ss; add.u32 %smp, %smp, %r7;
    st.shared.f32 [%smp], %f1;
NB1:
    bar.sync 0;
    ld.shared.f32 %f1, [sm_ss+0];
    ld.shared.f32 %f2, [sm_ss+4];  add.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_ss+8];  add.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_ss+12]; add.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_ss+16]; add.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_ss+20]; add.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_ss+24]; add.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_ss+28]; add.f32 %f1, %f1, %f2;
    ld.param.f32 %f3, [p_eps];
    mul.f32 %f1, %f1, 0f3b800000; add.f32 %f1, %f1, %f3; sqrt.rn.f32 %f1, %f1; rcp.rn.f32 %f1, %f1;

    mul.wide.u32 %rd4, %r2, 4; add.u64 %rd3, %rd3, %rd4;
    ld.global.nc.f32 %f4, [%rd3];
    mul.f32 %f0, %f0, %f1; mul.f32 %f0, %f0, %f4;
    shl.b32 %r7, %r2, 2; mov.u32 %smp, sm_v; add.u32 %smp, %smp, %r7;
    st.shared.f32 [%smp], %f0;
    bar.sync 0;

    setp.lt.u32 %p3, %r2, 32;
    @!%p3 bra ROPE_D;
    shl.b32 %r9, %r12, 5; add.u32 %r9, %r9, %r2;
    mul.wide.u32 %rd5, %r9, 4;
    ld.param.u64 %rd6, [p_cos]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f5, [%rd6];
    ld.param.u64 %rd6, [p_sin]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f6, [%rd6];
    ld.shared.f32 %f7, [%smp+128];
    mul.f32 %f8, %f0, %f5; neg.f32 %f9, %f7; fma.rn.f32 %f8, %f9, %f6, %f8;
    mul.f32 %f9, %f0, %f6; fma.rn.f32 %f9, %f7, %f5, %f9;
    st.shared.f32 [%smp], %f8;
    st.shared.f32 [%smp+128], %f9;
ROPE_D:
    bar.sync 0;
    ld.shared.f32 %f0, [%smp];
    @!%p1 bra ST_KV;
    shl.b32 %r9, %r11, 12;         // t * 4096
    shl.b32 %r6, %r1, 8; add.u32 %r9, %r9, %r6; add.u32 %r9, %r9, %r2;
    mul.wide.u32 %rd4, %r9, 4;
    ld.param.u64 %rd5, [p_qout]; add.u64 %rd5, %rd5, %rd4;
    st.global.f32 [%rd5], %f0;
    ret;
ST_KV:
    cvt.rn.f16.f32 %h0, %f0;
    ld.param.u64 %rd1, [p_v]; add.u64 %rd1, %rd1, %rd2;
    ld.global.f32 %f7, [%rd1];
    cvt.rn.f16.f32 %h1, %f7;
    shl.b32 %r9, %r12, 9; add.u32 %r9, %r9, %r6;
    mul.wide.u32 %rd5, %r9, 2;
    ld.param.u64 %rd6, [p_kc]; add.u64 %rd6, %rd6, %rd5; st.global.u16 [%rd6], %h0;
    ld.param.u64 %rd6, [p_vc]; add.u64 %rd6, %rd6, %rd5; st.global.u16 [%rd6], %h1;
EXIT:
    ret;
}

// 10. q4_qsa_attn_f16_hd256_b(q, q_full, kc, vc, out, out_ds, out_dsum, sel_idx, sel_stride, pos0, top_pools, kpool, b_tok)
// 8-warp split-K batched QSA attention (n_heads=16, n_kv=2, hd=256, scale=0.0625) + sigmoid gate!
// Decides dense vs sparse PER TOKEN so batches straddling seq_len=2048 stay 100% exact!
// When out_ds != 0, quantizes output directly to Q8_0 (out=i8 qs, out_ds=f32 scales, optional out_dsum) via 8-lane sub-warp butterfly.
// Launch: grid=(b_tok * 16), block=256.
.visible .entry q4_qsa_attn_f16_hd256_b(
    .param .u64 p_q,
    .param .u64 p_qfull,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_out,
    .param .u64 p_out_ds,
    .param .u64 p_out_dsum,
    .param .u64 p_sel,
    .param .u32 p_sstr,
    .param .u32 p_pos0,
    .param .u32 p_top,
    .param .u32 p_kpool,
    .param .u32 p_btok
) {
    .shared .align 16 .f32 sm_m[8];
    .shared .align 16 .f32 sm_l[8];
    .shared .align 16 .f32 sm_acc[2048]; // 8 warps * 256 floats = 8192B
    .reg .pred %p<5>;
    .reg .b16 %h<8>;
    .reg .b32 %r<20>, %smp;
    .reg .s32 %s<6>;
    .reg .f32 %q<8>, %a<8>, %f<18>;
    .reg .b64 %rd<12>;

    mov.u32 %r16, %ctaid.x;
    shr.u32 %r17, %r16, 4;         // t
    ld.param.u32 %r18, [p_btok];
    setp.ge.u32 %p1, %r17, %r18;
    @%p1 bra EXIT;
    and.b32 %r1, %r16, 15;         // h 0..15

    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;          // lane
    shr.u32 %r4, %r2, 5;           // warp 0..7
    shl.b32 %r5, %r3, 2;           // lane * 4

    shl.b32 %r6, %r16, 8; add.u32 %r6, %r6, %r5; // (t*16+h)*256 + lane*4
    ld.param.u64 %rd1, [p_q];
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd5, %rd1, %rd5;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%rd5];
    ld.global.nc.v4.f32 {%q4, %q5, %q6, %q7}, [%rd5+512];
    mov.f32 %f0, 0f3d800000;       // 1/sqrt(256)
    mul.f32 %q0, %q0, %f0; mul.f32 %q1, %q1, %f0; mul.f32 %q2, %q2, %f0; mul.f32 %q3, %q3, %f0;
    mul.f32 %q4, %q4, %f0; mul.f32 %q5, %q5, %f0; mul.f32 %q6, %q6, %f0; mul.f32 %q7, %q7, %f0;

    shr.u32 %r7, %r1, 3; shl.b32 %r7, %r7, 8; add.u32 %r7, %r7, %r5;

    ld.param.u32 %r8, [p_pos0]; add.u32 %r8, %r8, %r17; add.u32 %r8, %r8, 1; // seq_len
    ld.param.u32 %r18, [p_kpool];
    div.u32 %r19, %r8, %r18;       // n_pool
    ld.param.u32 %r12, [p_top];
    ld.param.u64 %rd6, [p_sel];
    setp.ne.u64 %p4, %rd6, 0;
    setp.gt.u32 %p3, %r19, %r12;
    and.pred %p4, %p4, %p3;        // per-token is_sparse!
    @!%p4 bra NATT_OK;
    ld.param.u32 %r13, [p_sstr];
    mul.wide.u32 %rd7, %r17, %r13; shl.b64 %rd7, %rd7, 2; add.u64 %rd6, %rd6, %rd7;
    mul.lo.u32 %r14, %r19, %r18; sub.u32 %r14, %r8, %r14; // tail
    mad.lo.u32 %r8, %r12, %r18, %r14; // top_pools*kpool + tail
NATT_OK:
    ld.param.u64 %rd2, [p_kc];
    ld.param.u64 %rd3, [p_vc];
    mov.f32 %f1, 0fff800000; mov.f32 %f2, 0.0;
    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;

    mov.u32 %r9, %r4;
TL:
    setp.ge.u32 %p1, %r9, %r8;
    @%p1 bra TD;
    mov.u32 %r10, %r9;
    @!%p4 bra GOT_T;
    mul.wide.u32 %rd7, %r9, 4; add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u32 %r10, [%rd7];
GOT_T:
    shl.b32 %r11, %r10, 9; add.u32 %r11, %r11, %r7;
    mul.wide.u32 %rd8, %r11, 2;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.nc.v2.u32 {%r12, %r13}, [%rd9];
    ld.global.nc.v2.u32 {%r14, %r15}, [%rd9+256];
    mov.b32 {%h0, %h1}, %r12; mov.b32 {%h2, %h3}, %r13;
    mov.b32 {%h4, %h5}, %r14; mov.b32 {%h6, %h7}, %r15;
    cvt.f32.f16 %f3, %h0; cvt.f32.f16 %f4, %h1; cvt.f32.f16 %f5, %h2; cvt.f32.f16 %f6, %h3;
    mul.f32 %f7, %q0, %f3; fma.rn.f32 %f7, %q1, %f4, %f7; fma.rn.f32 %f7, %q2, %f5, %f7; fma.rn.f32 %f7, %q3, %f6, %f7;
    cvt.f32.f16 %f3, %h4; cvt.f32.f16 %f4, %h5; cvt.f32.f16 %f5, %h6; cvt.f32.f16 %f6, %h7;
    fma.rn.f32 %f7, %q4, %f3, %f7; fma.rn.f32 %f7, %q5, %f4, %f7; fma.rn.f32 %f7, %q6, %f5, %f7; fma.rn.f32 %f7, %q7, %f6, %f7;

    shfl.sync.bfly.b32 %f8, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7,  8, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7,  4, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7,  2, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7,  1, 31, 0xffffffff; add.f32 %f7, %f7, %f8;

    max.f32 %f9, %f1, %f7;
    sub.f32 %f10, %f1, %f9; mul.f32 %f10, %f10, 0f3fb8aa3b; ex2.approx.f32 %f10, %f10;
    setp.eq.f32 %p2, %f2, 0.0; @%p2 mov.f32 %f10, 0.0;
    sub.f32 %f11, %f7, %f9; mul.f32 %f11, %f11, 0f3fb8aa3b; ex2.approx.f32 %f11, %f11;
    fma.rn.f32 %f2, %f2, %f10, %f11;
    mov.f32 %f1, %f9;

    add.u64 %rd10, %rd3, %rd8;
    ld.global.nc.v2.u32 {%r12, %r13}, [%rd10];
    ld.global.nc.v2.u32 {%r14, %r15}, [%rd10+256];
    mov.b32 {%h0, %h1}, %r12; mov.b32 {%h2, %h3}, %r13;
    mov.b32 {%h4, %h5}, %r14; mov.b32 {%h6, %h7}, %r15;
    cvt.f32.f16 %f3, %h0; cvt.f32.f16 %f4, %h1; cvt.f32.f16 %f5, %h2; cvt.f32.f16 %f6, %h3;
    mul.f32 %a0, %a0, %f10; fma.rn.f32 %a0, %f11, %f3, %a0;
    mul.f32 %a1, %a1, %f10; fma.rn.f32 %a1, %f11, %f4, %a1;
    mul.f32 %a2, %a2, %f10; fma.rn.f32 %a2, %f11, %f5, %a2;
    mul.f32 %a3, %a3, %f10; fma.rn.f32 %a3, %f11, %f6, %a3;
    cvt.f32.f16 %f3, %h4; cvt.f32.f16 %f4, %h5; cvt.f32.f16 %f5, %h6; cvt.f32.f16 %f6, %h7;
    mul.f32 %a4, %a4, %f10; fma.rn.f32 %a4, %f11, %f3, %a4;
    mul.f32 %a5, %a5, %f10; fma.rn.f32 %a5, %f11, %f4, %a5;
    mul.f32 %a6, %a6, %f10; fma.rn.f32 %a6, %f11, %f5, %a6;
    mul.f32 %a7, %a7, %f10; fma.rn.f32 %a7, %f11, %f6, %a7;

    add.u32 %r9, %r9, 8;
    bra TL;
TD:
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra SK_ML;
    shl.b32 %r12, %r4, 2;
    mov.u32 %smp, sm_m; add.u32 %smp, %smp, %r12; st.shared.f32 [%smp], %f1;
    mov.u32 %smp, sm_l; add.u32 %smp, %smp, %r12; st.shared.f32 [%smp], %f2;
SK_ML:
    shl.b32 %r12, %r4, 8; add.u32 %r12, %r12, %r5; shl.b32 %r12, %r12, 2;
    mov.u32 %smp, sm_acc; add.u32 %smp, %smp, %r12;
    st.shared.v4.f32 [%smp], {%a0, %a1, %a2, %a3};
    st.shared.v4.f32 [%smp+512], {%a4, %a5, %a6, %a7};
    bar.sync 0;

    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra EXIT;

    mov.f32 %f7, 0fff800000;
    mov.u32 %r9, 0;
MW:
    setp.ge.u32 %p1, %r9, 32; @%p1 bra AINIT;
    mov.u32 %smp, sm_m; add.u32 %smp, %smp, %r9; ld.shared.f32 %f3, [%smp];
    max.f32 %f7, %f7, %f3;
    add.u32 %r9, %r9, 4; bra MW;
AINIT:
    mov.f32 %f16, 0.0;
    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;
    mov.u32 %r9, 0;
AW:
    setp.ge.u32 %p1, %r9, 8; @%p1 bra GATE;
    shl.b32 %r12, %r9, 2;
    mov.u32 %smp, sm_l; add.u32 %smp, %smp, %r12; ld.shared.f32 %f12, [%smp];
    setp.eq.f32 %p3, %f12, 0.0; @%p3 bra AWN;
    mov.u32 %smp, sm_m; add.u32 %smp, %smp, %r12; ld.shared.f32 %f3, [%smp];
    sub.f32 %f4, %f3, %f7; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4;
    fma.rn.f32 %f16, %f12, %f4, %f16;
    shl.b32 %r12, %r9, 8; add.u32 %r12, %r12, %r5; shl.b32 %r12, %r12, 2;
    mov.u32 %smp, sm_acc; add.u32 %smp, %smp, %r12;
    ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%smp];
    ld.shared.v4.f32 {%q4, %q5, %q6, %q7}, [%smp+512];
    fma.rn.f32 %a0, %q0, %f4, %a0; fma.rn.f32 %a1, %q1, %f4, %a1;
    fma.rn.f32 %a2, %q2, %f4, %a2; fma.rn.f32 %a3, %q3, %f4, %a3;
    fma.rn.f32 %a4, %q4, %f4, %a4; fma.rn.f32 %a5, %q5, %f4, %a5;
    fma.rn.f32 %a6, %q6, %f4, %a6; fma.rn.f32 %a7, %q7, %f4, %a7;
AWN:
    add.u32 %r9, %r9, 1; bra AW;

GATE:
    rcp.rn.f32 %f17, %f16; setp.eq.f32 %p3, %f16, 0.0; @%p3 mov.f32 %f17, 0.0;
    ld.param.u64 %rd10, [p_qfull];
    shr.u32 %r14, %r16, 4; mul.lo.u32 %r14, %r14, 9216;
    and.b32 %r9, %r16, 15; shl.b32 %r9, %r9, 9; add.u32 %r14, %r14, %r9;
    add.u32 %r14, %r14, 256; add.u32 %r14, %r14, %r5;
    mul.wide.u32 %rd11, %r14, 4; add.u64 %rd10, %rd10, %rd11;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%rd10];
    ld.global.nc.v4.f32 {%q4, %q5, %q6, %q7}, [%rd10+512];
    neg.f32 %q0, %q0; mul.f32 %q0, %q0, 0f3fb8aa3b; ex2.approx.f32 %q0, %q0; add.f32 %q0, %q0, 1.0; rcp.rn.f32 %q0, %q0;
    neg.f32 %q1, %q1; mul.f32 %q1, %q1, 0f3fb8aa3b; ex2.approx.f32 %q1, %q1; add.f32 %q1, %q1, 1.0; rcp.rn.f32 %q1, %q1;
    neg.f32 %q2, %q2; mul.f32 %q2, %q2, 0f3fb8aa3b; ex2.approx.f32 %q2, %q2; add.f32 %q2, %q2, 1.0; rcp.rn.f32 %q2, %q2;
    neg.f32 %q3, %q3; mul.f32 %q3, %q3, 0f3fb8aa3b; ex2.approx.f32 %q3, %q3; add.f32 %q3, %q3, 1.0; rcp.rn.f32 %q3, %q3;
    neg.f32 %q4, %q4; mul.f32 %q4, %q4, 0f3fb8aa3b; ex2.approx.f32 %q4, %q4; add.f32 %q4, %q4, 1.0; rcp.rn.f32 %q4, %q4;
    neg.f32 %q5, %q5; mul.f32 %q5, %q5, 0f3fb8aa3b; ex2.approx.f32 %q5, %q5; add.f32 %q5, %q5, 1.0; rcp.rn.f32 %q5, %q5;
    neg.f32 %q6, %q6; mul.f32 %q6, %q6, 0f3fb8aa3b; ex2.approx.f32 %q6, %q6; add.f32 %q6, %q6, 1.0; rcp.rn.f32 %q6, %q6;
    neg.f32 %q7, %q7; mul.f32 %q7, %q7, 0f3fb8aa3b; ex2.approx.f32 %q7, %q7; add.f32 %q7, %q7, 1.0; rcp.rn.f32 %q7, %q7;

    mul.f32 %a0, %a0, %f17; mul.f32 %a0, %a0, %q0;
    mul.f32 %a1, %a1, %f17; mul.f32 %a1, %a1, %q1;
    mul.f32 %a2, %a2, %f17; mul.f32 %a2, %a2, %q2;
    mul.f32 %a3, %a3, %f17; mul.f32 %a3, %a3, %q3;
    mul.f32 %a4, %a4, %f17; mul.f32 %a4, %a4, %q4;
    mul.f32 %a5, %a5, %f17; mul.f32 %a5, %a5, %q5;
    mul.f32 %a6, %a6, %f17; mul.f32 %a6, %a6, %q6;
    mul.f32 %a7, %a7, %f17; mul.f32 %a7, %a7, %q7;

    ld.param.u64 %rd4, [p_out];
    ld.param.u64 %rd10, [p_out_ds];
    setp.ne.u64 %p3, %rd10, 0;
    @%p3 bra QSA_QST;
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd4, %rd4, %rd5;
    st.global.v4.f32 [%rd4], {%a0, %a1, %a2, %a3};
    st.global.v4.f32 [%rd4+512], {%a4, %a5, %a6, %a7};
    bra EXIT;
QSA_QST:
    ld.param.u64 %rd11, [p_out_dsum];
    cvt.u64.u32 %rd5, %r6; add.u64 %rd4, %rd4, %rd5;
    and.b32 %r9, %r3, 7;
    setp.eq.u32 %p4, %r9, 0;
    shr.u32 %r14, %r6, 5;
    mul.wide.u32 %rd5, %r14, 4;
    add.u64 %rd10, %rd10, %rd5;
    setp.ne.u64 %p2, %rd11, 0;
    @%p2 add.u64 %rd11, %rd11, %rd5;
    and.pred %p2, %p2, %p4;
    mov.f32 %f7, 0f42fe0000;
    mov.u32 %r15, 0;
QSA_QL:
    abs.f32 %f3, %a0; abs.f32 %f4, %a1; max.f32 %f3, %f3, %f4;
    abs.f32 %f4, %a2; max.f32 %f3, %f3, %f4; abs.f32 %f4, %a3; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 4, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 2, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 1, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    div.rn.f32 %f12, %f3, %f7;
    setp.gt.f32 %p3, %f3, 0.0; mov.f32 %f4, 0.0; @%p3 div.rn.f32 %f4, %f7, %f3;
    mul.f32 %a0, %a0, %f4; cvt.rni.s32.f32 %s0, %a0; max.s32 %s0, %s0, -127; min.s32 %s0, %s0, 127;
    mul.f32 %a1, %a1, %f4; cvt.rni.s32.f32 %s1, %a1; max.s32 %s1, %s1, -127; min.s32 %s1, %s1, 127;
    mul.f32 %a2, %a2, %f4; cvt.rni.s32.f32 %s2, %a2; max.s32 %s2, %s2, -127; min.s32 %s2, %s2, 127;
    mul.f32 %a3, %a3, %f4; cvt.rni.s32.f32 %s3, %a3; max.s32 %s3, %s3, -127; min.s32 %s3, %s3, 127;
    and.b32 %r9, %s0, 0xff;
    and.b32 %r12, %s1, 0xff; shl.b32 %r12, %r12, 8;  or.b32 %r9, %r9, %r12;
    and.b32 %r12, %s2, 0xff; shl.b32 %r12, %r12, 16; or.b32 %r9, %r9, %r12;
    and.b32 %r12, %s3, 0xff; shl.b32 %r12, %r12, 24; or.b32 %r9, %r9, %r12;
    st.global.u32 [%rd4], %r9;
    add.s32 %s4, %s0, %s1; add.s32 %s5, %s2, %s3; add.s32 %s4, %s4, %s5;
    shfl.sync.bfly.b32 %s5, %s4, 4, 31, 0xffffffff; add.s32 %s4, %s4, %s5;
    shfl.sync.bfly.b32 %s5, %s4, 2, 31, 0xffffffff; add.s32 %s4, %s4, %s5;
    shfl.sync.bfly.b32 %s5, %s4, 1, 31, 0xffffffff; add.s32 %s4, %s4, %s5;
    @%p4 st.global.f32 [%rd10], %f12;
    cvt.rn.f32.s32 %f3, %s4; mul.f32 %f3, %f3, %f12;
    @%p2 st.global.f32 [%rd11], %f3;
    setp.ne.u32 %p3, %r15, 0;
    @%p3 bra EXIT;
    mov.u32 %r15, 1;
    mov.f32 %a0, %a4; mov.f32 %a1, %a5; mov.f32 %a2, %a6; mov.f32 %a3, %a7;
    add.u64 %rd4, %rd4, 128; add.u64 %rd10, %rd10, 16; add.u64 %rd11, %rd11, 16;
    bra QSA_QL;
EXIT:
    ret;
}

// 10b. q4_qsa_attn_f16_hd256_sk_part(q, kc, vc, scratch, sel_idx, pos0, top_pools, kpool, sk_shift)
// Cross-CTA split-K stage 1 for B=1 QSA FP16 decode attention (n_heads=16, n_kv=2, hd=256).
// Writes part_o[16*sk, 256] + part_m[16*sk] + part_l[16*sk] into reusable scratch (<= 129 KiB for sk=8).
// Launch: grid=(16 << sk_shift), block=256.
.visible .entry q4_qsa_attn_f16_hd256_sk_part(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_scr,
    .param .u64 p_sel,
    .param .u32 p_pos0,
    .param .u32 p_top,
    .param .u32 p_kpool,
    .param .u32 p_sk_sh
) {
    .shared .align 16 .f32 sm_m[8];
    .shared .align 16 .f32 sm_l[8];
    .shared .align 16 .f32 sm_acc[2048];
    .reg .pred %p<5>;
    .reg .b16 %h<8>;
    .reg .b32 %r<22>, %smp;
    .reg .f32 %q<8>, %a<8>, %f<18>;
    .reg .b64 %rd<12>;

    mov.u32 %r16, %ctaid.x;        // (h << sk_sh) | sk_id
    ld.param.u32 %r17, [p_sk_sh];
    mov.u32 %r20, 1; shl.b32 %r20, %r20, %r17; // sk = 1 << sk_sh
    sub.u32 %r21, %r20, 1;
    shr.u32 %r1, %r16, %r17;       // h in 0..15
    and.b32 %r21, %r16, %r21;      // sk_id in 0..sk-1
    setp.ge.u32 %p1, %r1, 16;
    @%p1 bra EXIT;

    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;          // lane
    shr.u32 %r4, %r2, 5;           // warp 0..7
    shl.b32 %r5, %r3, 2;           // lane * 4

    shl.b32 %r6, %r1, 8; add.u32 %r6, %r6, %r5;
    ld.param.u64 %rd1, [p_q];
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd5, %rd1, %rd5;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%rd5];
    ld.global.nc.v4.f32 {%q4, %q5, %q6, %q7}, [%rd5+512];
    mov.f32 %f0, 0f3d800000;
    mul.f32 %q0, %q0, %f0; mul.f32 %q1, %q1, %f0; mul.f32 %q2, %q2, %f0; mul.f32 %q3, %q3, %f0;
    mul.f32 %q4, %q4, %f0; mul.f32 %q5, %q5, %f0; mul.f32 %q6, %q6, %f0; mul.f32 %q7, %q7, %f0;

    shr.u32 %r7, %r1, 3; shl.b32 %r7, %r7, 8; add.u32 %r7, %r7, %r5;

    ld.param.u32 %r8, [p_pos0]; add.u32 %r8, %r8, 1;
    ld.param.u32 %r18, [p_kpool];
    div.u32 %r19, %r8, %r18;
    ld.param.u32 %r12, [p_top];
    ld.param.u64 %rd6, [p_sel];
    setp.ne.u64 %p4, %rd6, 0;
    setp.gt.u32 %p3, %r19, %r12;
    and.pred %p4, %p4, %p3;
    @!%p4 bra NATT_OK;
    mul.lo.u32 %r14, %r19, %r18; sub.u32 %r14, %r8, %r14;
    mad.lo.u32 %r8, %r12, %r18, %r14;
NATT_OK:
    ld.param.u64 %rd2, [p_kc];
    ld.param.u64 %rd3, [p_vc];
    mov.f32 %f1, 0fff800000; mov.f32 %f2, 0.0;
    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;

    shl.b32 %r9, %r21, 3; add.u32 %r9, %r9, %r4;
    shl.b32 %r19, %r20, 3;         // stride = sk * 8
TL:
    setp.ge.u32 %p1, %r9, %r8;
    @%p1 bra TD;
    mov.u32 %r10, %r9;
    @!%p4 bra GOT_T;
    mul.wide.u32 %rd7, %r9, 4; add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u32 %r10, [%rd7];
GOT_T:
    shl.b32 %r11, %r10, 9; add.u32 %r11, %r11, %r7;
    mul.wide.u32 %rd8, %r11, 2;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.nc.v2.u32 {%r12, %r13}, [%rd9];
    ld.global.nc.v2.u32 {%r14, %r15}, [%rd9+256];
    mov.b32 {%h0, %h1}, %r12; mov.b32 {%h2, %h3}, %r13;
    mov.b32 {%h4, %h5}, %r14; mov.b32 {%h6, %h7}, %r15;
    cvt.f32.f16 %f3, %h0; cvt.f32.f16 %f4, %h1; cvt.f32.f16 %f5, %h2; cvt.f32.f16 %f6, %h3;
    mul.f32 %f7, %q0, %f3; fma.rn.f32 %f7, %q1, %f4, %f7; fma.rn.f32 %f7, %q2, %f5, %f7; fma.rn.f32 %f7, %q3, %f6, %f7;
    cvt.f32.f16 %f3, %h4; cvt.f32.f16 %f4, %h5; cvt.f32.f16 %f5, %h6; cvt.f32.f16 %f6, %h7;
    fma.rn.f32 %f7, %q4, %f3, %f7; fma.rn.f32 %f7, %q5, %f4, %f7; fma.rn.f32 %f7, %q6, %f5, %f7; fma.rn.f32 %f7, %q7, %f6, %f7;

    shfl.sync.bfly.b32 %f8, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7,  8, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7,  4, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7,  2, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f8, %f7,  1, 31, 0xffffffff; add.f32 %f7, %f7, %f8;

    max.f32 %f9, %f1, %f7;
    sub.f32 %f10, %f1, %f9; mul.f32 %f10, %f10, 0f3fb8aa3b; ex2.approx.f32 %f10, %f10;
    setp.eq.f32 %p2, %f2, 0.0; @%p2 mov.f32 %f10, 0.0;
    sub.f32 %f11, %f7, %f9; mul.f32 %f11, %f11, 0f3fb8aa3b; ex2.approx.f32 %f11, %f11;
    fma.rn.f32 %f2, %f2, %f10, %f11;
    mov.f32 %f1, %f9;

    add.u64 %rd10, %rd3, %rd8;
    ld.global.nc.v2.u32 {%r12, %r13}, [%rd10];
    ld.global.nc.v2.u32 {%r14, %r15}, [%rd10+256];
    mov.b32 {%h0, %h1}, %r12; mov.b32 {%h2, %h3}, %r13;
    mov.b32 {%h4, %h5}, %r14; mov.b32 {%h6, %h7}, %r15;
    cvt.f32.f16 %f3, %h0; cvt.f32.f16 %f4, %h1; cvt.f32.f16 %f5, %h2; cvt.f32.f16 %f6, %h3;
    mul.f32 %a0, %a0, %f10; fma.rn.f32 %a0, %f11, %f3, %a0;
    mul.f32 %a1, %a1, %f10; fma.rn.f32 %a1, %f11, %f4, %a1;
    mul.f32 %a2, %a2, %f10; fma.rn.f32 %a2, %f11, %f5, %a2;
    mul.f32 %a3, %a3, %f10; fma.rn.f32 %a3, %f11, %f6, %a3;
    cvt.f32.f16 %f3, %h4; cvt.f32.f16 %f4, %h5; cvt.f32.f16 %f5, %h6; cvt.f32.f16 %f6, %h7;
    mul.f32 %a4, %a4, %f10; fma.rn.f32 %a4, %f11, %f3, %a4;
    mul.f32 %a5, %a5, %f10; fma.rn.f32 %a5, %f11, %f4, %a5;
    mul.f32 %a6, %a6, %f10; fma.rn.f32 %a6, %f11, %f5, %a6;
    mul.f32 %a7, %a7, %f10; fma.rn.f32 %a7, %f11, %f6, %a7;

    add.u32 %r9, %r9, %r19;
    bra TL;
TD:
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra SK_ML;
    shl.b32 %r12, %r4, 2;
    mov.u32 %smp, sm_m; add.u32 %smp, %smp, %r12; st.shared.f32 [%smp], %f1;
    mov.u32 %smp, sm_l; add.u32 %smp, %smp, %r12; st.shared.f32 [%smp], %f2;
SK_ML:
    shl.b32 %r12, %r4, 8; add.u32 %r12, %r12, %r5; shl.b32 %r12, %r12, 2;
    mov.u32 %smp, sm_acc; add.u32 %smp, %smp, %r12;
    st.shared.v4.f32 [%smp], {%a0, %a1, %a2, %a3};
    st.shared.v4.f32 [%smp+512], {%a4, %a5, %a6, %a7};
    bar.sync 0;

    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra EXIT;
    mov.f32 %f7, 0fff800000;
    mov.u32 %r9, 0;
MW:
    setp.ge.u32 %p1, %r9, 32; @%p1 bra AINIT;
    mov.u32 %smp, sm_m; add.u32 %smp, %smp, %r9; ld.shared.f32 %f3, [%smp];
    max.f32 %f7, %f7, %f3;
    add.u32 %r9, %r9, 4; bra MW;
AINIT:
    mov.f32 %f16, 0.0;
    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;
    mov.u32 %r9, 0;
AW:
    setp.ge.u32 %p1, %r9, 8; @%p1 bra STORE;
    shl.b32 %r12, %r9, 2;
    mov.u32 %smp, sm_l; add.u32 %smp, %smp, %r12; ld.shared.f32 %f12, [%smp];
    setp.eq.f32 %p3, %f12, 0.0; @%p3 bra AWN;
    mov.u32 %smp, sm_m; add.u32 %smp, %smp, %r12; ld.shared.f32 %f3, [%smp];
    sub.f32 %f4, %f3, %f7; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4;
    fma.rn.f32 %f16, %f12, %f4, %f16;
    shl.b32 %r12, %r9, 8; add.u32 %r12, %r12, %r5; shl.b32 %r12, %r12, 2;
    mov.u32 %smp, sm_acc; add.u32 %smp, %smp, %r12;
    ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%smp];
    ld.shared.v4.f32 {%q4, %q5, %q6, %q7}, [%smp+512];
    fma.rn.f32 %a0, %q0, %f4, %a0; fma.rn.f32 %a1, %q1, %f4, %a1;
    fma.rn.f32 %a2, %q2, %f4, %a2; fma.rn.f32 %a3, %q3, %f4, %a3;
    fma.rn.f32 %a4, %q4, %f4, %a4; fma.rn.f32 %a5, %q5, %f4, %a5;
    fma.rn.f32 %a6, %q6, %f4, %a6; fma.rn.f32 %a7, %q7, %f4, %a7;
AWN:
    add.u32 %r9, %r9, 1; bra AW;
STORE:
    ld.param.u64 %rd4, [p_scr];
    shl.b32 %r12, %r16, 10; shl.b32 %r13, %r5, 2; add.u32 %r12, %r12, %r13;
    cvt.u64.u32 %rd5, %r12; add.u64 %rd5, %rd4, %rd5;
    st.global.v4.f32 [%rd5], {%a0, %a1, %a2, %a3};
    st.global.v4.f32 [%rd5+512], {%a4, %a5, %a6, %a7};
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra EXIT;
    shl.b32 %r14, %r20, 4;         // total_slots = 16 * sk
    shl.b32 %r15, %r14, 10;        // part_m byte base = total_slots * 1024
    shl.b32 %r13, %r16, 2;
    add.u32 %r12, %r15, %r13; cvt.u64.u32 %rd5, %r12; add.u64 %rd5, %rd4, %rd5;
    st.global.f32 [%rd5], %f7;
    shl.b32 %r14, %r14, 2; add.u32 %r12, %r12, %r14;
    cvt.u64.u32 %rd5, %r12; add.u64 %rd5, %rd4, %rd5;
    st.global.f32 [%rd5], %f16;
EXIT:
    ret;
}

// 10c. q4_qsa_attn_f16_hd256_sk_reduce(scratch, q_full, out, out_ds, out_dsum, sk_shift)
// Cross-CTA split-K stage 2 combine + sigmoid gate + optional fused Q8_0/dsum quantization.
// Launch: grid=(16), block=32.
.visible .entry q4_qsa_attn_f16_hd256_sk_reduce(
    .param .u64 p_scr,
    .param .u64 p_qfull,
    .param .u64 p_out,
    .param .u64 p_out_ds,
    .param .u64 p_out_dsum,
    .param .u32 p_sk_sh
) {
    .reg .pred %p<5>;
    .reg .b32 %r<18>;
    .reg .s32 %s<6>;
    .reg .f32 %q<8>, %a<8>, %f<18>;
    .reg .b64 %rd<12>;

    mov.u32 %r1, %ctaid.x;         // h in 0..15
    mov.u32 %r3, %tid.x;           // lane in 0..31
    shl.b32 %r5, %r3, 2;           // lane * 4
    shl.b32 %r6, %r1, 8; add.u32 %r6, %r6, %r5;
    ld.param.u32 %r10, [p_sk_sh];
    mov.u32 %r11, 1; shl.b32 %r11, %r11, %r10; // sk
    shl.b32 %r12, %r1, %r10;       // base slot = h * sk
    shl.b32 %r13, %r11, 4;         // total_slots = 16 * sk
    ld.param.u64 %rd1, [p_scr];
    shl.b32 %r14, %r13, 10; cvt.u64.u32 %rd2, %r14; add.u64 %rd2, %rd1, %rd2; // part_m
    shl.b32 %r14, %r13, 2;  cvt.u64.u32 %rd3, %r14; add.u64 %rd3, %rd2, %rd3; // part_l

    mov.f32 %f7, 0fff800000;
    mov.u32 %r9, 0;
RMW:
    setp.ge.u32 %p1, %r9, %r11; @%p1 bra RINIT;
    add.u32 %r14, %r12, %r9; shl.b32 %r14, %r14, 2;
    cvt.u64.u32 %rd5, %r14; add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f3, [%rd6];
    max.f32 %f7, %f7, %f3;
    add.u32 %r9, %r9, 1; bra RMW;
RINIT:
    mov.f32 %f16, 0.0;
    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;
    mov.u32 %r9, 0;
RAW:
    setp.ge.u32 %p1, %r9, %r11; @%p1 bra RGATE;
    add.u32 %r15, %r12, %r9; shl.b32 %r14, %r15, 2;
    cvt.u64.u32 %rd5, %r14;
    add.u64 %rd6, %rd3, %rd5; ld.global.f32 %f12, [%rd6];
    setp.eq.f32 %p3, %f12, 0.0; @%p3 bra RAWN;
    add.u64 %rd6, %rd2, %rd5; ld.global.f32 %f3, [%rd6];
    sub.f32 %f4, %f3, %f7; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4;
    fma.rn.f32 %f16, %f12, %f4, %f16;
    shl.b32 %r14, %r15, 10; shl.b32 %r16, %r5, 2; add.u32 %r14, %r14, %r16;
    cvt.u64.u32 %rd5, %r14; add.u64 %rd6, %rd1, %rd5;
    ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%rd6];
    ld.global.v4.f32 {%q4, %q5, %q6, %q7}, [%rd6+512];
    fma.rn.f32 %a0, %q0, %f4, %a0; fma.rn.f32 %a1, %q1, %f4, %a1;
    fma.rn.f32 %a2, %q2, %f4, %a2; fma.rn.f32 %a3, %q3, %f4, %a3;
    fma.rn.f32 %a4, %q4, %f4, %a4; fma.rn.f32 %a5, %q5, %f4, %a5;
    fma.rn.f32 %a6, %q6, %f4, %a6; fma.rn.f32 %a7, %q7, %f4, %a7;
RAWN:
    add.u32 %r9, %r9, 1; bra RAW;
RGATE:
    rcp.rn.f32 %f17, %f16; setp.eq.f32 %p3, %f16, 0.0; @%p3 mov.f32 %f17, 0.0;
    ld.param.u64 %rd10, [p_qfull];
    shl.b32 %r14, %r1, 9; add.u32 %r14, %r14, 256; add.u32 %r14, %r14, %r5;
    mul.wide.u32 %rd11, %r14, 4; add.u64 %rd10, %rd10, %rd11;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%rd10];
    ld.global.nc.v4.f32 {%q4, %q5, %q6, %q7}, [%rd10+512];
    neg.f32 %q0, %q0; mul.f32 %q0, %q0, 0f3fb8aa3b; ex2.approx.f32 %q0, %q0; add.f32 %q0, %q0, 1.0; rcp.rn.f32 %q0, %q0;
    neg.f32 %q1, %q1; mul.f32 %q1, %q1, 0f3fb8aa3b; ex2.approx.f32 %q1, %q1; add.f32 %q1, %q1, 1.0; rcp.rn.f32 %q1, %q1;
    neg.f32 %q2, %q2; mul.f32 %q2, %q2, 0f3fb8aa3b; ex2.approx.f32 %q2, %q2; add.f32 %q2, %q2, 1.0; rcp.rn.f32 %q2, %q2;
    neg.f32 %q3, %q3; mul.f32 %q3, %q3, 0f3fb8aa3b; ex2.approx.f32 %q3, %q3; add.f32 %q3, %q3, 1.0; rcp.rn.f32 %q3, %q3;
    neg.f32 %q4, %q4; mul.f32 %q4, %q4, 0f3fb8aa3b; ex2.approx.f32 %q4, %q4; add.f32 %q4, %q4, 1.0; rcp.rn.f32 %q4, %q4;
    neg.f32 %q5, %q5; mul.f32 %q5, %q5, 0f3fb8aa3b; ex2.approx.f32 %q5, %q5; add.f32 %q5, %q5, 1.0; rcp.rn.f32 %q5, %q5;
    neg.f32 %q6, %q6; mul.f32 %q6, %q6, 0f3fb8aa3b; ex2.approx.f32 %q6, %q6; add.f32 %q6, %q6, 1.0; rcp.rn.f32 %q6, %q6;
    neg.f32 %q7, %q7; mul.f32 %q7, %q7, 0f3fb8aa3b; ex2.approx.f32 %q7, %q7; add.f32 %q7, %q7, 1.0; rcp.rn.f32 %q7, %q7;
    mul.f32 %a0, %a0, %f17; mul.f32 %a0, %a0, %q0;
    mul.f32 %a1, %a1, %f17; mul.f32 %a1, %a1, %q1;
    mul.f32 %a2, %a2, %f17; mul.f32 %a2, %a2, %q2;
    mul.f32 %a3, %a3, %f17; mul.f32 %a3, %a3, %q3;
    mul.f32 %a4, %a4, %f17; mul.f32 %a4, %a4, %q4;
    mul.f32 %a5, %a5, %f17; mul.f32 %a5, %a5, %q5;
    mul.f32 %a6, %a6, %f17; mul.f32 %a6, %a6, %q6;
    mul.f32 %a7, %a7, %f17; mul.f32 %a7, %a7, %q7;

    ld.param.u64 %rd4, [p_out];
    ld.param.u64 %rd10, [p_out_ds];
    setp.ne.u64 %p3, %rd10, 0;
    @%p3 bra RQST;
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd4, %rd4, %rd5;
    st.global.v4.f32 [%rd4], {%a0, %a1, %a2, %a3};
    st.global.v4.f32 [%rd4+512], {%a4, %a5, %a6, %a7};
    bra REXIT;
RQST:
    ld.param.u64 %rd11, [p_out_dsum];
    cvt.u64.u32 %rd5, %r6; add.u64 %rd4, %rd4, %rd5;
    and.b32 %r9, %r3, 7;
    setp.eq.u32 %p4, %r9, 0;
    shr.u32 %r14, %r6, 5;
    mul.wide.u32 %rd5, %r14, 4;
    add.u64 %rd10, %rd10, %rd5;
    setp.ne.u64 %p2, %rd11, 0;
    @%p2 add.u64 %rd11, %rd11, %rd5;
    and.pred %p2, %p2, %p4;
    mov.f32 %f7, 0f42fe0000;
    mov.u32 %r15, 0;
RQL:
    abs.f32 %f3, %a0; abs.f32 %f4, %a1; max.f32 %f3, %f3, %f4;
    abs.f32 %f4, %a2; max.f32 %f3, %f3, %f4; abs.f32 %f4, %a3; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 4, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 2, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 1, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    div.rn.f32 %f12, %f3, %f7;
    setp.gt.f32 %p3, %f3, 0.0; mov.f32 %f4, 0.0; @%p3 div.rn.f32 %f4, %f7, %f3;
    mul.f32 %a0, %a0, %f4; cvt.rni.s32.f32 %s0, %a0; max.s32 %s0, %s0, -127; min.s32 %s0, %s0, 127;
    mul.f32 %a1, %a1, %f4; cvt.rni.s32.f32 %s1, %a1; max.s32 %s1, %s1, -127; min.s32 %s1, %s1, 127;
    mul.f32 %a2, %a2, %f4; cvt.rni.s32.f32 %s2, %a2; max.s32 %s2, %s2, -127; min.s32 %s2, %s2, 127;
    mul.f32 %a3, %a3, %f4; cvt.rni.s32.f32 %s3, %a3; max.s32 %s3, %s3, -127; min.s32 %s3, %s3, 127;
    and.b32 %r9, %s0, 0xff;
    and.b32 %r12, %s1, 0xff; shl.b32 %r12, %r12, 8;  or.b32 %r9, %r9, %r12;
    and.b32 %r12, %s2, 0xff; shl.b32 %r12, %r12, 16; or.b32 %r9, %r9, %r12;
    and.b32 %r12, %s3, 0xff; shl.b32 %r12, %r12, 24; or.b32 %r9, %r9, %r12;
    st.global.u32 [%rd4], %r9;
    add.s32 %s4, %s0, %s1; add.s32 %s5, %s2, %s3; add.s32 %s4, %s4, %s5;
    shfl.sync.bfly.b32 %s5, %s4, 4, 31, 0xffffffff; add.s32 %s4, %s4, %s5;
    shfl.sync.bfly.b32 %s5, %s4, 2, 31, 0xffffffff; add.s32 %s4, %s4, %s5;
    shfl.sync.bfly.b32 %s5, %s4, 1, 31, 0xffffffff; add.s32 %s4, %s4, %s5;
    @%p4 st.global.f32 [%rd10], %f12;
    cvt.rn.f32.s32 %f3, %s4; mul.f32 %f3, %f3, %f12;
    @%p2 st.global.f32 [%rd11], %f3;
    setp.ne.u32 %p3, %r15, 0;
    @%p3 bra REXIT;
    mov.u32 %r15, 1;
    mov.f32 %a0, %a4; mov.f32 %a1, %a5; mov.f32 %a2, %a6; mov.f32 %a3, %a7;
    add.u64 %rd4, %rd4, 128; add.u64 %rd10, %rd10, 16; add.u64 %rd11, %rd11, 16;
    bra RQL;
REXIT:
    ret;
}

// 11. q4_idx_pool_update_b(k_raw, acc, pool, kn, cos, sin, pos0, b_tok, commit_n, eps)
// Rollback-safe batched 4-token indexer key pool update (kpool=4, hd=128, rope_dim=64).
// Keeps acc in register; writes p_acc ONLY at t+1 == commit_n; writes completed pools immediately.
// Launch: grid=(1), block=128.
.visible .entry q4_idx_pool_update_b(
    .param .u64 p_kraw,
    .param .u64 p_acc,
    .param .u64 p_pool,
    .param .u64 p_kn,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_pos0,
    .param .u32 p_btok,
    .param .u32 p_commit,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm_v[128];
    .shared .align 4 .f32 sm_ss[4];
    .reg .pred %p<4>;
    .reg .b16 %h0;
    .reg .b32 %r<13>, %smp;
    .reg .f32 %f<12>;
    .reg .b64 %rd<8>;

    mov.u32 %r1, %tid.x;           // 0..127
    and.b32 %r4, %r1, 31;
    shr.u32 %r5, %r1, 5;
    ld.param.u32 %r8, [p_pos0];
    ld.param.u32 %r9, [p_btok];
    ld.param.u32 %r10, [p_commit];

    mul.wide.u32 %rd1, %r1, 4;
    ld.param.u64 %rd2, [p_kraw]; add.u64 %rd2, %rd2, %rd1;
    ld.param.u64 %rd3, [p_acc];  add.u64 %rd3, %rd3, %rd1;
    ld.param.u64 %rd4, [p_kn];   add.u64 %rd4, %rd4, %rd1;
    ld.global.nc.f32 %f4, [%rd4];
    ld.global.f32 %f10, [%rd3];    // running acc

    mov.u32 %r11, 0;
TL:
    setp.ge.u32 %p1, %r11, %r9;
    @%p1 bra DONE;
    add.u32 %r2, %r8, %r11;        // pos
    and.b32 %r3, %r2, 3;           // pos % 4
    ld.global.nc.f32 %f0, [%rd2];
    setp.ne.u32 %p2, %r3, 0;
    @%p2 add.f32 %f0, %f0, %f10;
    mov.f32 %f10, %f0;

    add.u32 %r12, %r11, 1;
    setp.eq.u32 %p2, %r12, %r10;
    @%p2 st.global.f32 [%rd3], %f10;

    setp.ne.u32 %p2, %r3, 3;
    @%p2 bra TN;

    mul.f32 %f0, %f10, 0f3e800000; // / 4.0
    mul.f32 %f1, %f0, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra B1;
    shl.b32 %r6, %r5, 2; mov.u32 %smp, sm_ss; add.u32 %smp, %smp, %r6;
    st.shared.f32 [%smp], %f1;
B1:
    bar.sync 0;
    ld.shared.f32 %f1, [sm_ss+0];
    ld.shared.f32 %f2, [sm_ss+4];  add.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_ss+8];  add.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_ss+12]; add.f32 %f1, %f1, %f2;
    ld.param.f32 %f3, [p_eps];
    mul.f32 %f1, %f1, 0f3c000000; add.f32 %f1, %f1, %f3; sqrt.rn.f32 %f1, %f1; rcp.rn.f32 %f1, %f1;
    mul.f32 %f0, %f0, %f1; mul.f32 %f0, %f0, %f4;
    shl.b32 %r6, %r1, 2; mov.u32 %smp, sm_v; add.u32 %smp, %smp, %r6;
    st.shared.f32 [%smp], %f0;
    bar.sync 0;

    setp.lt.u32 %p3, %r1, 32;
    @!%p3 bra B2;
    sub.u32 %r7, %r2, 3;
    shl.b32 %r7, %r7, 5; add.u32 %r7, %r7, %r1;
    mul.wide.u32 %rd5, %r7, 4;
    ld.param.u64 %rd6, [p_cos]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f5, [%rd6];
    ld.param.u64 %rd6, [p_sin]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f6, [%rd6];
    ld.shared.f32 %f7, [%smp+128];
    mul.f32 %f8, %f0, %f5; neg.f32 %f9, %f7; fma.rn.f32 %f8, %f9, %f6, %f8;
    mul.f32 %f9, %f0, %f6; fma.rn.f32 %f9, %f7, %f5, %f9;
    st.shared.f32 [%smp], %f8;
    st.shared.f32 [%smp+128], %f9;
B2:
    bar.sync 0;
    ld.shared.f32 %f0, [%smp];
    cvt.rn.f16.f32 %h0, %f0;
    shr.u32 %r7, %r2, 2;
    shl.b32 %r7, %r7, 7; add.u32 %r7, %r7, %r1;
    mul.wide.u32 %rd5, %r7, 2;
    ld.param.u64 %rd6, [p_pool]; add.u64 %rd6, %rd6, %rd5;
    st.global.u16 [%rd6], %h0;
    bar.sync 0;
TN:
    add.u64 %rd2, %rd2, 512;
    add.u32 %r11, %r11, 1;
    bra TL;
DONE:
    ret;
}

// 12. q4_idx_score_pools_b(q_raw, qn, pool, cos, sin, scores, scores_stride, pos0, n_pool_max, b_tok, eps)
// Batched indexer pool scoring (4 Q heads x 128, kpool=4).
// Launch: grid=(b_tok * div_ceil(n_pool_max, 4)), block=128.
.visible .entry q4_idx_score_pools_b(
    .param .u64 p_qraw,
    .param .u64 p_qn,
    .param .u64 p_pool,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_scores,
    .param .u32 p_sstr,
    .param .u32 p_pos0,
    .param .u32 p_npmax,
    .param .u32 p_btok,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 sm_q[512];
    .reg .pred %p<3>;
    .reg .b16 %h<4>;
    .reg .b32 %r<16>, %smp;
    .reg .f32 %f<16>;
    .reg .b64 %rd<9>;

    ld.param.u32 %r12, [p_npmax];
    add.u32 %r13, %r12, 3; shr.u32 %r13, %r13, 2; // ctas_per_tok
    mov.u32 %r14, %ctaid.x;
    div.u32 %r15, %r14, %r13;      // t
    rem.u32 %r14, %r14, %r13;      // pool_cta
    ld.param.u32 %r12, [p_btok];
    setp.ge.u32 %p1, %r15, %r12;
    @%p1 bra DONE;

    ld.param.u32 %r12, [p_pos0];
    add.u32 %r12, %r12, %r15;      // pos = pos0 + t
    add.u32 %r13, %r12, 1; shr.u32 %r13, %r13, 2; // n_pool(t) = (pos+1)/4

    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    shr.u32 %r3, %r1, 5;           // warp = head 0..3
    shl.b32 %r4, %r2, 2;

    shl.b32 %r5, %r3, 7; add.u32 %r5, %r5, %r4;
    shl.b32 %r8, %r15, 9; add.u32 %r8, %r8, %r5; // t*512 + h*128 + lane*4
    mul.wide.u32 %rd1, %r8, 4;
    ld.param.u64 %rd2, [p_qraw]; add.u64 %rd2, %rd2, %rd1;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd2];
    mul.f32 %f4, %f0, %f0; fma.rn.f32 %f4, %f1, %f1, %f4; fma.rn.f32 %f4, %f2, %f2, %f4; fma.rn.f32 %f4, %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    ld.param.f32 %f6, [p_eps];
    mul.f32 %f4, %f4, 0f3c000000; add.f32 %f4, %f4, %f6; sqrt.rn.f32 %f4, %f4; rcp.rn.f32 %f4, %f4;
    mul.wide.u32 %rd3, %r4, 4;
    ld.param.u64 %rd4, [p_qn]; add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f7, %f8, %f9, %f10}, [%rd4];
    mul.f32 %f0, %f0, %f4; mul.f32 %f0, %f0, %f7;
    mul.f32 %f1, %f1, %f4; mul.f32 %f1, %f1, %f8;
    mul.f32 %f2, %f2, %f4; mul.f32 %f2, %f2, %f9;
    mul.f32 %f3, %f3, %f4; mul.f32 %f3, %f3, %f10;
    shl.b32 %r6, %r5, 2; mov.u32 %smp, sm_q; add.u32 %smp, %smp, %r6;
    st.shared.v4.f32 [%smp], {%f0, %f1, %f2, %f3};
    bar.sync 0;

    shl.b32 %r8, %r12, 5; add.u32 %r8, %r8, %r2;
    mul.wide.u32 %rd5, %r8, 4;
    ld.param.u64 %rd6, [p_cos]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f11, [%rd6];
    ld.param.u64 %rd6, [p_sin]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f12, [%rd6];
    shl.b32 %r9, %r3, 7; add.u32 %r9, %r9, %r2; shl.b32 %r9, %r9, 2;
    mov.u32 %smp, sm_q; add.u32 %smp, %smp, %r9;
    ld.shared.f32 %f13, [%smp]; ld.shared.f32 %f14, [%smp+128];
    mul.f32 %f15, %f13, %f11; neg.f32 %f6, %f14; fma.rn.f32 %f15, %f6, %f12, %f15;
    mul.f32 %f6, %f13, %f12; fma.rn.f32 %f6, %f14, %f11, %f6;
    st.shared.f32 [%smp], %f15; st.shared.f32 [%smp+128], %f6;
    bar.sync 0;

    shl.b32 %r8, %r14, 2; add.u32 %r8, %r8, %r3; // pool b
    setp.ge.u32 %p1, %r8, %r13;
    @%p1 bra DONE;
    shl.b32 %r10, %r8, 7; add.u32 %r10, %r10, %r4;
    mul.wide.u32 %rd7, %r10, 2;
    ld.param.u64 %rd8, [p_pool]; add.u64 %rd8, %rd8, %rd7;
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd8];
    mov.b32 {%h0, %h1}, %r10; mov.b32 {%h2, %h3}, %r11;
    cvt.f32.f16 %f0, %h0; cvt.f32.f16 %f1, %h1; cvt.f32.f16 %f2, %h2; cvt.f32.f16 %f3, %h3;

    shl.b32 %r6, %r4, 2; mov.u32 %smp, sm_q; add.u32 %smp, %smp, %r6;
    mov.f32 %f15, 0.0; mov.u32 %r11, 0;
HL:
    setp.ge.u32 %p2, %r11, 4; @%p2 bra HD;
    ld.shared.v4.f32 {%f7, %f8, %f9, %f10}, [%smp];
    mul.f32 %f4, %f0, %f7; fma.rn.f32 %f4, %f1, %f8, %f4; fma.rn.f32 %f4, %f2, %f9, %f4; fma.rn.f32 %f4, %f3, %f10, %f4;
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    max.f32 %f4, %f4, 0.0; add.f32 %f15, %f15, %f4;
    add.u32 %smp, %smp, 512; add.u32 %r11, %r11, 1; bra HL;
HD:
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra DONE;
    mul.f32 %f15, %f15, 0f3db504f3;
    ld.param.u32 %r10, [p_sstr];
    mad.lo.u32 %r10, %r15, %r10, %r8;
    mul.wide.u32 %rd7, %r10, 4;
    ld.param.u64 %rd8, [p_scores]; add.u64 %rd8, %rd8, %rd7;
    st.global.f32 [%rd8], %f15;
DONE:
    ret;
}

// 13. q4_idx_top_pools_b(scores, scores_stride, sel, sel_stride, pos0, top_pools, kpool, b_tok)
// Parallel per-token exact binary-search top-K pool selector (1 CTA per token, skips if n_pool <= top_pools!).
// Launch: grid=(b_tok), block=256.
.visible .entry q4_idx_top_pools_b(
    .param .u64 p_scores,
    .param .u32 p_scstr,
    .param .u64 p_sel,
    .param .u32 p_sestr,
    .param .u32 p_pos0,
    .param .u32 p_top,
    .param .u32 p_kpool,
    .param .u32 p_btok
) {
    .shared .align 4 .u32 sm_cnt[8];
    .shared .align 4 .u32 sm_gt;
    .shared .align 4 .u32 sm_thr;
    .shared .align 4 .u32 sm_out;
    .reg .pred %p<5>;
    .reg .b32 %r<23>, %lo, %hi, %mid, %ord, %bits, %smp;
    .reg .b64 %rd<6>;

    mov.u32 %r22, %ctaid.x;        // t
    ld.param.u32 %r1, [p_btok];
    setp.ge.u32 %p1, %r22, %r1;
    @%p1 bra DONE;
    ld.param.u32 %r2, [p_top];
    ld.param.u32 %r4, [p_kpool];
    ld.param.u32 %r3, [p_pos0]; add.u32 %r3, %r3, %r22; add.u32 %r3, %r3, 1; // seq_len
    div.u32 %r1, %r3, %r4;         // n_pool
    setp.le.u32 %p1, %r1, %r2;
    @%p1 bra DONE;

    ld.param.u32 %r8, [p_scstr];
    mul.wide.u32 %rd3, %r22, %r8; shl.b64 %rd3, %rd3, 2;
    ld.param.u64 %rd1, [p_scores]; add.u64 %rd1, %rd1, %rd3;
    ld.param.u32 %r8, [p_sestr];
    mul.wide.u32 %rd3, %r22, %r8; shl.b64 %rd3, %rd3, 2;
    ld.param.u64 %rd2, [p_sel]; add.u64 %rd2, %rd2, %rd3;

    mov.u32 %r5, %tid.x;
    and.b32 %r6, %r5, 31;
    shr.u32 %r7, %r5, 5;

    mov.u32 %lo, 0; mov.u32 %hi, 0xffffffff; mov.u32 %r8, 0;
BS:
    setp.ge.u32 %p1, %r8, 32; @%p1 bra EMIT;
    sub.u32 %r9, %hi, %lo; shr.u32 %r9, %r9, 1; add.u32 %mid, %lo, %r9;
    mov.u32 %r10, 0; mov.u32 %r11, %r5;
CL:
    setp.ge.u32 %p2, %r11, %r1; @%p2 bra CR;
    mul.wide.u32 %rd3, %r11, 4; add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.b32 %bits, [%rd3];
    and.b32 %r12, %bits, 0x80000000; setp.ne.u32 %p3, %r12, 0;
    not.b32 %r13, %bits; xor.b32 %ord, %bits, 0x80000000; @%p3 mov.u32 %ord, %r13;
    setp.gt.u32 %p3, %ord, %mid; @%p3 add.u32 %r10, %r10, 1;
    add.u32 %r11, %r11, 256; bra CL;
CR:
    shfl.sync.bfly.b32 %r14, %r10, 16, 31, 0xffffffff; add.u32 %r10, %r10, %r14;
    shfl.sync.bfly.b32 %r14, %r10,  8, 31, 0xffffffff; add.u32 %r10, %r10, %r14;
    shfl.sync.bfly.b32 %r14, %r10,  4, 31, 0xffffffff; add.u32 %r10, %r10, %r14;
    shfl.sync.bfly.b32 %r14, %r10,  2, 31, 0xffffffff; add.u32 %r10, %r10, %r14;
    shfl.sync.bfly.b32 %r14, %r10,  1, 31, 0xffffffff; add.u32 %r10, %r10, %r14;
    setp.eq.u32 %p2, %r6, 0;
    @%p2 shl.b32 %r15, %r7, 2; @%p2 mov.u32 %smp, sm_cnt; @%p2 add.u32 %smp, %smp, %r15; @%p2 st.shared.u32 [%smp], %r10;
    bar.sync 0;
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra BW;
    ld.shared.u32 %r10, [sm_cnt+0];
    ld.shared.u32 %r14, [sm_cnt+4];  add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+8];  add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+12]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+16]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+20]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+24]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+28]; add.u32 %r10, %r10, %r14;
    st.shared.u32 [sm_gt], %r10;
BW:
    bar.sync 0;
    ld.shared.u32 %r10, [sm_gt];
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 add.u32 %lo, %mid, 1;
    @!%p2 mov.u32 %hi, %mid;
    add.u32 %r8, %r8, 1; bra BS;

EMIT:
    mov.u32 %r10, 0; mov.u32 %r11, %r5;
GL:
    setp.ge.u32 %p2, %r11, %r1; @%p2 bra GR;
    mul.wide.u32 %rd3, %r11, 4; add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.b32 %bits, [%rd3];
    and.b32 %r12, %bits, 0x80000000; setp.ne.u32 %p3, %r12, 0;
    not.b32 %r13, %bits; xor.b32 %ord, %bits, 0x80000000; @%p3 mov.u32 %ord, %r13;
    setp.gt.u32 %p3, %ord, %lo; @%p3 add.u32 %r10, %r10, 1;
    add.u32 %r11, %r11, 256; bra GL;
GR:
    shfl.sync.bfly.b32 %r14, %r10, 16, 31, 0xffffffff; add.u32 %r10, %r10, %r14;
    shfl.sync.bfly.b32 %r14, %r10,  8, 31, 0xffffffff; add.u32 %r10, %r10, %r14;
    shfl.sync.bfly.b32 %r14, %r10,  4, 31, 0xffffffff; add.u32 %r10, %r10, %r14;
    shfl.sync.bfly.b32 %r14, %r10,  2, 31, 0xffffffff; add.u32 %r10, %r10, %r14;
    shfl.sync.bfly.b32 %r14, %r10,  1, 31, 0xffffffff; add.u32 %r10, %r10, %r14;
    setp.eq.u32 %p2, %r6, 0;
    @%p2 shl.b32 %r15, %r7, 2; @%p2 mov.u32 %smp, sm_cnt; @%p2 add.u32 %smp, %smp, %r15; @%p2 st.shared.u32 [%smp], %r10;
    bar.sync 0;
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra PP;
    ld.shared.u32 %r10, [sm_cnt+0];
    ld.shared.u32 %r14, [sm_cnt+4];  add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+8];  add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+12]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+16]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+20]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+24]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+28]; add.u32 %r10, %r10, %r14;
    sub.u32 %r16, %r2, %r10;
    st.shared.u32 [sm_thr], %r16;
    st.shared.u32 [sm_out], 0;
PP:
    bar.sync 0;
    mov.u32 %r11, 0;
    mov.u32 %r21, 1; shl.b32 %r21, %r21, %r6; sub.u32 %r21, %r21, 1;
PS:
    setp.ge.u32 %p2, %r11, %r1; @%p2 bra TAIL;
    add.u32 %r12, %r11, %r5;
    setp.lt.u32 %p1, %r12, %r1;
    mov.u32 %bits, 0;
    @%p1 mul.wide.u32 %rd3, %r12, 4; @%p1 add.u64 %rd3, %rd1, %rd3; @%p1 ld.global.nc.b32 %bits, [%rd3];
    and.b32 %r13, %bits, 0x80000000; setp.ne.u32 %p3, %r13, 0;
    not.b32 %r14, %bits; xor.b32 %ord, %bits, 0x80000000; @%p3 mov.u32 %ord, %r14;
    setp.gt.u32 %p3, %ord, %lo; and.pred %p3, %p3, %p1;
    setp.eq.u32 %p4, %ord, %lo; and.pred %p4, %p4, %p1;

    vote.sync.ballot.b32 %r13, %p4, 0xffffffff; popc.b32 %r14, %r13;
    setp.eq.u32 %p2, %r6, 0;
    @%p2 shl.b32 %r15, %r7, 2; @%p2 mov.u32 %smp, sm_cnt; @%p2 add.u32 %smp, %smp, %r15; @%p2 st.shared.u32 [%smp], %r14;
    bar.sync 0;
    mov.u32 %r16, 0; mov.u32 %r17, 0;
EP:
    setp.ge.u32 %p2, %r17, %r7; @%p2 bra EC;
    shl.b32 %r15, %r17, 2; mov.u32 %smp, sm_cnt; add.u32 %smp, %smp, %r15;
    ld.shared.u32 %r14, [%smp]; add.u32 %r16, %r16, %r14;
    add.u32 %r17, %r17, 1; bra EP;
EC:
    and.b32 %r14, %r13, %r21; popc.b32 %r14, %r14; add.u32 %r16, %r16, %r14;
    ld.shared.u32 %r17, [sm_thr]; setp.lt.u32 %p2, %r16, %r17;
    and.pred %p4, %p4, %p2; or.pred %p3, %p3, %p4;
    bar.sync 0;
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra TS;
    ld.shared.u32 %r10, [sm_cnt+0];
    ld.shared.u32 %r14, [sm_cnt+4];  add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+8];  add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+12]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+16]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+20]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+24]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+28]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r17, [sm_thr]; min.u32 %r10, %r10, %r17; sub.u32 %r17, %r17, %r10;
    st.shared.u32 [sm_thr], %r17;
TS:
    bar.sync 0;
    vote.sync.ballot.b32 %r13, %p3, 0xffffffff; popc.b32 %r14, %r13;
    setp.eq.u32 %p2, %r6, 0;
    @%p2 shl.b32 %r15, %r7, 2; @%p2 mov.u32 %smp, sm_cnt; @%p2 add.u32 %smp, %smp, %r15; @%p2 st.shared.u32 [%smp], %r14;
    bar.sync 0;
    ld.shared.u32 %r16, [sm_out]; mov.u32 %r17, 0;
TP:
    setp.ge.u32 %p2, %r17, %r7; @%p2 bra TE;
    shl.b32 %r15, %r17, 2; mov.u32 %smp, sm_cnt; add.u32 %smp, %smp, %r15;
    ld.shared.u32 %r14, [%smp]; add.u32 %r16, %r16, %r14;
    add.u32 %r17, %r17, 1; bra TP;
TE:
    and.b32 %r14, %r13, %r21; popc.b32 %r14, %r14; add.u32 %r16, %r16, %r14;
    @!%p3 bra TD;
    mul.lo.u32 %r18, %r12, %r4; mul.lo.u32 %r17, %r16, %r4; mov.u32 %r19, 0;
KE:
    setp.ge.u32 %p4, %r19, %r4; @%p4 bra TD;
    add.u32 %r20, %r18, %r19; add.u32 %r15, %r17, %r19;
    mul.wide.u32 %rd4, %r15, 4; add.u64 %rd4, %rd2, %rd4;
    st.global.u32 [%rd4], %r20;
    add.u32 %r19, %r19, 1; bra KE;
TD:
    bar.sync 0;
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra NC;
    ld.shared.u32 %r10, [sm_cnt+0];
    ld.shared.u32 %r14, [sm_cnt+4];  add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+8];  add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+12]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+16]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+20]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+24]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r14, [sm_cnt+28]; add.u32 %r10, %r10, %r14;
    ld.shared.u32 %r16, [sm_out]; add.u32 %r16, %r16, %r10; st.shared.u32 [sm_out], %r16;
NC:
    bar.sync 0;
    add.u32 %r11, %r11, 256; bra PS;

TAIL:
    setp.ne.u32 %p2, %r5, 0; @%p2 bra DONE;
    mul.lo.u32 %r17, %r2, %r4; mul.lo.u32 %r18, %r1, %r4;
TL:
    setp.ge.u32 %p2, %r18, %r3; @%p2 bra DONE;
    mul.wide.u32 %rd4, %r17, 4; add.u64 %rd4, %rd2, %rd4;
    st.global.u32 [%rd4], %r18;
    add.u32 %r17, %r17, 1; add.u32 %r18, %r18, 1; bra TL;
DONE:
    ret;
}

// 14. q4_router_top8_softmax_b(logits, out_idx, out_w, b_tok)
// Batched 256-expert softmax -> top-8 (tie-break lower index) -> renorm (clamp 2^-14).
// Launch: grid=(b_tok), block=256.
.visible .entry q4_router_top8_softmax_b(
    .param .u64 p_logits,
    .param .u64 p_idx,
    .param .u64 p_w,
    .param .u32 p_btok
) {
    .shared .align 4 .f32 sm_p[256];
    .shared .align 4 .f32 sm_v[8];
    .shared .align 4 .u32 sm_i[8];
    .shared .align 4 .u32 sm_ti[8];
    .shared .align 4 .f32 sm_tw[8];
    .reg .pred %p<4>;
    .reg .b32 %r<14>, %smp;
    .reg .f32 %f<8>;
    .reg .b64 %rd<5>;

    mov.u32 %r12, %ctaid.x;        // t
    ld.param.u32 %r13, [p_btok];
    setp.ge.u32 %p1, %r12, %r13;
    @%p1 bra EXIT;

    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    shr.u32 %r3, %r1, 5;
    shl.b32 %r4, %r12, 8; add.u32 %r4, %r4, %r1;
    mul.wide.u32 %rd2, %r4, 4;
    ld.param.u64 %rd1, [p_logits]; add.u64 %rd2, %rd1, %rd2;
    ld.global.f32 %f0, [%rd2];

    mov.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    setp.eq.u32 %p1, %r2, 0;
    @%p1 shl.b32 %r4, %r3, 2; @%p1 mov.u32 %smp, sm_v; @%p1 add.u32 %smp, %smp, %r4; @%p1 st.shared.f32 [%smp], %f1;
    bar.sync 0;
    ld.shared.f32 %f1, [sm_v+0];
    ld.shared.f32 %f2, [sm_v+4];  max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_v+8];  max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_v+12]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_v+16]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_v+20]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_v+24]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_v+28]; max.f32 %f1, %f1, %f2;

    sub.f32 %f0, %f0, %f1; mul.f32 %f0, %f0, 0f3fb8aa3b; ex2.approx.f32 %f0, %f0;
    mov.f32 %f3, %f0;
    shfl.sync.bfly.b32 %f2, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  8, 31, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  4, 31, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  2, 31, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  1, 31, 0xffffffff; add.f32 %f3, %f3, %f2;
    bar.sync 0;
    @%p1 shl.b32 %r4, %r3, 2; @%p1 mov.u32 %smp, sm_v; @%p1 add.u32 %smp, %smp, %r4; @%p1 st.shared.f32 [%smp], %f3;
    bar.sync 0;
    ld.shared.f32 %f3, [sm_v+0];
    ld.shared.f32 %f2, [sm_v+4];  add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [sm_v+8];  add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [sm_v+12]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [sm_v+16]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [sm_v+20]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [sm_v+24]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [sm_v+28]; add.f32 %f3, %f3, %f2;
    rcp.rn.f32 %f3, %f3; mul.f32 %f0, %f0, %f3;
    shl.b32 %r6, %r1, 2; mov.u32 %r7, sm_p; add.u32 %r7, %r7, %r6;
    st.shared.f32 [%r7], %f0;
    bar.sync 0;

    mov.u32 %r8, 0;
KL:
    setp.ge.u32 %p2, %r8, 8; @%p2 bra NO;
    ld.shared.f32 %f4, [%r7]; mov.u32 %r9, %r1;
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; shfl.sync.bfly.b32 %r10, %r9, 16, 31, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; @%p3 setp.lt.u32 %p2, %r10, %r9;
    @%p2 mov.f32 %f4, %f5; @%p2 mov.u32 %r9, %r10;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; shfl.sync.bfly.b32 %r10, %r9,  8, 31, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; @%p3 setp.lt.u32 %p2, %r10, %r9;
    @%p2 mov.f32 %f4, %f5; @%p2 mov.u32 %r9, %r10;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; shfl.sync.bfly.b32 %r10, %r9,  4, 31, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; @%p3 setp.lt.u32 %p2, %r10, %r9;
    @%p2 mov.f32 %f4, %f5; @%p2 mov.u32 %r9, %r10;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; shfl.sync.bfly.b32 %r10, %r9,  2, 31, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; @%p3 setp.lt.u32 %p2, %r10, %r9;
    @%p2 mov.f32 %f4, %f5; @%p2 mov.u32 %r9, %r10;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; shfl.sync.bfly.b32 %r10, %r9,  1, 31, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; @%p3 setp.lt.u32 %p2, %r10, %r9;
    @%p2 mov.f32 %f4, %f5; @%p2 mov.u32 %r9, %r10;
    @!%p1 bra KB1;
    shl.b32 %r4, %r3, 2;
    mov.u32 %smp, sm_v; add.u32 %smp, %smp, %r4; st.shared.f32 [%smp], %f4;
    mov.u32 %smp, sm_i; add.u32 %smp, %smp, %r4; st.shared.u32 [%smp], %r9;
KB1:
    bar.sync 0;
    setp.eq.u32 %p2, %r1, 0;
    @!%p2 bra KB2;
    ld.shared.f32 %f4, [sm_v+0]; ld.shared.u32 %r9, [sm_i+0];
    mov.u32 %r11, 4;
KL2:
    setp.ge.u32 %p2, %r11, 32; @%p2 bra KL2D;
    mov.u32 %smp, sm_v; add.u32 %smp, %smp, %r11; ld.shared.f32 %f5, [%smp];
    mov.u32 %smp, sm_i; add.u32 %smp, %smp, %r11; ld.shared.u32 %r10, [%smp];
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; @%p3 setp.lt.u32 %p2, %r10, %r9;
    @%p2 mov.f32 %f4, %f5; @%p2 mov.u32 %r9, %r10;
    add.u32 %r11, %r11, 4; bra KL2;
KL2D:
    shl.b32 %r4, %r8, 2;
    mov.u32 %smp, sm_ti; add.u32 %smp, %smp, %r4; st.shared.u32 [%smp], %r9;
    mov.u32 %smp, sm_tw; add.u32 %smp, %smp, %r4; st.shared.f32 [%smp], %f4;
    shl.b32 %r4, %r9, 2;
    mov.u32 %smp, sm_p; add.u32 %smp, %smp, %r4; st.shared.f32 [%smp], 0fff800000;
KB2:
    bar.sync 0;
    add.u32 %r8, %r8, 1; bra KL;

NO:
    setp.lt.u32 %p2, %r1, 8;
    @!%p2 bra EXIT;
    ld.shared.f32 %f6, [sm_tw+0];
    ld.shared.f32 %f7, [sm_tw+4];  add.f32 %f6, %f6, %f7;
    ld.shared.f32 %f7, [sm_tw+8];  add.f32 %f6, %f6, %f7;
    ld.shared.f32 %f7, [sm_tw+12]; add.f32 %f6, %f6, %f7;
    ld.shared.f32 %f7, [sm_tw+16]; add.f32 %f6, %f6, %f7;
    ld.shared.f32 %f7, [sm_tw+20]; add.f32 %f6, %f6, %f7;
    ld.shared.f32 %f7, [sm_tw+24]; add.f32 %f6, %f6, %f7;
    ld.shared.f32 %f7, [sm_tw+28]; add.f32 %f6, %f6, %f7;
    max.f32 %f6, %f6, 0f38800000; rcp.rn.f32 %f6, %f6;
    shl.b32 %r4, %r1, 2;
    mov.u32 %smp, sm_ti; add.u32 %smp, %smp, %r4; ld.shared.u32 %r9, [%smp];
    mov.u32 %smp, sm_tw; add.u32 %smp, %smp, %r4; ld.shared.f32 %f7, [%smp];
    mul.f32 %f7, %f7, %f6;
    shl.b32 %r4, %r12, 3; add.u32 %r4, %r4, %r1;
    mul.wide.u32 %rd2, %r4, 4;
    ld.param.u64 %rd3, [p_idx]; add.u64 %rd3, %rd3, %rd2; st.global.u32 [%rd3], %r9;
    ld.param.u64 %rd4, [p_w];   add.u64 %rd4, %rd4, %rd2; st.global.f32 [%rd4], %f7;
EXIT:
    ret;
}

// 15. q4_argmax_f32_b(logits, out_ids, vocab, b_tok)
// Exact batched greedy argmax (tie-break lower index). Launch: grid=(b_tok), block=256.
.visible .entry q4_argmax_f32_b(
    .param .u64 p_logits,
    .param .u64 p_out,
    .param .u32 p_vocab,
    .param .u32 p_btok
) {
    .shared .align 4 .f32 sm_v[8];
    .shared .align 4 .u32 sm_i[8];
    .reg .pred %p<4>;
    .reg .b32 %r<9>, %bi, %oi, %smp;
    .reg .f32 %bv, %ov, %v;
    .reg .b64 %rd<4>;

    mov.u32 %r1, %ctaid.x;
    ld.param.u32 %r2, [p_btok];
    setp.ge.u32 %p1, %r1, %r2; @%p1 bra DONE;
    ld.param.u32 %r3, [p_vocab];
    mov.u32 %r4, %tid.x; and.b32 %r5, %r4, 31; shr.u32 %r6, %r4, 5;

    mul.wide.u32 %rd1, %r1, %r3; shl.b64 %rd1, %rd1, 2;
    ld.param.u64 %rd2, [p_logits]; add.u64 %rd1, %rd2, %rd1;

    mov.f32 %bv, 0fff800000; mov.u32 %bi, 0xffffffff;
    mov.u32 %r7, %r4;
SL:
    setp.ge.u32 %p1, %r7, %r3; @%p1 bra RED;
    mul.wide.u32 %rd2, %r7, 4; add.u64 %rd2, %rd1, %rd2;
    ld.global.nc.f32 %v, [%rd2];
    setp.gt.f32 %p2, %v, %bv; setp.eq.f32 %p3, %v, %bv; @%p3 setp.lt.u32 %p2, %r7, %bi;
    @%p2 mov.f32 %bv, %v; @%p2 mov.u32 %bi, %r7;
    add.u32 %r7, %r7, 256; bra SL;
RED:
    shfl.sync.bfly.b32 %ov, %bv, 16, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi, 16, 31, 0xffffffff;
    setp.gt.f32 %p2, %ov, %bv; setp.eq.f32 %p3, %ov, %bv; @%p3 setp.lt.u32 %p2, %oi, %bi;
    @%p2 mov.f32 %bv, %ov; @%p2 mov.u32 %bi, %oi;
    shfl.sync.bfly.b32 %ov, %bv,  8, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  8, 31, 0xffffffff;
    setp.gt.f32 %p2, %ov, %bv; setp.eq.f32 %p3, %ov, %bv; @%p3 setp.lt.u32 %p2, %oi, %bi;
    @%p2 mov.f32 %bv, %ov; @%p2 mov.u32 %bi, %oi;
    shfl.sync.bfly.b32 %ov, %bv,  4, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  4, 31, 0xffffffff;
    setp.gt.f32 %p2, %ov, %bv; setp.eq.f32 %p3, %ov, %bv; @%p3 setp.lt.u32 %p2, %oi, %bi;
    @%p2 mov.f32 %bv, %ov; @%p2 mov.u32 %bi, %oi;
    shfl.sync.bfly.b32 %ov, %bv,  2, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  2, 31, 0xffffffff;
    setp.gt.f32 %p2, %ov, %bv; setp.eq.f32 %p3, %ov, %bv; @%p3 setp.lt.u32 %p2, %oi, %bi;
    @%p2 mov.f32 %bv, %ov; @%p2 mov.u32 %bi, %oi;
    shfl.sync.bfly.b32 %ov, %bv,  1, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  1, 31, 0xffffffff;
    setp.gt.f32 %p2, %ov, %bv; setp.eq.f32 %p3, %ov, %bv; @%p3 setp.lt.u32 %p2, %oi, %bi;
    @%p2 mov.f32 %bv, %ov; @%p2 mov.u32 %bi, %oi;
    setp.eq.u32 %p1, %r5, 0;
    @!%p1 bra WB;
    shl.b32 %r8, %r6, 2;
    mov.u32 %smp, sm_v; add.u32 %smp, %smp, %r8; st.shared.f32 [%smp], %bv;
    mov.u32 %smp, sm_i; add.u32 %smp, %smp, %r8; st.shared.u32 [%smp], %bi;
WB:
    bar.sync 0;
    setp.ne.u32 %p1, %r4, 0; @%p1 bra DONE;
    ld.shared.f32 %bv, [sm_v+0]; ld.shared.u32 %bi, [sm_i+0];
    mov.u32 %r8, 4;
M8:
    setp.ge.u32 %p1, %r8, 32; @%p1 bra ST;
    mov.u32 %smp, sm_v; add.u32 %smp, %smp, %r8; ld.shared.f32 %ov, [%smp];
    mov.u32 %smp, sm_i; add.u32 %smp, %smp, %r8; ld.shared.u32 %oi, [%smp];
    setp.gt.f32 %p2, %ov, %bv; setp.eq.f32 %p3, %ov, %bv; @%p3 setp.lt.u32 %p2, %oi, %bi;
    @%p2 mov.f32 %bv, %ov; @%p2 mov.u32 %bi, %oi;
    add.u32 %r8, %r8, 4; bra M8;
ST:
    mul.wide.u32 %rd3, %r1, 4;
    ld.param.u64 %rd2, [p_out]; add.u64 %rd2, %rd2, %rd3;
    st.global.u32 [%rd2], %bi;
DONE:
    ret;
}

// 16. q4_rmsnorm_quant_b(src, w, out_f32, out_qs, out_ds, out_dsum, dim, b_tok, eps)
// Batched standard RMSNorm -> optional f32 + optional Q8_0 (out_qs, out_ds) + optional out_dsum.
// Launch: grid=(b_tok), block=256.
.visible .entry q4_rmsnorm_quant_b(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_of32,
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u64 p_dsum,
    .param .u32 p_dim,
    .param .u32 p_btok,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 smem[16];
    .reg .pred %p<6>;
    .reg .b32 %r<14>, %smp;
    .reg .s32 %s0, %s1, %s2;
    .reg .f32 %f<16>;
    .reg .b64 %rd<14>;

    mov.u32 %r10, %ctaid.x;        // t
    ld.param.u32 %r11, [p_btok];
    setp.ge.u32 %p1, %r10, %r11; @%p1 bra DONE;
    ld.param.u32 %r1, [p_dim];
    mul.lo.u32 %r12, %r10, %r1;
    mul.wide.u32 %rd10, %r12, 4;
    shr.u32 %r13, %r12, 5; mul.wide.u32 %rd12, %r13, 4;

    ld.param.u64 %rd1, [p_x]; add.u64 %rd1, %rd1, %rd10;
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd11, [p_of32]; setp.ne.u64 %p0, %rd11, 0; @%p0 add.u64 %rd11, %rd11, %rd10;
    ld.param.u64 %rd3, [p_qs]; setp.ne.u64 %p5, %rd3, 0;
    cvt.u64.u32 %rd5, %r12; @%p5 add.u64 %rd3, %rd3, %rd5;
    ld.param.u64 %rd4, [p_ds]; @%p5 add.u64 %rd4, %rd4, %rd12;
    ld.param.u64 %rd13, [p_dsum]; setp.ne.u64 %p4, %rd13, 0; and.pred %p4, %p4, %p5;
    @%p4 add.u64 %rd13, %rd13, %rd12;
    ld.param.f32 %f1, [p_eps];

    mov.u32 %r2, %tid.x; and.b32 %r3, %r2, 31; shr.u32 %r4, %r2, 5;
    mov.f32 %f2, 0.0; mov.u32 %r5, %r2;
SL:
    setp.ge.u32 %p1, %r5, %r1; @%p1 bra SD;
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f3, [%rd6]; fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r5, %r5, 256; bra SL;
SD:
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    setp.eq.u32 %p1, %r3, 0;
    @%p1 shl.b32 %r6, %r4, 2; @%p1 mov.u32 %smp, smem; @%p1 add.u32 %smp, %smp, %r6; @%p1 st.shared.f32 [%smp], %f2;
    bar.sync 0;
    setp.eq.u32 %p1, %r2, 0;
    @!%p1 bra SR;
    ld.shared.f32 %f5, [smem+0];
    ld.shared.f32 %f6, [smem+4];  add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+8];  add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+12]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+16]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+20]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+24]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [smem+28]; add.f32 %f5, %f5, %f6;
    cvt.rn.f32.u32 %f7, %r1; div.rn.f32 %f5, %f5, %f7; add.f32 %f5, %f5, %f1;
    sqrt.rn.f32 %f5, %f5; rcp.rn.f32 %f5, %f5; st.shared.f32 [smem+32], %f5;
SR:
    bar.sync 0;
    ld.shared.f32 %f8, [smem+32];
    shr.u32 %r7, %r1, 5; mov.u32 %r8, %r4;
QL:
    setp.ge.u32 %p1, %r8, %r7; @%p1 bra DONE;
    shl.b32 %r9, %r8, 5; add.u32 %r9, %r9, %r3;
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f9, [%rd6];
    add.u64 %rd7, %rd2, %rd5; ld.global.nc.f32 %f10, [%rd7];
    mul.f32 %f9, %f9, %f8; mul.f32 %f9, %f9, %f10;
    @%p0 add.u64 %rd8, %rd11, %rd5; @%p0 st.global.f32 [%rd8], %f9;
    @!%p5 bra QN;

    abs.f32 %f11, %f9;
    shfl.sync.bfly.b32 %f12, %f11, 16, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  8, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  4, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  2, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11,  1, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    mov.f32 %f13, 0f42fe0000; div.rn.f32 %f14, %f11, %f13;
    setp.gt.f32 %p2, %f11, 0.0; mov.f32 %f15, 0.0; @%p2 div.rn.f32 %f15, %f13, %f11;
    mul.f32 %f9, %f9, %f15; cvt.rni.s32.f32 %s0, %f9;
    max.s32 %s0, %s0, -127; min.s32 %s0, %s0, 127;
    cvt.u64.u32 %rd9, %r9; add.u64 %rd9, %rd3, %rd9; st.global.s8 [%rd9], %s0;

    @%p4 mov.s32 %s1, %s0;
    @%p4 shfl.sync.bfly.b32 %s2, %s1, 16, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  8, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  4, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  2, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;
    @%p4 shfl.sync.bfly.b32 %s2, %s1,  1, 31, 0xffffffff; @%p4 add.s32 %s1, %s1, %s2;

    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra QN;
    mul.wide.u32 %rd9, %r8, 4;
    add.u64 %rd6, %rd4, %rd9; st.global.f32 [%rd6], %f14;
    @!%p4 bra QN;
    cvt.rn.f32.s32 %f12, %s1; mul.f32 %f12, %f12, %f14;
    add.u64 %rd6, %rd13, %rd9; st.global.f32 [%rd6], %f12;
QN:
    add.u32 %r8, %r8, 8; bra QL;
DONE:
    ret;
}

// 17. q4_dflash2_qk_norm_rope_kv(q, k, v, qn, kn, kc_ring, vc_ring, cos, sin, pos0, win_cap, b_tok, write_kv, eps)
// Full NeoX RoPE (head_dim=128, pairs (i, i+64), cos/sin [max_seq, 64]) + RMSNorm for DFlash2.
// write_kv == 0 (draft): grid=(b_tok * 18), block=128 -> in-place norm+RoPE on Q[b,16,128] and K[b,2,128].
// write_kv == 1 (inject): grid=(b_tok * 2), block=128 -> norm+RoPE K[b,2,128] + write F16 K & V into ring[(pos0+t)%win_cap].
.visible .entry q4_dflash2_qk_norm_rope_kv(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_qn,
    .param .u64 p_kn,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_pos0,
    .param .u32 p_wcap,
    .param .u32 p_btok,
    .param .u32 p_wkv,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm_v[128];
    .shared .align 4 .f32 sm_ss[4];
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<14>, %smp;
    .reg .f32 %f<10>;
    .reg .b64 %rd<7>;

    mov.u32 %r2, %tid.x;           // 0..127
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    ld.param.u32 %r13, [p_wkv];
    setp.ne.u32 %p0, %r13, 0;      // is_inject
    mov.u32 %r10, %ctaid.x;
    @%p0 shr.u32 %r11, %r10, 1;
    @%p0 and.b32 %r1, %r10, 1;
    @!%p0 div.u32 %r11, %r10, 18;
    @!%p0 rem.u32 %r1, %r10, 18;
    ld.param.u32 %r12, [p_btok];
    setp.ge.u32 %p1, %r11, %r12; @%p1 bra EXIT;
    ld.param.u32 %r12, [p_pos0]; add.u32 %r12, %r12, %r11; // pos

    setp.lt.u32 %p1, %r1, 16;
    @%p0 setp.ne.u32 %p1, %r13, %r13; // false when inject
    @%p1 bra LD_Q;
    @!%p0 sub.u32 %r5, %r1, 16;
    @%p0 mov.u32 %r5, %r1;         // kh 0..1
    shl.b32 %r6, %r5, 7; add.u32 %r6, %r6, %r2;
    @%p0 shl.b32 %r9, %r11, 9;     // inject: fused [k(256); v(256)] stride 512
    @!%p0 mul.lo.u32 %r9, %r11, 2560; // draft: fused [k(256); v(256); q(2048)] stride 2560
    add.u32 %r9, %r9, %r6;
    mul.wide.u32 %rd2, %r9, 4;
    ld.param.u64 %rd1, [p_k]; add.u64 %rd1, %rd1, %rd2;
    ld.global.f32 %f0, [%rd1];
    ld.param.u64 %rd3, [p_kn];
    bra NORM;
LD_Q:
    mul.lo.u32 %r9, %r11, 2560; shl.b32 %r6, %r1, 7; add.u32 %r9, %r9, %r6; add.u32 %r9, %r9, %r2;
    mul.wide.u32 %rd2, %r9, 4;
    ld.param.u64 %rd1, [p_q]; add.u64 %rd1, %rd1, %rd2;
    ld.global.f32 %f0, [%rd1];
    ld.param.u64 %rd3, [p_qn];
NORM:
    mul.f32 %f1, %f0, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    setp.eq.u32 %p2, %r3, 0;
    @%p2 shl.b32 %r7, %r4, 2; @%p2 mov.u32 %smp, sm_ss; @%p2 add.u32 %smp, %smp, %r7; @%p2 st.shared.f32 [%smp], %f1;
    bar.sync 0;
    ld.shared.f32 %f1, [sm_ss+0];
    ld.shared.f32 %f2, [sm_ss+4];  add.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_ss+8];  add.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_ss+12]; add.f32 %f1, %f1, %f2;
    ld.param.f32 %f3, [p_eps];
    mul.f32 %f1, %f1, 0f3c000000; add.f32 %f1, %f1, %f3; sqrt.rn.f32 %f1, %f1; rcp.rn.f32 %f1, %f1;

    mul.wide.u32 %rd4, %r2, 4; add.u64 %rd3, %rd3, %rd4;
    ld.global.nc.f32 %f4, [%rd3];
    mul.f32 %f0, %f0, %f1; mul.f32 %f0, %f0, %f4;
    shl.b32 %r7, %r2, 2; mov.u32 %smp, sm_v; add.u32 %smp, %smp, %r7;
    st.shared.f32 [%smp], %f0;
    bar.sync 0;

    // Full NeoX RoPE on channels 0..128: threads 0..63 rotate pair (i, i+64)
    setp.lt.u32 %p3, %r2, 64;
    @!%p3 bra RD;
    shl.b32 %r9, %r12, 6; add.u32 %r9, %r9, %r2; // pos * 64 + i
    mul.wide.u32 %rd5, %r9, 4;
    ld.param.u64 %rd6, [p_cos]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f5, [%rd6];
    ld.param.u64 %rd6, [p_sin]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f6, [%rd6];
    ld.shared.f32 %f7, [%smp+256];
    mul.f32 %f8, %f0, %f5; neg.f32 %f9, %f7; fma.rn.f32 %f8, %f9, %f6, %f8;
    mul.f32 %f9, %f0, %f6; fma.rn.f32 %f9, %f7, %f5, %f9;
    st.shared.f32 [%smp], %f8;
    st.shared.f32 [%smp+256], %f9;
RD:
    bar.sync 0;
    ld.shared.f32 %f0, [%smp];
    @%p0 bra ST_RING;
    st.global.f32 [%rd1], %f0;
    ret;
ST_RING:
    cvt.rn.f16.f32 %h0, %f0;
    ld.param.u64 %rd4, [p_v]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f7, [%rd4];
    cvt.rn.f16.f32 %h1, %f7;
    ld.param.u32 %r8, [p_wcap];
    rem.u32 %r9, %r12, %r8;
    shl.b32 %r9, %r9, 8; add.u32 %r9, %r9, %r6; // slot*256 + kh*128 + tid
    mul.wide.u32 %rd5, %r9, 2;
    ld.param.u64 %rd6, [p_kc]; add.u64 %rd6, %rd6, %rd5; st.global.u16 [%rd6], %h0;
    ld.param.u64 %rd6, [p_vc]; add.u64 %rd6, %rd6, %rd5; st.global.u16 [%rd6], %h1;
EXIT:
    ret;
}
"""


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def _silu(x: float) -> float:
    return x * _sig(x)


def _rmsnorm(x: list[float], w: list[float], eps: float) -> list[float]:
    inv = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [x[i] * inv * w[i] for i in range(len(x))]


def _f16(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _f16_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h))[0]


def _q8_check(src: list[float], qs_b: bytes, ds_f: tuple[float, ...], dsum_f: tuple[float, ...] | None):
    nb = len(src) // 32
    qs = struct.unpack(f"<{len(src)}b", qs_b)
    for b in range(nb):
        sl = src[b * 32 : (b + 1) * 32]
        am = max(abs(v) for v in sl)
        d = am / 127.0
        assert abs(ds_f[b] - d) < 1e-5, (b, ds_f[b], d)
        s = 0
        for i in range(32):
            dq = qs[b * 32 + i] * ds_f[b]
            assert abs(dq - sl[i]) <= d * 0.55 + 2e-5
            s += qs[b * 32 + i]
        if dsum_f is not None:
            assert abs(dsum_f[b] - s * ds_f[b]) < 1e-4, (b, dsum_f[b], s * ds_f[b])


def verify_and_bench_cuda(elf: bytes, kernel_names: list[str] | None = None) -> None:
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

    def fn(name: str):
        f = ctypes.c_void_p()
        chk(cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode()), name)
        return f

    # Bare-metal QMD does not allocate per-thread local spill stacks: require 0B local mem!
    for kn in kernel_names or []:
        loc = ctypes.c_int()
        chk(cu.cuFuncGetAttribute(ctypes.byref(loc), 3, fn(kn)), f"loc {kn}")
        assert loc.value == 0, f"Kernel {kn} spilled {loc.value}B to local memory!"
    if kernel_names:
        print(f"[OK] zero local register spills across {len(kernel_names)} kernels")

    def alloc(n: int) -> ctypes.c_uint64:
        p = ctypes.c_uint64()
        chk(cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(max(4, n))), f"alloc {n}")
        return p

    def h2d(dst, b: bytes):
        chk(cu.cuMemcpyHtoD_v2(dst, b, ctypes.c_size_t(len(b))), "h2d")

    def d2h(src, n: int) -> bytes:
        buf = ctypes.create_string_buffer(n)
        chk(cu.cuMemcpyDtoH_v2(buf, src, ctypes.c_size_t(n)), "d2h")
        return buf.raw

    def launch(f, gx, bx, *args):
        arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        chk(cu.cuLaunchKernel(f, gx, 1, 1, bx, 1, 1, 0, None, arr, None), "launch")

    rng = random.Random(2026)
    eps = 1e-6
    bt, dim = 5, 256

    # 1. q4_init_hc_b
    emb = [rng.uniform(-1, 1) for _ in range(bt * dim)]
    de, dr = alloc(bt * dim * 4), alloc(bt * 4 * dim * 4)
    h2d(de, struct.pack(f"<{len(emb)}f", *emb))
    launch(fn("q4_init_hc_b"), (bt * dim + 127) // 128, 128, de, dr, ctypes.c_uint32(dim), ctypes.c_uint32(bt))
    chk(cu.cuCtxSynchronize(), "init_hc_b")
    got = struct.unpack(f"<{bt*4*dim}f", d2h(dr, bt * 4 * dim * 4))
    for t in range(bt):
        row = struct.unpack(f"<{dim}f", struct.pack(f"<{dim}f", *emb[t*dim:(t+1)*dim]))
        for s in range(4):
            assert got[(t*4+s)*dim:(t*4+s+1)*dim] == row
    print("[OK] q4_init_hc_b")

    # 2. q4_hc_norm_quant_b (with dsum!)
    x = [rng.uniform(-2, 2) for _ in range(bt * 4 * dim)]
    w = [rng.uniform(0.5, 1.5) for _ in range(4 * dim)]
    dx, dw, dxn = alloc(len(x)*4), alloc(len(w)*4), alloc(len(x)*4)
    dqs, dds, ddsum = alloc(len(x)), alloc((len(x)//32)*4), alloc((len(x)//32)*4)
    h2d(dx, struct.pack(f"<{len(x)}f", *x)); h2d(dw, struct.pack(f"<{len(w)}f", *w))
    launch(fn("q4_hc_norm_quant_b"), bt * 4, 256, dx, dw, dxn, dqs, dds, ddsum, ctypes.c_uint32(dim), ctypes.c_uint32(bt), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "hc_nq")
    gxn = list(struct.unpack(f"<{len(x)}f", d2h(dxn, len(x)*4)))
    ref_xn = []
    for t in range(bt):
        for s in range(4):
            ref_xn.extend(_rmsnorm(x[(t*4+s)*dim:(t*4+s+1)*dim], w[s*dim:(s+1)*dim], eps))
    assert max(abs(a - b) for a, b in zip(gxn, ref_xn)) < 1e-5
    _q8_check(ref_xn, d2h(dqs, len(x)), struct.unpack(f"<{len(x)//32}f", d2h(dds, (len(x)//32)*4)),
              struct.unpack(f"<{len(x)//32}f", d2h(ddsum, (len(x)//32)*4)))
    print("[OK] q4_hc_norm_quant_b (f32 + q8 + dsum)")

    # 3. q4_hc_lo_silu_quant_b (stride=260, lr=256)
    lr, st_lo = 256, 260
    hlo = [rng.uniform(-3, 3) for _ in range(bt * st_lo)]
    dhlo, dof = alloc(len(hlo)*4), alloc(bt*lr*4)
    h2d(dhlo, struct.pack(f"<{len(hlo)}f", *hlo))
    nb_lo = bt * (lr // 32)
    launch(fn("q4_hc_lo_silu_quant_b"), (nb_lo + 3) // 4, 128, dhlo, dof, dqs, dds, ddsum,
           ctypes.c_uint32(lr), ctypes.c_uint32(st_lo), ctypes.c_uint32(bt), ctypes.c_float(0.25))
    chk(cu.cuCtxSynchronize(), "lo_silu")
    ref_lo = [_silu(hlo[t*st_lo + i] * 0.25) for t in range(bt) for i in range(lr)]
    glo = list(struct.unpack(f"<{bt*lr}f", d2h(dof, bt*lr*4)))
    assert max(abs(a - b) for a, b in zip(glo, ref_lo)) < 1e-5
    _q8_check(ref_lo, d2h(dqs, bt*lr), struct.unpack(f"<{nb_lo}f", d2h(dds, nb_lo*4)),
              struct.unpack(f"<{nb_lo}f", d2h(ddsum, nb_lo*4)))
    print("[OK] q4_hc_lo_silu_quant_b (stride=260 + dsum)")

    # 4. q4_hc_pre_mix_quant_b (with strided tap_stride = 5*dim!)
    gate = [rng.uniform(-2, 2) for _ in range(bt * 4 * dim)]
    dg, dcur, dtap = alloc(len(gate)*4), alloc(bt*dim*4), alloc(bt*5*dim*4)
    h2d(dg, struct.pack(f"<{len(gate)}f", *gate))
    tap_off = 2 * dim * 4
    launch(fn("q4_hc_pre_mix_quant_b"), (bt * (dim // 32) + 3) // 4, 128,
           dxn, dg, dcur, dqs, dds, ddsum, ctypes.c_uint64(dtap.value + tap_off),
           ctypes.c_uint32(5 * dim), ctypes.c_uint32(dim), ctypes.c_uint32(bt))
    chk(cu.cuCtxSynchronize(), "pre_mix")
    ref_cur = [0.25 * sum(gxn[(t*4+s)*dim+i] * _sig(gate[(t*4+s)*dim+i]) for s in range(4)) for t in range(bt) for i in range(dim)]
    gcur = list(struct.unpack(f"<{bt*dim}f", d2h(dcur, bt*dim*4)))
    gtap = list(struct.unpack(f"<{bt*5*dim}f", d2h(dtap, bt*5*dim*4)))
    assert max(abs(a - b) for a, b in zip(gcur, ref_cur)) < 1e-5
    for t in range(bt):
        assert gtap[(t*5+2)*dim:(t*5+3)*dim] == gcur[t*dim:(t+1)*dim]
    _q8_check(ref_cur, d2h(dqs, bt*dim), struct.unpack(f"<{bt*(dim//32)}f", d2h(dds, bt*(dim//32)*4)),
              struct.unpack(f"<{bt*(dim//32)}f", d2h(ddsum, bt*(dim//32)*4)))
    print("[OK] q4_hc_pre_mix_quant_b (tap_stride + dsum)")

    # 5. q4_hc_combine_b (with extra + egate[t])
    bout = [rng.uniform(-1, 1) for _ in range(bt * dim)]
    ext = [rng.uniform(-1, 1) for _ in range(bt * dim)]
    eg = [rng.uniform(-2, 2) for _ in range(bt)]
    dbout, dext, deg = alloc(len(bout)*4), alloc(len(ext)*4), alloc(bt*4)
    h2d(dx, struct.pack(f"<{len(x)}f", *x))
    h2d(dbout, struct.pack(f"<{len(bout)}f", *bout))
    h2d(dext, struct.pack(f"<{len(ext)}f", *ext))
    h2d(deg, struct.pack(f"<{bt}f", *eg))
    launch(fn("q4_hc_combine_b"), (bt * dim + 127) // 128, 128,
           dx, dbout, dhlo, ctypes.c_uint32(st_lo), ctypes.c_uint32(256), ctypes.c_float(0.25),
           dext, deg, ctypes.c_uint32(dim), ctypes.c_uint32(bt))
    chk(cu.cuCtxSynchronize(), "comb")
    gcomb = struct.unpack(f"<{len(x)}f", d2h(dx, len(x)*4))
    ec = 0.0
    for t in range(bt):
        es = _sig(eg[t])
        for s in range(4):
            sc = 2.0 * _sig(hlo[t*st_lo + 256 + s] * 0.25)
            for i in range(dim):
                ref = x[(t*4+s)*dim+i] + (bout[t*dim+i] + ext[t*dim+i] * es) * sc
                ec = max(ec, abs(gcomb[(t*4+s)*dim+i] - ref))
    assert ec < 1e-5, ec
    print("[OK] q4_hc_combine_b")

    # 5b. q4_hc_combine_norm_quant_b (with optional miss + extra + out_tok0 slice + Q8_0 + dsum)
    miss = [rng.uniform(-0.5, 0.5) for _ in range(bt * dim)]
    dmiss = alloc(len(miss) * 4)
    h2d(dmiss, struct.pack(f"<{len(miss)}f", *miss))
    for tok0 in (0, bt - 1):
        h2d(dx, struct.pack(f"<{len(x)}f", *x))
        launch(
            fn("q4_hc_combine_norm_quant_b"),
            bt * 4,
            256,
            dx, dbout, dmiss, dhlo, ctypes.c_uint32(st_lo), ctypes.c_uint32(256), ctypes.c_float(0.25),
            dext, deg, dw, dxn, dqs, dds, ddsum,
            ctypes.c_uint32(dim), ctypes.c_uint32(bt), ctypes.c_uint32(tok0), ctypes.c_float(eps),
        )
        chk(cu.cuCtxSynchronize(), "comb_nq")
        got_r = struct.unpack(f"<{len(x)}f", d2h(dx, len(x) * 4))
        nb_t = (bt - tok0) * 4
        got_xn = struct.unpack(f"<{nb_t * dim}f", d2h(dxn, nb_t * dim * 4))
        got_qs = d2h(dqs, nb_t * dim)
        got_ds = struct.unpack(f"<{nb_t * (dim // 32)}f", d2h(dds, nb_t * (dim // 32) * 4))
        got_sm = struct.unpack(f"<{nb_t * (dim // 32)}f", d2h(ddsum, nb_t * (dim // 32) * 4))
        for t in range(bt):
            es = _sig(eg[t])
            for s in range(4):
                sc = 2.0 * _sig(hlo[t * st_lo + 256 + s] * 0.25)
                row = [x[(t * 4 + s) * dim + i] + (bout[t * dim + i] + miss[t * dim + i] + ext[t * dim + i] * es) * sc for i in range(dim)]
                assert max(abs(got_r[(t * 4 + s) * dim + i] - row[i]) for i in range(dim)) < 1e-5
                if t >= tok0:
                    oid = (t - tok0) * 4 + s
                    rn = _rmsnorm(row, w[s * dim : (s + 1) * dim], eps)
                    assert max(abs(got_xn[oid * dim + i] - rn[i]) for i in range(dim)) < 1e-5
                    nb_s = dim // 32
                    _q8_check(rn, got_qs[oid * dim : (oid + 1) * dim], got_ds[oid * nb_s : (oid + 1) * nb_s], got_sm[oid * nb_s : (oid + 1) * nb_s])
    print("[OK] q4_hc_combine_norm_quant_b (miss + extra + out_tok0 + dsum)")

    # 6. q4_ple_gate_conv_add_b (bt=8: test commit=0 ro + commit-only=5 + full commit=8!)
    bt8, pdim = 8, 256
    pres = [rng.uniform(-1, 1) for _ in range(bt8 * 4 * pdim)]
    pkey = [rng.uniform(-1, 1) for _ in range(bt8 * 4 * pdim)]
    pval = [rng.uniform(-1, 1) for _ in range(bt8 * pdim)]
    wnk = [rng.uniform(0.5, 1.5) for _ in range(4 * pdim)]
    wnq = [rng.uniform(0.5, 1.5) for _ in range(4 * pdim)]
    wnc = [rng.uniform(0.5, 1.5) for _ in range(4 * pdim)]
    wcv = [rng.uniform(-0.5, 0.5) for _ in range(4 * pdim * 4)]
    hist0 = [rng.uniform(-1, 1) for _ in range(9 * 4 * pdim)]
    hpos0 = 4
    d_pr, d_pk, d_pv = alloc(len(pres)*4), alloc(len(pkey)*4), alloc(len(pval)*4)
    d_nk, d_nq, d_nc, d_wc = alloc(len(wnk)*4), alloc(len(wnq)*4), alloc(len(wnc)*4), alloc(len(wcv)*4)
    d_hi, d_tm = alloc(len(hist0)*4), alloc(bt8 * 4 * pdim * 4)
    h2d(d_pr, struct.pack(f"<{len(pres)}f", *pres)); h2d(d_pk, struct.pack(f"<{len(pkey)}f", *pkey))
    h2d(d_pv, struct.pack(f"<{len(pval)}f", *pval)); h2d(d_nk, struct.pack(f"<{len(wnk)}f", *wnk))
    h2d(d_nq, struct.pack(f"<{len(wnq)}f", *wnq)); h2d(d_nc, struct.pack(f"<{len(wnc)}f", *wnc))
    h2d(d_wc, struct.pack(f"<{len(wcv)}f", *wcv)); h2d(d_hi, struct.pack(f"<{len(hist0)}f", *hist0))
    # Verify read-only commit_n=0
    launch(fn("q4_ple_gate_conv_add_b"), 4, 256, d_pr, d_pk, d_pv, d_nk, d_nq, d_nc, d_wc, d_hi, d_tm,
           ctypes.c_uint32(hpos0), ctypes.c_uint32(pdim), ctypes.c_uint32(bt8), ctypes.c_uint32(0), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "ple_ro")
    assert d2h(d_hi, len(hist0)*4) == struct.pack(f"<{len(hist0)}f", *hist0), "ple ro mutated hist"
    gpr = struct.unpack(f"<{len(pres)}f", d2h(d_pr, len(pres)*4))
    # Commit-only 5 frames
    launch(fn("q4_ple_gate_conv_add_b"), 4, 256, ctypes.c_uint64(0), d_pk, d_pv, d_nk, d_nq, d_nc, d_wc, d_hi, d_tm,
           ctypes.c_uint32(hpos0), ctypes.c_uint32(pdim), ctypes.c_uint32(5), ctypes.c_uint32(5), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "ple_co")
    ghi5 = struct.unpack(f"<{len(hist0)}f", d2h(d_hi, len(hist0)*4))
    # Reference sequential step-by-step
    h_ref = list(hist0); hp = hpos0; r_ref = list(pres); h_ref5 = None
    for t in range(bt8):
        for s in range(4):
            off = (t*4+s)*pdim; soff = s*pdim
            nk = _rmsnorm(pkey[off:off+pdim], wnk[soff:soff+pdim], eps)
            nq = _rmsnorm(r_ref[off:off+pdim], wnq[soff:soff+pdim], eps)
            sv = sum(a*b for a, b in zip(nk, nq)) / math.sqrt(pdim)
            sg = (1.0 if sv > 0 else (-1.0 if sv < 0 else 0.0)) * math.sqrt(max(abs(sv), 1e-6))
            gv = _sig(sg)
            vl = pval[t*pdim:(t+1)*pdim]
            gated = [v * gv for v in vl]
            normed = _rmsnorm(gated, wnc[soff:soff+pdim], eps)
            p0, p1, p2 = hp, (hp + 3) % 9, (hp + 6) % 9
            for i in range(pdim):
                ch = soff + i
                t0_ = h_ref[p0*4*pdim+ch]; h_ref[p0*4*pdim+ch] = normed[i]
                t1_ = h_ref[p1*4*pdim+ch]; t2_ = h_ref[p2*4*pdim+ch]
                cw = wcv[ch*4:ch*4+4]
                cv = _silu(cw[0]*t0_ + cw[1]*t1_ + cw[2]*t2_ + cw[3]*normed[i])
                r_ref[off+i] += gated[i] + cv
        hp = (hp + 1) % 9
        if t == 4:
            h_ref5 = list(h_ref)
    assert max(abs(a - b) for a, b in zip(gpr, r_ref)) < 1e-5
    assert max(abs(a - b) for a, b in zip(ghi5, h_ref5)) < 1e-5
    # Full commit=8
    h2d(d_pr, struct.pack(f"<{len(pres)}f", *pres)); h2d(d_hi, struct.pack(f"<{len(hist0)}f", *hist0))
    launch(fn("q4_ple_gate_conv_add_b"), 4, 256, d_pr, d_pk, d_pv, d_nk, d_nq, d_nc, d_wc, d_hi, d_tm,
           ctypes.c_uint32(hpos0), ctypes.c_uint32(pdim), ctypes.c_uint32(bt8), ctypes.c_uint32(bt8), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "ple_c8")
    assert max(abs(a - b) for a, b in zip(struct.unpack(f"<{len(hist0)}f", d2h(d_hi, len(hist0)*4)), h_ref)) < 1e-5
    print("[OK] q4_ple_gate_conv_add_b (B=8 ro + commit=5 + commit=8)")

    # 7. q4_gdn_conv_silu_b (fused SiLU + L2 norm on Q/K heads 0..31!)
    cdim, zdim = 8192, 4096
    qkvz = [rng.uniform(-1, 1) for _ in range(bt * (cdim + zdim))]
    cs0 = [rng.uniform(-1, 1) for _ in range(cdim * 3)]
    cw = [rng.uniform(-0.5, 0.5) for _ in range(cdim * 4)]
    dqz, dcs, dcw = alloc(len(qkvz)*4), alloc(len(cs0)*4), alloc(len(cw)*4)
    doc, doz = alloc(bt * cdim * 4), alloc(bt * zdim * 4)
    h2d(dqz, struct.pack(f"<{len(qkvz)}f", *qkvz)); h2d(dcs, struct.pack(f"<{len(cs0)}f", *cs0))
    h2d(dcw, struct.pack(f"<{len(cw)}f", *cw))
    launch(fn("q4_gdn_conv_silu_b"), cdim // 128, 128, dqz, dcs, dcw, doc, doz,
           ctypes.c_uint32(cdim), ctypes.c_uint32(zdim), ctypes.c_uint32(bt), ctypes.c_uint32(0), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "gdn_cv_ro")
    assert d2h(dcs, len(cs0)*4) == struct.pack(f"<{len(cs0)}f", *cs0)
    launch(fn("q4_gdn_conv_silu_b"), cdim // 128, 128, dqz, dcs, dcw, ctypes.c_uint64(0), ctypes.c_uint64(0),
           ctypes.c_uint32(cdim), ctypes.c_uint32(zdim), ctypes.c_uint32(3), ctypes.c_uint32(3), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "gdn_cv_co")
    goc = struct.unpack(f"<{bt*cdim}f", d2h(doc, bt*cdim*4))
    goz = struct.unpack(f"<{bt*zdim}f", d2h(doz, bt*zdim*4))
    gcs = struct.unpack(f"<{cdim*3}f", d2h(dcs, cdim*3*4))
    for h in (0, 15, 31, 32, 63):
        raw_t = [[0.0] * 128 for _ in range(bt)]
        for i in range(128):
            ch = h * 128 + i
            s0, s1, s2 = cs0[ch*3:ch*3+3]
            w0, w1, w2, w3 = cw[ch*4:ch*4+4]
            for t in range(bt):
                xv = qkvz[t*(cdim+zdim)+ch]
                raw_t[t][i] = _silu(s0*w0 + s1*w1 + s2*w2 + xv*w3)
                s0, s1, s2 = s1, s2, xv
                if t == 2:
                    assert max(abs(gcs[ch*3+k] - [s0, s1, s2][k]) for k in range(3)) < 1e-6
                if ch < zdim:
                    assert abs(goz[t*zdim+ch] - qkvz[t*(cdim+zdim)+cdim+ch]) < 1e-6
        for t in range(bt):
            sl = raw_t[t]
            inv = (1.0 / math.sqrt(sum(v*v for v in sl) + eps)) if h < 32 else 1.0
            assert max(abs(goc[t*cdim+h*128+i] - sl[i]*inv) for i in range(128)) < 1e-5, (h, t)
    print("[OK] q4_gdn_conv_silu_b (fused L2 norm Q/K + raw V + ro + commit=3 + z)")

    # 8. QSA batched stack straddling sparse threshold! (pos0=2046, b_tok=8, top_pools=512, kpool=4!)
    # seq_len = 2047..2054 -> n_pool = 511, 512 (DENSE!) and 512, 512, 512, 513, 513, 513 (SPARSE!)
    pos0_q = 2046; max_seq = 2064; max_pools = max_seq // 4; sstr = 2056
    cos64 = [math.cos(p / (1e7 ** (2*i / 64.0))) for p in range(max_seq) for i in range(32)]
    sin64 = [math.sin(p / (1e7 ** (2*i / 64.0))) for p in range(max_seq) for i in range(32)]
    dcos, dsin = alloc(len(cos64)*4), alloc(len(sin64)*4)
    h2d(dcos, struct.pack(f"<{len(cos64)}f", *cos64)); h2d(dsin, struct.pack(f"<{len(sin64)}f", *sin64))
    kc_h = [_f16(rng.uniform(-0.3, 0.3)) for _ in range(max_seq * 512)]
    vc_h = [_f16(rng.uniform(-0.3, 0.3)) for _ in range(max_seq * 512)]
    dkc, dvc = alloc(len(kc_h)*2), alloc(len(vc_h)*2)
    h2d(dkc, struct.pack(f"<{len(kc_h)}H", *kc_h)); h2d(dvc, struct.pack(f"<{len(vc_h)}H", *vc_h))
    qkv_f = [rng.uniform(-0.5, 0.5) for _ in range(8 * 9216)]
    qn = [rng.uniform(0.7, 1.3) for _ in range(256)]
    kn = [rng.uniform(0.7, 1.3) for _ in range(256)]
    dqf, dqn, dkn = alloc(len(qkv_f)*4), alloc(256*4), alloc(256*4)
    dkv = ctypes.c_uint64(dqf.value + 8192 * 4)
    dvv = ctypes.c_uint64(dqf.value + 8704 * 4)
    dqo, dao = alloc(8*4096*4), alloc(8*4096*4)
    h2d(dqf, struct.pack(f"<{len(qkv_f)}f", *qkv_f))
    h2d(dqn, struct.pack("<256f", *qn)); h2d(dkn, struct.pack("<256f", *kn))
    launch(fn("q4_qsa_norm_rope_kv_b"), 8 * 18, 256, dqf, dkv, dvv, dqn, dkn, dqo, dkc, dvc, dcos, dsin,
           ctypes.c_uint32(pos0_q), ctypes.c_uint32(8), ctypes.c_float(eps))
    # Indexer pool update (crossing 2047->pool 511 and 2051->pool 512!), score, top_pools
    pl_h = [_f16(rng.uniform(-0.3, 0.3)) for _ in range(max_pools * 128)]
    acc0 = [rng.uniform(-0.5, 0.5) for _ in range(128)]
    ikr = [rng.uniform(-0.5, 0.5) for _ in range(8 * 128)]
    iqr = [rng.uniform(-0.5, 0.5) for _ in range(8 * 512)]
    ikn = [rng.uniform(0.7, 1.3) for _ in range(128)]
    iqn = [rng.uniform(0.7, 1.3) for _ in range(128)]
    dpl, dacc, dikr, diqr, dikn, diqn = alloc(len(pl_h)*2), alloc(128*4), alloc(len(ikr)*4), alloc(len(iqr)*4), alloc(128*4), alloc(128*4)
    dsc, dsel = alloc(8 * max_pools * 4), alloc(8 * sstr * 4)
    h2d(dpl, struct.pack(f"<{len(pl_h)}H", *pl_h)); h2d(dacc, struct.pack("<128f", *acc0))
    h2d(dikr, struct.pack(f"<{len(ikr)}f", *ikr)); h2d(diqr, struct.pack(f"<{len(iqr)}f", *iqr))
    h2d(dikn, struct.pack("<128f", *ikn)); h2d(diqn, struct.pack("<128f", *iqn))
    # Read-only commit=0
    launch(fn("q4_idx_pool_update_b"), 1, 128, dikr, dacc, dpl, dikn, dcos, dsin,
           ctypes.c_uint32(pos0_q), ctypes.c_uint32(8), ctypes.c_uint32(0), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "idx_upd_ro")
    assert d2h(dacc, 128*4) == struct.pack("<128f", *acc0), "idx_acc mutated on commit=0"
    np_max = (pos0_q + 8) // 4
    launch(fn("q4_idx_score_pools_b"), 8 * ((np_max + 3) // 4), 128, diqr, diqn, dpl, dcos, dsin, dsc,
           ctypes.c_uint32(max_pools), ctypes.c_uint32(pos0_q), ctypes.c_uint32(np_max), ctypes.c_uint32(8), ctypes.c_float(eps))
    launch(fn("q4_idx_top_pools_b"), 8, 256, dsc, ctypes.c_uint32(max_pools), dsel, ctypes.c_uint32(sstr),
           ctypes.c_uint32(pos0_q), ctypes.c_uint32(512), ctypes.c_uint32(4), ctypes.c_uint32(8))
    dao_qs, dao_ds, dao_dsum = alloc(8 * 4096), alloc(8 * 128 * 4), alloc(8 * 128 * 4)
    launch(fn("q4_qsa_attn_f16_hd256_b"), 8 * 16, 256, dqo, dqf, dkc, dvc, dao,
           ctypes.c_uint64(0), ctypes.c_uint64(0), dsel,
           ctypes.c_uint32(sstr), ctypes.c_uint32(pos0_q), ctypes.c_uint32(512), ctypes.c_uint32(4), ctypes.c_uint32(8))
    launch(fn("q4_qsa_attn_f16_hd256_b"), 8 * 16, 256, dqo, dqf, dkc, dvc, dao_qs,
           dao_ds, dao_dsum, dsel,
           ctypes.c_uint32(sstr), ctypes.c_uint32(pos0_q), ctypes.c_uint32(512), ctypes.c_uint32(4), ctypes.c_uint32(8))
    chk(cu.cuCtxSynchronize(), "qsa_all")
    # Spot check commit=5 on idx_pool_update_b
    launch(fn("q4_idx_pool_update_b"), 1, 128, dikr, dacc, dpl, dikn, dcos, dsin,
           ctypes.c_uint32(pos0_q), ctypes.c_uint32(5), ctypes.c_uint32(5), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "idx_upd_c5")
    gacc5 = struct.unpack("<128f", d2h(dacc, 128*4))
    acc_ref = list(acc0)
    for t in range(5):
        p_ = pos0_q + t
        acc_ref = [ikr[t*128+i] if (p_ % 4 == 0) else acc_ref[i] + ikr[t*128+i] for i in range(128)]
    assert max(abs(a - b) for a, b in zip(gacc5, acc_ref)) < 1e-5
    # Verify t=0 (dense 2047) and t=7 (sparse 512*4 + 2 = 2050) attention output!
    gqo = struct.unpack(f"<{8*4096}f", d2h(dqo, 8*4096*4))
    gao = struct.unpack(f"<{8*4096}f", d2h(dao, 8*4096*4))
    g_qs = struct.unpack(f"<{8*4096}b", d2h(dao_qs, 8*4096))
    g_ds = struct.unpack(f"<{8*128}f", d2h(dao_ds, 8*128*4))
    g_dsum = struct.unpack(f"<{8*128}f", d2h(dao_dsum, 8*128*4))
    for blk in range(8 * 128):
        seg = gao[blk*32:(blk+1)*32]
        am = max(abs(v) for v in seg)
        d_ref = am / 127.0
        inv = (127.0 / am) if am > 0.0 else 0.0
        assert abs(g_ds[blk] - d_ref) <= 1e-7 + 1e-6 * abs(d_ref), (blk, g_ds[blk], d_ref)
        qs_ref = [max(-127, min(127, int(round(v * inv)))) for v in seg]
        assert max(abs(a - b) for a, b in zip(g_qs[blk*32:(blk+1)*32], qs_ref)) <= 1, blk
        dsum_ref = sum(g_qs[blk*32:(blk+1)*32]) * g_ds[blk]
        assert abs(g_dsum[blk] - dsum_ref) <= 1e-6 + 1e-6 * abs(dsum_ref), (blk, g_dsum[blk], dsum_ref)
    gkc = struct.unpack(f"<{max_seq*512}H", d2h(dkc, max_seq*512*2))
    gvc = struct.unpack(f"<{max_seq*512}H", d2h(dvc, max_seq*512*2))
    gsc = struct.unpack(f"<{8*max_pools}f", d2h(dsc, 8*max_pools*4))
    gsel = struct.unpack(f"<{8*sstr}I", d2h(dsel, 8*sstr*4))
    for t in (0, 7):
        sl_ = pos0_q + t + 1
        np_ = sl_ // 4
        if np_ > 512:
            sc_row = gsc[t*max_pools:t*max_pools+np_]
            top_p = sorted(sorted(range(np_), key=lambda i: (-sc_row[i], i))[:512])
            idxs = [p*4+k for p in top_p for k in range(4)] + list(range(np_*4, sl_))
            assert list(gsel[t*sstr:t*sstr+len(idxs)]) == idxs
        else:
            idxs = list(range(sl_))
        h = 9; hk = h // 8
        qv = gqo[(t*16+h)*256:(t*16+h+1)*256]
        scs = [sum(qv[d]*_f16_to_f32(gkc[ti*512+hk*256+d]) for d in range(256))*0.0625 for ti in idxs]
        mx = max(scs); ex = [math.exp(s-mx) for s in scs]; sm = sum(ex)
        for d in (0, 63, 128, 255):
            av = sum(ex[i]*_f16_to_f32(gvc[idxs[i]*512+hk*256+d]) for i in range(len(idxs))) / sm
            av *= _sig(qkv_f[t*9216 + h*512 + 256 + d])
            assert abs(gao[(t*16+h)*256+d] - av) < 1e-4, (t, d, gao[(t*16+h)*256+d], av)
    print("[OK] QSA batched stack (fused QKV 9216 stride + dense->sparse + idx rollback)")

    # 9. q4_router_top8_softmax_b + q4_argmax_f32_b
    rl = [rng.uniform(-4, 4) for _ in range(bt * 256)]
    drl, dri, drw = alloc(len(rl)*4), alloc(bt*8*4), alloc(bt*8*4)
    h2d(drl, struct.pack(f"<{len(rl)}f", *rl))
    launch(fn("q4_router_top8_softmax_b"), bt, 256, drl, dri, drw, ctypes.c_uint32(bt))
    chk(cu.cuCtxSynchronize(), "router_b")
    gi = struct.unpack(f"<{bt*8}I", d2h(dri, bt*8*4))
    gw = struct.unpack(f"<{bt*8}f", d2h(drw, bt*8*4))
    for t in range(bt):
        row = rl[t*256:(t+1)*256]
        mx = max(row); ex = [math.exp(v-mx) for v in row]; sm = sum(ex); pr = [v/sm for v in ex]
        top = sorted(range(256), key=lambda i: (-pr[i], i))[:8]
        assert list(gi[t*8:(t+1)*8]) == top
        ws = max(sum(pr[i] for i in top), 2**-14)
        assert max(abs(gw[t*8+k] - pr[top[k]]/ws) for k in range(8)) < 1e-5
    voc = 5000
    lg = [rng.uniform(-5, 5) for _ in range(bt * voc)]
    for t in range(bt):
        lg[t*voc + t*777 + 13] = 12.5
    dlg, dam = alloc(len(lg)*4), alloc(bt*4)
    h2d(dlg, struct.pack(f"<{len(lg)}f", *lg))
    launch(fn("q4_argmax_f32_b"), bt, 256, dlg, dam, ctypes.c_uint32(voc), ctypes.c_uint32(bt))
    chk(cu.cuCtxSynchronize(), "argmax_b")
    assert list(struct.unpack(f"<{bt}I", d2h(dam, bt*4))) == [t*777+13 for t in range(bt)]
    print("[OK] q4_router_top8_softmax_b + q4_argmax_f32_b")

    # 10. q4_rmsnorm_quant_b + q4_dflash2_qk_norm_rope_kv (draft + ring inject!)
    rn_x = [rng.uniform(-2, 2) for _ in range(bt * dim)]
    rn_w = [rng.uniform(0.5, 1.5) for _ in range(dim)]
    drx, drw_, dro = alloc(len(rn_x)*4), alloc(dim*4), alloc(len(rn_x)*4)
    h2d(drx, struct.pack(f"<{len(rn_x)}f", *rn_x)); h2d(drw_, struct.pack(f"<{dim}f", *rn_w))
    launch(fn("q4_rmsnorm_quant_b"), bt, 256, drx, drw_, dro, dqs, dds, ddsum,
           ctypes.c_uint32(dim), ctypes.c_uint32(bt), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "rms_q_b")
    ref_rn = [v for t in range(bt) for v in _rmsnorm(rn_x[t*dim:(t+1)*dim], rn_w, eps)]
    assert max(abs(a - b) for a, b in zip(struct.unpack(f"<{bt*dim}f", d2h(dro, bt*dim*4)), ref_rn)) < 1e-5
    _q8_check(ref_rn, d2h(dqs, bt*dim), struct.unpack(f"<{bt*(dim//32)}f", d2h(dds, bt*(dim//32)*4)),
              struct.unpack(f"<{bt*(dim//32)}f", d2h(ddsum, bt*(dim//32)*4)))

    wcap, pos0_d = 16, 14
    cos128 = [math.cos(p / (1e7 ** (2*i / 128.0))) for p in range(32) for i in range(64)]
    sin128 = [math.sin(p / (1e7 ** (2*i / 128.0))) for p in range(32) for i in range(64)]
    dc128, ds128 = alloc(len(cos128)*4), alloc(len(sin128)*4)
    h2d(dc128, struct.pack(f"<{len(cos128)}f", *cos128)); h2d(ds128, struct.pack(f"<{len(sin128)}f", *sin128))
    dqd = [rng.uniform(-1, 1) for _ in range(bt * 16 * 128)]
    dkd = [rng.uniform(-1, 1) for _ in range(bt * 2 * 128)]
    dvd = [rng.uniform(-1, 1) for _ in range(bt * 2 * 128)]
    qnd = [rng.uniform(0.7, 1.3) for _ in range(128)]
    knd = [rng.uniform(0.7, 1.3) for _ in range(128)]
    # Fused [k(256); v(256)] stride 512 for inject, [k(256); v(256); q(2048)] stride 2560 for draft
    inj_kv = [v for t in range(bt) for v in (dkd[t*256:(t+1)*256] + dvd[t*256:(t+1)*256])]
    dft_qkv = [v for t in range(bt) for v in (dkd[t*256:(t+1)*256] + dvd[t*256:(t+1)*256] + dqd[t*2048:(t+1)*2048])]
    p_inj, p_dft = alloc(len(inj_kv)*4), alloc(len(dft_qkv)*4)
    p_qnd, p_knd = alloc(128*4), alloc(128*4)
    p_kcr, p_vcr = alloc(wcap * 256 * 2), alloc(wcap * 256 * 2)
    h2d(p_inj, struct.pack(f"<{len(inj_kv)}f", *inj_kv))
    h2d(p_dft, struct.pack(f"<{len(dft_qkv)}f", *dft_qkv))
    h2d(p_qnd, struct.pack("<128f", *qnd)); h2d(p_knd, struct.pack("<128f", *knd))
    # Inject mode (write_kv = 1, stride 512, wraps around wcap=16!)
    launch(fn("q4_dflash2_qk_norm_rope_kv"), bt * 2, 128, ctypes.c_uint64(0),
           p_inj, ctypes.c_uint64(p_inj.value + 256*4), p_qnd, p_knd,
           p_kcr, p_vcr, dc128, ds128, ctypes.c_uint32(pos0_d), ctypes.c_uint32(wcap),
           ctypes.c_uint32(bt), ctypes.c_uint32(1), ctypes.c_float(eps))
    # Draft mode (write_kv = 0, stride 2560, in-place Q and K!)
    launch(fn("q4_dflash2_qk_norm_rope_kv"), bt * 18, 128,
           ctypes.c_uint64(p_dft.value + 512*4), p_dft, ctypes.c_uint64(p_dft.value + 256*4), p_qnd, p_knd,
           ctypes.c_uint64(0), ctypes.c_uint64(0), dc128, ds128, ctypes.c_uint32(pos0_d), ctypes.c_uint32(wcap),
           ctypes.c_uint32(bt), ctypes.c_uint32(0), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "df2_rope")
    gdft = struct.unpack(f"<{len(dft_qkv)}f", d2h(p_dft, len(dft_qkv)*4))
    gkcr = struct.unpack(f"<{wcap*256}H", d2h(p_kcr, wcap*256*2))
    gvcr = struct.unpack(f"<{wcap*256}H", d2h(p_vcr, wcap*256*2))
    for t in range(bt):
        pos = pos0_d + t; sl = pos % wcap
        for kh in range(2):
            nk = _rmsnorm(dkd[(t*2+kh)*128:(t*2+kh+1)*128], knd, eps)
            rot = list(nk)
            for i in range(64):
                c_, s_ = cos128[pos*64+i], sin128[pos*64+i]
                rot[i] = nk[i]*c_ - nk[i+64]*s_
                rot[i+64] = nk[i]*s_ + nk[i+64]*c_
            assert max(abs(gdft[t*2560+kh*128+i] - rot[i]) for i in range(128)) < 1e-5
            assert max(abs(_f16_to_f32(gkcr[sl*256+kh*128+i]) - _f16_to_f32(_f16(rot[i]))) for i in range(128)) <= 2e-3
            assert max(abs(_f16_to_f32(gvcr[sl*256+kh*128+i]) - _f16_to_f32(_f16(dvd[(t*2+kh)*128+i]))) for i in range(128)) == 0.0
        nq = _rmsnorm(dqd[(t*16+5)*128:(t*16+6)*128], qnd, eps)
        rq = list(nq)
        for i in range(64):
            c_, s_ = cos128[pos*64+i], sin128[pos*64+i]
            rq[i] = nq[i]*c_ - nq[i+64]*s_
            rq[i+64] = nq[i]*s_ + nq[i+64]*c_
        assert max(abs(gdft[t*2560+512+5*128+i] - rq[i]) for i in range(128)) < 1e-5
    print("[OK] q4_rmsnorm_quant_b + q4_dflash2_qk_norm_rope_kv (fused 512/2560 stride draft + inject)")

    # Quick benchmark of 8-warp q4_qsa_attn_f16_hd256_b @ n_att=2048 (B=1 vs B=8)
    fa = fn("q4_qsa_attn_f16_hd256_b")
    for b_ in (1, 8):
        for _ in range(3):
            launch(fa, b_ * 16, 256, dqo, dqf, dkc, dvc, dao, ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
                   ctypes.c_uint32(sstr), ctypes.c_uint32(2040), ctypes.c_uint32(512), ctypes.c_uint32(4), ctypes.c_uint32(b_))
        chk(cu.cuCtxSynchronize(), "wq")
        t0 = time.perf_counter()
        for _ in range(40):
            launch(fa, b_ * 16, 256, dqo, dqf, dkc, dvc, dao, ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
                   ctypes.c_uint32(sstr), ctypes.c_uint32(2040), ctypes.c_uint32(512), ctypes.c_uint32(4), ctypes.c_uint32(b_))
        chk(cu.cuCtxSynchronize(), "bq")
        dt = (time.perf_counter() - t0) / 40
        print(f"[BENCH] q4_qsa_attn_f16_hd256_b (8-warp, ctx=2048) B={b_}: {dt*1e6:5.1f}us | 10L={dt*10*1e3:4.2f}ms")

    # 10b/10c. Verify and benchmark cross-CTA split-K QSA attention (sk=4, sk=8) vs 1-CTA/head at B=1.
    fsp, fsr = fn("q4_qsa_attn_f16_hd256_sk_part"), fn("q4_qsa_attn_f16_hd256_sk_reduce")
    dscr = alloc(16 * 8 * 1032)
    dao_sk = alloc(16 * 256 * 4)
    launch(fa, 16, 256, dqo, dqf, dkc, dvc, dao, ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
           ctypes.c_uint32(sstr), ctypes.c_uint32(2040), ctypes.c_uint32(512), ctypes.c_uint32(4), ctypes.c_uint32(1))
    chk(cu.cuCtxSynchronize(), "ref_sk")
    ref_sk = struct.unpack("<4096f", d2h(dao, 4096 * 4))
    for sk_sh in (2, 3):
        sk = 1 << sk_sh
        launch(fsp, 16 * sk, 256, dqo, dkc, dvc, dscr, ctypes.c_uint64(0),
               ctypes.c_uint32(2040), ctypes.c_uint32(512), ctypes.c_uint32(4), ctypes.c_uint32(sk_sh))
        launch(fsr, 16, 32, dscr, dqf, dao_sk, ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint32(sk_sh))
        chk(cu.cuCtxSynchronize(), f"sk{sk}")
        got_sk = struct.unpack("<4096f", d2h(dao_sk, 4096 * 4))
        err_sk = max(abs(a - b) for a, b in zip(ref_sk, got_sk))
        assert err_sk < 1e-4, f"sk={sk} err={err_sk}"
        for _ in range(3):
            launch(fsp, 16 * sk, 256, dqo, dkc, dvc, dscr, ctypes.c_uint64(0),
                   ctypes.c_uint32(2040), ctypes.c_uint32(512), ctypes.c_uint32(4), ctypes.c_uint32(sk_sh))
            launch(fsr, 16, 32, dscr, dqf, dao_sk, ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint32(sk_sh))
        chk(cu.cuCtxSynchronize(), f"wsk{sk}")
        t0 = time.perf_counter()
        for _ in range(40):
            launch(fsp, 16 * sk, 256, dqo, dkc, dvc, dscr, ctypes.c_uint64(0),
                   ctypes.c_uint32(2040), ctypes.c_uint32(512), ctypes.c_uint32(4), ctypes.c_uint32(sk_sh))
            launch(fsr, 16, 32, dscr, dqf, dao_sk, ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint32(sk_sh))
        chk(cu.cuCtxSynchronize(), f"bsk{sk}")
        dt = (time.perf_counter() - t0) / 40
        print(f"[BENCH] q4_qsa_attn_f16_hd256_sk{sk} (ctx=2048) B=1: {dt*1e6:5.1f}us | 10L={dt*10*1e3:4.2f}ms | err={err_sk:.2e}")
    # Also verify Q8_0 + dsum output matches ref for sk=4.
    dqs1, dds1, dsm1 = alloc(4096), alloc(128 * 4), alloc(128 * 4)
    dqs2, dds2, dsm2 = alloc(4096), alloc(128 * 4), alloc(128 * 4)
    launch(fa, 16, 256, dqo, dqf, dkc, dvc, dqs1, dds1, dsm1, ctypes.c_uint64(0),
           ctypes.c_uint32(sstr), ctypes.c_uint32(2040), ctypes.c_uint32(512), ctypes.c_uint32(4), ctypes.c_uint32(1))
    launch(fsp, 64, 256, dqo, dkc, dvc, dscr, ctypes.c_uint64(0),
           ctypes.c_uint32(2040), ctypes.c_uint32(512), ctypes.c_uint32(4), ctypes.c_uint32(2))
    launch(fsr, 16, 32, dscr, dqf, dqs2, dds2, dsm2, ctypes.c_uint32(2))
    chk(cu.cuCtxSynchronize(), "sk_q8")
    q1 = struct.unpack("<4096b", d2h(dqs1, 4096))
    q2 = struct.unpack("<4096b", d2h(dqs2, 4096))
    assert max(abs(a - b) for a, b in zip(q1, q2)) <= 1
    print("[OK] q4_qsa_attn_f16_hd256_sk_part + sk_reduce (f32 + Q8_0 + dsum)")
    # Benchmark fused q4_hc_combine_norm_quant_b vs separate combine + norm_quant at B=1 dim=2048.
    bdim = 2048
    bx = alloc(4 * bdim * 4); bb = alloc(bdim * 4); be = alloc(bdim * 4); bxn = alloc(4 * bdim * 4)
    bqs = alloc(4 * bdim); bds = alloc(256 * 4); bsm = alloc(256 * 4); bw = alloc(4 * bdim * 4)
    fc, fnq, fcnq = fn("q4_hc_combine_b"), fn("q4_hc_norm_quant_b"), fn("q4_hc_combine_norm_quant_b")
    for label, step in (
        ("sep combine+norm_q", lambda: (
            launch(fc, bdim // 128, 128, bx, bb, dhlo, ctypes.c_uint32(st_lo), ctypes.c_uint32(256), ctypes.c_float(0.25), be, deg, ctypes.c_uint32(bdim), ctypes.c_uint32(1)),
            launch(fnq, 4, 256, bx, bw, bxn, bqs, bds, bsm, ctypes.c_uint32(bdim), ctypes.c_uint32(1), ctypes.c_float(eps)),
        )),
        ("fused combine_norm_q", lambda: launch(
            fcnq, 4, 256, bx, bb, ctypes.c_uint64(0), dhlo, ctypes.c_uint32(st_lo), ctypes.c_uint32(256), ctypes.c_float(0.25),
            be, deg, bw, bxn, bqs, bds, bsm, ctypes.c_uint32(bdim), ctypes.c_uint32(1), ctypes.c_uint32(0), ctypes.c_float(eps),
        )),
    ):
        for _ in range(10):
            step()
        chk(cu.cuCtxSynchronize(), "whc")
        t0 = time.perf_counter()
        for _ in range(200):
            step()
        chk(cu.cuCtxSynchronize(), "bhc")
        dt = (time.perf_counter() - t0) / 200
        print(f"[BENCH] {label:22s} B=1 dim=2048: {dt*1e6:5.1f}us | 80x={dt*80*1e3:4.2f}ms")


def emit_rust(kernels: dict[str, dict], out_path: Path) -> None:
    lines = [
        "//! Precompiled native NVIDIA Turing (`sm_75`) SASS batched v0.14 kernels for Qwen4-35B-A3B + DFlash2.",
        "//! Generated by `scripts/compile_nv_qwen4_b_kernels.py` via `libnvidia-ptxjitcompiler.so`",
        "//! and verified numerically on RTX 2070 (`TU106M`).",
        "",
        "use crate::nvgpu_kernels::NvKernelBlob;",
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
    ap.add_argument("--out", type=Path, default=Path("crates/cranos-kernel/src/nvgpu_qwen4_b_kernels.rs"))
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    elf = compile_ptx_to_cubin(PTX_SOURCE.encode(), "sm_75")
    kernels = parse_cubin(elf)
    for name in sorted(kernels):
        k = kernels[name]
        print(
            f"  {name:28s} code={len(k['code']):5d}B nregs={k['nregs']:2d} nbar={k['nbar']} "
            f"shmem={k['shmem']:4d}B cbuf0={k['cbuf0_size']:3d}B params={k['param_off']:#x}+{k['param_sz']}"
        )
    if not args.no_verify:
        verify_and_bench_cuda(elf, sorted(kernels))
    emit_rust(kernels, args.out)


if __name__ == "__main__":
    main()
