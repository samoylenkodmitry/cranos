#!/usr/bin/env python3
"""Offline PTX -> NVIDIA Turing (sm_75) SASS compiler & CUDA verifier for Qwen4-35B-A3B (`qwen4exp`).

Run on `samarch` with `/usr/lib/libnvidia-ptxjitcompiler.so` and `/usr/lib/libcuda.so`.
Emits `crates/cranos-kernel/src/nvgpu_qwen4_kernels.rs` keeping `nvgpu_kernels.rs` untouched.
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

// 1. q4_init_hc(emb: *f32, res_hc: *f32, dim: u32)
// Broadcasts emb[0..dim] into 4 identical HC streams res_hc[0..4*dim].
// Launch: grid=(dim/128), block=128.
.visible .entry q4_init_hc(
    .param .u64 p_emb,
    .param .u64 p_res,
    .param .u32 p_dim
) {
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .f32 %f<2>;
    .reg .b64 %rd<8>;

    ld.param.u32 %r1, [p_dim];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_emb];
    ld.param.u64 %rd2, [p_res];
    mul.wide.u32 %rd3, %r5, 4;
    mul.wide.u32 %rd4, %r1, 4;
    add.u64 %rd5, %rd1, %rd3;
    ld.global.nc.f32 %f1, [%rd5];
    add.u64 %rd6, %rd2, %rd3;
    st.global.f32 [%rd6], %f1;
    add.u64 %rd6, %rd6, %rd4;
    st.global.f32 [%rd6], %f1;
    add.u64 %rd6, %rd6, %rd4;
    st.global.f32 [%rd6], %f1;
    add.u64 %rd6, %rd6, %rd4;
    st.global.f32 [%rd6], %f1;
DONE:
    ret;
}

// 2. matvec_q8_0_dp4a_k8(w_qs, w_ds, x_qs, x_ds, out, n_rows)
// Fast zero-loop dp4a matvec specialized for n_blocks == 8 (dim == 256: hc_*_up).
// 16 threads (half-warp) per output row -> 8 rows per 128-thread CTA.
// Launch: grid=((n_rows + 7) / 8), block=128.
.visible .entry matvec_q8_0_dp4a_k8(
    .param .u64 p_wqs,
    .param .u64 p_wds,
    .param .u64 p_xqs,
    .param .u64 p_xds,
    .param .u64 p_out,
    .param .u32 p_nrows
) {
    .reg .pred %p<3>;
    .reg .b16 %h0;
    .reg .b32 %r<20>;
    .reg .s32 %acc;
    .reg .f32 %f<7>;
    .reg .b64 %rd<12>;

    ld.param.u32 %r1, [p_nrows];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 15;          // hl 0..15
    shr.u32 %r5, %r3, 4;           // hw 0..7
    shl.b32 %r6, %r2, 3;
    add.u32 %r6, %r6, %r5;         // row
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_wqs];
    ld.param.u64 %rd2, [p_wds];
    ld.param.u64 %rd3, [p_xqs];
    ld.param.u64 %rd4, [p_xds];
    ld.param.u64 %rd5, [p_out];

    // w_qs ptr = p_wqs + row * 256 + hl * 16
    shl.b32 %r7, %r4, 4;
    mul.wide.u32 %rd6, %r6, 256;
    cvt.u64.u32 %rd7, %r7;
    add.u64 %rd1, %rd1, %rd6;
    add.u64 %rd1, %rd1, %rd7;
    add.u64 %rd3, %rd3, %rd7;

    // blk = hl >> 1 (0..7)
    shr.u32 %r8, %r4, 1;
    mul.wide.u32 %rd8, %r6, 16;
    mul.wide.u32 %rd9, %r8, 2;
    add.u64 %rd2, %rd2, %rd8;
    add.u64 %rd2, %rd2, %rd9;
    mul.wide.u32 %rd10, %r8, 4;
    add.u64 %rd4, %rd4, %rd10;

    ld.global.cs.v4.u32 {%r10, %r11, %r12, %r13}, [%rd1];
    ld.global.nc.v4.u32 {%r14, %r15, %r16, %r17}, [%rd3];
    ld.global.cs.u16 %h0, [%rd2];
    ld.global.nc.f32 %f2, [%rd4];

    mov.s32 %acc, 0;
    dp4a.s32.s32 %acc, %r10, %r14, %acc;
    dp4a.s32.s32 %acc, %r11, %r15, %acc;
    dp4a.s32.s32 %acc, %r12, %r16, %acc;
    dp4a.s32.s32 %acc, %r13, %r17, %acc;

    cvt.f32.f16 %f1, %h0;
    cvt.rn.f32.s32 %f3, %acc;
    mul.f32 %f4, %f1, %f2;
    mul.f32 %f0, %f3, %f4;

    shfl.sync.bfly.b32 %f5, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f5;

    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra DONE;
    mul.wide.u32 %rd11, %r6, 4;
    add.u64 %rd11, %rd5, %rd11;
    st.global.f32 [%rd11], %f0;
DONE:
    ret;
}

// 3. matvec_f32(w: *f32, x: *f32, out: *f32, n_rows: u32, cols: u32)
// 1 warp per output row, 4 rows per 128-thread CTA. cols must be multiple of 128.
// Launch: grid=((n_rows + 3) / 4), block=128.
.visible .entry matvec_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .f32 %f<12>;
    .reg .b64 %rd<10>;

    ld.param.u32 %r1, [p_nrows];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    shl.b32 %r6, %r2, 2;
    add.u32 %r6, %r6, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r7, [p_cols];

    mul.wide.u32 %rd4, %r6, %r7;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd1, %rd1, %rd4;
    shl.b32 %r8, %r4, 2;           // lane * 4 floats
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd1, %rd1, %rd5;
    add.u64 %rd2, %rd2, %rd5;

    mov.f32 %f0, 0.0;
    mov.u32 %r9, %r8;
LOOP:
    setp.ge.u32 %p2, %r9, %r7;
    @%p2 bra RED;
    ld.global.cs.v4.f32 {%f1, %f2, %f3, %f4}, [%rd1];
    ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd2];
    fma.rn.f32 %f0, %f1, %f5, %f0;
    fma.rn.f32 %f0, %f2, %f6, %f0;
    fma.rn.f32 %f0, %f3, %f7, %f0;
    fma.rn.f32 %f0, %f4, %f8, %f0;
    add.u64 %rd1, %rd1, 512;
    add.u64 %rd2, %rd2, 512;
    add.u32 %r9, %r9, 128;
    bra LOOP;
RED:
    shfl.sync.bfly.b32 %f9, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd6, %rd3, %rd6;
    st.global.f32 [%rd6], %f0;
DONE:
    ret;
}

// 4. matvec_bf16(w: *u16, x: *f32, out: *f32, n_rows: u32, cols: u32)
// 1 warp per output row, 4 rows per 128-thread CTA. cols must be multiple of 128.
// Launch: grid=((n_rows + 3) / 4), block=128.
.visible .entry matvec_bf16(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .f32 %f<12>;
    .reg .b64 %rd<10>;

    ld.param.u32 %r1, [p_nrows];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    shl.b32 %r6, %r2, 2;
    add.u32 %r6, %r6, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r7, [p_cols];

    mul.wide.u32 %rd4, %r6, %r7;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd1, %rd1, %rd4;
    shl.b32 %r8, %r4, 2;           // lane * 4 elems
    mul.wide.u32 %rd5, %r8, 2;
    add.u64 %rd1, %rd1, %rd5;
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd2, %rd2, %rd6;

    mov.f32 %f0, 0.0;
    mov.u32 %r9, %r8;
LOOP:
    setp.ge.u32 %p2, %r9, %r7;
    @%p2 bra RED;
    ld.global.cs.v2.u32 {%r10, %r11}, [%rd1];
    ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd2];
    shl.b32 %r12, %r10, 16; mov.b32 %f1, %r12;
    and.b32 %r13, %r10, 0xffff0000; mov.b32 %f2, %r13;
    shl.b32 %r14, %r11, 16; mov.b32 %f3, %r14;
    and.b32 %r15, %r11, 0xffff0000; mov.b32 %f4, %r15;
    fma.rn.f32 %f0, %f1, %f5, %f0;
    fma.rn.f32 %f0, %f2, %f6, %f0;
    fma.rn.f32 %f0, %f3, %f7, %f0;
    fma.rn.f32 %f0, %f4, %f8, %f0;
    add.u64 %rd1, %rd1, 256;
    add.u64 %rd2, %rd2, 512;
    add.u32 %r9, %r9, 128;
    bra LOOP;
RED:
    shfl.sync.bfly.b32 %f9, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd7, %rd3, %rd7;
    st.global.f32 [%rd7], %f0;
DONE:
    ret;
}

// 5. matvec_q4_k_moe_gu(exps_base, exp_stride, top_idx, x_qs, x_ds, out, n_rows, n_sb)
// Native zero-repack GGML Q4_K (144B/256-elem superblock) x Q8_0 input via Turing dp4a.u32.s32!
// Evaluates ALL 8 top-k experts in one launch: out[slot * n_rows + row].
// 1 warp (32 lanes) per row; 4 rows per 128-thread CTA. Each CTA belongs to one expert slot.
// Launch: grid=((n_rows / 4) * 8), block=128. (n_rows must be multiple of 4.)
.visible .entry matvec_q4_k_moe_gu(
    .param .u64 p_exps,
    .param .u64 p_estride,
    .param .u64 p_topidx,
    .param .u64 p_xqs,
    .param .u64 p_xds,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_nsb
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .s32 %s<6>;
    .reg .u32 %c_one;
    .reg .f32 %f<16>;
    .reg .b64 %rd<14>;

    ld.param.u32 %r1, [p_nrows];
    shr.u32 %r2, %r1, 2;           // ctas_per_exp = n_rows / 4
    mov.u32 %r3, %ctaid.x;
    div.u32 %r4, %r3, %r2;         // slot 0..7
    rem.u32 %r5, %r3, %r2;         // cta_in_exp
    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;          // lane 0..31
    shr.u32 %r8, %r6, 5;           // warp 0..3
    shl.b32 %r9, %r5, 2;
    add.u32 %r9, %r9, %r8;         // row 0..n_rows-1

    ld.param.u64 %rd1, [p_topidx];
    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd2, %rd1, %rd2;
    ld.global.nc.u32 %r10, [%rd2]; // expert id

    ld.param.u64 %rd3, [p_exps];
    ld.param.u64 %rd4, [p_estride];
    cvt.u64.u32 %rd5, %r10;
    mul.lo.u64 %rd5, %rd5, %rd4;
    add.u64 %rd3, %rd3, %rd5;      // exp_base

    ld.param.u32 %r11, [p_nsb];
    mul.lo.u32 %r12, %r11, 144;    // row_bytes
    mul.wide.u32 %rd6, %r9, %r12;
    add.u64 %rd3, %rd3, %rd6;      // row_ptr (superblock 0)

    ld.param.u64 %rd7, [p_xqs];
    ld.param.u64 %rd8, [p_xds];

    // Lane geometry inside a 256-elem Q4_K superblock:
    // j = lane >> 3 (0..3), off = (lane & 7) * 4 (0..28)
    shr.u32 %r13, %r7, 3;          // j
    and.b32 %r14, %r7, 7;
    shl.b32 %r14, %r14, 2;         // off in 0..28
    shl.b32 %r15, %r7, 2;          // qs byte offset = j*32 + off = lane * 4
    add.u32 %r15, %r15, 16;        // +16 header
    cvt.u64.u32 %rd9, %r15;

    // x_qs base offset for this lane: j*64 + off
    shl.b32 %r16, %r13, 6;
    add.u32 %r16, %r16, %r14;
    cvt.u64.u32 %rd10, %r16;
    add.u64 %rd7, %rd7, %rd10;

    // x_ds base offset for this lane: (2*j) * 4 bytes
    shl.b32 %r17, %r13, 3;
    cvt.u64.u32 %rd11, %r17;
    add.u64 %rd8, %rd8, %rd11;

    // Precompute scale-byte relative offsets inside header[4..16]
    setp.lt.u32 %p1, %r13, 2;      // j < 2
    shl.b32 %r18, %r13, 1;         // 2*j (0,2,4,6)
    @!%p1 sub.u32 %r18, %r18, 4;   // idx in {0, 2}

    min.u32 %c_one, %r1, 1;
    mul.lo.u32 %c_one, %c_one, 16843009;
    mov.f32 %f0, 0.0;
    mov.u32 %r19, 0;               // sb = 0
SB_LOOP:
    setp.ge.u32 %p2, %r19, %r11;
    @%p2 bra REDUCE;

    ld.global.nc.u16 %h0, [%rd3];
    ld.global.nc.u16 %h1, [%rd3+2];
    cvt.f32.f16 %f1, %h0;          // d
    cvt.f32.f16 %f2, %h1;          // dmin

    // Unpack (sc1, m1, sc2, m2) for sub-blocks (2*j, 2*j+1)
    cvt.u64.u32 %rd12, %r18;
    add.u64 %rd12, %rd3, %rd12;
    ld.global.nc.u8 %r20, [%rd12+4];  // s[idx]
    ld.global.nc.u8 %r21, [%rd12+5];  // s[idx+1]
    ld.global.nc.u8 %r22, [%rd12+8];  // s[idx+4]
    ld.global.nc.u8 %r23, [%rd12+9];  // s[idx+5]
    @%p1 bra SC_LOW;
    ld.global.nc.u8 %r24, [%rd12+12]; // s[idx+8]
    ld.global.nc.u8 %r25, [%rd12+13]; // s[idx+9]
    and.b32 %r26, %r24, 15; shr.u32 %r20, %r20, 6; shl.b32 %r20, %r20, 4; or.b32 %r20, %r26, %r20; // sc1
    shr.u32 %r26, %r24, 4;  shr.u32 %r22, %r22, 6; shl.b32 %r22, %r22, 4; or.b32 %r22, %r26, %r22; // m1
    and.b32 %r26, %r25, 15; shr.u32 %r21, %r21, 6; shl.b32 %r21, %r21, 4; or.b32 %r21, %r26, %r21; // sc2
    shr.u32 %r26, %r25, 4;  shr.u32 %r23, %r23, 6; shl.b32 %r23, %r23, 4; or.b32 %r23, %r26, %r23; // m2
    bra SC_DONE;
SC_LOW:
    and.b32 %r20, %r20, 63;
    and.b32 %r21, %r21, 63;
    and.b32 %r22, %r22, 63;
    and.b32 %r23, %r23, 63;
SC_DONE:
    // Load 4 packed Q4 bytes (coalesced 128B across warp!)
    add.u64 %rd13, %rd3, %rd9;
    ld.global.cs.u32 %r27, [%rd13];
    and.b32 %r28, %r27, 0x0f0f0f0f; // q_lo
    shr.u32 %r29, %r27, 4;
    and.b32 %r29, %r29, 0x0f0f0f0f; // q_hi

    ld.global.nc.u32 %r30, [%rd7];     // x_lo
    ld.global.nc.u32 %r31, [%rd7+32];  // x_hi
    ld.global.nc.f32 %f3, [%rd8];      // xd_lo
    ld.global.nc.f32 %f4, [%rd8+4];    // xd_hi

    mov.s32 %s0, 0;
    mov.s32 %s1, 0;
    mov.s32 %s2, 0;
    mov.s32 %s3, 0;
    dp4a.u32.s32 %s0, %r28, %r30, %s0;         // q_lo . x_lo
    dp4a.u32.s32 %s1, %c_one, %r30, %s1;       // sum(x_lo)
    dp4a.u32.s32 %s2, %r29, %r31, %s2;         // q_hi . x_hi
    dp4a.u32.s32 %s3, %c_one, %r31, %s3;       // sum(x_hi)

    cvt.rn.f32.u32 %f5, %r20;  // sc1
    cvt.rn.f32.u32 %f6, %r22;  // m1
    cvt.rn.f32.u32 %f7, %r21;  // sc2
    cvt.rn.f32.u32 %f8, %r23;  // m2
    cvt.rn.f32.s32 %f9,  %s0;
    cvt.rn.f32.s32 %f10, %s1;
    cvt.rn.f32.s32 %f11, %s2;
    cvt.rn.f32.s32 %f12, %s3;

    mul.f32 %f13, %f1, %f5; mul.f32 %f13, %f13, %f9;
    neg.f32 %f14, %f2; mul.f32 %f14, %f14, %f6;
    fma.rn.f32 %f13, %f14, %f10, %f13;
    fma.rn.f32 %f0, %f13, %f3, %f0;

    mul.f32 %f13, %f1, %f7; mul.f32 %f13, %f13, %f11;
    neg.f32 %f14, %f2; mul.f32 %f14, %f14, %f8;
    fma.rn.f32 %f13, %f14, %f12, %f13;
    fma.rn.f32 %f0, %f13, %f4, %f0;

    add.u64 %rd3, %rd3, 144;
    add.u64 %rd7, %rd7, 256;
    add.u64 %rd8, %rd8, 32;
    add.u32 %r19, %r19, 1;
    bra SB_LOOP;

REDUCE:
    shfl.sync.bfly.b32 %f15, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f15;
    shfl.sync.bfly.b32 %f15, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f15;
    shfl.sync.bfly.b32 %f15, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f15;
    shfl.sync.bfly.b32 %f15, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f15;
    shfl.sync.bfly.b32 %f15, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f15;

    setp.eq.u32 %p3, %r7, 0;
    @!%p3 bra DONE;
    ld.param.u64 %rd12, [p_out];
    mad.lo.u32 %r20, %r4, %r1, %r9;
    mul.wide.u32 %rd13, %r20, 4;
    add.u64 %rd13, %rd12, %rd13;
    st.global.f32 [%rd13], %f0;
DONE:
    ret;
}

// 6. matvec_q4_k_moe_down_sum(exps_base, exp_stride, top_idx, top_w, x_qs, x_ds, out, n_rows, n_sb)
// Fused down-projection + top-8 weighted sum across all 8 experts (zero intermediate buffer!).
// x_qs holds [8 * n_sb * 256] i8, x_ds holds [8 * n_sb * 8] f32.
// Launch: grid=((n_rows + 3) / 4), block=128.
.visible .entry matvec_q4_k_moe_down_sum(
    .param .u64 p_exps,
    .param .u64 p_estride,
    .param .u64 p_topidx,
    .param .u64 p_topw,
    .param .u64 p_xqs,
    .param .u64 p_xds,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_nsb
) {
    .reg .pred %p<5>;
    .reg .b16 %h<2>;
    .reg .b32 %r<34>;
    .reg .s32 %s<4>;
    .reg .u32 %c_one;
    .reg .f32 %f<18>;
    .reg .b64 %rd<18>;

    ld.param.u32 %r1, [p_nrows];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r7, %r3, 31;          // lane
    shr.u32 %r8, %r3, 5;           // warp
    shl.b32 %r9, %r2, 2;
    add.u32 %r9, %r9, %r8;         // row
    setp.ge.u32 %p4, %r9, %r1;
    @%p4 bra DONE;

    ld.param.u64 %rd0, [p_exps];
    ld.param.u64 %rd1, [p_estride];
    ld.param.u64 %rd2, [p_topidx];
    ld.param.u64 %rd14, [p_topw];
    ld.param.u64 %rd15, [p_xqs];
    ld.param.u64 %rd16, [p_xds];
    ld.param.u32 %r11, [p_nsb];

    mul.lo.u32 %r12, %r11, 144;
    mul.wide.u32 %rd17, %r9, %r12; // row byte off inside each expert

    shr.u32 %r13, %r7, 3;          // j
    and.b32 %r14, %r7, 7;
    shl.b32 %r14, %r14, 2;         // off
    shl.b32 %r15, %r7, 2;
    add.u32 %r15, %r15, 16;
    cvt.u64.u32 %rd9, %r15;        // qs lane offset

    shl.b32 %r16, %r13, 6;
    add.u32 %r16, %r16, %r14;
    cvt.u64.u32 %rd10, %r16;       // x_qs lane offset
    add.u64 %rd15, %rd15, %rd10;

    shl.b32 %r17, %r13, 3;
    cvt.u64.u32 %rd11, %r17;       // x_ds lane offset
    add.u64 %rd16, %rd16, %rd11;

    setp.lt.u32 %p1, %r13, 2;
    shl.b32 %r18, %r13, 1;
    @!%p1 sub.u32 %r18, %r18, 4;

    min.u32 %c_one, %r1, 1;
    mul.lo.u32 %c_one, %c_one, 16843009;
    mov.f32 %f16, 0.0;             // total weighted sum
    mov.u32 %r4, 0;                // slot 0..7
SLOT_LOOP:
    setp.ge.u32 %p3, %r4, 8;
    @%p3 bra FINAL_RED;

    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.nc.u32 %r10, [%rd5]; // eid
    add.u64 %rd5, %rd14, %rd4;
    ld.global.nc.f32 %f17, [%rd5]; // top_w[slot]

    cvt.u64.u32 %rd6, %r10;
    mul.lo.u64 %rd6, %rd6, %rd1;
    add.u64 %rd3, %rd0, %rd6;
    add.u64 %rd3, %rd3, %rd17;     // row_ptr for slot

    mov.f32 %f0, 0.0;
    mov.u32 %r19, 0;
SB_LOOP:
    setp.ge.u32 %p2, %r19, %r11;
    @%p2 bra SLOT_NEXT;

    ld.global.nc.u16 %h0, [%rd3];
    ld.global.nc.u16 %h1, [%rd3+2];
    cvt.f32.f16 %f1, %h0;
    cvt.f32.f16 %f2, %h1;

    cvt.u64.u32 %rd12, %r18;
    add.u64 %rd12, %rd3, %rd12;
    ld.global.nc.u8 %r20, [%rd12+4];
    ld.global.nc.u8 %r21, [%rd12+5];
    ld.global.nc.u8 %r22, [%rd12+8];
    ld.global.nc.u8 %r23, [%rd12+9];
    @%p1 bra SC_LOW;
    ld.global.nc.u8 %r24, [%rd12+12];
    ld.global.nc.u8 %r25, [%rd12+13];
    and.b32 %r26, %r24, 15; shr.u32 %r20, %r20, 6; shl.b32 %r20, %r20, 4; or.b32 %r20, %r26, %r20;
    shr.u32 %r26, %r24, 4;  shr.u32 %r22, %r22, 6; shl.b32 %r22, %r22, 4; or.b32 %r22, %r26, %r22;
    and.b32 %r26, %r25, 15; shr.u32 %r21, %r21, 6; shl.b32 %r21, %r21, 4; or.b32 %r21, %r26, %r21;
    shr.u32 %r26, %r25, 4;  shr.u32 %r23, %r23, 6; shl.b32 %r23, %r23, 4; or.b32 %r23, %r26, %r23;
    bra SC_DONE;
SC_LOW:
    and.b32 %r20, %r20, 63;
    and.b32 %r21, %r21, 63;
    and.b32 %r22, %r22, 63;
    and.b32 %r23, %r23, 63;
SC_DONE:
    add.u64 %rd13, %rd3, %rd9;
    ld.global.cs.u32 %r27, [%rd13];
    and.b32 %r28, %r27, 0x0f0f0f0f;
    shr.u32 %r29, %r27, 4;
    and.b32 %r29, %r29, 0x0f0f0f0f;

    ld.global.nc.u32 %r30, [%rd15];
    ld.global.nc.u32 %r31, [%rd15+32];
    ld.global.nc.f32 %f3, [%rd16];
    ld.global.nc.f32 %f4, [%rd16+4];

    mov.s32 %s0, 0;
    mov.s32 %s1, 0;
    mov.s32 %s2, 0;
    mov.s32 %s3, 0;
    dp4a.u32.s32 %s0, %r28, %r30, %s0;
    dp4a.u32.s32 %s1, %c_one, %r30, %s1;
    dp4a.u32.s32 %s2, %r29, %r31, %s2;
    dp4a.u32.s32 %s3, %c_one, %r31, %s3;

    cvt.rn.f32.u32 %f5, %r20;
    cvt.rn.f32.u32 %f6, %r22;
    cvt.rn.f32.u32 %f7, %r21;
    cvt.rn.f32.u32 %f8, %r23;
    cvt.rn.f32.s32 %f9,  %s0;
    cvt.rn.f32.s32 %f10, %s1;
    cvt.rn.f32.s32 %f11, %s2;
    cvt.rn.f32.s32 %f12, %s3;

    mul.f32 %f13, %f1, %f5; mul.f32 %f13, %f13, %f9;
    neg.f32 %f14, %f2; mul.f32 %f14, %f14, %f6;
    fma.rn.f32 %f13, %f14, %f10, %f13;
    fma.rn.f32 %f0, %f13, %f3, %f0;

    mul.f32 %f13, %f1, %f7; mul.f32 %f13, %f13, %f11;
    neg.f32 %f14, %f2; mul.f32 %f14, %f14, %f8;
    fma.rn.f32 %f13, %f14, %f12, %f13;
    fma.rn.f32 %f0, %f13, %f4, %f0;

    add.u64 %rd3, %rd3, 144;
    add.u64 %rd15, %rd15, 256;
    add.u64 %rd16, %rd16, 32;
    add.u32 %r19, %r19, 1;
    bra SB_LOOP;

SLOT_NEXT:
    fma.rn.f32 %f16, %f0, %f17, %f16;
    add.u32 %r4, %r4, 1;
    bra SLOT_LOOP;

FINAL_RED:
    shfl.sync.bfly.b32 %f15, %f16, 16, 31, 0xffffffff; add.f32 %f16, %f16, %f15;
    shfl.sync.bfly.b32 %f15, %f16,  8, 31, 0xffffffff; add.f32 %f16, %f16, %f15;
    shfl.sync.bfly.b32 %f15, %f16,  4, 31, 0xffffffff; add.f32 %f16, %f16, %f15;
    shfl.sync.bfly.b32 %f15, %f16,  2, 31, 0xffffffff; add.f32 %f16, %f16, %f15;
    shfl.sync.bfly.b32 %f15, %f16,  1, 31, 0xffffffff; add.f32 %f16, %f16, %f15;

    setp.eq.u32 %p3, %r7, 0;
    @!%p3 bra DONE;
    ld.param.u64 %rd12, [p_out];
    mul.wide.u32 %rd13, %r9, 4;
    add.u64 %rd13, %rd12, %rd13;
    st.global.f32 [%rd13], %f16;
DONE:
    ret;
}

// 7. q4_hc_norm_quant(res_hc, w_norm, out_xn, out_qs, out_ds, dim, eps)
// Grouped per-stream RMSNorm over 4 HC streams -> stores f32 out_xn AND Q8_0 (out_qs, out_ds).
// Launch: grid=(4), block=256 (1 CTA per HC stream; dim must be multiple of 32).
.visible .entry q4_hc_norm_quant(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_xn,
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u32 p_dim,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 smem[16];
    .reg .pred %p<4>;
    .reg .b32 %r<14>;
    .reg .s32 %rs0;
    .reg .f32 %f<16>;
    .reg .b64 %rd<12>;

    ld.param.u32 %r1, [p_dim];
    mov.u32 %r10, %ctaid.x;        // stream s
    mul.lo.u32 %r12, %r10, %r1;    // stream elem base
    mul.wide.u32 %rd10, %r12, 4;

    ld.param.u64 %rd1, [p_x];  add.u64 %rd1, %rd1, %rd10;
    ld.param.u64 %rd2, [p_w];  add.u64 %rd2, %rd2, %rd10;
    ld.param.u64 %rd11, [p_xn]; add.u64 %rd11, %rd11, %rd10;
    ld.param.u64 %rd3, [p_qs];
    cvt.u64.u32 %rd5, %r12; add.u64 %rd3, %rd3, %rd5;
    ld.param.u64 %rd4, [p_ds];
    shr.u32 %r13, %r12, 5; mul.wide.u32 %rd5, %r13, 4; add.u64 %rd4, %rd4, %rd5;
    ld.param.f32 %f1, [p_eps];

    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;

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
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f4;

    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra SKIP_S;
    shl.b32 %r6, %r4, 2;
    mov.u32 %r7, smem; add.u32 %r6, %r7, %r6;
    st.shared.f32 [%r6], %f2;
SKIP_S:
    bar.sync 0;

    setp.eq.u32 %p1, %r2, 0;
    @!%p1 bra SKIP_R;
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
SKIP_R:
    bar.sync 0;
    ld.shared.f32 %f8, [smem+32];

    shr.u32 %r7, %r1, 5;           // n_blocks
    mov.u32 %r8, %r4;
QL:
    setp.ge.u32 %p1, %r8, %r7;
    @%p1 bra DONE;
    shl.b32 %r9, %r8, 5;
    add.u32 %r9, %r9, %r3;
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    add.u64 %rd8, %rd11, %rd5;
    ld.global.f32 %f9, [%rd6];
    ld.global.nc.f32 %f10, [%rd7];
    mul.f32 %f9, %f9, %f8;
    mul.f32 %f9, %f9, %f10;
    st.global.f32 [%rd8], %f9;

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

    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra SK_D;
    mul.wide.u32 %rd9, %r8, 4;
    add.u64 %rd9, %rd4, %rd9;
    st.global.f32 [%rd9], %f14;
SK_D:
    mul.f32 %f9, %f9, %f15;
    cvt.rni.s32.f32 %rs0, %f9;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;
    cvt.u64.u32 %rd9, %r9;
    add.u64 %rd9, %rd3, %rd9;
    st.global.s8 [%rd9], %rs0;

    add.u32 %r8, %r8, 8;
    bra QL;
DONE:
    ret;
}

// 8. q4_scale_silu_quant(x, out_f32, out_qs, out_ds, n_blocks, scale)
// Computes y = silu(x * scale), writes f32 out_f32 (if non-null) and Q8_0 (out_qs, out_ds).
// Launch: grid=((n_blocks + 3) / 4), block=128 (for lr=256: n_blocks=8, grid=2).
.visible .entry q4_scale_silu_quant(
    .param .u64 p_x,
    .param .u64 p_of32,
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u32 p_nb,
    .param .f32 p_scale
) {
    .reg .pred %p<5>;
    .reg .b32 %r<8>;
    .reg .s32 %rs0;
    .reg .f32 %f<11>;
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

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_of32];
    ld.param.u64 %rd3, [p_qs];
    ld.param.u64 %rd4, [p_ds];
    ld.param.f32 %f0, [p_scale];

    shl.b32 %r7, %r6, 5;
    add.u32 %r7, %r7, %r4;
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    mul.f32 %f1, %f1, %f0;
    neg.f32 %f2, %f1;
    mul.f32 %f2, %f2, 0f3fb8aa3b;
    ex2.approx.f32 %f3, %f2;
    add.f32 %f3, %f3, 1.0;
    div.rn.f32 %f1, %f1, %f3;

    setp.ne.u64 %p4, %rd2, 0;
    @!%p4 bra NO_F32;
    add.u64 %rd7, %rd2, %rd5;
    st.global.f32 [%rd7], %f1;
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

    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra SK_D;
    mul.wide.u32 %rd8, %r6, 4;
    add.u64 %rd8, %rd4, %rd8;
    st.global.f32 [%rd8], %f7;
SK_D:
    mul.f32 %f1, %f1, %f8;
    cvt.rni.s32.f32 %rs0, %f1;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;
    cvt.u64.u32 %rd8, %r7;
    add.u64 %rd8, %rd3, %rd8;
    st.global.s8 [%rd8], %rs0;
DONE:
    ret;
}

// 9. q4_hc_pre_mix_quant(xn, gate, out_cur, out_qs, out_ds, out_sys, dim)
// Computes cur[i] = 0.25 * sum_{s=0..3} xn[s*dim+i] * sigmoid(gate[s*dim+i]),
// stores f32 out_cur, optional coherent sysmem out_sys (if non-null), AND Q8_0 (out_qs, out_ds).
// Launch: grid=((dim/32 + 3) / 4), block=128 (for dim=2048: grid=16).
.visible .entry q4_hc_pre_mix_quant(
    .param .u64 p_xn,
    .param .u64 p_gate,
    .param .u64 p_cur,
    .param .u64 p_qs,
    .param .u64 p_ds,
    .param .u64 p_sys,
    .param .u32 p_dim
) {
    .reg .pred %p<5>;
    .reg .b32 %r<9>;
    .reg .s32 %rs0;
    .reg .f32 %f<12>;
    .reg .b64 %rd<12>;

    ld.param.u32 %r1, [p_dim];
    shr.u32 %r8, %r1, 5;           // n_blocks
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    shl.b32 %r6, %r2, 2;
    add.u32 %r6, %r6, %r5;         // blk
    setp.ge.u32 %p1, %r6, %r8;
    @%p1 bra DONE;

    shl.b32 %r7, %r6, 5;
    add.u32 %r7, %r7, %r4;         // i in 0..dim-1
    mul.wide.u32 %rd7, %r7, 4;
    mul.wide.u32 %rd8, %r1, 4;     // stream byte stride

    ld.param.u64 %rd1, [p_xn];   add.u64 %rd1, %rd1, %rd7;
    ld.param.u64 %rd2, [p_gate]; add.u64 %rd2, %rd2, %rd7;

    mov.f32 %f0, 0.0;
    // Stream 0
    ld.global.f32 %f1, [%rd1]; ld.global.f32 %f2, [%rd2];
    neg.f32 %f2, %f2; mul.f32 %f2, %f2, 0f3fb8aa3b; ex2.approx.f32 %f2, %f2; add.f32 %f2, %f2, 1.0; rcp.rn.f32 %f2, %f2;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    // Stream 1
    add.u64 %rd1, %rd1, %rd8; add.u64 %rd2, %rd2, %rd8;
    ld.global.f32 %f1, [%rd1]; ld.global.f32 %f2, [%rd2];
    neg.f32 %f2, %f2; mul.f32 %f2, %f2, 0f3fb8aa3b; ex2.approx.f32 %f2, %f2; add.f32 %f2, %f2, 1.0; rcp.rn.f32 %f2, %f2;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    // Stream 2
    add.u64 %rd1, %rd1, %rd8; add.u64 %rd2, %rd2, %rd8;
    ld.global.f32 %f1, [%rd1]; ld.global.f32 %f2, [%rd2];
    neg.f32 %f2, %f2; mul.f32 %f2, %f2, 0f3fb8aa3b; ex2.approx.f32 %f2, %f2; add.f32 %f2, %f2, 1.0; rcp.rn.f32 %f2, %f2;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    // Stream 3
    add.u64 %rd1, %rd1, %rd8; add.u64 %rd2, %rd2, %rd8;
    ld.global.f32 %f1, [%rd1]; ld.global.f32 %f2, [%rd2];
    neg.f32 %f2, %f2; mul.f32 %f2, %f2, 0f3fb8aa3b; ex2.approx.f32 %f2, %f2; add.f32 %f2, %f2, 1.0; rcp.rn.f32 %f2, %f2;
    fma.rn.f32 %f0, %f1, %f2, %f0;

    mul.f32 %f0, %f0, 0f3e800000;  // * 0.25

    ld.param.u64 %rd3, [p_cur];
    add.u64 %rd9, %rd3, %rd7;
    st.global.f32 [%rd9], %f0;

    ld.param.u64 %rd6, [p_sys];
    setp.ne.u64 %p4, %rd6, 0;
    @!%p4 bra NO_SYS;
    add.u64 %rd9, %rd6, %rd7;
    st.global.f32 [%rd9], %f0;
NO_SYS:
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

    ld.param.u64 %rd4, [p_qs];
    ld.param.u64 %rd5, [p_ds];
    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra SK_D;
    mul.wide.u32 %rd10, %r6, 4;
    add.u64 %rd10, %rd5, %rd10;
    st.global.f32 [%rd10], %f7;
SK_D:
    mul.f32 %f0, %f0, %f8;
    cvt.rni.s32.f32 %rs0, %f0;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;
    cvt.u64.u32 %rd11, %r7;
    add.u64 %rd11, %rd4, %rd11;
    st.global.s8 [%rd11], %rs0;
DONE:
    ret;
}

// 10. q4_hc_combine(res_hc, block_out, inj_ptr, inj_scale, extra_ptr, extra_gate_ptr, dim)
// b = block_out[i] + (extra_ptr ? extra_ptr[i] * sigmoid(*extra_gate_ptr) : 0)
// res_hc[s*dim + i] += b * 2.0 * sigmoid(inj_ptr[s] * inj_scale) for s=0..3.
// Launch: grid=(dim/128), block=128.
.visible .entry q4_hc_combine(
    .param .u64 p_res,
    .param .u64 p_bout,
    .param .u64 p_inj,
    .param .f32 p_iscale,
    .param .u64 p_extra,
    .param .u64 p_egate,
    .param .u32 p_dim
) {
    .reg .pred %p<3>;
    .reg .b32 %r<6>;
    .reg .f32 %f<10>;
    .reg .b64 %rd<10>;

    ld.param.u32 %r1, [p_dim];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    mul.wide.u32 %rd6, %r5, 4;
    mul.wide.u32 %rd7, %r1, 4;
    ld.param.u64 %rd1, [p_res]; add.u64 %rd1, %rd1, %rd6;
    ld.param.u64 %rd2, [p_bout]; add.u64 %rd2, %rd2, %rd6;
    ld.param.u64 %rd3, [p_inj];
    ld.param.f32 %f0, [p_iscale];

    ld.global.f32 %f1, [%rd2];     // b
    ld.param.u64 %rd4, [p_extra];
    setp.ne.u64 %p2, %rd4, 0;
    @!%p2 bra NO_EX;
    add.u64 %rd4, %rd4, %rd6;
    ld.global.f32 %f2, [%rd4];
    ld.param.u64 %rd5, [p_egate];
    ld.global.nc.f32 %f3, [%rd5];
    neg.f32 %f3, %f3; mul.f32 %f3, %f3, 0f3fb8aa3b; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.rn.f32 %f3, %f3;
    fma.rn.f32 %f1, %f2, %f3, %f1;
NO_EX:
    // Stream 0
    ld.global.nc.f32 %f4, [%rd3+0]; mul.f32 %f4, %f4, %f0;
    neg.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.rn.f32 %f4, %f4; mul.f32 %f4, %f4, 2.0;
    ld.global.f32 %f5, [%rd1]; fma.rn.f32 %f5, %f1, %f4, %f5; st.global.f32 [%rd1], %f5;
    // Stream 1
    add.u64 %rd1, %rd1, %rd7;
    ld.global.nc.f32 %f4, [%rd3+4]; mul.f32 %f4, %f4, %f0;
    neg.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.rn.f32 %f4, %f4; mul.f32 %f4, %f4, 2.0;
    ld.global.f32 %f5, [%rd1]; fma.rn.f32 %f5, %f1, %f4, %f5; st.global.f32 [%rd1], %f5;
    // Stream 2
    add.u64 %rd1, %rd1, %rd7;
    ld.global.nc.f32 %f4, [%rd3+8]; mul.f32 %f4, %f4, %f0;
    neg.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.rn.f32 %f4, %f4; mul.f32 %f4, %f4, 2.0;
    ld.global.f32 %f5, [%rd1]; fma.rn.f32 %f5, %f1, %f4, %f5; st.global.f32 [%rd1], %f5;
    // Stream 3
    add.u64 %rd1, %rd1, %rd7;
    ld.global.nc.f32 %f4, [%rd3+12]; mul.f32 %f4, %f4, %f0;
    neg.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.rn.f32 %f4, %f4; mul.f32 %f4, %f4, 2.0;
    ld.global.f32 %f5, [%rd1]; fma.rn.f32 %f5, %f1, %f4, %f5; st.global.f32 [%rd1], %f5;
DONE:
    ret;
}

// 11. q4_ple_gate_conv_add(res_hc, ple_key, ple_val, w_nk, w_nq, w_nc, w_conv, ple_hist, hpos, dim, eps)
// Fused layer-1 PLE: 3 grouped RMSNorms + signed-sqrt gate + dilated conv1d (k=4, dil=3, hist=9) + silu + residual add.
// Launch: grid=(4), block=256 (1 CTA per HC stream).
.visible .entry q4_ple_gate_conv_add(
    .param .u64 p_res,
    .param .u64 p_key,
    .param .u64 p_val,
    .param .u64 p_wnk,
    .param .u64 p_wnq,
    .param .u64 p_wnc,
    .param .u64 p_wconv,
    .param .u64 p_hist,
    .param .u32 p_hpos,
    .param .u32 p_dim,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm_a[8];
    .shared .align 4 .f32 sm_b[8];
    .shared .align 4 .f32 sm_sc[4]; // [inv_k, inv_q, gate, inv_g]
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .f32 %f<20>;
    .reg .b64 %rd<16>;

    ld.param.u32 %r1, [p_dim];     // 2048
    shl.b32 %r12, %r1, 2;          // hc_dim = 8192
    mov.u32 %r2, %ctaid.x;         // stream s
    mul.lo.u32 %r3, %r2, %r1;      // stream elem base
    mul.wide.u32 %rd10, %r3, 4;

    ld.param.u64 %rd1, [p_res];  add.u64 %rd1, %rd1, %rd10;
    ld.param.u64 %rd2, [p_key];  add.u64 %rd2, %rd2, %rd10;
    ld.param.u64 %rd3, [p_val];
    ld.param.u64 %rd4, [p_wnk];  add.u64 %rd4, %rd4, %rd10;
    ld.param.u64 %rd5, [p_wnq];  add.u64 %rd5, %rd5, %rd10;
    ld.param.u64 %rd6, [p_wnc];  add.u64 %rd6, %rd6, %rd10;
    ld.param.u64 %rd7, [p_wconv];
    ld.param.u64 %rd8, [p_hist];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r4, %tid.x;
    and.b32 %r5, %r4, 31;          // lane
    shr.u32 %r6, %r4, 5;           // warp 0..7

    // Pass 1: ss_key and ss_query
    mov.f32 %f1, 0.0;
    mov.f32 %f2, 0.0;
    mov.u32 %r7, %r4;
P1:
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra P1_DONE;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd11, %rd2, %rd9; ld.global.f32 %f3, [%rd11];
    add.u64 %rd11, %rd1, %rd9; ld.global.f32 %f4, [%rd11];
    fma.rn.f32 %f1, %f3, %f3, %f1;
    fma.rn.f32 %f2, %f4, %f4, %f2;
    add.u32 %r7, %r7, 256;
    bra P1;
P1_DONE:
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
    setp.eq.u32 %p1, %r5, 0;
    @!%p1 bra P1_BAR;
    shl.b32 %r8, %r6, 2;
    mov.u32 %r9, sm_a; add.u32 %r9, %r9, %r8; st.shared.f32 [%r9], %f1;
    mov.u32 %r9, sm_b; add.u32 %r9, %r9, %r8; st.shared.f32 [%r9], %f2;
P1_BAR:
    bar.sync 0;
    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra P1_BAR2;
    mov.f32 %f1, 0.0; mov.f32 %f2, 0.0;
    mov.u32 %r8, 0;
R1:
    setp.ge.u32 %p2, %r8, 32; @%p2 bra R1_END;
    mov.u32 %r9, sm_a; add.u32 %r9, %r9, %r8; ld.shared.f32 %f3, [%r9]; add.f32 %f1, %f1, %f3;
    mov.u32 %r9, sm_b; add.u32 %r9, %r9, %r8; ld.shared.f32 %f4, [%r9]; add.f32 %f2, %f2, %f4;
    add.u32 %r8, %r8, 4; bra R1;
R1_END:
    cvt.rn.f32.u32 %f6, %r1;
    div.rn.f32 %f1, %f1, %f6; add.f32 %f1, %f1, %f0; sqrt.rn.f32 %f1, %f1; rcp.rn.f32 %f1, %f1;
    div.rn.f32 %f2, %f2, %f6; add.f32 %f2, %f2, %f0; sqrt.rn.f32 %f2, %f2; rcp.rn.f32 %f2, %f2;
    st.shared.f32 [sm_sc+0], %f1;
    st.shared.f32 [sm_sc+4], %f2;
P1_BAR2:
    bar.sync 0;
    ld.shared.f32 %f10, [sm_sc+0]; // inv_k
    ld.shared.f32 %f11, [sm_sc+4]; // inv_q

    // Pass 2: dot(norm_key, norm_query) and ss_val
    mov.f32 %f1, 0.0;
    mov.f32 %f2, 0.0;
    mov.u32 %r7, %r4;
P2:
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra P2_DONE;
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
    add.u32 %r7, %r7, 256;
    bra P2;
P2_DONE:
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
    setp.eq.u32 %p1, %r5, 0;
    @!%p1 bra P2_BAR;
    shl.b32 %r8, %r6, 2;
    mov.u32 %r9, sm_a; add.u32 %r9, %r9, %r8; st.shared.f32 [%r9], %f1;
    mov.u32 %r9, sm_b; add.u32 %r9, %r9, %r8; st.shared.f32 [%r9], %f2;
P2_BAR:
    bar.sync 0;
    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra P2_BAR2;
    mov.f32 %f1, 0.0; mov.f32 %f2, 0.0;
    mov.u32 %r8, 0;
R2:
    setp.ge.u32 %p2, %r8, 32; @%p2 bra R2_END;
    mov.u32 %r9, sm_a; add.u32 %r9, %r9, %r8; ld.shared.f32 %f3, [%r9]; add.f32 %f1, %f1, %f3;
    mov.u32 %r9, sm_b; add.u32 %r9, %r9, %r8; ld.shared.f32 %f4, [%r9]; add.f32 %f2, %f2, %f4;
    add.u32 %r8, %r8, 4; bra R2;
R2_END:
    cvt.rn.f32.u32 %f6, %r1;
    sqrt.rn.f32 %f7, %f6;
    div.rn.f32 %f1, %f1, %f7;      // s = dot / sqrt(dim)
    abs.f32 %f8, %f1;
    max.f32 %f8, %f8, 0f358637bd;  // max(|s|, 1e-6)
    sqrt.rn.f32 %f8, %f8;
    mov.f32 %f9, 0.0;
    setp.gt.f32 %p2, %f1, 0.0; @%p2 mov.f32 %f9, 1.0;
    setp.lt.f32 %p3, %f1, 0.0; @%p3 mov.f32 %f9, -1.0;
    mul.f32 %f8, %f8, %f9;
    neg.f32 %f8, %f8; mul.f32 %f8, %f8, 0f3fb8aa3b; ex2.approx.f32 %f8, %f8; add.f32 %f8, %f8, 1.0; rcp.rn.f32 %f8, %f8; // gate
    mul.f32 %f9, %f8, %f8;
    div.rn.f32 %f2, %f2, %f6;
    fma.rn.f32 %f2, %f2, %f9, %f0;
    sqrt.rn.f32 %f2, %f2; rcp.rn.f32 %f2, %f2; // inv_g
    st.shared.f32 [sm_sc+8], %f8;
    st.shared.f32 [sm_sc+12], %f2;
P2_BAR2:
    bar.sync 0;
    ld.shared.f32 %f12, [sm_sc+8];  // gate
    ld.shared.f32 %f13, [sm_sc+12]; // inv_g

    // Ring buffer frame offsets for hist=9, dil=3, k=4
    ld.param.u32 %r10, [p_hpos];
    add.u32 %r11, %r10, 3; rem.u32 %r11, %r11, 9;
    add.u32 %r13, %r10, 6; rem.u32 %r13, %r13, 9;
    mul.lo.u32 %r10, %r10, %r12; add.u32 %r10, %r10, %r3;
    mul.lo.u32 %r11, %r11, %r12; add.u32 %r11, %r11, %r3;
    mul.lo.u32 %r13, %r13, %r12; add.u32 %r13, %r13, %r3;
    mul.wide.u32 %rd12, %r10, 4; add.u64 %rd12, %rd8, %rd12; // tap0 (and write slot!)
    mul.wide.u32 %rd13, %r11, 4; add.u64 %rd13, %rd8, %rd13; // tap1
    mul.wide.u32 %rd14, %r13, 4; add.u64 %rd14, %rd8, %rd14; // tap2

    mov.u32 %r7, %r4;
P3:
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd11, %rd3, %rd9; ld.global.nc.f32 %f3, [%rd11];
    mul.f32 %f3, %f3, %f12;        // gated
    add.u64 %rd11, %rd6, %rd9; ld.global.nc.f32 %f4, [%rd11];
    mul.f32 %f5, %f3, %f13; mul.f32 %f5, %f5, %f4; // normed

    add.u32 %r14, %r3, %r7;        // ch
    mul.wide.u32 %rd15, %r14, 16;  // ch * 4 * 4
    add.u64 %rd15, %rd7, %rd15;
    ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd15];

    add.u64 %rd11, %rd12, %rd9; ld.global.f32 %f6, [%rd11]; st.global.f32 [%rd11], %f5;
    add.u64 %rd11, %rd13, %rd9; ld.global.f32 %f7, [%rd11];
    add.u64 %rd11, %rd14, %rd9; ld.global.f32 %f8, [%rd11];

    mul.f32 %f9, %f14, %f6;
    fma.rn.f32 %f9, %f15, %f7, %f9;
    fma.rn.f32 %f9, %f16, %f8, %f9;
    fma.rn.f32 %f9, %f17, %f5, %f9;
    neg.f32 %f18, %f9; mul.f32 %f18, %f18, 0f3fb8aa3b; ex2.approx.f32 %f18, %f18; add.f32 %f18, %f18, 1.0; div.rn.f32 %f9, %f9, %f18;

    add.u64 %rd11, %rd1, %rd9;
    ld.global.f32 %f19, [%rd11];
    add.f32 %f19, %f19, %f3;
    add.f32 %f19, %f19, %f9;
    st.global.f32 [%rd11], %f19;

    add.u32 %r7, %r7, 256;
    bra P3;
DONE:
    ret;
}

// 12. q4_gdn_conv_silu(qkv, cstate, cw, out, conv_dim)
// Causal depthwise conv1d (d_conv=4, hist=3) + SiLU. cstate is [conv_dim][3], cw is [conv_dim][4].
// Launch: grid=(conv_dim/128), block=128.
.visible .entry q4_gdn_conv_silu(
    .param .u64 p_qkv,
    .param .u64 p_cs,
    .param .u64 p_cw,
    .param .u64 p_out,
    .param .u32 p_cdim
) {
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .f32 %f<11>;
    .reg .b64 %rd<10>;

    ld.param.u32 %r1, [p_cdim];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_qkv];
    ld.param.u64 %rd2, [p_cs];
    ld.param.u64 %rd3, [p_cw];
    ld.param.u64 %rd4, [p_out];

    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f0, [%rd6]; // x
    mul.wide.u32 %rd7, %r5, 12; add.u64 %rd7, %rd2, %rd7;
    ld.global.f32 %f1, [%rd7+0]; // s0
    ld.global.f32 %f2, [%rd7+4]; // s1
    ld.global.f32 %f3, [%rd7+8]; // s2
    st.global.f32 [%rd7+0], %f2;
    st.global.f32 [%rd7+4], %f3;
    st.global.f32 [%rd7+8], %f0;

    mul.wide.u32 %rd8, %r5, 16; add.u64 %rd8, %rd3, %rd8;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd8];

    mul.f32 %f8, %f1, %f4;
    fma.rn.f32 %f8, %f2, %f5, %f8;
    fma.rn.f32 %f8, %f3, %f6, %f8;
    fma.rn.f32 %f8, %f0, %f7, %f8;

    neg.f32 %f9, %f8;
    mul.f32 %f9, %f9, 0f3fb8aa3b;
    ex2.approx.f32 %f9, %f9;
    add.f32 %f9, %f9, 1.0;
    div.rn.f32 %f10, %f8, %f9;

    add.u64 %rd9, %rd4, %rd5;
    st.global.f32 [%rd9], %f10;
DONE:
    ret;
}

// 13. q4_gdn_l2_norm_128(data, n_heads, eps)
// In-place L2 norm (x / sqrt(sum(x^2) + eps)) on n_heads contiguous 128-float vectors.
// 1 warp (32 threads, 4 floats/lane) per head. Launch: grid=(n_heads), block=32.
.visible .entry q4_gdn_l2_norm_128(
    .param .u64 p_data,
    .param .u32 p_nh,
    .param .f32 p_eps
) {
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;

    ld.param.u32 %r1, [p_nh];
    mov.u32 %r2, %ctaid.x;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;
    mov.u32 %r3, %tid.x;
    shl.b32 %r4, %r2, 7;
    shl.b32 %r3, %r3, 2;
    add.u32 %r4, %r4, %r3;
    ld.param.u64 %rd1, [p_data];
    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];
    mul.f32 %f4, %f0, %f0;
    fma.rn.f32 %f4, %f1, %f1, %f4;
    fma.rn.f32 %f4, %f2, %f2, %f4;
    fma.rn.f32 %f4, %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    ld.param.f32 %f6, [p_eps];
    add.f32 %f4, %f4, %f6;
    sqrt.rn.f32 %f4, %f4;
    rcp.rn.f32 %f7, %f4;
    mul.f32 %f0, %f0, %f7;
    mul.f32 %f1, %f1, %f7;
    mul.f32 %f2, %f2, %f7;
    mul.f32 %f3, %f3, %f7;
    st.global.v4.f32 [%rd3], {%f0, %f1, %f2, %f3};
DONE:
    ret;
}

// 14. q4_gdn_step_norm_gate(conv_out, z, ba, dt_bias, ssm_a, ssm_norm, state, out, eps)
// Specialized for n_k=16, n_v=32, d_state=128 (iq = iv % 16, ik = iv % 16!).
// Fuses beta/decay + 128x128 state recurrence + per-head RMSNorm + sigmoid(z) gate.
// Launch: grid=(32), block=128 (4 warps per head, coalesced v4.f32 rows!).
.visible .entry q4_gdn_step_norm_gate(
    .param .u64 p_conv,
    .param .u64 p_z,
    .param .u64 p_ba,
    .param .u64 p_dt,
    .param .u64 p_a,
    .param .u64 p_norm,
    .param .u64 p_state,
    .param .u64 p_out,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 sm_out[128];
    .shared .align 4 .f32 sm_ss[4];
    .reg .pred %p<3>;
    .reg .b32 %r<12>;
    .reg .f32 %q<4>;
    .reg .f32 %k<4>;
    .reg .f32 %m<4>;
    .reg .f32 %f<14>;
    .reg .b64 %rd<12>;

    mov.u32 %r1, %ctaid.x;         // h in 0..31
    and.b32 %r2, %r1, 15;          // hk = h % 16 (ggml modulo repeat!)
    mov.u32 %r3, %tid.x;           // 0..127
    and.b32 %r4, %r3, 31;          // lane 0..31
    shr.u32 %r5, %r3, 5;           // warp 0..3
    shl.b32 %r6, %r4, 2;           // lane * 4

    ld.param.u64 %rd1, [p_conv];
    // qh at hk*128 + lane*4, kh at 2048 + hk*128 + lane*4
    shl.b32 %r7, %r2, 7;
    add.u32 %r7, %r7, %r6;
    mul.wide.u32 %rd2, %r7, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%rd3];
    add.u64 %rd3, %rd3, 8192;
    ld.global.nc.v4.f32 {%k0, %k1, %k2, %k3}, [%rd3];

    // Load beta = sigmoid(ba[h]), decay = exp(softplus(ba[32+h] + dt_bias[h]) * ssm_a[h])
    ld.param.u64 %rd4, [p_ba];
    mul.wide.u32 %rd5, %r1, 4;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.nc.f32 %f0, [%rd6];      // raw beta
    ld.global.nc.f32 %f1, [%rd6+128];  // raw alpha
    neg.f32 %f0, %f0; mul.f32 %f0, %f0, 0f3fb8aa3b; ex2.approx.f32 %f0, %f0; add.f32 %f0, %f0, 1.0; rcp.rn.f32 %f0, %f0; // beta

    ld.param.u64 %rd7, [p_dt]; add.u64 %rd7, %rd7, %rd5; ld.global.nc.f32 %f2, [%rd7];
    ld.param.u64 %rd7, [p_a];  add.u64 %rd7, %rd7, %rd5; ld.global.nc.f32 %f3, [%rd7];
    add.f32 %f1, %f1, %f2;         // x = alpha + dt_bias
    setp.gt.f32 %p1, %f1, 0f41a00000; // > 20.0
    @%p1 bra SP_DONE;
    mul.f32 %f4, %f1, 0f3fb8aa3b;
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f4, 1.0;
    lg2.approx.f32 %f4, %f4;
    mul.f32 %f1, %f4, 0f3f317218;  // * ln(2)
SP_DONE:
    mul.f32 %f1, %f1, %f3;         // g = sp * ssm_a
    mul.f32 %f1, %f1, 0f3fb8aa3b;
    ex2.approx.f32 %f1, %f1;       // decay

    // vh base = conv_out + (4096 + h * 128) * 4
    shl.b32 %r8, %r1, 7;
    add.u32 %r8, %r8, 4096;
    mul.wide.u32 %rd8, %r8, 4;
    add.u64 %rd8, %rd1, %rd8;

    // state base = state + h * 16384 * 4 + (warp * 128 + lane * 4) * 4
    ld.param.u64 %rd9, [p_state];
    mul.wide.u32 %rd10, %r1, 65536;
    add.u64 %rd9, %rd9, %rd10;
    shl.b32 %r9, %r5, 7;
    add.u32 %r9, %r9, %r6;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd9, %rd9, %rd10;

    mov.u32 %r10, %r5;             // row j = warp_id, stride 4
J_LOOP:
    setp.ge.u32 %p1, %r10, 128;
    @%p1 bra J_DONE;

    ld.global.v4.f32 {%m0, %m1, %m2, %m3}, [%rd9];
    mul.f32 %m0, %m0, %f1;
    mul.f32 %m1, %m1, %f1;
    mul.f32 %m2, %m2, %f1;
    mul.f32 %m3, %m3, %f1;

    mul.f32 %f5, %m0, %k0;
    fma.rn.f32 %f5, %m1, %k1, %f5;
    fma.rn.f32 %f5, %m2, %k2, %f5;
    fma.rn.f32 %f5, %m3, %k3, %f5;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  8, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  4, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  2, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  1, 31, 0xffffffff; add.f32 %f5, %f5, %f6;

    mul.wide.u32 %rd11, %r10, 4;
    add.u64 %rd11, %rd8, %rd11;
    ld.global.nc.f32 %f7, [%rd11]; // v[j]
    sub.f32 %f7, %f7, %f5;
    mul.f32 %f7, %f7, %f0;         // delta = (v[j] - pred) * beta

    fma.rn.f32 %m0, %f7, %k0, %m0;
    fma.rn.f32 %m1, %f7, %k1, %m1;
    fma.rn.f32 %m2, %f7, %k2, %m2;
    fma.rn.f32 %m3, %f7, %k3, %m3;
    st.global.v4.f32 [%rd9], {%m0, %m1, %m2, %m3};

    mul.f32 %f8, %m0, %q0;
    fma.rn.f32 %f8, %m1, %q1, %f8;
    fma.rn.f32 %f8, %m2, %q2, %f8;
    fma.rn.f32 %f8, %m3, %q3, %f8;
    shfl.sync.bfly.b32 %f6, %f8, 16, 31, 0xffffffff; add.f32 %f8, %f8, %f6;
    shfl.sync.bfly.b32 %f6, %f8,  8, 31, 0xffffffff; add.f32 %f8, %f8, %f6;
    shfl.sync.bfly.b32 %f6, %f8,  4, 31, 0xffffffff; add.f32 %f8, %f8, %f6;
    shfl.sync.bfly.b32 %f6, %f8,  2, 31, 0xffffffff; add.f32 %f8, %f8, %f6;
    shfl.sync.bfly.b32 %f6, %f8,  1, 31, 0xffffffff; add.f32 %f8, %f8, %f6;

    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra J_NEXT;
    mul.f32 %f8, %f8, 0f3db504f3;  // * 1/sqrt(128)
    shl.b32 %r11, %r10, 2;
    mov.u32 %r7, sm_out; add.u32 %r7, %r7, %r11;
    st.shared.f32 [%r7], %f8;
J_NEXT:
    add.u64 %rd9, %rd9, 2048;      // 4 rows * 128 floats * 4 bytes
    add.u32 %r10, %r10, 4;
    bra J_LOOP;

J_DONE:
    bar.sync 0;
    // Per-head RMSNorm over sm_out[0..128] + multiply by sigmoid(z[h*128 + tid])
    shl.b32 %r11, %r3, 2;
    mov.u32 %r7, sm_out; add.u32 %r7, %r7, %r11;
    ld.shared.f32 %f9, [%r7];
    mul.f32 %f10, %f9, %f9;
    shfl.sync.bfly.b32 %f6, %f10, 16, 31, 0xffffffff; add.f32 %f10, %f10, %f6;
    shfl.sync.bfly.b32 %f6, %f10,  8, 31, 0xffffffff; add.f32 %f10, %f10, %f6;
    shfl.sync.bfly.b32 %f6, %f10,  4, 31, 0xffffffff; add.f32 %f10, %f10, %f6;
    shfl.sync.bfly.b32 %f6, %f10,  2, 31, 0xffffffff; add.f32 %f10, %f10, %f6;
    shfl.sync.bfly.b32 %f6, %f10,  1, 31, 0xffffffff; add.f32 %f10, %f10, %f6;
    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra N_BAR;
    shl.b32 %r8, %r5, 2;
    mov.u32 %r7, sm_ss; add.u32 %r7, %r7, %r8;
    st.shared.f32 [%r7], %f10;
N_BAR:
    bar.sync 0;
    ld.shared.f32 %f10, [sm_ss+0];
    ld.shared.f32 %f11, [sm_ss+4];  add.f32 %f10, %f10, %f11;
    ld.shared.f32 %f11, [sm_ss+8];  add.f32 %f10, %f10, %f11;
    ld.shared.f32 %f11, [sm_ss+12]; add.f32 %f10, %f10, %f11;
    ld.param.f32 %f12, [p_eps];
    mul.f32 %f10, %f10, 0f3c000000; // / 128.0
    add.f32 %f10, %f10, %f12;
    sqrt.rn.f32 %f10, %f10;
    rcp.rn.f32 %f10, %f10;

    ld.param.u64 %rd10, [p_norm];
    mul.wide.u32 %rd11, %r3, 4; add.u64 %rd10, %rd10, %rd11;
    ld.global.nc.f32 %f11, [%rd10];
    mul.f32 %f9, %f9, %f10;
    mul.f32 %f9, %f9, %f11;

    shl.b32 %r9, %r1, 7; add.u32 %r9, %r9, %r3;
    mul.wide.u32 %rd11, %r9, 4;
    ld.param.u64 %rd10, [p_z]; add.u64 %rd10, %rd10, %rd11;
    ld.global.nc.f32 %f13, [%rd10];
    neg.f32 %f13, %f13; mul.f32 %f13, %f13, 0f3fb8aa3b; ex2.approx.f32 %f13, %f13; add.f32 %f13, %f13, 1.0; rcp.rn.f32 %f13, %f13;
    mul.f32 %f9, %f9, %f13;

    ld.param.u64 %rd10, [p_out]; add.u64 %rd10, %rd10, %rd11;
    st.global.f32 [%rd10], %f9;
    ret;
}

// 15. q4_qsa_norm_rope_kv(q_full, k, v, q_norm, k_norm, q_out, kc, vc, cos, sin, pos, eps)
// Specialized for n_heads=16, n_kv_heads=2, head_dim=256, rope_dim=64 (partial NeoX pairs (i, i+32)).
// CTAs 0..15: de-interleave Q from q_full[h*512 + 0..256], RMSNorm, partial RoPE -> q_out[h*256..].
// CTAs 16..17: RMSNorm K, partial RoPE, store F16 K & V into kc/vc[pos*512 + kh*256..].
// Launch: grid=(18), block=256.
.visible .entry q4_qsa_norm_rope_kv(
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
    .param .u32 p_pos,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm_v[256];
    .shared .align 4 .f32 sm_ss[8];
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<10>;
    .reg .f32 %f<10>;
    .reg .b64 %rd<8>;

    mov.u32 %r1, %ctaid.x;         // 0..17
    mov.u32 %r2, %tid.x;           // 0..255
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    setp.lt.u32 %p1, %r1, 16;      // is Q?

    @%p1 bra LD_Q;
    sub.u32 %r5, %r1, 16;          // kh 0..1
    shl.b32 %r6, %r5, 8; add.u32 %r6, %r6, %r2;
    mul.wide.u32 %rd2, %r6, 4;
    ld.param.u64 %rd1, [p_k]; add.u64 %rd1, %rd1, %rd2;
    ld.global.f32 %f0, [%rd1];
    ld.param.u64 %rd3, [p_kn];
    bra DO_NORM;
LD_Q:
    shl.b32 %r6, %r1, 9; add.u32 %r6, %r6, %r2; // h * 512 + tid
    mul.wide.u32 %rd2, %r6, 4;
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
    shl.b32 %r7, %r4, 2; mov.u32 %r8, sm_ss; add.u32 %r8, %r8, %r7;
    st.shared.f32 [%r8], %f1;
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
    mul.f32 %f1, %f1, 0f3b800000;  // / 256.0
    add.f32 %f1, %f1, %f3;
    sqrt.rn.f32 %f1, %f1;
    rcp.rn.f32 %f1, %f1;

    mul.wide.u32 %rd4, %r2, 4; add.u64 %rd3, %rd3, %rd4;
    ld.global.nc.f32 %f4, [%rd3];
    mul.f32 %f0, %f0, %f1; mul.f32 %f0, %f0, %f4;
    shl.b32 %r7, %r2, 2; mov.u32 %r8, sm_v; add.u32 %r8, %r8, %r7;
    st.shared.f32 [%r8], %f0;
    bar.sync 0;

    // Apply partial NeoX RoPE on channels 0..64 (threads 0..31 update pairs (i, i+32))
    setp.lt.u32 %p3, %r2, 32;
    @!%p3 bra ROPE_DONE;
    ld.param.u32 %r9, [p_pos];
    shl.b32 %r9, %r9, 5; add.u32 %r9, %r9, %r2; // pos * 32 + i
    mul.wide.u32 %rd5, %r9, 4;
    ld.param.u64 %rd6, [p_cos]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f5, [%rd6];
    ld.param.u64 %rd6, [p_sin]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f6, [%rd6];
    ld.shared.f32 %f7, [%r8+128];  // x1 = sm_v[i + 32]
    mul.f32 %f8, %f0, %f5; neg.f32 %f9, %f7; fma.rn.f32 %f8, %f9, %f6, %f8;
    mul.f32 %f9, %f0, %f6; fma.rn.f32 %f9, %f7, %f5, %f9;
    st.shared.f32 [%r8], %f8;
    st.shared.f32 [%r8+128], %f9;
ROPE_DONE:
    bar.sync 0;
    ld.shared.f32 %f0, [%r8];
    @!%p1 bra ST_KV;
    shl.b32 %r6, %r1, 8; add.u32 %r6, %r6, %r2;
    mul.wide.u32 %rd4, %r6, 4;
    ld.param.u64 %rd5, [p_qout]; add.u64 %rd5, %rd5, %rd4;
    st.global.f32 [%rd5], %f0;
    ret;
ST_KV:
    cvt.rn.f16.f32 %h0, %f0;
    ld.param.u64 %rd1, [p_v]; add.u64 %rd1, %rd1, %rd2;
    ld.global.f32 %f7, [%rd1];
    cvt.rn.f16.f32 %h1, %f7;
    ld.param.u32 %r9, [p_pos];
    shl.b32 %r9, %r9, 9; add.u32 %r9, %r9, %r6; // pos * 512 + kh * 256 + tid
    mul.wide.u32 %rd5, %r9, 2;
    ld.param.u64 %rd6, [p_kc]; add.u64 %rd6, %rd6, %rd5; st.global.u16 [%rd6], %h0;
    ld.param.u64 %rd6, [p_vc]; add.u64 %rd6, %rd6, %rd5; st.global.u16 [%rd6], %h1;
    ret;
}

// 16. q4_qsa_attn_f16_hd256(q, q_full, kc, vc, out, sel_idx, n_att)
// Specialized for n_heads=16, n_kv_heads=2 (kv_group=8), head_dim=256, kv_dim=512, scale=0.0625.
// If sel_idx == 0: dense causal over t in 0..n_att. Else: sparse over t = sel_idx[0..n_att].
// Applies sigmoid(q_full[h*512 + 256 + i]) output gate in epilogue!
// Launch: grid=(16), block=128 (4 warps; each lane holds 8 floats = 2 x v4.f32).
.visible .entry q4_qsa_attn_f16_hd256(
    .param .u64 p_q,
    .param .u64 p_qfull,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_out,
    .param .u64 p_sel,
    .param .u32 p_natt
) {
    .shared .align 16 .f32 sm_m[4];
    .shared .align 16 .f32 sm_l[4];
    .shared .align 16 .f32 sm_acc[1024]; // 4 warps * 256 floats = 4096B
    .reg .pred %p<5>;
    .reg .b16 %h<8>;
    .reg .b32 %r<16>;
    .reg .f32 %q<8>;
    .reg .f32 %a<8>;
    .reg .f32 %f<18>;
    .reg .b64 %rd<12>;

    mov.u32 %r1, %ctaid.x;         // h 0..15
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;          // lane
    shr.u32 %r4, %r2, 5;           // warp 0..3
    shl.b32 %r5, %r3, 2;           // lane * 4 (0..124; second chunk at +128)

    ld.param.u64 %rd1, [p_q];
    shl.b32 %r6, %r1, 8; add.u32 %r6, %r6, %r5;
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd5, %rd1, %rd5;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%rd5];
    ld.global.nc.v4.f32 {%q4, %q5, %q6, %q7}, [%rd5+512];
    mov.f32 %f0, 0f3d800000;       // 0.0625 = 1/sqrt(256)
    mul.f32 %q0, %q0, %f0; mul.f32 %q1, %q1, %f0; mul.f32 %q2, %q2, %f0; mul.f32 %q3, %q3, %f0;
    mul.f32 %q4, %q4, %f0; mul.f32 %q5, %q5, %f0; mul.f32 %q6, %q6, %f0; mul.f32 %q7, %q7, %f0;

    // kvh_off = (h >> 3) * 256 + lane * 4
    shr.u32 %r7, %r1, 3;
    shl.b32 %r7, %r7, 8;
    add.u32 %r7, %r7, %r5;

    ld.param.u64 %rd2, [p_kc];
    ld.param.u64 %rd3, [p_vc];
    ld.param.u64 %rd6, [p_sel];
    ld.param.u32 %r8, [p_natt];
    setp.ne.u64 %p4, %rd6, 0;

    mov.f32 %f1, 0fff800000;       // m = -inf
    mov.f32 %f2, 0.0;              // l = 0
    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;

    mov.u32 %r9, %r4;              // idx = warp
TL:
    setp.ge.u32 %p1, %r9, %r8;
    @%p1 bra TD;
    mov.u32 %r10, %r9;
    @!%p4 bra GOT_T;
    mul.wide.u32 %rd7, %r9, 4; add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u32 %r10, [%rd7];
GOT_T:
    shl.b32 %r11, %r10, 9; add.u32 %r11, %r11, %r7; // t * 512 + kvh_off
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

    add.u32 %r9, %r9, 4;
    bra TL;
TD:
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra SK_ML;
    shl.b32 %r12, %r4, 2;
    mov.u32 %r13, sm_m; add.u32 %r13, %r13, %r12; st.shared.f32 [%r13], %f1;
    mov.u32 %r13, sm_l; add.u32 %r13, %r13, %r12; st.shared.f32 [%r13], %f2;
SK_ML:
    shl.b32 %r12, %r4, 8; add.u32 %r12, %r12, %r5; shl.b32 %r12, %r12, 2;
    mov.u32 %r13, sm_acc; add.u32 %r13, %r13, %r12;
    st.shared.v4.f32 [%r13], {%a0, %a1, %a2, %a3};
    st.shared.v4.f32 [%r13+512], {%a4, %a5, %a6, %a7};
    bar.sync 0;

    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra EXIT;

    ld.shared.f32 %f3, [sm_m+0]; ld.shared.f32 %f4, [sm_m+4];
    ld.shared.f32 %f5, [sm_m+8]; ld.shared.f32 %f6, [sm_m+12];
    max.f32 %f7, %f3, %f4; max.f32 %f8, %f5, %f6; max.f32 %f7, %f7, %f8;

    ld.shared.f32 %f12, [sm_l+0]; ld.shared.f32 %f13, [sm_l+4];
    ld.shared.f32 %f14, [sm_l+8]; ld.shared.f32 %f15, [sm_l+12];
    sub.f32 %f3, %f3, %f7; mul.f32 %f3, %f3, 0f3fb8aa3b; ex2.approx.f32 %f3, %f3; setp.eq.f32 %p3, %f12, 0.0; @%p3 mov.f32 %f3, 0.0;
    sub.f32 %f4, %f4, %f7; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4; setp.eq.f32 %p3, %f13, 0.0; @%p3 mov.f32 %f4, 0.0;
    sub.f32 %f5, %f5, %f7; mul.f32 %f5, %f5, 0f3fb8aa3b; ex2.approx.f32 %f5, %f5; setp.eq.f32 %p3, %f14, 0.0; @%p3 mov.f32 %f5, 0.0;
    sub.f32 %f6, %f6, %f7; mul.f32 %f6, %f6, 0f3fb8aa3b; ex2.approx.f32 %f6, %f6; setp.eq.f32 %p3, %f15, 0.0; @%p3 mov.f32 %f6, 0.0;

    mul.f32 %f16, %f12, %f3;
    fma.rn.f32 %f16, %f13, %f4, %f16;
    fma.rn.f32 %f16, %f14, %f5, %f16;
    fma.rn.f32 %f16, %f15, %f6, %f16;
    rcp.rn.f32 %f17, %f16; setp.eq.f32 %p3, %f16, 0.0; @%p3 mov.f32 %f17, 0.0;

    mul.f32 %a0, %a0, %f3; mul.f32 %a1, %a1, %f3; mul.f32 %a2, %a2, %f3; mul.f32 %a3, %a3, %f3;
    mul.f32 %a4, %a4, %f3; mul.f32 %a5, %a5, %f3; mul.f32 %a6, %a6, %f3; mul.f32 %a7, %a7, %f3;

    shl.b32 %r12, %r5, 2; mov.u32 %r13, sm_acc; add.u32 %r13, %r13, %r12;
    ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%r13+1024];
    fma.rn.f32 %a0, %q0, %f4, %a0; fma.rn.f32 %a1, %q1, %f4, %a1; fma.rn.f32 %a2, %q2, %f4, %a2; fma.rn.f32 %a3, %q3, %f4, %a3;
    ld.shared.v4.f32 {%q4, %q5, %q6, %q7}, [%r13+1536];
    fma.rn.f32 %a4, %q4, %f4, %a4; fma.rn.f32 %a5, %q5, %f4, %a5; fma.rn.f32 %a6, %q6, %f4, %a6; fma.rn.f32 %a7, %q7, %f4, %a7;

    ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%r13+2048];
    fma.rn.f32 %a0, %q0, %f5, %a0; fma.rn.f32 %a1, %q1, %f5, %a1; fma.rn.f32 %a2, %q2, %f5, %a2; fma.rn.f32 %a3, %q3, %f5, %a3;
    ld.shared.v4.f32 {%q4, %q5, %q6, %q7}, [%r13+2560];
    fma.rn.f32 %a4, %q4, %f5, %a4; fma.rn.f32 %a5, %q5, %f5, %a5; fma.rn.f32 %a6, %q6, %f5, %a6; fma.rn.f32 %a7, %q7, %f5, %a7;

    ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%r13+3072];
    fma.rn.f32 %a0, %q0, %f6, %a0; fma.rn.f32 %a1, %q1, %f6, %a1; fma.rn.f32 %a2, %q2, %f6, %a2; fma.rn.f32 %a3, %q3, %f6, %a3;
    ld.shared.v4.f32 {%q4, %q5, %q6, %q7}, [%r13+3584];
    fma.rn.f32 %a4, %q4, %f6, %a4; fma.rn.f32 %a5, %q5, %f6, %a5; fma.rn.f32 %a6, %q6, %f6, %a6; fma.rn.f32 %a7, %q7, %f6, %a7;

    // Multiply by inv_l * sigmoid(gate[h*512 + 256 + i])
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
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd4, %rd4, %rd5;
    st.global.v4.f32 [%rd4], {%a0, %a1, %a2, %a3};
    st.global.v4.f32 [%rd4+512], {%a4, %a5, %a6, %a7};
EXIT:
    ret;
}

// 17. q4_idx_pool_update(k_raw, acc, pooled_k, k_norm, cos, sin, pos, eps)
// Updates 4-token pooled QSA indexer key cache (idx_head_dim=128, kpool=4, rope_dim=64).
// Launch: grid=(1), block=128.
.visible .entry q4_idx_pool_update(
    .param .u64 p_kraw,
    .param .u64 p_acc,
    .param .u64 p_pool,
    .param .u64 p_kn,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_pos,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm_v[128];
    .shared .align 4 .f32 sm_ss[4];
    .reg .pred %p<4>;
    .reg .b16 %h0;
    .reg .b32 %r<8>;
    .reg .f32 %f<10>;
    .reg .b64 %rd<7>;

    mov.u32 %r1, %tid.x;           // 0..127
    ld.param.u32 %r2, [p_pos];
    and.b32 %r3, %r2, 3;           // pos % 4
    mul.wide.u32 %rd1, %r1, 4;
    ld.param.u64 %rd2, [p_kraw]; add.u64 %rd2, %rd2, %rd1;
    ld.param.u64 %rd3, [p_acc];  add.u64 %rd3, %rd3, %rd1;
    ld.global.f32 %f0, [%rd2];
    setp.eq.u32 %p1, %r3, 0;
    @%p1 bra ST_ACC;
    ld.global.f32 %f1, [%rd3];
    add.f32 %f0, %f0, %f1;
ST_ACC:
    st.global.f32 [%rd3], %f0;
    setp.ne.u32 %p2, %r3, 3;
    @%p2 bra DONE;

    mul.f32 %f0, %f0, 0f3e800000;  // / 4.0
    mul.f32 %f1, %f0, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    and.b32 %r4, %r1, 31; shr.u32 %r5, %r1, 5;
    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra B1;
    shl.b32 %r6, %r5, 2; mov.u32 %r7, sm_ss; add.u32 %r7, %r7, %r6;
    st.shared.f32 [%r7], %f1;
B1:
    bar.sync 0;
    ld.shared.f32 %f1, [sm_ss+0];
    ld.shared.f32 %f2, [sm_ss+4];  add.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_ss+8];  add.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_ss+12]; add.f32 %f1, %f1, %f2;
    ld.param.f32 %f3, [p_eps];
    mul.f32 %f1, %f1, 0f3c000000;  // / 128.0
    add.f32 %f1, %f1, %f3; sqrt.rn.f32 %f1, %f1; rcp.rn.f32 %f1, %f1;

    ld.param.u64 %rd4, [p_kn]; add.u64 %rd4, %rd4, %rd1;
    ld.global.nc.f32 %f4, [%rd4];
    mul.f32 %f0, %f0, %f1; mul.f32 %f0, %f0, %f4;
    shl.b32 %r6, %r1, 2; mov.u32 %r7, sm_v; add.u32 %r7, %r7, %r6;
    st.shared.f32 [%r7], %f0;
    bar.sync 0;

    setp.lt.u32 %p3, %r1, 32;
    @!%p3 bra B2;
    sub.u32 %r4, %r2, 3;           // first_pos = pos - 3
    shl.b32 %r4, %r4, 5; add.u32 %r4, %r4, %r1;
    mul.wide.u32 %rd5, %r4, 4;
    ld.param.u64 %rd6, [p_cos]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f5, [%rd6];
    ld.param.u64 %rd6, [p_sin]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f6, [%rd6];
    ld.shared.f32 %f7, [%r7+128];
    mul.f32 %f8, %f0, %f5; neg.f32 %f9, %f7; fma.rn.f32 %f8, %f9, %f6, %f8;
    mul.f32 %f9, %f0, %f6; fma.rn.f32 %f9, %f7, %f5, %f9;
    st.shared.f32 [%r7], %f8;
    st.shared.f32 [%r7+128], %f9;
B2:
    bar.sync 0;
    ld.shared.f32 %f0, [%r7];
    cvt.rn.f16.f32 %h0, %f0;
    shr.u32 %r4, %r2, 2;           // pool_idx = pos / 4
    shl.b32 %r4, %r4, 7; add.u32 %r4, %r4, %r1;
    mul.wide.u32 %rd5, %r4, 2;
    ld.param.u64 %rd6, [p_pool]; add.u64 %rd6, %rd6, %rd5;
    st.global.u16 [%rd6], %h0;
DONE:
    ret;
}

// 18. q4_router_top8_softmax(logits, out_idx, out_w)
// Exact 256-expert softmax -> top-8 selection (tie-break lower index) -> renorm (clamp 2^-14).
// Launch: grid=(1), block=256.
.visible .entry q4_router_top8_softmax(
    .param .u64 p_logits,
    .param .u64 p_idx,
    .param .u64 p_w
) {
    .shared .align 4 .f32 sm_p[256];
    .shared .align 4 .f32 sm_v[8];
    .shared .align 4 .u32 sm_i[8];
    .shared .align 4 .u32 sm_ti[8];
    .shared .align 4 .f32 sm_tw[8];
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<5>;

    mov.u32 %r1, %tid.x;           // 0..255
    and.b32 %r2, %r1, 31;          // lane
    shr.u32 %r3, %r1, 5;           // warp 0..7
    ld.param.u64 %rd1, [p_logits];
    mul.wide.u32 %rd2, %r1, 4; add.u64 %rd2, %rd1, %rd2;
    ld.global.f32 %f0, [%rd2];

    // Max reduction
    mov.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    setp.eq.u32 %p1, %r2, 0;
    @!%p1 bra M_BAR;
    shl.b32 %r4, %r3, 2; mov.u32 %r5, sm_v; add.u32 %r5, %r5, %r4; st.shared.f32 [%r5], %f1;
M_BAR:
    bar.sync 0;
    ld.shared.f32 %f1, [sm_v+0];
    ld.shared.f32 %f2, [sm_v+4];  max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_v+8];  max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_v+12]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_v+16]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_v+20]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_v+24]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [sm_v+28]; max.f32 %f1, %f1, %f2;

    // Exp + sum
    sub.f32 %f0, %f0, %f1;
    mul.f32 %f0, %f0, 0f3fb8aa3b;
    ex2.approx.f32 %f0, %f0;
    mov.f32 %f3, %f0;
    shfl.sync.bfly.b32 %f2, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  8, 31, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  4, 31, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  2, 31, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  1, 31, 0xffffffff; add.f32 %f3, %f3, %f2;
    bar.sync 0;
    @!%p1 bra S_BAR;
    shl.b32 %r4, %r3, 2; mov.u32 %r5, sm_v; add.u32 %r5, %r5, %r4; st.shared.f32 [%r5], %f3;
S_BAR:
    bar.sync 0;
    ld.shared.f32 %f3, [sm_v+0];
    ld.shared.f32 %f2, [sm_v+4];  add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [sm_v+8];  add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [sm_v+12]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [sm_v+16]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [sm_v+20]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [sm_v+24]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [sm_v+28]; add.f32 %f3, %f3, %f2;
    rcp.rn.f32 %f3, %f3;
    mul.f32 %f0, %f0, %f3;
    shl.b32 %r6, %r1, 2; mov.u32 %r7, sm_p; add.u32 %r7, %r7, %r6;
    st.shared.f32 [%r7], %f0;
    bar.sync 0;

    // 8 rounds of parallel argmax (tie-break: prefer lower expert index)
    mov.u32 %r8, 0;
K_LOOP:
    setp.ge.u32 %p2, %r8, 8;
    @%p2 bra NORM_OUT;
    ld.shared.f32 %f4, [%r7];
    mov.u32 %r9, %r1;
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

    @!%p1 bra K_B1;
    shl.b32 %r4, %r3, 2;
    mov.u32 %r5, sm_v; add.u32 %r5, %r5, %r4; st.shared.f32 [%r5], %f4;
    mov.u32 %r5, sm_i; add.u32 %r5, %r5, %r4; st.shared.u32 [%r5], %r9;
K_B1:
    bar.sync 0;
    setp.eq.u32 %p2, %r1, 0;
    @!%p2 bra K_B2;
    ld.shared.f32 %f4, [sm_v+0]; ld.shared.u32 %r9, [sm_i+0];
    mov.u32 %r11, 4;
KL2:
    setp.ge.u32 %p2, %r11, 32; @%p2 bra KL2_D;
    mov.u32 %r5, sm_v; add.u32 %r5, %r5, %r11; ld.shared.f32 %f5, [%r5];
    mov.u32 %r5, sm_i; add.u32 %r5, %r5, %r11; ld.shared.u32 %r10, [%r5];
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; @%p3 setp.lt.u32 %p2, %r10, %r9;
    @%p2 mov.f32 %f4, %f5; @%p2 mov.u32 %r9, %r10;
    add.u32 %r11, %r11, 4; bra KL2;
KL2_D:
    shl.b32 %r4, %r8, 2;
    mov.u32 %r5, sm_ti; add.u32 %r5, %r5, %r4; st.shared.u32 [%r5], %r9;
    mov.u32 %r5, sm_tw; add.u32 %r5, %r5, %r4; st.shared.f32 [%r5], %f4;
    shl.b32 %r4, %r9, 2;
    mov.u32 %r5, sm_p; add.u32 %r5, %r5, %r4; st.shared.f32 [%r5], 0fff800000;
K_B2:
    bar.sync 0;
    add.u32 %r8, %r8, 1;
    bra K_LOOP;

NORM_OUT:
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
    max.f32 %f6, %f6, 0f38800000;  // clamp f16 min normal 2^-14
    rcp.rn.f32 %f6, %f6;
    shl.b32 %r4, %r1, 2;
    mov.u32 %r5, sm_ti; add.u32 %r5, %r5, %r4; ld.shared.u32 %r9, [%r5];
    mov.u32 %r5, sm_tw; add.u32 %r5, %r5, %r4; ld.shared.f32 %f7, [%r5];
    mul.f32 %f7, %f7, %f6;
    mul.wide.u32 %rd2, %r1, 4;
    ld.param.u64 %rd3, [p_idx]; add.u64 %rd3, %rd3, %rd2; st.global.u32 [%rd3], %r9;
    ld.param.u64 %rd4, [p_w];   add.u64 %rd4, %rd4, %rd2; st.global.f32 [%rd4], %f7;
EXIT:
    ret;
}

// 19. q4_idx_score_pools(q_raw, q_norm, pooled_k, cos, sin, scores, pos, n_pool, eps)
// Norms + partial-RoPEs 4 indexer Q heads [4, 128] in shared memory, scores n_pool F16 pools:
// scores[b] = sum_{h=0..3} max(0, dot(q[h], pooled_k[b])) / sqrt(128).
// Launch: grid=((n_pool + 3) / 4), block=128 (4 warps = 4 pools per CTA).
.visible .entry q4_idx_score_pools(
    .param .u64 p_qraw,
    .param .u64 p_qn,
    .param .u64 p_pool,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_scores,
    .param .u32 p_pos,
    .param .u32 p_npool,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 sm_q[512]; // 4 heads * 128 floats
    .reg .pred %p<3>;
    .reg .b16 %h<4>;
    .reg .b32 %r<12>;
    .reg .f32 %f<16>;
    .reg .b64 %rd<9>;

    mov.u32 %r1, %tid.x;           // 0..127
    and.b32 %r2, %r1, 31;          // lane
    shr.u32 %r3, %r1, 5;           // warp 0..3 -> doubles as Q head during setup!
    shl.b32 %r4, %r2, 2;           // lane * 4

    // Load + RMSNorm Q head h = warp (4 floats/lane)
    shl.b32 %r5, %r3, 7; add.u32 %r5, %r5, %r4;
    mul.wide.u32 %rd1, %r5, 4;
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
    shl.b32 %r6, %r5, 2; mov.u32 %r7, sm_q; add.u32 %r7, %r7, %r6;
    st.shared.v4.f32 [%r7], {%f0, %f1, %f2, %f3};
    bar.sync 0;

    // Partial NeoX RoPE (pairs i, i+32 for i=0..31) — 1 warp per head!
    ld.param.u32 %r8, [p_pos];
    shl.b32 %r8, %r8, 5; add.u32 %r8, %r8, %r2;
    mul.wide.u32 %rd5, %r8, 4;
    ld.param.u64 %rd6, [p_cos]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f11, [%rd6];
    ld.param.u64 %rd6, [p_sin]; add.u64 %rd6, %rd6, %rd5; ld.global.nc.f32 %f12, [%rd6];
    shl.b32 %r9, %r3, 7; add.u32 %r9, %r9, %r2; shl.b32 %r9, %r9, 2;
    mov.u32 %r10, sm_q; add.u32 %r10, %r10, %r9;
    ld.shared.f32 %f13, [%r10];
    ld.shared.f32 %f14, [%r10+128];
    mul.f32 %f15, %f13, %f11; neg.f32 %f6, %f14; fma.rn.f32 %f15, %f6, %f12, %f15;
    mul.f32 %f6, %f13, %f12; fma.rn.f32 %f6, %f14, %f11, %f6;
    st.shared.f32 [%r10], %f15;
    st.shared.f32 [%r10+128], %f6;
    bar.sync 0;

    // Score pool b = ctaid * 4 + warp
    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r3;
    ld.param.u32 %r9, [p_npool];
    setp.ge.u32 %p1, %r8, %r9;
    @%p1 bra DONE;
    shl.b32 %r10, %r8, 7; add.u32 %r10, %r10, %r4;
    mul.wide.u32 %rd7, %r10, 2;
    ld.param.u64 %rd8, [p_pool]; add.u64 %rd8, %rd8, %rd7;
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd8];
    mov.b32 {%h0, %h1}, %r10; mov.b32 {%h2, %h3}, %r11;
    cvt.f32.f16 %f0, %h0; cvt.f32.f16 %f1, %h1; cvt.f32.f16 %f2, %h2; cvt.f32.f16 %f3, %h3;

    shl.b32 %r6, %r4, 2; mov.u32 %r7, sm_q; add.u32 %r7, %r7, %r6;
    mov.f32 %f15, 0.0;
    mov.u32 %r11, 0;
HL:
    setp.ge.u32 %p2, %r11, 4; @%p2 bra HD;
    ld.shared.v4.f32 {%f7, %f8, %f9, %f10}, [%r7];
    mul.f32 %f4, %f0, %f7; fma.rn.f32 %f4, %f1, %f8, %f4; fma.rn.f32 %f4, %f2, %f9, %f4; fma.rn.f32 %f4, %f3, %f10, %f4;
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; add.f32 %f4, %f4, %f5;
    max.f32 %f4, %f4, 0.0;
    add.f32 %f15, %f15, %f4;
    add.u32 %r7, %r7, 512;
    add.u32 %r11, %r11, 1;
    bra HL;
HD:
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra DONE;
    mul.f32 %f15, %f15, 0f3db504f3; // / sqrt(128)
    mul.wide.u32 %rd7, %r8, 4;
    ld.param.u64 %rd8, [p_scores]; add.u64 %rd8, %rd8, %rd7;
    st.global.f32 [%rd8], %f15;
DONE:
    ret;
}
"""


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def _silu(x: float) -> float:
    return x * _sigmoid(x)


def _softplus(x: float) -> float:
    return x if x > 20.0 else math.log1p(math.exp(x))


def _rmsnorm(x: list[float], w: list[float], eps: float) -> list[float]:
    inv = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [x[i] * inv * w[i] for i in range(len(x))]


def _get_scale_min_k4(j: int, sc: bytes) -> tuple[int, int]:
    if j < 4:
        return sc[j] & 63, sc[j + 4] & 63
    return (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)


def _dequant_q4k_row(raw: bytes, n_sb: int) -> list[float]:
    out = []
    for sb in range(n_sb):
        blk = raw[sb * 144 : (sb + 1) * 144]
        d = struct.unpack_from("<e", blk, 0)[0]
        dmin = struct.unpack_from("<e", blk, 2)[0]
        sc = blk[4:16]
        qs = blk[16:144]
        for j in range(4):
            sc1, m1 = _get_scale_min_k4(2 * j, sc)
            sc2, m2 = _get_scale_min_k4(2 * j + 1, sc)
            d1, min1 = d * sc1, dmin * m1
            d2, min2 = d * sc2, dmin * m2
            q = qs[j * 32 : (j + 1) * 32]
            out.extend(d1 * (b & 0xF) - min1 for b in q)
            out.extend(d2 * (b >> 4) - min2 for b in q)
    return out


def _quant_q8_0(x: list[float]) -> tuple[bytes, bytes, list[float]]:
    nb = len(x) // 32
    qs = bytearray()
    ds = []
    dq = []
    for b in range(nb):
        sl = x[b * 32 : (b + 1) * 32]
        am = max(abs(v) for v in sl)
        d = am / 127.0
        inv = 127.0 / am if am > 0.0 else 0.0
        ds.append(d)
        for v in sl:
            q = max(-127, min(127, int(round(v * inv))))
            qs.append(q & 0xFF)
            dq.append(q * d)
    return bytes(qs), struct.pack(f"<{nb}f", *ds), dq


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
        chk(cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(max(4, nbytes))), f"alloc {nbytes}")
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

    rng = random.Random(1337)
    eps = 1e-6

    # 1. q4_init_hc
    dim = 2048
    emb = list(struct.unpack(f"<{dim}f", struct.pack(f"<{dim}f", *(rng.uniform(-1, 1) for _ in range(dim)))))
    d_emb, d_res = dalloc(dim * 4), dalloc(4 * dim * 4)
    h2d(d_emb, struct.pack(f"<{dim}f", *emb))
    launch(get_fn("q4_init_hc"), dim // 128, 128, d_emb, d_res, ctypes.c_uint32(dim))
    chk(cu.cuCtxSynchronize(), "q4_init_hc")
    got = struct.unpack(f"<{4*dim}f", d2h(d_res, 4 * dim * 4))
    assert list(got) == emb * 4
    print("[OK] q4_init_hc")

    # 2. matvec_q8_0_dp4a_k8 (512 x 256)
    nr = 512
    wqs = [rng.randint(-127, 127) for _ in range(nr * 256)]
    wds_b = b"".join(struct.pack("<e", rng.uniform(0.002, 0.05)) for _ in range(nr * 8))
    wds = list(struct.unpack(f"<{nr*8}e", wds_b))
    x256 = [rng.uniform(-2, 2) for _ in range(256)]
    xqs_b, xds_b, xdq = _quant_q8_0(x256)
    dwq, dwd, dxq, dxd, dout = dalloc(len(wqs)), dalloc(len(wds_b)), dalloc(256), dalloc(32), dalloc(nr * 4)
    h2d(dwq, struct.pack(f"<{len(wqs)}b", *wqs)); h2d(dwd, wds_b); h2d(dxq, xqs_b); h2d(dxd, xds_b)
    launch(get_fn("matvec_q8_0_dp4a_k8"), nr // 8, 128, dwq, dwd, dxq, dxd, dout, ctypes.c_uint32(nr))
    chk(cu.cuCtxSynchronize(), "k8")
    got = struct.unpack(f"<{nr}f", d2h(dout, nr * 4))
    err = max(abs(got[r] - sum(wds[r * 8 + i // 32] * wqs[r * 256 + i] * xdq[i] for i in range(256))) for r in range(nr))
    assert err < 1e-4, f"k8 err={err}"
    print(f"[OK] matvec_q8_0_dp4a_k8 (err={err:.2e})")

    # 3. matvec_f32 & matvec_bf16
    nr, cols = 64, 512
    wf = [rng.uniform(-1, 1) for _ in range(nr * cols)]
    xf = [rng.uniform(-1, 1) for _ in range(cols)]
    dwf, dxf, dof = dalloc(nr * cols * 4), dalloc(cols * 4), dalloc(nr * 4)
    h2d(dwf, struct.pack(f"<{nr*cols}f", *wf)); h2d(dxf, struct.pack(f"<{cols}f", *xf))
    launch(get_fn("matvec_f32"), nr // 4, 128, dwf, dxf, dof, ctypes.c_uint32(nr), ctypes.c_uint32(cols))
    chk(cu.cuCtxSynchronize(), "mv_f32")
    got = struct.unpack(f"<{nr}f", d2h(dof, nr * 4))
    err = max(abs(got[r] - sum(wf[r * cols + c] * xf[c] for c in range(cols))) for r in range(nr))
    assert err < 1e-4, f"f32 err={err}"
    print(f"[OK] matvec_f32 (err={err:.2e})")

    wb_u16 = [struct.unpack("<I", struct.pack("<f", v))[0] >> 16 for v in wf]
    wb_f = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in wb_u16]
    dwb = dalloc(nr * cols * 2)
    h2d(dwb, struct.pack(f"<{nr*cols}H", *wb_u16))
    launch(get_fn("matvec_bf16"), nr // 4, 128, dwb, dxf, dof, ctypes.c_uint32(nr), ctypes.c_uint32(cols))
    chk(cu.cuCtxSynchronize(), "mv_bf16")
    got = struct.unpack(f"<{nr}f", d2h(dof, nr * 4))
    err = max(abs(got[r] - sum(wb_f[r * cols + c] * xf[c] for c in range(cols))) for r in range(nr))
    assert err < 1e-4, f"bf16 err={err}"
    print(f"[OK] matvec_bf16 (err={err:.2e})")

    # 4. matvec_q4_k_moe_gu & matvec_q4_k_moe_down_sum
    n_exp, nr_g, n_sb_g = 12, 32, 4  # cols = 1024
    estride_g = nr_g * n_sb_g * 144
    raw_g = bytearray()
    for _ in range(n_exp * nr_g * n_sb_g):
        raw_g += struct.pack("<ee", rng.uniform(0.001, 0.02), rng.uniform(0.001, 0.02))
        raw_g += bytes(rng.randint(0, 255) for _ in range(12 + 128))
    top_idx = [11, 2, 7, 0, 9, 4, 6, 1]
    top_w = [0.22, 0.18, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07]
    xin = [rng.uniform(-1.5, 1.5) for _ in range(n_sb_g * 256)]
    xq_b, xd_b, xdq = _quant_q8_0(xin)
    dex, dti, dtw, dxq, dxd, dog = (
        dalloc(len(raw_g)), dalloc(32), dalloc(32), dalloc(len(xq_b)), dalloc(len(xd_b)), dalloc(8 * nr_g * 4)
    )
    h2d(dex, bytes(raw_g)); h2d(dti, struct.pack("<8I", *top_idx)); h2d(dtw, struct.pack("<8f", *top_w))
    h2d(dxq, xq_b); h2d(dxd, xd_b)
    launch(get_fn("matvec_q4_k_moe_gu"), (nr_g // 4) * 8, 128, dex, ctypes.c_uint64(estride_g), dti, dxq, dxd, dog, ctypes.c_uint32(nr_g), ctypes.c_uint32(n_sb_g))
    chk(cu.cuCtxSynchronize(), "q4k_gu")
    got = struct.unpack(f"<{8*nr_g}f", d2h(dog, 8 * nr_g * 4))
    max_e = 0.0
    for sl, eid in enumerate(top_idx):
        for r in range(nr_g):
            off = eid * estride_g + r * n_sb_g * 144
            wrow = _dequant_q4k_row(raw_g[off : off + n_sb_g * 144], n_sb_g)
            ref = sum(wrow[i] * xdq[i] for i in range(len(xdq)))
            max_e = max(max_e, abs(got[sl * nr_g + r] - ref))
    assert max_e < 1e-3, f"q4k_gu err={max_e}"
    print(f"[OK] matvec_q4_k_moe_gu (err={max_e:.2e})")

    # down_sum: 8 distinct slot inputs
    n_sb_d, nr_d = 2, 64  # cols = 512
    estride_d = nr_d * n_sb_d * 144
    raw_d = bytearray()
    for _ in range(n_exp * nr_d * n_sb_d):
        raw_d += struct.pack("<ee", rng.uniform(0.001, 0.02), rng.uniform(0.001, 0.02))
        raw_d += bytes(rng.randint(0, 255) for _ in range(12 + 128))
    xq_all, xd_all, xdq_all = bytearray(), bytearray(), []
    for _ in range(8):
        xs = [rng.uniform(-1.5, 1.5) for _ in range(n_sb_d * 256)]
        qb, db, dq = _quant_q8_0(xs)
        xq_all += qb; xd_all += db; xdq_all.append(dq)
    dexd, dxqd, dxdd, dod = dalloc(len(raw_d)), dalloc(len(xq_all)), dalloc(len(xd_all)), dalloc(nr_d * 4)
    h2d(dexd, bytes(raw_d)); h2d(dxqd, bytes(xq_all)); h2d(dxdd, bytes(xd_all))
    launch(get_fn("matvec_q4_k_moe_down_sum"), nr_d // 4, 128, dexd, ctypes.c_uint64(estride_d), dti, dtw, dxqd, dxdd, dod, ctypes.c_uint32(nr_d), ctypes.c_uint32(n_sb_d))
    chk(cu.cuCtxSynchronize(), "q4k_down")
    got = struct.unpack(f"<{nr_d}f", d2h(dod, nr_d * 4))
    max_e = 0.0
    for r in range(nr_d):
        ref = 0.0
        for sl, eid in enumerate(top_idx):
            off = eid * estride_d + r * n_sb_d * 144
            wrow = _dequant_q4k_row(raw_d[off : off + n_sb_d * 144], n_sb_d)
            ref += top_w[sl] * sum(wrow[i] * xdq_all[sl][i] for i in range(512))
        max_e = max(max_e, abs(got[r] - ref))
    assert max_e < 1e-3, f"q4k_down err={max_e}"
    print(f"[OK] matvec_q4_k_moe_down_sum (err={max_e:.2e})")

    # 5. HC kernels: q4_hc_norm_quant, q4_scale_silu_quant, q4_hc_pre_mix_quant, q4_hc_combine
    hc_x = [rng.uniform(-2, 2) for _ in range(4 * dim)]
    hc_w = [rng.uniform(0.5, 1.5) for _ in range(4 * dim)]
    hc_g = [rng.uniform(-3, 3) for _ in range(4 * dim)]
    dx, dw, dxn, dqs, dds, dg, dcur, dsys = (
        dalloc(4 * dim * 4), dalloc(4 * dim * 4), dalloc(4 * dim * 4), dalloc(4 * dim),
        dalloc(4 * (dim // 32) * 4), dalloc(4 * dim * 4), dalloc(dim * 4), dalloc(dim * 4)
    )
    h2d(dx, struct.pack(f"<{4*dim}f", *hc_x)); h2d(dw, struct.pack(f"<{4*dim}f", *hc_w)); h2d(dg, struct.pack(f"<{4*dim}f", *hc_g))
    launch(get_fn("q4_hc_norm_quant"), 4, 256, dx, dw, dxn, dqs, dds, ctypes.c_uint32(dim), ctypes.c_float(eps))
    launch(get_fn("q4_hc_pre_mix_quant"), (dim // 32) // 4, 128, dxn, dg, dcur, dqs, dds, dsys, ctypes.c_uint32(dim))
    chk(cu.cuCtxSynchronize(), "hc_mix")
    ref_xn = []
    for s in range(4):
        ref_xn.extend(_rmsnorm(hc_x[s * dim : (s + 1) * dim], hc_w[s * dim : (s + 1) * dim], eps))
    ref_cur = [0.25 * sum(ref_xn[s * dim + i] * _sigmoid(hc_g[s * dim + i]) for s in range(4)) for i in range(dim)]
    got_cur = struct.unpack(f"<{dim}f", d2h(dcur, dim * 4))
    got_sys = struct.unpack(f"<{dim}f", d2h(dsys, dim * 4))
    assert max(abs(got_cur[i] - ref_cur[i]) for i in range(dim)) < 1e-5
    assert list(got_cur) == list(got_sys)
    lo = [rng.uniform(-4, 4) for _ in range(256)]
    dlo, dlo_o = dalloc(256 * 4), dalloc(256 * 4)
    h2d(dlo, struct.pack("<256f", *lo))
    launch(get_fn("q4_scale_silu_quant"), 2, 128, dlo, dlo_o, dqs, dds, ctypes.c_uint32(8), ctypes.c_float(0.25))
    chk(cu.cuCtxSynchronize(), "scale_silu")
    got_lo = struct.unpack("<256f", d2h(dlo_o, 256 * 4))
    assert max(abs(got_lo[i] - _silu(lo[i] * 0.25)) for i in range(256)) < 1e-5
    bout = [rng.uniform(-1, 1) for _ in range(dim)]
    extra = [rng.uniform(-1, 1) for _ in range(dim)]
    eg = 0.7
    inj = [0.3, -1.2, 2.0, 0.0]
    dbout, dextra, deg, dinj = dalloc(dim * 4), dalloc(dim * 4), dalloc(4), dalloc(16)
    h2d(dbout, struct.pack(f"<{dim}f", *bout)); h2d(dextra, struct.pack(f"<{dim}f", *extra))
    h2d(deg, struct.pack("<f", eg)); h2d(dinj, struct.pack("<4f", *inj))
    launch(get_fn("q4_hc_combine"), dim // 128, 128, dx, dbout, dinj, ctypes.c_float(0.25), dextra, deg, ctypes.c_uint32(dim))
    chk(cu.cuCtxSynchronize(), "hc_combine")
    got_res = struct.unpack(f"<{4*dim}f", d2h(dx, 4 * dim * 4))
    sg = _sigmoid(eg)
    max_e = max(abs(got_res[s * dim + i] - (hc_x[s * dim + i] + (bout[i] + extra[i] * sg) * 2.0 * _sigmoid(inj[s] * 0.25))) for s in range(4) for i in range(dim))
    assert max_e < 1e-5, f"hc_combine err={max_e}"
    print(f"[OK] HC kernels (max err={max_e:.2e})")

    # 6. q4_ple_gate_conv_add (run 4 steps to verify ring buffer & dilation=3)
    hdim = 4 * dim
    pk_w = [rng.uniform(-1, 1) for _ in range(hdim)]
    pv_w = [rng.uniform(-1, 1) for _ in range(dim)]
    wnk = [rng.uniform(0.5, 1.5) for _ in range(hdim)]
    wnq = [rng.uniform(0.5, 1.5) for _ in range(hdim)]
    wnc = [rng.uniform(0.5, 1.5) for _ in range(hdim)]
    wc = [rng.uniform(-0.5, 0.5) for _ in range(hdim * 4)]
    res_ref = [rng.uniform(-1, 1) for _ in range(hdim)]
    hist_ref = [0.0] * (9 * hdim)
    d_pr, d_pk, d_pv, d_wnk, d_wnq, d_wnc, d_wc, d_ph = (
        dalloc(hdim * 4), dalloc(hdim * 4), dalloc(dim * 4), dalloc(hdim * 4),
        dalloc(hdim * 4), dalloc(hdim * 4), dalloc(hdim * 16), dalloc(9 * hdim * 4)
    )
    h2d(d_pr, struct.pack(f"<{hdim}f", *res_ref))
    h2d(d_wnk, struct.pack(f"<{hdim}f", *wnk)); h2d(d_wnq, struct.pack(f"<{hdim}f", *wnq))
    h2d(d_wnc, struct.pack(f"<{hdim}f", *wnc)); h2d(d_wc, struct.pack(f"<{hdim*4}f", *wc))
    h2d(d_ph, b"\x00" * (9 * hdim * 4))
    for step in range(4):
        pk_w = [rng.uniform(-1, 1) for _ in range(hdim)]
        pv_w = [rng.uniform(-1, 1) for _ in range(dim)]
        h2d(d_pk, struct.pack(f"<{hdim}f", *pk_w)); h2d(d_pv, struct.pack(f"<{dim}f", *pv_w))
        launch(get_fn("q4_ple_gate_conv_add"), 4, 256, d_pr, d_pk, d_pv, d_wnk, d_wnq, d_wnc, d_wc, d_ph, ctypes.c_uint32(step % 9), ctypes.c_uint32(dim), ctypes.c_float(eps))
        gated = [0.0] * hdim; normed = [0.0] * hdim
        for s in range(4):
            o = s * dim
            kn = _rmsnorm(pk_w[o:o+dim], wnk[o:o+dim], eps)
            qn = _rmsnorm(res_ref[o:o+dim], wnq[o:o+dim], eps)
            d = sum(kn[i] * qn[i] for i in range(dim)) / math.sqrt(dim)
            sgn = 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)
            g = _sigmoid(sgn * math.sqrt(max(abs(d), 1e-6)))
            gs = [pv_w[i] * g for i in range(dim)]
            gated[o:o+dim] = gs
            normed[o:o+dim] = _rmsnorm(gs, wnc[o:o+dim], eps)
        hp = step % 9
        t0, t1, t2 = hp * hdim, ((hp + 3) % 9) * hdim, ((hp + 6) % 9) * hdim
        for ch in range(hdim):
            acc = wc[ch*4]*hist_ref[t0+ch] + wc[ch*4+1]*hist_ref[t1+ch] + wc[ch*4+2]*hist_ref[t2+ch] + wc[ch*4+3]*normed[ch]
            res_ref[ch] += gated[ch] + _silu(acc)
            hist_ref[t0+ch] = normed[ch]
    chk(cu.cuCtxSynchronize(), "ple")
    got_pr = struct.unpack(f"<{hdim}f", d2h(d_pr, hdim * 4))
    err = max(abs(got_pr[i] - res_ref[i]) for i in range(hdim))
    assert err < 2e-5, f"ple err={err}"
    print(f"[OK] q4_ple_gate_conv_add (4 steps, err={err:.2e})")

    # 7. DeltaNet kernels: q4_gdn_conv_silu + q4_gdn_l2_norm_128 + q4_gdn_step_norm_gate
    cdim = 8192
    cw = [rng.uniform(-0.5, 0.5) for _ in range(cdim * 4)]
    dt_b = [rng.uniform(-1, 1) for _ in range(32)]
    ssm_a = [rng.uniform(-2.0, -0.05) for _ in range(32)]
    snorm = [rng.uniform(0.5, 1.5) for _ in range(128)]
    cs_ref = [0.0] * (cdim * 3)
    st_ref = [0.0] * (32 * 128 * 128)
    dqkv, dcs, dcw, dco, dz, dba, ddt, da, dsn, dst, dso = (
        dalloc(cdim * 4), dalloc(cdim * 12), dalloc(cdim * 16), dalloc(cdim * 4),
        dalloc(4096 * 4), dalloc(64 * 4), dalloc(32 * 4), dalloc(32 * 4),
        dalloc(128 * 4), dalloc(32 * 128 * 128 * 4), dalloc(4096 * 4)
    )
    h2d(dcs, b"\x00" * (cdim * 12)); h2d(dcw, struct.pack(f"<{cdim*4}f", *cw))
    h2d(ddt, struct.pack("<32f", *dt_b)); h2d(da, struct.pack("<32f", *ssm_a))
    h2d(dsn, struct.pack("<128f", *snorm)); h2d(dst, b"\x00" * (32 * 128 * 128 * 4))
    for _ in range(2):
        qkv = [rng.uniform(-1, 1) for _ in range(cdim)]
        z = [rng.uniform(-2, 2) for _ in range(4096)]
        ba = [rng.uniform(-2, 2) for _ in range(64)]
        h2d(dqkv, struct.pack(f"<{cdim}f", *qkv)); h2d(dz, struct.pack("<4096f", *z)); h2d(dba, struct.pack("<64f", *ba))
        launch(get_fn("q4_gdn_conv_silu"), cdim // 128, 128, dqkv, dcs, dcw, dco, ctypes.c_uint32(cdim))
        launch(get_fn("q4_gdn_l2_norm_128"), 32, 32, dco, ctypes.c_uint32(32), ctypes.c_float(eps))
        launch(get_fn("q4_gdn_step_norm_gate"), 32, 128, dco, dz, dba, ddt, da, dsn, dst, dso, ctypes.c_float(eps))
        co = [0.0] * cdim
        for ch in range(cdim):
            s0, s1, s2 = cs_ref[ch*3:ch*3+3]
            cs_ref[ch*3:ch*3+3] = [s1, s2, qkv[ch]]
            co[ch] = _silu(s0*cw[ch*4] + s1*cw[ch*4+1] + s2*cw[ch*4+2] + qkv[ch]*cw[ch*4+3])
        for h in range(32):
            sl = co[h*128:(h+1)*128]
            inv = 1.0 / math.sqrt(sum(v*v for v in sl) + eps)
            co[h*128:(h+1)*128] = [v * inv for v in sl]
        ref_so = [0.0] * 4096
        sc = 1.0 / math.sqrt(128.0)
        for h in range(32):
            hk = h % 16
            qh = co[hk*128:(hk+1)*128]; kh = co[2048+hk*128:2048+(hk+1)*128]; vh = co[4096+h*128:4096+(h+1)*128]
            bv = _sigmoid(ba[h]); dec = math.exp(_softplus(ba[32+h] + dt_b[h]) * ssm_a[h])
            oh = [0.0] * 128
            for j in range(128):
                rb = h * 16384 + j * 128
                row = [st_ref[rb + i] * dec for i in range(128)]
                d = (vh[j] - sum(row[i] * kh[i] for i in range(128))) * bv
                row = [row[i] + d * kh[i] for i in range(128)]
                st_ref[rb:rb+128] = row
                oh[j] = sum(row[i] * qh[i] for i in range(128)) * sc
            oh = _rmsnorm(oh, snorm, eps)
            ref_so[h*128:(h+1)*128] = [oh[j] * _sigmoid(z[h*128+j]) for j in range(128)]
    chk(cu.cuCtxSynchronize(), "gdn")
    got_so = struct.unpack("<4096f", d2h(dso, 4096 * 4))
    err = max(abs(got_so[i] - ref_so[i]) for i in range(4096))
    assert err < 2e-5, f"gdn err={err}"
    print(f"[OK] DeltaNet kernels (2 steps, err={err:.2e})")

    # 8. QSA kernels (norm_rope_kv + attn_f16_hd256 dense & sparse + idx_pool_update + idx_score_pools)
    seq = 12
    half = 32
    cos_t = [math.cos(p / (10000000.0 ** (2 * i / 64.0))) for p in range(seq) for i in range(half)]
    sin_t = [math.sin(p / (10000000.0 ** (2 * i / 64.0))) for p in range(seq) for i in range(half)]
    qn = [rng.uniform(0.5, 1.5) for _ in range(256)]
    kn = [rng.uniform(0.5, 1.5) for _ in range(256)]
    dqf, dk, dv, dqn, dkn, dqo, dkc, dvc, dcos, dsin, dao = (
        dalloc(8192*4), dalloc(512*4), dalloc(512*4), dalloc(256*4), dalloc(256*4),
        dalloc(4096*4), dalloc(seq*512*2), dalloc(seq*512*2), dalloc(len(cos_t)*4), dalloc(len(sin_t)*4), dalloc(4096*4)
    )
    h2d(dqn, struct.pack("<256f", *qn)); h2d(dkn, struct.pack("<256f", *kn))
    h2d(dcos, struct.pack(f"<{len(cos_t)}f", *cos_t)); h2d(dsin, struct.pack(f"<{len(sin_t)}f", *sin_t))
    rkc, rvc = [], []
    last_q, last_g = None, None
    for p in range(seq):
        qf = [rng.uniform(-1, 1) for _ in range(8192)]
        k = [rng.uniform(-1, 1) for _ in range(512)]
        v = [rng.uniform(-1, 1) for _ in range(512)]
        h2d(dqf, struct.pack("<8192f", *qf)); h2d(dk, struct.pack("<512f", *k)); h2d(dv, struct.pack("<512f", *v))
        launch(get_fn("q4_qsa_norm_rope_kv"), 18, 256, dqf, dk, dv, dqn, dkn, dqo, dkc, dvc, dcos, dsin, ctypes.c_uint32(p), ctypes.c_float(eps))
        ql, gl = [], []
        for h in range(16):
            qh = _rmsnorm(qf[h*512:h*512+256], qn, eps)
            for i in range(32):
                c, s = cos_t[p*32+i], sin_t[p*32+i]
                qh[i], qh[i+32] = qh[i]*c - qh[i+32]*s, qh[i]*s + qh[i+32]*c
            ql.extend(qh); gl.extend(qf[h*512+256:(h+1)*512])
        last_q, last_g = ql, gl
        kl = []
        for h in range(2):
            kh = _rmsnorm(k[h*256:(h+1)*256], kn, eps)
            for i in range(32):
                c, s = cos_t[p*32+i], sin_t[p*32+i]
                kh[i], kh[i+32] = kh[i]*c - kh[i+32]*s, kh[i]*s + kh[i+32]*c
            kl.extend(struct.unpack("<e", struct.pack("<e", x))[0] for x in kh)
        rkc.append(kl); rvc.append([struct.unpack("<e", struct.pack("<e", x))[0] for x in v])
    launch(get_fn("q4_qsa_attn_f16_hd256"), 16, 128, dqo, dqf, dkc, dvc, dao, ctypes.c_uint64(0), ctypes.c_uint32(seq))
    chk(cu.cuCtxSynchronize(), "qsa_dense")
    got_ao = struct.unpack("<4096f", d2h(dao, 4096*4))
    max_e = 0.0
    for h in range(16):
        kvh = h // 8
        sc = [sum(last_q[h*256+j] * rkc[t][kvh*256+j] for j in range(256)) * 0.0625 for t in range(seq)]
        mx = max(sc); ex = [math.exp(s - mx) for s in sc]; inv = 1.0 / sum(ex)
        for j in range(256):
            rv = sum(ex[t] * inv * rvc[t][kvh*256+j] for t in range(seq)) * _sigmoid(last_g[h*256+j])
            max_e = max(max_e, abs(got_ao[h*256+j] - rv))
    assert max_e < 1e-3, f"qsa_dense err={max_e}"
    # Sparse selection test
    sel = [0, 3, 5, 8, 11]
    dsel = dalloc(len(sel) * 4); h2d(dsel, struct.pack(f"<{len(sel)}I", *sel))
    launch(get_fn("q4_qsa_attn_f16_hd256"), 16, 128, dqo, dqf, dkc, dvc, dao, dsel, ctypes.c_uint32(len(sel)))
    chk(cu.cuCtxSynchronize(), "qsa_sparse")
    got_sp = struct.unpack("<4096f", d2h(dao, 4096*4))
    max_se = 0.0
    for h in range(16):
        kvh = h // 8
        sc = [sum(last_q[h*256+j] * rkc[t][kvh*256+j] for j in range(256)) * 0.0625 for t in sel]
        mx = max(sc); ex = [math.exp(s - mx) for s in sc]; inv = 1.0 / sum(ex)
        for j in range(256):
            rv = sum(ex[si] * inv * rvc[t][kvh*256+j] for si, t in enumerate(sel)) * _sigmoid(last_g[h*256+j])
            max_se = max(max_se, abs(got_sp[h*256+j] - rv))
    assert max_se < 1e-3, f"qsa_sparse err={max_se}"
    print(f"[OK] QSA norm_rope_kv + attn_hd256 (dense err={max_e:.2e}, sparse err={max_se:.2e})")

    # Indexer pool update + score
    ikn = [rng.uniform(0.5, 1.5) for _ in range(128)]
    iqn = [rng.uniform(0.5, 1.5) for _ in range(128)]
    dkr, dacc, dpool, dikn, diqn, diqr, dsc = (
        dalloc(128*4), dalloc(128*4), dalloc(3*128*2), dalloc(128*4), dalloc(128*4), dalloc(512*4), dalloc(12)
    )
    h2d(dikn, struct.pack("<128f", *ikn)); h2d(diqn, struct.pack("<128f", *iqn))
    acc_r = [0.0] * 128; pools_r = []
    for p in range(12):
        kr = [rng.uniform(-1, 1) for _ in range(128)]
        h2d(dkr, struct.pack("<128f", *kr))
        launch(get_fn("q4_idx_pool_update"), 1, 128, dkr, dacc, dpool, dikn, dcos, dsin, ctypes.c_uint32(p), ctypes.c_float(eps))
        acc_r = list(kr) if (p % 4 == 0) else [acc_r[i] + kr[i] for i in range(128)]
        if p % 4 == 3:
            t = _rmsnorm([v * 0.25 for v in acc_r], ikn, eps)
            fp = p - 3
            for i in range(32):
                c, s = cos_t[fp*32+i], sin_t[fp*32+i]
                t[i], t[i+32] = t[i]*c - t[i+32]*s, t[i]*s + t[i+32]*c
            pools_r.append([struct.unpack("<e", struct.pack("<e", x))[0] for x in t])
    iqr = [rng.uniform(-1, 1) for _ in range(512)]
    h2d(diqr, struct.pack("<512f", *iqr))
    launch(get_fn("q4_idx_score_pools"), 1, 128, diqr, diqn, dpool, dcos, dsin, dsc, ctypes.c_uint32(11), ctypes.c_uint32(3), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "idx")
    got_sc = struct.unpack("<3f", d2h(dsc, 12))
    iq_rot = []
    for h in range(4):
        t = _rmsnorm(iqr[h*128:(h+1)*128], iqn, eps)
        for i in range(32):
            c, s = cos_t[11*32+i], sin_t[11*32+i]
            t[i], t[i+32] = t[i]*c - t[i+32]*s, t[i]*s + t[i+32]*c
        iq_rot.append(t)
    ref_sc = [sum(max(0.0, sum(iq_rot[h][i] * pools_r[b][i] for i in range(128))) for h in range(4)) / math.sqrt(128.0) for b in range(3)]
    err = max(abs(got_sc[b] - ref_sc[b]) for b in range(3))
    assert err < 2e-3, f"idx err={err}"
    print(f"[OK] QSA indexer pool_update + score_pools (err={err:.2e})")

    # 9. q4_router_top8_softmax (including tie-break test!)
    rl = [rng.uniform(-5, 5) for _ in range(256)]
    rl[50] = 7.5; rl[12] = 7.5  # exact tie: 12 must precede 50
    drl = dalloc(256 * 4); h2d(drl, struct.pack("<256f", *rl))
    launch(get_fn("q4_router_top8_softmax"), 1, 256, drl, dti, dtw)
    chk(cu.cuCtxSynchronize(), "router")
    gi = list(struct.unpack("<8I", d2h(dti, 32)))
    gw = list(struct.unpack("<8f", d2h(dtw, 32)))
    mx = max(rl); ex = [math.exp(v - mx) for v in rl]; se = sum(ex); pr = [v / se for v in ex]
    ranked = sorted(range(256), key=lambda i: (-pr[i], i))[:8]
    sw = sum(pr[i] for i in ranked)
    rw = [pr[i] / max(sw, 2**-14) for i in ranked]
    assert gi == ranked, f"router idx got={gi} ref={ranked}"
    assert max(abs(gw[i] - rw[i]) for i in range(8)) < 1e-5
    print("[OK] q4_router_top8_softmax (exact top-8 + tie-break)")

    # 10. GDDR6 bandwidth benchmark for real Qwen4-35B-A3B Q4_K expert sizes (256x512x2048 = 144 MiB)
    es_real = 512 * 8 * 144
    d_big = dalloc(256 * es_real)
    d_xq_2k = dalloc(4096); d_xd_2k = dalloc(512); d_bo = dalloc(8 * 512 * 4); d_bd = dalloc(2048 * 4)
    fn_gu = get_fn("matvec_q4_k_moe_gu")
    fn_dn = get_fn("matvec_q4_k_moe_down_sum")
    h2d(dti, struct.pack("<8I", 3, 41, 88, 127, 160, 199, 221, 250))
    for _ in range(10):
        launch(fn_gu, (512 // 4) * 8, 128, d_big, ctypes.c_uint64(es_real), dti, d_xq_2k, d_xd_2k, d_bo, ctypes.c_uint32(512), ctypes.c_uint32(8))
    chk(cu.cuCtxSynchronize(), "warm gu")
    iters = 200
    t0 = time.perf_counter()
    for _ in range(iters):
        launch(fn_gu, (512 // 4) * 8, 128, d_big, ctypes.c_uint64(es_real), dti, d_xq_2k, d_xd_2k, d_bo, ctypes.c_uint32(512), ctypes.c_uint32(8))
    chk(cu.cuCtxSynchronize(), "bench gu")
    dt = time.perf_counter() - t0
    b_tok = 8 * es_real
    print(f"[BENCH] matvec_q4_k_moe_gu (8x512x2048, {b_tok/1e6:.2f}MB): {b_tok*iters/dt/1e9:.1f} GB/s ({dt/iters*1e6:.1f} us)")

    for _ in range(10):
        launch(fn_dn, 2048 // 4, 128, d_big, ctypes.c_uint64(es_real), dti, dtw, d_xq_2k, d_xd_2k, d_bd, ctypes.c_uint32(2048), ctypes.c_uint32(2))
    chk(cu.cuCtxSynchronize(), "warm dn")
    t0 = time.perf_counter()
    for _ in range(iters):
        launch(fn_dn, 2048 // 4, 128, d_big, ctypes.c_uint64(es_real), dti, dtw, d_xq_2k, d_xd_2k, d_bd, ctypes.c_uint32(2048), ctypes.c_uint32(2))
    chk(cu.cuCtxSynchronize(), "bench dn")
    dt = time.perf_counter() - t0
    print(f"[BENCH] matvec_q4_k_moe_down_sum (8x2048x512, {b_tok/1e6:.2f}MB): {b_tok*iters/dt/1e9:.1f} GB/s ({dt/iters*1e6:.1f} us)")


def emit_rust(kernels: dict[str, dict], out_path: Path) -> None:
    lines = [
        "//! Precompiled native NVIDIA Turing (`sm_75`) SASS compute kernels for Qwen4-35B-A3B.",
        "//! Generated by `scripts/compile_nv_qwen4_kernels.py` via `libnvidia-ptxjitcompiler.so`",
        "//! and verified numerically against Python/CPU reference implementations.",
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
    ap.add_argument("--out", type=Path, default=Path("crates/cranos-kernel/src/nvgpu_qwen4_kernels.rs"))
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
        verify_and_bench_cuda(elf)
    emit_rust(kernels, args.out)


if __name__ == "__main__":
    main()
