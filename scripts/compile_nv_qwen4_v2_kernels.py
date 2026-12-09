#!/usr/bin/env python3
"""Offline PTX -> NVIDIA Turing (sm_75) SASS compiler & CUDA verifier for CranOS v0.14 Qwen4.

Adds batched B=1..=8 GEMM (Q8_0, repacked Q4_0, F32, BF16), slot-indirected grouped MoE
kernels (Q4_K, Q6_K, Q2_K, raw Q8_0), GPU sparse QSA top-K pool selector, zero-copy
batched Gated DeltaNet with selective commit, and DFlash2 block-diffusion kernels.

Run on `samarch` with `/usr/lib/libnvidia-ptxjitcompiler.so` and `/usr/lib/libcuda.so`.
Emits `crates/cranos-kernel/src/nvgpu_qwen4_v2_kernels.rs` keeping earlier files untouched.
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


def _gen_moe_q4k_kernel(is_down: bool, is_q5: bool = False) -> str:
    """sm_75 INT8 Tensor Core (mma.sync.m8n8k16.u8.s8) grouped Q4_K / Q5_K MoE kernel (16 rows/CTA!).
    Each warp processes TWO 8-row tiles (A, B) sharing x_qs, x_d, AND c_one*x mma outputs (2x fewer x/m ops!).
    Launch: grid=(div_ceil(nrows, 16) * n_exp), block=128.
    """
    qtag = "q5_k" if is_q5 else "q4_k"
    name = f"moe_{qtag}_dn_slot" if is_down else f"moe_{qtag}_gu_slot"
    sb_bytes = 176 if is_q5 else 144
    qs_off = 48 if is_q5 else 16
    extra_param = "    .param .u64 p_tokw,\n" if is_down else ""
    qh_decls = ", %qh0, %qh1, %ht0, %qhsh, %c_m16" if is_q5 else ""
    qh_setup = (
        "    add.u32 %r26, %r26, 16; cvt.u64.u32 %rd17, %r26; shl.b32 %qhsh, %r8, 1; mov.b32 %c_m16, 0x10101010;\n"
        if is_q5 else ""
    )
    def _st(acc: str, row_r: str, tok_r: str, tw_off: int) -> str:
        if is_down:
            return f"ld.global.nc.f32 %f14, [%rd14+{tw_off}]; mul.f32 {acc}, {acc}, %f14; mad.lo.u32 %r20, {tok_r}, %r1, {row_r}; mul.wide.u32 %rd13, %r20, 4; add.u64 %rd13, %rd12, %rd13; red.global.add.f32 [%rd13], {acc};"
        return f"add.u32 %r20, %r35, {tok_r}; mad.lo.u32 %r20, %r20, %r1, {row_r}; mul.wide.u32 %rd13, %r20, 4; add.u64 %rd13, %rd12, %rd13; st.global.f32 [%rd13], {acc};"
    def _hdr_and_mma(ptr: str, acc0: str, acc1: str, tag: str) -> str:
        qh_ld = (
            f"    add.u64 %rd13, {ptr}, %rd17;\n"
            f"    ld.global.nc.v2.u32 {{%qh0, %qh1}}, [%rd13];\n"
            f"    shr.u32 %qh0, %qh0, %qhsh; shr.u32 %qh1, %qh1, %qhsh;\n"
            if is_q5 else ""
        )
        qh_lo = (
            "    shl.b32 %ht0, %qh0, 4; lop3.b32 %w0, %ht0, %c_m16, %w0, 0xea;\n"
            "    shl.b32 %ht0, %qh1, 4; lop3.b32 %w1, %ht0, %c_m16, %w1, 0xea;\n"
            if is_q5 else ""
        )
        qh_hi = (
            "    shl.b32 %ht0, %qh0, 3; lop3.b32 %w0, %ht0, %c_m16, %w0, 0xea;\n"
            "    shl.b32 %ht0, %qh1, 3; lop3.b32 %w1, %ht0, %c_m16, %w1, 0xea;\n"
            if is_q5 else ""
        )
        return f"""
    ld.global.nc.v4.u32 {{%hw0, %hw1, %hw2, %hw3}}, [{ptr}];
    mov.b32 {{%h0, %h1}}, %hw0;
    cvt.f32.f16 %f1, %h0; cvt.f32.f16 %f2, %h1; neg.f32 %f14, %f2;
    shr.u32 %r20, %hw1, %bsh; shr.u32 %r21, %r20, 8; and.b32 %r20, %r20, 255; and.b32 %r21, %r21, 255;
    shr.u32 %r22, %hw2, %bsh; shr.u32 %r23, %r22, 8; and.b32 %r22, %r22, 255; and.b32 %r23, %r23, 255;
    @%p1 bra SCL_{tag};
    shr.u32 %r24, %hw3, %bsh; shr.u32 %r25, %r24, 8; and.b32 %r24, %r24, 255; and.b32 %r25, %r25, 255;
    and.b32 %r26, %r24, 15; shr.u32 %r20, %r20, 6; shl.b32 %r20, %r20, 4; or.b32 %r20, %r26, %r20;
    shr.u32 %r26, %r24, 4;  shr.u32 %r22, %r22, 6; shl.b32 %r22, %r22, 4; or.b32 %r22, %r26, %r22;
    and.b32 %r26, %r25, 15; shr.u32 %r21, %r21, 6; shl.b32 %r21, %r21, 4; or.b32 %r21, %r26, %r21;
    shr.u32 %r26, %r25, 4;  shr.u32 %r23, %r23, 6; shl.b32 %r23, %r23, 4; or.b32 %r23, %r26, %r23;
    bra SCD_{tag};
SCL_{tag}:
    and.b32 %r20, %r20, 63; and.b32 %r21, %r21, 63;
    and.b32 %r22, %r22, 63; and.b32 %r23, %r23, 63;
SCD_{tag}:
    cvt.rn.f32.u32 %f5, %r20; mul.f32 %f5, %f1, %f5;
    cvt.rn.f32.u32 %f6, %r22; mul.f32 %f6, %f14, %f6;
    cvt.rn.f32.u32 %f7, %r21; mul.f32 %f7, %f1, %f7;
    cvt.rn.f32.u32 %f8, %r23; mul.f32 %f8, %f14, %f8;
{qh_ld}    add.u64 %rd13, {ptr}, %rd9;
    ld.global.cs.v2.u32 {{%wp0, %wp1}}, [%rd13];
    and.b32 %w0, %wp0, %c_m15; and.b32 %w1, %wp1, %c_m15;
{qh_lo}    mov.s32 %d0, 0; mov.s32 %d1, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%d0, %d1}}, {{%w0}}, {{%x0}}, {{%d0, %d1}};
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%d0, %d1}}, {{%w1}}, {{%x1}}, {{%d0, %d1}};
    cvt.rn.f32.s32 %f9, %d0; mul.f32 %f13, %f5, %f9; fma.rn.f32 %f13, %f6, %fm0l, %f13; fma.rn.f32 {acc0}, %f13, %xd00, {acc0};
    cvt.rn.f32.s32 %f9, %d1; mul.f32 %f13, %f5, %f9; fma.rn.f32 %f13, %f6, %fm1l, %f13; fma.rn.f32 {acc1}, %f13, %xd10, {acc1};
    shr.u32 %w0, %wp0, 4; and.b32 %w0, %w0, %c_m15;
    shr.u32 %w1, %wp1, 4; and.b32 %w1, %w1, %c_m15;
{qh_hi}    mov.s32 %d0, 0; mov.s32 %d1, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%d0, %d1}}, {{%w0}}, {{%x2}}, {{%d0, %d1}};
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%d0, %d1}}, {{%w1}}, {{%x3}}, {{%d0, %d1}};
    cvt.rn.f32.s32 %f9, %d0; mul.f32 %f13, %f7, %f9; fma.rn.f32 %f13, %f8, %fm0h, %f13; fma.rn.f32 {acc0}, %f13, %xd01, {acc0};
    cvt.rn.f32.s32 %f9, %d1; mul.f32 %f13, %f7, %f9; fma.rn.f32 %f13, %f8, %fm1h, %f13; fma.rn.f32 {acc1}, %f13, %xd11, {acc1};
"""
    return f"""
.visible .entry {name}(
    .param .u64 p_slot_va,
    .param .u64 p_mask,
{extra_param}    .param .u64 p_xqs,
    .param .u64 p_xd,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_nsb,
    .param .u32 p_btok
) {{
    .shared .align 16 .f32 sm_red[512]; // 4 warps * 16 rows * 8 tokens
    .reg .pred %p<6>, %prA, %prB, %ptc, %pt0, %pt1;
    .reg .b16 %h<2>;
    .reg .b32 %r<36>, %r9B, %hw0, %hw1, %hw2, %hw3, %wp0, %wp1, %w0, %w1{qh_decls};
    .reg .b32 %x0, %x1, %x2, %x3, %c_one, %c_m15, %bsh, %rloc, %ql, %t0, %t1, %smp, %mask;
    .reg .s32 %d0, %d1, %m0, %m1;
    .reg .f32 %f<16>, %fm0l, %fm1l, %fm0h, %fm1h, %xd00, %xd01, %xd10, %xd11, %accA0, %accA1, %accB0, %accB1;
    .reg .b64 %rd<18>, %rd3B;

    ld.param.u32 %r1, [p_nrows];
    ld.param.u32 %r11, [p_nsb];
    ld.param.u32 %r32, [p_btok];
    add.u32 %r2, %r1, 15; shr.u32 %r2, %r2, 4; // ctas_per_exp (16 rows/CTA)
    mov.u32 %r3, %ctaid.x;
    div.u32 %r4, %r3, %r2;
    rem.u32 %r5, %r3, %r2;

    ld.param.u64 %rd1, [p_mask];
    mul.wide.u32 %rd2, %r4, 4; add.u64 %rd2, %rd1, %rd2;
    ld.global.nc.u32 %mask, [%rd2];
    setp.eq.u32 %p4, %mask, 0;
    @%p4 bra DONE;

    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;
    shr.u32 %r8, %r6, 5;           // warp == j (0..3)
    shr.u32 %rloc, %r7, 2;
    and.b32 %ql, %r7, 3;
    shl.b32 %t0, %ql, 1;
    add.u32 %t1, %t0, 1;

    shl.b32 %r9, %r5, 4; add.u32 %r9, %r9, %rloc;
    add.u32 %r9B, %r9, 8;
    setp.lt.u32 %prA, %r9, %r1;
    setp.lt.u32 %prB, %r9B, %r1;
    sub.u32 %r10, %r1, 1;
    min.u32 %r14, %r9B, %r10;
    min.u32 %r10, %r9, %r10;

    shr.u32 %r26, %mask, %rloc; and.b32 %r26, %r26, 1; setp.ne.u32 %ptc, %r26, 0;
    shr.u32 %r26, %mask, %t0;   and.b32 %r26, %r26, 1; setp.ne.u32 %pt0, %r26, 0;
    shr.u32 %r26, %mask, %t1;   and.b32 %r26, %r26, 1; setp.ne.u32 %pt1, %r26, 0;

    ld.param.u64 %rd0, [p_slot_va];
    mul.wide.u32 %rd2, %r4, 8; add.u64 %rd2, %rd0, %rd2;
    ld.global.nc.u64 %rd0, [%rd2];
    mul.lo.u32 %r12, %r11, {sb_bytes};
    mul.wide.u32 %rd6, %r10, %r12; add.u64 %rd3, %rd0, %rd6;
    mul.wide.u32 %rd6, %r14, %r12; add.u64 %rd3B, %rd0, %rd6;

    shl.b32 %r15, %r8, 5; shl.b32 %r26, %ql, 3; add.u32 %r15, %r15, %r26; add.u32 %r15, %r15, {qs_off};
    cvt.u64.u32 %rd9, %r15;

    shl.b32 %r33, %r11, 8;
    shl.b32 %r34, %r11, 5;
    ld.param.u64 %rd7, [p_xqs];
    ld.param.u64 %rd8, [p_xd];
    {"mul.lo.u32 %r35, %r4, %r32; mul.wide.u32 %rd10, %r35, %r33; add.u64 %rd7, %rd7, %rd10; mul.wide.u32 %rd11, %r35, %r34; add.u64 %rd8, %rd8, %rd11;" if is_down else ""}
    shl.b32 %r16, %r8, 6; add.u32 %r16, %r16, %r26;
{qh_setup}    mul.wide.u32 %rd10, %rloc, %r33; add.u64 %rd7, %rd7, %rd10;
    cvt.u64.u32 %rd10, %r16; add.u64 %rd7, %rd7, %rd10;

    shl.b32 %r17, %r8, 3; cvt.u64.u32 %rd10, %r17; add.u64 %rd8, %rd8, %rd10;
    mul.wide.u32 %rd10, %t0, %r34; add.u64 %rd15, %rd8, %rd10;
    mul.wide.u32 %rd10, %t1, %r34; add.u64 %rd16, %rd8, %rd10;

    setp.lt.u32 %p1, %r8, 2;
    and.b32 %bsh, %r8, 1; shl.b32 %bsh, %bsh, 4;

    min.u32 %c_one, %r1, 1;
    mul.lo.u32 %c_one, %c_one, 16843009;
    mul.lo.u32 %c_m15, %c_one, 15;
    mov.f32 %accA0, 0.0; mov.f32 %accA1, 0.0;
    mov.f32 %accB0, 0.0; mov.f32 %accB1, 0.0;
    mov.u32 %r19, 0;
SB_LOOP:
    setp.ge.u32 %p2, %r19, %r11;
    @%p2 bra REDUCE;

    mov.b32 %x0, 0; mov.b32 %x1, 0; mov.b32 %x2, 0; mov.b32 %x3, 0;
    @%ptc ld.global.nc.v2.u32 {{%x0, %x1}}, [%rd7];
    @%ptc ld.global.nc.v2.u32 {{%x2, %x3}}, [%rd7+32];
    mov.f32 %xd00, 0.0; mov.f32 %xd01, 0.0;
    mov.f32 %xd10, 0.0; mov.f32 %xd11, 0.0;
    @%pt0 ld.global.nc.v2.f32 {{%xd00, %xd01}}, [%rd15];
    @%pt1 ld.global.nc.v2.f32 {{%xd10, %xd11}}, [%rd16];

    // Compute c_one * x ONCE and reuse across all 16 output rows (A and B)!
    mov.s32 %m0, 0; mov.s32 %m1, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%m0, %m1}}, {{%c_one}}, {{%x0}}, {{%m0, %m1}};
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%m0, %m1}}, {{%c_one}}, {{%x1}}, {{%m0, %m1}};
    cvt.rn.f32.s32 %fm0l, %m0; cvt.rn.f32.s32 %fm1l, %m1;
    mov.s32 %m0, 0; mov.s32 %m1, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%m0, %m1}}, {{%c_one}}, {{%x2}}, {{%m0, %m1}};
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%m0, %m1}}, {{%c_one}}, {{%x3}}, {{%m0, %m1}};
    cvt.rn.f32.s32 %fm0h, %m0; cvt.rn.f32.s32 %fm1h, %m1;

    {_hdr_and_mma("%rd3", "%accA0", "%accA1", "A")}
    {_hdr_and_mma("%rd3B", "%accB0", "%accB1", "B")}

    add.u64 %rd3, %rd3, {sb_bytes};
    add.u64 %rd3B, %rd3B, {sb_bytes};
    add.u64 %rd7, %rd7, 256;
    add.u64 %rd15, %rd15, 32;
    add.u64 %rd16, %rd16, 32;
    add.u32 %r19, %r19, 1;
    bra SB_LOOP;

REDUCE:
    shl.b32 %r26, %r8, 7; shl.b32 %r25, %r7, 2; add.u32 %r26, %r26, %r25; shl.b32 %r26, %r26, 2;
    mov.u32 %smp, sm_red; add.u32 %smp, %smp, %r26;
    st.shared.v4.f32 [%smp], {{%accA0, %accA1, %accB0, %accB1}};
    bar.sync 0;
    setp.ne.u32 %p3, %r8, 0;
    @%p3 bra DONE;
    ld.shared.v4.f32 {{%f5, %f6, %f7, %f8}}, [%smp+512];  add.f32 %accA0, %accA0, %f5; add.f32 %accA1, %accA1, %f6; add.f32 %accB0, %accB0, %f7; add.f32 %accB1, %accB1, %f8;
    ld.shared.v4.f32 {{%f5, %f6, %f7, %f8}}, [%smp+1024]; add.f32 %accA0, %accA0, %f5; add.f32 %accA1, %accA1, %f6; add.f32 %accB0, %accB0, %f7; add.f32 %accB1, %accB1, %f8;
    ld.shared.v4.f32 {{%f5, %f6, %f7, %f8}}, [%smp+1536]; add.f32 %accA0, %accA0, %f5; add.f32 %accA1, %accA1, %f6; add.f32 %accB0, %accB0, %f7; add.f32 %accB1, %accB1, %f8;
    ld.param.u64 %rd12, [p_out];
    {"ld.param.u64 %rd14, [p_tokw]; shl.b32 %r35, %r4, 3; add.u32 %r35, %r35, %t0; mul.wide.u32 %rd15, %r35, 4; add.u64 %rd14, %rd14, %rd15;" if is_down else "mul.lo.u32 %r35, %r4, %r32;"}
    @!%prA bra STB;
    @!%pt0 bra STA1;
    {_st("%accA0", "%r9", "%t0", 0)}
STA1:
    @!%pt1 bra STB;
    {_st("%accA1", "%r9", "%t1", 4)}
STB:
    @!%prB bra DONE;
    @!%pt0 bra STB1;
    {_st("%accB0", "%r9B", "%t0", 0)}
STB1:
    @!%pt1 bra DONE;
    {_st("%accB1", "%r9B", "%t1", 4)}
DONE:
    ret;
}}
"""


def _q2k_imma_sub16(s: int) -> str:
    scA = "%scA0" if s < 2 else "%scA1"
    scB = "%scB0" if s < 2 else "%scB1"
    sh_sc = (s & 1) * 16
    sh_q = s * 2
    x_off = s * 32
    xd_a = f"%xd0{s}"
    xd_b = f"%xd1{s}"
    def _unp(wp0: str, wp1: str) -> str:
        if sh_q == 0:
            return f"and.b32 %w0, {wp0}, %c_m3; and.b32 %w1, {wp1}, %c_m3;"
        return f"shr.u32 %w0, {wp0}, {sh_q}; and.b32 %w0, %w0, %c_m3; shr.u32 %w1, {wp1}, {sh_q}; and.b32 %w1, %w1, %c_m3;"
    def _sc(reg: str) -> str:
        return f"shr.u32 %r24, {reg}, {sh_sc};" if sh_sc else f"mov.u32 %r24, {reg};"
    return f"""
    mov.b32 %x0, 0; mov.b32 %x1, 0;
    @%ptc ld.global.nc.u32 %x0, [%rd7+{x_off}];
    @%ptc ld.global.nc.u32 %x1, [%rd7+{x_off+16}];
    mov.s32 %m0a, 0; mov.s32 %m1a, 0; mov.s32 %m0b, 0; mov.s32 %m1b, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%m0a, %m1a}}, {{%c_one}}, {{%x0}}, {{%m0a, %m1a}};
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%m0b, %m1b}}, {{%c_one}}, {{%x1}}, {{%m0b, %m1b}};

    {_unp("%wpA0", "%wpA1")}
    mov.s32 %d0a, 0; mov.s32 %d1a, 0; mov.s32 %d0b, 0; mov.s32 %d1b, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%d0a, %d1a}}, {{%w0}}, {{%x0}}, {{%d0a, %d1a}};
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%d0b, %d1b}}, {{%w1}}, {{%x1}}, {{%d0b, %d1b}};
    {_sc(scA)}
    and.b32 %dl0, %r24, 15; shr.u32 %ml0, %r24, 4; and.b32 %ml0, %ml0, 15;
    shr.u32 %dl1, %r24, 8; and.b32 %dl1, %dl1, 15; shr.u32 %ml1, %r24, 12; and.b32 %ml1, %ml1, 15;
    mul.lo.s32 %dq0, %dl0, %d0a; mad.lo.s32 %dq0, %dl1, %d0b, %dq0;
    mul.lo.s32 %dm0, %ml0, %m0a; mad.lo.s32 %dm0, %ml1, %m0b, %dm0;
    cvt.rn.f32.s32 %f9, %dq0; cvt.rn.f32.s32 %f10, %dm0;
    mul.f32 %f13, %f1A, %f9; fma.rn.f32 %f13, %f2A, %f10, %f13; fma.rn.f32 %accA0, %f13, {xd_a}, %accA0;
    mul.lo.s32 %dq0, %dl0, %d1a; mad.lo.s32 %dq0, %dl1, %d1b, %dq0;
    mul.lo.s32 %dm0, %ml0, %m1a; mad.lo.s32 %dm0, %ml1, %m1b, %dm0;
    cvt.rn.f32.s32 %f9, %dq0; cvt.rn.f32.s32 %f10, %dm0;
    mul.f32 %f13, %f1A, %f9; fma.rn.f32 %f13, %f2A, %f10, %f13; fma.rn.f32 %accA1, %f13, {xd_b}, %accA1;

    {_unp("%wpB0", "%wpB1")}
    mov.s32 %d0a, 0; mov.s32 %d1a, 0; mov.s32 %d0b, 0; mov.s32 %d1b, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%d0a, %d1a}}, {{%w0}}, {{%x0}}, {{%d0a, %d1a}};
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%d0b, %d1b}}, {{%w1}}, {{%x1}}, {{%d0b, %d1b}};
    {_sc(scB)}
    and.b32 %dl0, %r24, 15; shr.u32 %ml0, %r24, 4; and.b32 %ml0, %ml0, 15;
    shr.u32 %dl1, %r24, 8; and.b32 %dl1, %dl1, 15; shr.u32 %ml1, %r24, 12; and.b32 %ml1, %ml1, 15;
    mul.lo.s32 %dq0, %dl0, %d0a; mad.lo.s32 %dq0, %dl1, %d0b, %dq0;
    mul.lo.s32 %dm0, %ml0, %m0a; mad.lo.s32 %dm0, %ml1, %m0b, %dm0;
    cvt.rn.f32.s32 %f9, %dq0; cvt.rn.f32.s32 %f10, %dm0;
    mul.f32 %f13, %f1B, %f9; fma.rn.f32 %f13, %f2B, %f10, %f13; fma.rn.f32 %accB0, %f13, {xd_a}, %accB0;
    mul.lo.s32 %dq0, %dl0, %d1a; mad.lo.s32 %dq0, %dl1, %d1b, %dq0;
    mul.lo.s32 %dm0, %ml0, %m1a; mad.lo.s32 %dm0, %ml1, %m1b, %dm0;
    cvt.rn.f32.s32 %f9, %dq0; cvt.rn.f32.s32 %f10, %dm0;
    mul.f32 %f13, %f1B, %f9; fma.rn.f32 %f13, %f2B, %f10, %f13; fma.rn.f32 %accB1, %f13, {xd_b}, %accB1;
"""


def _gen_moe_q2k_kernel(is_down: bool) -> str:
    """sm_75 INT8 Tensor Core (mma.sync.m8n8k16.u8.s8) grouped Q2_K MoE kernel (16 rows/CTA!).
    Shares x_qs, x_d, AND c_one*x mma sums across TWO 8-row tiles (2x fewer x/m ops!).
    Launch: grid=(div_ceil(nrows, 16) * n_exp), block=128.
    """
    name = "moe_q2_k_dn_slot" if is_down else "moe_q2_k_gu_slot"
    extra_param = "    .param .u64 p_tokw,\n" if is_down else ""
    def _st(acc: str, row_r: str, tok_r: str, tw_off: int) -> str:
        if is_down:
            return f"ld.global.nc.f32 %f14, [%rd14+{tw_off}]; mul.f32 {acc}, {acc}, %f14; mad.lo.u32 %r20, {tok_r}, %r1, {row_r}; mul.wide.u32 %rd13, %r20, 4; add.u64 %rd13, %rd12, %rd13; red.global.add.f32 [%rd13], {acc};"
        return f"add.u32 %r20, %r35, {tok_r}; mad.lo.u32 %r20, %r20, %r1, {row_r}; mul.wide.u32 %rd13, %r20, 4; add.u64 %rd13, %rd12, %rd13; st.global.f32 [%rd13], {acc};"
    subs = "".join(_q2k_imma_sub16(s) for s in range(4))
    return f"""
.visible .entry {name}(
    .param .u64 p_slot_va,
    .param .u64 p_mask,
{extra_param}    .param .u64 p_xqs,
    .param .u64 p_xd,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_nsb,
    .param .u32 p_btok
) {{
    .shared .align 16 .f32 sm_red[512]; // 4 warps * 16 rows * 8 tokens
    .reg .pred %p<6>, %prA, %prB, %ptc, %pt0, %pt1;
    .reg .b16 %h<2>;
    .reg .b32 %r<36>, %r9B, %wpA0, %wpA1, %wpB0, %wpB1, %w0, %w1, %x0, %x1, %scA0, %scA1, %scB0, %scB1, %dd;
    .reg .b32 %c_one, %c_m3, %rloc, %ql, %t0, %t1, %smp, %mask;
    .reg .s32 %d0a, %d1a, %m0a, %m1a, %d0b, %d1b, %m0b, %m1b, %dl0, %ml0, %dl1, %ml1, %dq0, %dm0;
    .reg .f32 %f<16>, %f1A, %f2A, %f1B, %f2B, %xd00, %xd01, %xd02, %xd03, %xd10, %xd11, %xd12, %xd13;
    .reg .f32 %accA0, %accA1, %accB0, %accB1;
    .reg .b64 %rd<18>, %rd3B;

    ld.param.u32 %r1, [p_nrows];
    ld.param.u32 %r11, [p_nsb];
    ld.param.u32 %r32, [p_btok];
    add.u32 %r2, %r1, 15; shr.u32 %r2, %r2, 4; // 16 rows/CTA
    mov.u32 %r3, %ctaid.x;
    div.u32 %r4, %r3, %r2;
    rem.u32 %r5, %r3, %r2;

    ld.param.u64 %rd1, [p_mask];
    mul.wide.u32 %rd2, %r4, 4; add.u64 %rd2, %rd1, %rd2;
    ld.global.nc.u32 %mask, [%rd2];
    setp.eq.u32 %p4, %mask, 0;
    @%p4 bra DONE;

    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;
    shr.u32 %r8, %r6, 5;
    shr.u32 %r19, %r8, 1;
    and.b32 %r13, %r8, 1;
    shr.u32 %rloc, %r7, 2;
    and.b32 %ql, %r7, 3;
    shl.b32 %t0, %ql, 1;
    add.u32 %t1, %t0, 1;

    shl.b32 %r9, %r5, 4; add.u32 %r9, %r9, %rloc;
    add.u32 %r9B, %r9, 8;
    setp.lt.u32 %prA, %r9, %r1;
    setp.lt.u32 %prB, %r9B, %r1;
    sub.u32 %r10, %r1, 1;
    min.u32 %r14, %r9B, %r10;
    min.u32 %r10, %r9, %r10;

    shr.u32 %r26, %mask, %rloc; and.b32 %r26, %r26, 1; setp.ne.u32 %ptc, %r26, 0;
    shr.u32 %r26, %mask, %t0;   and.b32 %r26, %r26, 1; setp.ne.u32 %pt0, %r26, 0;
    shr.u32 %r26, %mask, %t1;   and.b32 %r26, %r26, 1; setp.ne.u32 %pt1, %r26, 0;

    ld.param.u64 %rd0, [p_slot_va];
    mul.wide.u32 %rd2, %r4, 8; add.u64 %rd2, %rd0, %rd2;
    ld.global.nc.u64 %rd0, [%rd2];
    mul.lo.u32 %r12, %r11, 84;
    mul.lo.u32 %r20, %r19, 84; cvt.u64.u32 %rd6, %r20; add.u64 %rd0, %rd0, %rd6;
    mul.wide.u32 %rd6, %r10, %r12; add.u64 %rd3, %rd0, %rd6;
    mul.wide.u32 %rd6, %r14, %r12; add.u64 %rd3B, %rd0, %rd6;

    shl.b32 %r18, %r13, 3; cvt.u64.u32 %rd17, %r18;
    shl.b32 %r15, %r13, 5; shl.b32 %r26, %ql, 2; add.u32 %r15, %r15, %r26; add.u32 %r15, %r15, 16;
    cvt.u64.u32 %rd9, %r15;

    shl.b32 %r33, %r11, 8;
    shl.b32 %r34, %r11, 5;
    ld.param.u64 %rd7, [p_xqs];
    ld.param.u64 %rd8, [p_xd];
    {"mul.lo.u32 %r35, %r4, %r32; mul.wide.u32 %rd10, %r35, %r33; add.u64 %rd7, %rd7, %rd10; mul.wide.u32 %rd11, %r35, %r34; add.u64 %rd8, %rd8, %rd11;" if is_down else ""}
    shl.b32 %r16, %r19, 8; shl.b32 %r25, %r13, 7; add.u32 %r16, %r16, %r25; add.u32 %r16, %r16, %r26;
    mul.wide.u32 %rd10, %rloc, %r33; add.u64 %rd7, %rd7, %rd10;
    cvt.u64.u32 %rd10, %r16; add.u64 %rd7, %rd7, %rd10;

    shl.b32 %r17, %r19, 5; shl.b32 %r25, %r13, 4; add.u32 %r17, %r17, %r25;
    cvt.u64.u32 %rd10, %r17; add.u64 %rd8, %rd8, %rd10;
    mul.wide.u32 %rd10, %t0, %r34; add.u64 %rd15, %rd8, %rd10;
    mul.wide.u32 %rd10, %t1, %r34; add.u64 %rd16, %rd8, %rd10;

    min.u32 %c_one, %r1, 1;
    mul.lo.u32 %c_one, %c_one, 16843009;
    mul.lo.u32 %c_m3, %c_one, 3;
    mov.f32 %accA0, 0.0; mov.f32 %accA1, 0.0;
    mov.f32 %accB0, 0.0; mov.f32 %accB1, 0.0;
SB_LOOP:
    setp.ge.u32 %p2, %r19, %r11;
    @%p2 bra REDUCE;

    ld.global.nc.u32 %dd, [%rd3+80];
    mov.b32 {{%h0, %h1}}, %dd; cvt.f32.f16 %f1A, %h0; cvt.f32.f16 %f2A, %h1; neg.f32 %f2A, %f2A;
    ld.global.nc.u32 %dd, [%rd3B+80];
    mov.b32 {{%h0, %h1}}, %dd; cvt.f32.f16 %f1B, %h0; cvt.f32.f16 %f2B, %h1; neg.f32 %f2B, %f2B;

    add.u64 %rd12, %rd3, %rd17;  ld.global.nc.u32 %scA0, [%rd12]; ld.global.nc.u32 %scA1, [%rd12+4];
    add.u64 %rd12, %rd3B, %rd17; ld.global.nc.u32 %scB0, [%rd12]; ld.global.nc.u32 %scB1, [%rd12+4];
    add.u64 %rd13, %rd3, %rd9;   ld.global.nc.u32 %wpA0, [%rd13]; ld.global.nc.u32 %wpA1, [%rd13+16];
    add.u64 %rd13, %rd3B, %rd9;  ld.global.nc.u32 %wpB0, [%rd13]; ld.global.nc.u32 %wpB1, [%rd13+16];

    mov.f32 %xd00, 0.0; mov.f32 %xd01, 0.0; mov.f32 %xd02, 0.0; mov.f32 %xd03, 0.0;
    mov.f32 %xd10, 0.0; mov.f32 %xd11, 0.0; mov.f32 %xd12, 0.0; mov.f32 %xd13, 0.0;
    @%pt0 ld.global.nc.v4.f32 {{%xd00, %xd01, %xd02, %xd03}}, [%rd15];
    @%pt1 ld.global.nc.v4.f32 {{%xd10, %xd11, %xd12, %xd13}}, [%rd16];
    {subs}
    add.u64 %rd3, %rd3, 168;
    add.u64 %rd3B, %rd3B, 168;
    add.u64 %rd7, %rd7, 512;
    add.u64 %rd15, %rd15, 64;
    add.u64 %rd16, %rd16, 64;
    add.u32 %r19, %r19, 2;
    bra SB_LOOP;

REDUCE:
    shl.b32 %r26, %r8, 7; shl.b32 %r25, %r7, 2; add.u32 %r26, %r26, %r25; shl.b32 %r26, %r26, 2;
    mov.u32 %smp, sm_red; add.u32 %smp, %smp, %r26;
    st.shared.v4.f32 [%smp], {{%accA0, %accA1, %accB0, %accB1}};
    bar.sync 0;
    setp.ne.u32 %p3, %r8, 0;
    @%p3 bra DONE;
    ld.shared.v4.f32 {{%f5, %f6, %f7, %f8}}, [%smp+512];  add.f32 %accA0, %accA0, %f5; add.f32 %accA1, %accA1, %f6; add.f32 %accB0, %accB0, %f7; add.f32 %accB1, %accB1, %f8;
    ld.shared.v4.f32 {{%f5, %f6, %f7, %f8}}, [%smp+1024]; add.f32 %accA0, %accA0, %f5; add.f32 %accA1, %accA1, %f6; add.f32 %accB0, %accB0, %f7; add.f32 %accB1, %accB1, %f8;
    ld.shared.v4.f32 {{%f5, %f6, %f7, %f8}}, [%smp+1536]; add.f32 %accA0, %accA0, %f5; add.f32 %accA1, %accA1, %f6; add.f32 %accB0, %accB0, %f7; add.f32 %accB1, %accB1, %f8;
    ld.param.u64 %rd12, [p_out];
    {"ld.param.u64 %rd14, [p_tokw]; shl.b32 %r35, %r4, 3; add.u32 %r35, %r35, %t0; mul.wide.u32 %rd15, %r35, 4; add.u64 %rd14, %rd14, %rd15;" if is_down else "mul.lo.u32 %r35, %r4, %r32;"}
    @!%prA bra STB;
    @!%pt0 bra STA1;
    {_st("%accA0", "%r9", "%t0", 0)}
STA1:
    @!%pt1 bra STB;
    {_st("%accA1", "%r9", "%t1", 4)}
STB:
    @!%prB bra DONE;
    @!%pt0 bra STB1;
    {_st("%accB0", "%r9B", "%t0", 0)}
STB1:
    @!%pt1 bra DONE;
    {_st("%accB1", "%r9B", "%t1", 4)}
DONE:
    ret;
}}
"""


def _moe_reduce_store(t: int, is_down: bool) -> str:
    if is_down:
        store = f"""
    ld.global.nc.f32 %f14, [%rd14+{t * 4}];
    mul.f32 %acc{t}, %acc{t}, %f14;
    mad.lo.u32 %r20, {t}, %r1, %r9;
    mul.wide.u32 %rd13, %r20, 4;
    add.u64 %rd13, %rd12, %rd13;
    red.global.add.f32 [%rd13], %acc{t};"""
    else:
        store = f"""
    add.u32 %r20, %r35, {t};
    mad.lo.u32 %r20, %r20, %r1, %r9;
    mul.wide.u32 %rd13, %r20, 4;
    add.u64 %rd13, %rd12, %rd13;
    st.global.f32 [%rd13], %acc{t};"""
    return f"""
    and.b32 %bit, %mask, {1 << t};
    setp.eq.u32 %p5, %bit, 0;
    @%p5 bra RSK_{t};
    shfl.sync.bfly.b32 %f15, %acc{t}, 16, 31, 0xffffffff; add.f32 %acc{t}, %acc{t}, %f15;
    shfl.sync.bfly.b32 %f15, %acc{t},  8, 31, 0xffffffff; add.f32 %acc{t}, %acc{t}, %f15;
    shfl.sync.bfly.b32 %f15, %acc{t},  4, 31, 0xffffffff; add.f32 %acc{t}, %acc{t}, %f15;
    shfl.sync.bfly.b32 %f15, %acc{t},  2, 31, 0xffffffff; add.f32 %acc{t}, %acc{t}, %f15;
    shfl.sync.bfly.b32 %f15, %acc{t},  1, 31, 0xffffffff; add.f32 %acc{t}, %acc{t}, %f15;
    setp.eq.u32 %p3, %r7, 0;
    @!%p3 bra RSK_{t};
    {store}
RSK_{t}:
"""


def _gen_moe_q6k_kernel(is_down: bool) -> str:
    """GGML Q6_K: 210B (2-byte aligned!) per 256 weights: ql[128], qh[64], scales[16 i8], f16 d.
    32 lanes x 8 weights/lane (uses safe u16 loads so odd superblocks never misalign!):
      half = lane >> 4 (0..1)
      qgroup = (lane >> 3) & 1 (0 -> q1,q2 using ql lo nibbles; 1 -> q3,q4 using ql hi nibbles)
      idx = lane & 7 (0..7 -> l_base = idx*4 in 0..28)
      is_sub = idx >> 2 (0 or 1)
    """
    name = "moe_q6_k_dn_slot" if is_down else "moe_q6_k_gu_slot"
    extra_param = "    .param .u64 p_tokw,\n" if is_down else ""
    tok_steps = []
    for t in range(8):
        tok_steps.append(f"""
    and.b32 %bit, %mask, {1 << t};
    setp.eq.u32 %p5, %bit, 0;
    @%p5 bra SK_T{t};
    ld.global.nc.u32 %r30, [%rd14];
    ld.global.nc.u32 %r31, [%rd14+32];
    ld.global.nc.f32 %f3, [%rd15];
    ld.global.nc.f32 %f4, [%rd15+4];
    mov.s32 %s0, 0; mov.s32 %s1, 0; mov.s32 %s2, 0; mov.s32 %s3, 0;
    dp4a.u32.s32 %s0, %r28, %r30, %s0;
    dp4a.u32.s32 %s1, %c_one, %r30, %s1;
    dp4a.u32.s32 %s2, %r29, %r31, %s2;
    dp4a.u32.s32 %s3, %c_one, %r31, %s3;
    shl.b32 %s1, %s1, 5; sub.s32 %s0, %s0, %s1;
    shl.b32 %s3, %s3, 5; sub.s32 %s2, %s2, %s3;
    cvt.rn.f32.s32 %f9, %s0; cvt.rn.f32.s32 %f11, %s2;
    mul.f32 %f13, %f5, %f9;  fma.rn.f32 %acc{t}, %f13, %f3, %acc{t};
    mul.f32 %f13, %f7, %f11; fma.rn.f32 %acc{t}, %f13, %f4, %acc{t};
SK_T{t}:
    {"add.u64 %rd14, %rd14, %rd16; add.u64 %rd15, %rd15, %rd17;" if t < 7 else ""}
""")
    return f"""
.visible .entry {name}(
    .param .u64 p_slot_va,
    .param .u64 p_mask,
{extra_param}    .param .u64 p_xqs,
    .param .u64 p_xd,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_nsb,
    .param .u32 p_btok
) {{
    .reg .pred %p<6>;
    .reg .b16 %h0;
    .reg .b32 %r<36>;
    .reg .s32 %s<4>, %sc0, %sc1;
    .reg .u32 %c_one, %c_m15, %c_m3, %mask, %bit, %qh;
    .reg .f32 %f<16>;
    .reg .f32 %acc<8>;
    .reg .b64 %rd<18>;

    ld.param.u32 %r1, [p_nrows];
    ld.param.u32 %r11, [p_nsb];
    ld.param.u32 %r32, [p_btok];
    add.u32 %r2, %r1, 3; shr.u32 %r2, %r2, 2;
    mov.u32 %r3, %ctaid.x;
    div.u32 %r4, %r3, %r2;
    rem.u32 %r5, %r3, %r2;

    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;
    shr.u32 %r8, %r6, 5;
    shl.b32 %r9, %r5, 2; add.u32 %r9, %r9, %r8;
    setp.ge.u32 %p4, %r9, %r1;
    @%p4 bra DONE;

    ld.param.u64 %rd1, [p_mask];
    mul.wide.u32 %rd2, %r4, 4; add.u64 %rd2, %rd1, %rd2;
    ld.global.nc.u32 %mask, [%rd2];
    setp.eq.u32 %p4, %mask, 0;
    @%p4 bra DONE;

    ld.param.u64 %rd0, [p_slot_va];
    mul.wide.u32 %rd2, %r4, 8; add.u64 %rd2, %rd0, %rd2;
    ld.global.nc.u64 %rd3, [%rd2];
    mul.lo.u32 %r12, %r11, 210;
    mul.wide.u32 %rd6, %r9, %r12;
    add.u64 %rd3, %rd3, %rd6;

    shr.u32 %r13, %r7, 4;          // half (0..1)
    shr.u32 %r14, %r7, 3; and.b32 %r14, %r14, 1; // qgroup (0..1)
    and.b32 %r15, %r7, 7;          // idx (0..7)
    shl.b32 %r25, %r15, 2;         // l_base = idx*4 (0..28)

    shl.b32 %r24, %r13, 6; add.u32 %r24, %r24, %r25; // ql off = half*64 + l_base
    cvt.u64.u32 %rd9, %r24;
    shl.b32 %r20, %r13, 5; add.u32 %r20, %r20, %r25; add.u32 %r20, %r20, 128; // qh off = 128 + half*32 + l_base

    shl.b32 %r18, %r13, 3;         // half*8
    shl.b32 %r26, %r14, 2; add.u32 %r18, %r18, %r26; // + qgroup*4
    shr.u32 %r26, %r15, 2; add.u32 %r18, %r18, %r26; // + is_sub
    add.u32 %r18, %r18, 192;       // scales off

    shl.b32 %r21, %r14, 2;         // ql_shift = qgroup*4 (0 or 4), also qh_shift1 = qgroup*4
    add.u32 %r22, %r21, 2;         // qh_shift2 = qh_shift1 + 2

    shl.b32 %r16, %r13, 7;
    shl.b32 %r26, %r14, 6; add.u32 %r16, %r16, %r26;
    add.u32 %r16, %r16, %r25;      // x_qs off
    shl.b32 %r17, %r13, 2;
    shl.b32 %r26, %r14, 1; add.u32 %r17, %r17, %r26;
    shl.b32 %r17, %r17, 2;         // x_d off (bytes)

    shl.b32 %r33, %r11, 8;
    shl.b32 %r34, %r11, 5;
    ld.param.u64 %rd7, [p_xqs];
    ld.param.u64 %rd8, [p_xd];
    cvt.u64.u32 %rd10, %r16; add.u64 %rd7, %rd7, %rd10;
    cvt.u64.u32 %rd11, %r17; add.u64 %rd8, %rd8, %rd11;
    {"mul.lo.u32 %r35, %r4, %r32; mul.wide.u32 %rd10, %r35, %r33; add.u64 %rd7, %rd7, %rd10; mul.wide.u32 %rd11, %r35, %r34; add.u64 %rd8, %rd8, %rd11;" if is_down else ""}

    min.u32 %c_one, %r1, 1;
    mul.lo.u32 %c_one, %c_one, 16843009;
    mul.lo.u32 %c_m15, %c_one, 15;
    mul.lo.u32 %c_m3, %c_one, 3;
    mov.f32 %acc0, 0.0; mov.f32 %acc1, 0.0; mov.f32 %acc2, 0.0; mov.f32 %acc3, 0.0;
    mov.f32 %acc4, 0.0; mov.f32 %acc5, 0.0; mov.f32 %acc6, 0.0; mov.f32 %acc7, 0.0;
    mov.u32 %r19, 0;
SB_LOOP:
    setp.ge.u32 %p2, %r19, %r11;
    @%p2 bra REDUCE;

    ld.global.nc.u16 %h0, [%rd3+208];
    cvt.f32.f16 %f1, %h0;

    cvt.u64.u32 %rd12, %r18; add.u64 %rd12, %rd3, %rd12;
    ld.global.nc.s8 %sc0, [%rd12];
    ld.global.nc.s8 %sc1, [%rd12+2];
    cvt.rn.f32.s32 %f5, %sc0; mul.f32 %f5, %f1, %f5;
    cvt.rn.f32.s32 %f7, %sc1; mul.f32 %f7, %f1, %f7;

    // Safe 2-byte aligned loads (210 % 4 == 2)
    add.u64 %rd13, %rd3, %rd9;
    ld.global.cs.u16 %r26, [%rd13];    ld.global.cs.u16 %r27, [%rd13+2];
    shl.b32 %r27, %r27, 16; or.b32 %r28, %r26, %r27; // ql[l..l+4]
    ld.global.cs.u16 %r26, [%rd13+32]; ld.global.cs.u16 %r27, [%rd13+34];
    shl.b32 %r27, %r27, 16; or.b32 %r29, %r26, %r27; // ql[l+32..l+36]

    cvt.u64.u32 %rd12, %r20; add.u64 %rd12, %rd3, %rd12;
    ld.global.cs.u16 %r26, [%rd12];    ld.global.cs.u16 %r27, [%rd12+2];
    shl.b32 %r27, %r27, 16; or.b32 %qh, %r26, %r27;  // qh[l..l+4]

    shr.u32 %r28, %r28, %r21; and.b32 %r28, %r28, %c_m15;
    shr.u32 %r26, %qh, %r21;  and.b32 %r26, %r26, %c_m3; shl.b32 %r26, %r26, 4;
    or.b32 %r28, %r28, %r26; // unsigned 0..63 for first 4 weights

    shr.u32 %r29, %r29, %r21; and.b32 %r29, %r29, %c_m15;
    shr.u32 %r26, %qh, %r22;  and.b32 %r26, %r26, %c_m3; shl.b32 %r26, %r26, 4;
    or.b32 %r29, %r29, %r26; // unsigned 0..63 for second 4 weights

    mov.u64 %rd14, %rd7; mov.u64 %rd15, %rd8;
    cvt.u64.u32 %rd16, %r33; cvt.u64.u32 %rd17, %r34;
    {"".join(tok_steps)}

    add.u64 %rd3, %rd3, 210;
    add.u64 %rd7, %rd7, 256;
    add.u64 %rd8, %rd8, 32;
    add.u32 %r19, %r19, 1;
    bra SB_LOOP;

REDUCE:
    ld.param.u64 %rd12, [p_out];
    {"ld.param.u64 %rd14, [p_tokw]; shl.b32 %r35, %r4, 3; mul.wide.u32 %rd15, %r35, 4; add.u64 %rd14, %rd14, %rd15;" if is_down else "mul.lo.u32 %r35, %r4, %r32;"}
    {"".join(_moe_reduce_store(t, is_down) for t in range(8))}
DONE:
    ret;
}}
"""


def _gen_moe_q8raw_kernel(is_down: bool) -> str:
    """GGML raw Q8_0: 34B (2-byte aligned!) per 32 weights: [0..2] f16 d, [2..34] i8 qs.
    p_nsb = ncols / 32 (number of 32-elem blocks; multiple of 8).
    32 lanes = 4 blocks = 128 weights per iteration (8 lanes/block, 4 weights/lane via two u16 loads).
    """
    name = "moe_q8_0_raw_dn_slot" if is_down else "moe_q8_0_raw_gu_slot"
    extra_param = "    .param .u64 p_tokw,\n" if is_down else ""
    tok_steps = []
    for t in range(8):
        tok_steps.append(f"""
    and.b32 %bit, %mask, {1 << t};
    setp.eq.u32 %p5, %bit, 0;
    @%p5 bra SK_T{t};
    ld.global.nc.u32 %r30, [%rd14];
    ld.global.nc.f32 %f3, [%rd15];
    mov.s32 %s0, 0;
    dp4a.s32.s32 %s0, %r28, %r30, %s0;
    cvt.rn.f32.s32 %f9, %s0;
    mul.f32 %f13, %f1, %f3;
    fma.rn.f32 %acc{t}, %f13, %f9, %acc{t};
SK_T{t}:
    {"add.u64 %rd14, %rd14, %rd16; add.u64 %rd15, %rd15, %rd17;" if t < 7 else ""}
""")
    return f"""
.visible .entry {name}(
    .param .u64 p_slot_va,
    .param .u64 p_mask,
{extra_param}    .param .u64 p_xqs,
    .param .u64 p_xd,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_nblk,
    .param .u32 p_btok
) {{
    .reg .pred %p<6>;
    .reg .b16 %h0;
    .reg .b32 %r<36>;
    .reg .s32 %s0;
    .reg .u32 %mask, %bit;
    .reg .f32 %f<16>;
    .reg .f32 %acc<8>;
    .reg .b64 %rd<18>;

    ld.param.u32 %r1, [p_nrows];
    ld.param.u32 %r11, [p_nblk];
    ld.param.u32 %r32, [p_btok];
    add.u32 %r2, %r1, 3; shr.u32 %r2, %r2, 2;
    mov.u32 %r3, %ctaid.x;
    div.u32 %r4, %r3, %r2;
    rem.u32 %r5, %r3, %r2;

    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;
    shr.u32 %r8, %r6, 5;
    shl.b32 %r9, %r5, 2; add.u32 %r9, %r9, %r8;
    setp.ge.u32 %p4, %r9, %r1;
    @%p4 bra DONE;

    ld.param.u64 %rd1, [p_mask];
    mul.wide.u32 %rd2, %r4, 4; add.u64 %rd2, %rd1, %rd2;
    ld.global.nc.u32 %mask, [%rd2];
    setp.eq.u32 %p4, %mask, 0;
    @%p4 bra DONE;

    ld.param.u64 %rd0, [p_slot_va];
    mul.wide.u32 %rd2, %r4, 8; add.u64 %rd2, %rd0, %rd2;
    ld.global.nc.u64 %rd3, [%rd2];
    mul.lo.u32 %r12, %r11, 34;
    mul.wide.u32 %rd6, %r9, %r12;
    add.u64 %rd3, %rd3, %rd6;

    shr.u32 %r13, %r7, 3;          // blk_in_step 0..3
    and.b32 %r14, %r7, 7;          // quad 0..7
    mul.lo.u32 %r15, %r13, 34;
    cvt.u64.u32 %rd9, %r15;        // d byte off
    shl.b32 %r16, %r14, 2; add.u32 %r16, %r16, 2;
    cvt.u64.u32 %rd12, %r16;       // qs off within block

    shl.b32 %r17, %r7, 2;          // x_qs lane off = lane*4
    shl.b32 %r18, %r13, 2;         // x_d lane off = blk_in_step*4

    shl.b32 %r33, %r11, 5;         // x_qs row stride = nblk*32
    shl.b32 %r34, %r11, 2;         // x_d row stride = nblk*4
    ld.param.u64 %rd7, [p_xqs];
    ld.param.u64 %rd8, [p_xd];
    cvt.u64.u32 %rd10, %r17; add.u64 %rd7, %rd7, %rd10;
    cvt.u64.u32 %rd11, %r18; add.u64 %rd8, %rd8, %rd11;
    {"mul.lo.u32 %r35, %r4, %r32; mul.wide.u32 %rd10, %r35, %r33; add.u64 %rd7, %rd7, %rd10; mul.wide.u32 %rd11, %r35, %r34; add.u64 %rd8, %rd8, %rd11;" if is_down else ""}
    add.u64 %rd3, %rd3, %rd9;

    mov.f32 %acc0, 0.0; mov.f32 %acc1, 0.0; mov.f32 %acc2, 0.0; mov.f32 %acc3, 0.0;
    mov.f32 %acc4, 0.0; mov.f32 %acc5, 0.0; mov.f32 %acc6, 0.0; mov.f32 %acc7, 0.0;
    mov.u32 %r19, 0;
BLK_LOOP:
    setp.ge.u32 %p2, %r19, %r11;
    @%p2 bra REDUCE;
    ld.global.nc.u16 %h0, [%rd3];
    cvt.f32.f16 %f1, %h0;
    add.u64 %rd13, %rd3, %rd12;
    ld.global.cs.u16 %r26, [%rd13];
    ld.global.cs.u16 %r27, [%rd13+2];
    shl.b32 %r27, %r27, 16; or.b32 %r28, %r26, %r27;

    mov.u64 %rd14, %rd7; mov.u64 %rd15, %rd8;
    cvt.u64.u32 %rd16, %r33; cvt.u64.u32 %rd17, %r34;
    {"".join(tok_steps)}

    add.u64 %rd3, %rd3, 136;       // 4 * 34
    add.u64 %rd7, %rd7, 128;       // 4 * 32
    add.u64 %rd8, %rd8, 16;        // 4 * 4
    add.u32 %r19, %r19, 4;
    bra BLK_LOOP;

REDUCE:
    ld.param.u64 %rd12, [p_out];
    {"ld.param.u64 %rd14, [p_tokw]; shl.b32 %r35, %r4, 3; mul.wide.u32 %rd15, %r35, 4; add.u64 %rd14, %rd14, %rd15;" if is_down else "mul.lo.u32 %r35, %r4, %r32;"}
    {"".join(_moe_reduce_store(t, is_down) for t in range(8))}
DONE:
    ret;
}}
"""


def _gen_moe_iq4xs_kernel(is_down: bool) -> str:
    """sm_75 INT8 Tensor Core (mma.sync.m8n8k16.s8.s8) grouped IQ4_XS MoE kernel (16 rows/CTA).
    Decodes KVALUES_IQ4NL via branchless register PRMT + LOP3.LUT (zero shared-memory LUT traffic).
    Launch: grid=(div_ceil(nrows, 16) * n_exp), block=128.
    """
    kvals = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
    lut0, lut1, lut2, lut3 = struct.unpack("<4I", struct.pack("<16b", *kvals))
    name = "moe_iq4_xs_dn_slot" if is_down else "moe_iq4_xs_gu_slot"
    extra_param = "    .param .u64 p_tokw,\n" if is_down else ""
    def _st(acc: str, row_r: str, tok_r: str, tw_off: int) -> str:
        if is_down:
            return f"ld.global.nc.f32 %f14, [%rd14+{tw_off}]; mul.f32 {acc}, {acc}, %f14; mad.lo.u32 %r20, {tok_r}, %r1, {row_r}; mul.wide.u32 %rd13, %r20, 4; add.u64 %rd13, %rd12, %rd13; red.global.add.f32 [%rd13], {acc};"
        return f"add.u32 %r20, %r35, {tok_r}; mad.lo.u32 %r20, %r20, %r1, {row_r}; mul.wide.u32 %rd13, %r20, 4; add.u64 %rd13, %rd12, %rd13; st.global.f32 [%rd13], {acc};"
    def _lut4(src: str, dst: str) -> str:
        return (
            f"    and.b32 %lt0, {src}, 0x07000700; shr.u32 %lt0, %lt0, 4;\n"
            f"    lop3.b32 %lt0, {src}, 0x00070007, %lt0, 0xea;\n"
            f"    prmt.b32 %lsel, %lt0, 0, 0x0020;\n"
            f"    prmt.b32 %llo, %lut0, %lut1, %lsel;\n"
            f"    prmt.b32 %lhi, %lut2, %lut3, %lsel;\n"
            f"    and.b32 %lt0, {src}, 0x08080808; shr.u32 %lt0, %lt0, 3; mul.lo.u32 %lt0, %lt0, 255;\n"
            f"    lop3.b32 {dst}, %llo, %lhi, %lt0, 0xd8;\n"
        )
    def _tile(ptr: str, acc0: str, acc1: str) -> str:
        return (
            f"    ld.global.nc.v2.u32 {{%hw0, %hw1}}, [{ptr}];\n"
            f"    mov.b32 {{%h0, %h1}}, %hw0;\n"
            f"    cvt.f32.f16 %f1, %h0;\n"
            f"    cvt.u32.u16 %r22, %h1;\n"
            f"    shr.u32 %r20, %hw1, %lsh; and.b32 %r20, %r20, 15;\n"
            f"    shr.u32 %r24, %r22, %hsh; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r20, %r20, %r24;\n"
            f"    sub.s32 %s0, %r20, 32; cvt.rn.f32.s32 %f5, %s0; mul.f32 %f5, %f1, %f5;\n"
            f"    add.u32 %r23, %lsh, 4; shr.u32 %r21, %hw1, %r23; and.b32 %r21, %r21, 15;\n"
            f"    add.u32 %r23, %hsh, 2; shr.u32 %r25, %r22, %r23; and.b32 %r25, %r25, 3; shl.b32 %r25, %r25, 4; or.b32 %r21, %r21, %r25;\n"
            f"    sub.s32 %s1, %r21, 32; cvt.rn.f32.s32 %f7, %s1; mul.f32 %f7, %f1, %f7;\n"
            f"    add.u64 %rd13, {ptr}, %rd9;\n"
            f"    ld.global.cs.u32 %wp0, [%rd13];\n"
            f"    ld.global.cs.u32 %wp1, [%rd13+16];\n"
            + _lut4("%wp0", "%w0")
            + "    shr.u32 %wph, %wp0, 4;\n"
            + _lut4("%wph", "%w1")
            + "    mov.s32 %d0, 0; mov.s32 %d1, 0;\n"
            + "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%w0}, {%x0}, {%d0, %d1};\n"
            + "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%w1}, {%x1}, {%d0, %d1};\n"
            + f"    cvt.rn.f32.s32 %f9, %d0; mul.f32 %f13, %f5, %f9; fma.rn.f32 {acc0}, %f13, %xd00, {acc0};\n"
            + f"    cvt.rn.f32.s32 %f9, %d1; mul.f32 %f13, %f5, %f9; fma.rn.f32 {acc1}, %f13, %xd10, {acc1};\n"
            + _lut4("%wp1", "%w0")
            + "    shr.u32 %wph, %wp1, 4;\n"
            + _lut4("%wph", "%w1")
            + "    mov.s32 %d0, 0; mov.s32 %d1, 0;\n"
            + "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%w0}, {%x2}, {%d0, %d1};\n"
            + "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%w1}, {%x3}, {%d0, %d1};\n"
            + f"    cvt.rn.f32.s32 %f9, %d0; mul.f32 %f13, %f7, %f9; fma.rn.f32 {acc0}, %f13, %xd01, {acc0};\n"
            + f"    cvt.rn.f32.s32 %f9, %d1; mul.f32 %f13, %f7, %f9; fma.rn.f32 {acc1}, %f13, %xd11, {acc1};\n"
        )
    return f"""
.visible .entry {name}(
    .param .u64 p_slot_va,
    .param .u64 p_mask,
{extra_param}    .param .u64 p_xqs,
    .param .u64 p_xd,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_nsb,
    .param .u32 p_btok
) {{
    .shared .align 16 .f32 sm_red[512];
    .reg .pred %p<5>, %prA, %prB, %ptc, %pt0, %pt1;
    .reg .b16 %h<2>;
    .reg .b32 %r<36>, %r9B, %hw0, %hw1, %wp0, %wp1, %wph, %w0, %w1;
    .reg .b32 %x0, %x1, %x2, %x3, %lsh, %hsh, %rloc, %ql, %t0, %t1, %smp, %mask;
    .reg .b32 %lut0, %lut1, %lut2, %lut3, %lt0, %lsel, %llo, %lhi;
    .reg .s32 %d0, %d1, %s0, %s1;
    .reg .f32 %f<16>, %xd00, %xd01, %xd10, %xd11, %accA0, %accA1, %accB0, %accB1;
    .reg .b64 %rd<18>, %rd3B;

    ld.param.u32 %r1, [p_nrows];
    ld.param.u32 %r11, [p_nsb];
    ld.param.u32 %r32, [p_btok];
    add.u32 %r2, %r1, 15; shr.u32 %r2, %r2, 4;
    mov.u32 %r3, %ctaid.x;
    div.u32 %r4, %r3, %r2;
    rem.u32 %r5, %r3, %r2;

    ld.param.u64 %rd1, [p_mask];
    mul.wide.u32 %rd2, %r4, 4; add.u64 %rd2, %rd1, %rd2;
    ld.global.nc.u32 %mask, [%rd2];
    setp.eq.u32 %p4, %mask, 0;
    @%p4 bra DONE;

    mov.b32 %lut0, 0x{lut0:08x};
    mov.b32 %lut1, 0x{lut1:08x};
    mov.b32 %lut2, 0x{lut2:08x};
    mov.b32 %lut3, 0x{lut3:08x};

    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;
    shr.u32 %r8, %r6, 5;
    shr.u32 %rloc, %r7, 2;
    and.b32 %ql, %r7, 3;
    shl.b32 %t0, %ql, 1;
    add.u32 %t1, %t0, 1;
    shl.b32 %lsh, %r8, 3;
    shl.b32 %hsh, %r8, 2;

    shl.b32 %r9, %r5, 4; add.u32 %r9, %r9, %rloc;
    add.u32 %r9B, %r9, 8;
    setp.lt.u32 %prA, %r9, %r1;
    setp.lt.u32 %prB, %r9B, %r1;
    sub.u32 %r10, %r1, 1;
    min.u32 %r14, %r9B, %r10;
    min.u32 %r10, %r9, %r10;

    shr.u32 %r26, %mask, %rloc; and.b32 %r26, %r26, 1; setp.ne.u32 %ptc, %r26, 0;
    shr.u32 %r26, %mask, %t0;   and.b32 %r26, %r26, 1; setp.ne.u32 %pt0, %r26, 0;
    shr.u32 %r26, %mask, %t1;   and.b32 %r26, %r26, 1; setp.ne.u32 %pt1, %r26, 0;

    ld.param.u64 %rd0, [p_slot_va];
    mul.wide.u32 %rd2, %r4, 8; add.u64 %rd2, %rd0, %rd2;
    ld.global.nc.u64 %rd0, [%rd2];
    mul.lo.u32 %r12, %r11, 136;
    mul.wide.u32 %rd6, %r10, %r12; add.u64 %rd3, %rd0, %rd6;
    mul.wide.u32 %rd6, %r14, %r12; add.u64 %rd3B, %rd0, %rd6;

    shl.b32 %r15, %r8, 5; shl.b32 %r26, %ql, 2; add.u32 %r15, %r15, %r26; add.u32 %r15, %r15, 8;
    cvt.u64.u32 %rd9, %r15;

    shl.b32 %r33, %r11, 8;
    shl.b32 %r34, %r11, 5;
    ld.param.u64 %rd7, [p_xqs];
    ld.param.u64 %rd8, [p_xd];
    {"mul.lo.u32 %r35, %r4, %r32; mul.wide.u32 %rd10, %r35, %r33; add.u64 %rd7, %rd7, %rd10; mul.wide.u32 %rd11, %r35, %r34; add.u64 %rd8, %rd8, %rd11;" if is_down else ""}
    shl.b32 %r16, %r8, 6; add.u32 %r16, %r16, %r26;
    mul.wide.u32 %rd10, %rloc, %r33; add.u64 %rd7, %rd7, %rd10;
    cvt.u64.u32 %rd10, %r16; add.u64 %rd7, %rd7, %rd10;

    shl.b32 %r17, %r8, 3; cvt.u64.u32 %rd10, %r17; add.u64 %rd8, %rd8, %rd10;
    mul.wide.u32 %rd10, %t0, %r34; add.u64 %rd15, %rd8, %rd10;
    mul.wide.u32 %rd10, %t1, %r34; add.u64 %rd16, %rd8, %rd10;

    mov.f32 %accA0, 0.0; mov.f32 %accA1, 0.0;
    mov.f32 %accB0, 0.0; mov.f32 %accB1, 0.0;
    mov.u32 %r19, 0;
SB_LOOP:
    setp.ge.u32 %p2, %r19, %r11;
    @%p2 bra REDUCE;

    mov.b32 %x0, 0; mov.b32 %x1, 0; mov.b32 %x2, 0; mov.b32 %x3, 0;
    @%ptc ld.global.nc.u32 %x0, [%rd7];
    @%ptc ld.global.nc.u32 %x1, [%rd7+16];
    @%ptc ld.global.nc.u32 %x2, [%rd7+32];
    @%ptc ld.global.nc.u32 %x3, [%rd7+48];
    mov.f32 %xd00, 0.0; mov.f32 %xd01, 0.0;
    mov.f32 %xd10, 0.0; mov.f32 %xd11, 0.0;
    @%pt0 ld.global.nc.v2.f32 {{%xd00, %xd01}}, [%rd15];
    @%pt1 ld.global.nc.v2.f32 {{%xd10, %xd11}}, [%rd16];

{_tile("%rd3", "%accA0", "%accA1")}
{_tile("%rd3B", "%accB0", "%accB1")}

    add.u64 %rd3, %rd3, 136;
    add.u64 %rd3B, %rd3B, 136;
    add.u64 %rd7, %rd7, 256;
    add.u64 %rd15, %rd15, 32;
    add.u64 %rd16, %rd16, 32;
    add.u32 %r19, %r19, 1;
    bra SB_LOOP;

REDUCE:
    shl.b32 %r26, %r8, 7; shl.b32 %r25, %r7, 2; add.u32 %r26, %r26, %r25; shl.b32 %r26, %r26, 2;
    mov.u32 %smp, sm_red; add.u32 %smp, %smp, %r26;
    st.shared.v4.f32 [%smp], {{%accA0, %accA1, %accB0, %accB1}};
    bar.sync 0;
    setp.ne.u32 %p3, %r8, 0;
    @%p3 bra DONE;
    ld.shared.v4.f32 {{%f5, %f6, %f7, %f8}}, [%smp+512];  add.f32 %accA0, %accA0, %f5; add.f32 %accA1, %accA1, %f6; add.f32 %accB0, %accB0, %f7; add.f32 %accB1, %accB1, %f8;
    ld.shared.v4.f32 {{%f5, %f6, %f7, %f8}}, [%smp+1024]; add.f32 %accA0, %accA0, %f5; add.f32 %accA1, %accA1, %f6; add.f32 %accB0, %accB0, %f7; add.f32 %accB1, %accB1, %f8;
    ld.shared.v4.f32 {{%f5, %f6, %f7, %f8}}, [%smp+1536]; add.f32 %accA0, %accA0, %f5; add.f32 %accA1, %accA1, %f6; add.f32 %accB0, %accB0, %f7; add.f32 %accB1, %accB1, %f8;
    ld.param.u64 %rd12, [p_out];
    {"ld.param.u64 %rd14, [p_tokw]; shl.b32 %r35, %r4, 3; add.u32 %r35, %r35, %t0; mul.wide.u32 %rd15, %r35, 4; add.u64 %rd14, %rd14, %rd15;" if is_down else "mul.lo.u32 %r35, %r4, %r32;"}
    @!%prA bra STB;
    @!%pt0 bra STA1;
    {_st("%accA0", "%r9", "%t0", 0)}
STA1:
    @!%pt1 bra STB;
    {_st("%accA1", "%r9", "%t1", 4)}
STB:
    @!%prB bra DONE;
    @!%pt0 bra STB1;
    {_st("%accB0", "%r9B", "%t0", 0)}
STB1:
    @!%pt1 bra DONE;
    {_st("%accB1", "%r9B", "%t1", 4)}
DONE:
    ret;
}}
"""


def _gen_matmul_q8_b() -> str:
    """Universal batched B=1..=8 Q8_0 (repacked qs+ds) x Q8_0 GEMM.
    - B=1: 2-row/warp dp4a GEMV (339 GB/s GDDR6). Launch: grid=div_ceil(nrows, 8), block=128.
    - B=2..=8: 2-tile (16 rows/CTA!) 4-warp split-K sm_75 IMMA m8n8k16.s8.s8 sharing x/xd across
      all 16 output rows with exact-permutation v2.u32 32B-sector loads.
      Launch: grid=div_ceil(nrows, 16), block=128.
    """
    return r"""
.visible .entry matmul_q8_0_dp4a_b(
    .param .u64 p_wqs,
    .param .u64 p_wds,
    .param .u64 p_xqs,
    .param .u64 p_xd,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_ncols,
    .param .u32 p_btok
) {
    .shared .align 16 .f32 sm_red[512];
    .reg .pred %p<4>, %prA, %prB, %ptc, %pt0, %pt1;
    .reg .b16 %h0, %h1;
    .reg .b32 %r<18>, %r6B, %w0, %w1, %w2, %w3, %x0, %x1, %btok, %rloc, %ql, %t0, %t1, %smp;
    .reg .s32 %d0, %d1;
    .reg .f32 %f<8>, %xd0, %xd1, %accA0, %accA1, %accB0, %accB1;
    .reg .b64 %rd<18>;

    ld.param.u32 %r1, [p_nrows];
    ld.param.u32 %r2, [p_ncols];
    ld.param.u32 %btok, [p_btok];
    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    shr.u32 %r7, %r2, 5;
    setp.eq.u32 %p1, %btok, 1;
    @%p1 bra B1_PATH;

    // ---- B=2..=8: 16 rows/CTA (2x8 IMMA tiles sharing x & xd!) ----
    shr.u32 %rloc, %r4, 2;
    and.b32 %ql, %r4, 3;
    shl.b32 %t0, %ql, 1;
    add.u32 %t1, %t0, 1;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4; add.u32 %r6, %r6, %rloc;
    add.u32 %r6B, %r6, 8;
    setp.lt.u32 %prA, %r6, %r1;
    setp.lt.u32 %prB, %r6B, %r1;
    sub.u32 %r14, %r1, 1;
    min.u32 %r15, %r6B, %r14;
    min.u32 %r14, %r6, %r14;
    setp.lt.u32 %ptc, %rloc, %btok;
    setp.lt.u32 %pt0, %t0, %btok;
    setp.lt.u32 %pt1, %t1, %btok;

    shl.b32 %r9, %r5, 5; shl.b32 %r10, %ql, 3; add.u32 %r9, %r9, %r10;
    ld.param.u64 %rd0, [p_wqs]; cvt.u64.u32 %rd3, %r9; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %r14, %r2; add.u64 %rd1, %rd0, %rd2;
    mul.wide.u32 %rd2, %r15, %r2; add.u64 %rd5, %rd0, %rd2;

    ld.param.u64 %rd0, [p_wds]; mul.wide.u32 %rd3, %r5, 2; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %r14, %r7; shl.b64 %rd2, %rd2, 1; add.u64 %rd4, %rd0, %rd2;
    mul.wide.u32 %rd2, %r15, %r7; shl.b64 %rd2, %rd2, 1; add.u64 %rd6, %rd0, %rd2;

    ld.param.u64 %rd0, [p_xqs]; cvt.u64.u32 %rd3, %r9; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %rloc, %r2; add.u64 %rd7, %rd0, %rd2;

    ld.param.u64 %rd0, [p_xd]; mul.wide.u32 %rd3, %r5, 4; add.u64 %rd0, %rd0, %rd3;
    shl.b32 %r12, %r7, 2;
    mul.wide.u32 %rd2, %t0, %r12; add.u64 %rd8, %rd0, %rd2;
    mul.wide.u32 %rd2, %t1, %r12; add.u64 %rd9, %rd0, %rd2;

    mov.f32 %accA0, 0.0; mov.f32 %accA1, 0.0;
    mov.f32 %accB0, 0.0; mov.f32 %accB1, 0.0;
    mov.u32 %r11, %r5;
KL_IMMA:
    setp.ge.u32 %p2, %r11, %r7;
    @%p2 bra RED_IMMA;
    ld.global.nc.v2.u32 {%w0, %w1}, [%rd1];
    ld.global.nc.v2.u32 {%w2, %w3}, [%rd5];
    ld.global.nc.u16 %h0, [%rd4]; ld.global.nc.u16 %h1, [%rd6];
    cvt.f32.f16 %f1, %h0; cvt.f32.f16 %f6, %h1;
    mov.b32 %x0, 0; mov.b32 %x1, 0;
    @%ptc ld.global.nc.v2.u32 {%x0, %x1}, [%rd7];
    mov.f32 %xd0, 0.0; mov.f32 %xd1, 0.0;
    @%pt0 ld.global.nc.f32 %xd0, [%rd8];
    @%pt1 ld.global.nc.f32 %xd1, [%rd9];
    mov.s32 %d0, 0; mov.s32 %d1, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%w0}, {%x0}, {%d0, %d1};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%w1}, {%x1}, {%d0, %d1};
    cvt.rn.f32.s32 %f2, %d0; mul.f32 %f4, %f1, %xd0; fma.rn.f32 %accA0, %f4, %f2, %accA0;
    cvt.rn.f32.s32 %f3, %d1; mul.f32 %f5, %f1, %xd1; fma.rn.f32 %accA1, %f5, %f3, %accA1;
    mov.s32 %d0, 0; mov.s32 %d1, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%w2}, {%x0}, {%d0, %d1};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%w3}, {%x1}, {%d0, %d1};
    cvt.rn.f32.s32 %f2, %d0; mul.f32 %f4, %f6, %xd0; fma.rn.f32 %accB0, %f4, %f2, %accB0;
    cvt.rn.f32.s32 %f3, %d1; mul.f32 %f5, %f6, %xd1; fma.rn.f32 %accB1, %f5, %f3, %accB1;
    add.u64 %rd1, %rd1, 128; add.u64 %rd5, %rd5, 128;
    add.u64 %rd4, %rd4, 8;   add.u64 %rd6, %rd6, 8;
    add.u64 %rd7, %rd7, 128;
    add.u64 %rd8, %rd8, 16;  add.u64 %rd9, %rd9, 16;
    add.u32 %r11, %r11, 4;
    bra KL_IMMA;

RED_IMMA:
    shl.b32 %r15, %r5, 7; shl.b32 %r16, %r4, 2; add.u32 %r15, %r15, %r16; shl.b32 %r15, %r15, 2;
    mov.u32 %smp, sm_red; add.u32 %smp, %smp, %r15;
    st.shared.v4.f32 [%smp], {%accA0, %accA1, %accB0, %accB1};
    bar.sync 0;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra DONE;
    ld.shared.v4.f32 {%f2, %f3, %f4, %f5}, [%smp+512];  add.f32 %accA0, %accA0, %f2; add.f32 %accA1, %accA1, %f3; add.f32 %accB0, %accB0, %f4; add.f32 %accB1, %accB1, %f5;
    ld.shared.v4.f32 {%f2, %f3, %f4, %f5}, [%smp+1024]; add.f32 %accA0, %accA0, %f2; add.f32 %accA1, %accA1, %f3; add.f32 %accB0, %accB0, %f4; add.f32 %accB1, %accB1, %f5;
    ld.shared.v4.f32 {%f2, %f3, %f4, %f5}, [%smp+1536]; add.f32 %accA0, %accA0, %f2; add.f32 %accA1, %accA1, %f3; add.f32 %accB0, %accB0, %f4; add.f32 %accB1, %accB1, %f5;
    ld.param.u64 %rd12, [p_out];
    @!%prA bra STB_8;
    @!%pt0 bra STA1_8;
    mad.lo.u32 %r12, %t0, %r1, %r6; mul.wide.u32 %rd13, %r12, 4; add.u64 %rd13, %rd12, %rd13; st.global.f32 [%rd13], %accA0;
STA1_8:
    @!%pt1 bra STB_8;
    mad.lo.u32 %r12, %t1, %r1, %r6; mul.wide.u32 %rd13, %r12, 4; add.u64 %rd13, %rd12, %rd13; st.global.f32 [%rd13], %accA1;
STB_8:
    @!%prB bra DONE;
    @!%pt0 bra STB1_8;
    mad.lo.u32 %r12, %t0, %r1, %r6B; mul.wide.u32 %rd13, %r12, 4; add.u64 %rd13, %rd12, %rd13; st.global.f32 [%rd13], %accB0;
STB1_8:
    @!%pt1 bra DONE;
    mad.lo.u32 %r12, %t1, %r1, %r6B; mul.wide.u32 %rd13, %r12, 4; add.u64 %rd13, %rd12, %rd13; st.global.f32 [%rd13], %accB1;
    ret;

    // ---- B=1: 2-row/warp dp4a GEMV (339 GB/s GDDR6) ----
B1_PATH:
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 3; shl.b32 %r13, %r5, 1; add.u32 %r6, %r6, %r13;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;
    add.u32 %r14, %r6, 1;
    setp.lt.u32 %p0, %r14, %r1;
    @!%p0 mov.u32 %r14, %r6;
    shr.u32 %r8, %r4, 2;
    shl.b32 %r9, %r4, 3;
    ld.param.u64 %rd0, [p_wqs]; cvt.u64.u32 %rd3, %r9;
    mul.wide.u32 %rd2, %r6, %r2;  add.u64 %rd1, %rd0, %rd2; add.u64 %rd1, %rd1, %rd3;
    mul.wide.u32 %rd2, %r14, %r2; add.u64 %rd5, %rd0, %rd2; add.u64 %rd5, %rd5, %rd3;
    ld.param.u64 %rd0, [p_wds]; mul.wide.u32 %rd3, %r8, 2;
    mul.wide.u32 %rd2, %r6, %r7;  shl.b64 %rd2, %rd2, 1; add.u64 %rd4, %rd0, %rd2; add.u64 %rd4, %rd4, %rd3;
    mul.wide.u32 %rd2, %r14, %r7; shl.b64 %rd2, %rd2, 1; add.u64 %rd6, %rd0, %rd2; add.u64 %rd6, %rd6, %rd3;
    ld.param.u64 %rd7, [p_xqs]; cvt.u64.u32 %rd3, %r9; add.u64 %rd7, %rd7, %rd3;
    ld.param.u64 %rd8, [p_xd];  mul.wide.u32 %rd3, %r8, 4; add.u64 %rd8, %rd8, %rd3;
    mov.f32 %accA0, 0.0; mov.f32 %accA1, 0.0;
    mov.u32 %r11, 0;
KL_B1:
    setp.ge.u32 %p2, %r11, %r2;
    @%p2 bra RED_B1;
    ld.global.cs.v2.u32 {%w0, %w1}, [%rd1];
    ld.global.cs.v2.u32 {%w2, %w3}, [%rd5];
    ld.global.nc.u16 %h0, [%rd4]; ld.global.nc.u16 %h1, [%rd6];
    cvt.f32.f16 %f1, %h0; cvt.f32.f16 %f2, %h1;
    ld.global.nc.v2.u32 {%x0, %x1}, [%rd7];
    ld.global.nc.f32 %f3, [%rd8];
    mov.s32 %d0, 0; dp4a.s32.s32 %d0, %w0, %x0, %d0; dp4a.s32.s32 %d0, %w1, %x1, %d0;
    cvt.rn.f32.s32 %f4, %d0; mul.f32 %f5, %f1, %f3; fma.rn.f32 %accA0, %f5, %f4, %accA0;
    mov.s32 %d1, 0; dp4a.s32.s32 %d1, %w2, %x0, %d1; dp4a.s32.s32 %d1, %w3, %x1, %d1;
    cvt.rn.f32.s32 %f4, %d1; mul.f32 %f5, %f2, %f3; fma.rn.f32 %accA1, %f5, %f4, %accA1;
    add.u64 %rd1, %rd1, 256; add.u64 %rd5, %rd5, 256;
    add.u64 %rd4, %rd4, 16;  add.u64 %rd6, %rd6, 16;
    add.u64 %rd7, %rd7, 256; add.u64 %rd8, %rd8, 32;
    add.u32 %r11, %r11, 256;
    bra KL_B1;
RED_B1:
    shfl.sync.bfly.b32 %f6, %accA0, 16, 31, 0xffffffff; add.f32 %accA0, %accA0, %f6;
    shfl.sync.bfly.b32 %f6, %accA0,  8, 31, 0xffffffff; add.f32 %accA0, %accA0, %f6;
    shfl.sync.bfly.b32 %f6, %accA0,  4, 31, 0xffffffff; add.f32 %accA0, %accA0, %f6;
    shfl.sync.bfly.b32 %f6, %accA0,  2, 31, 0xffffffff; add.f32 %accA0, %accA0, %f6;
    shfl.sync.bfly.b32 %f6, %accA0,  1, 31, 0xffffffff; add.f32 %accA0, %accA0, %f6;
    shfl.sync.bfly.b32 %f6, %accA1, 16, 31, 0xffffffff; add.f32 %accA1, %accA1, %f6;
    shfl.sync.bfly.b32 %f6, %accA1,  8, 31, 0xffffffff; add.f32 %accA1, %accA1, %f6;
    shfl.sync.bfly.b32 %f6, %accA1,  4, 31, 0xffffffff; add.f32 %accA1, %accA1, %f6;
    shfl.sync.bfly.b32 %f6, %accA1,  2, 31, 0xffffffff; add.f32 %accA1, %accA1, %f6;
    shfl.sync.bfly.b32 %f6, %accA1,  1, 31, 0xffffffff; add.f32 %accA1, %accA1, %f6;
    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra DONE;
    ld.param.u64 %rd12, [p_out];
    mul.wide.u32 %rd13, %r6, 4; add.u64 %rd13, %rd12, %rd13;
    st.global.f32 [%rd13], %accA0;
    @%p0 st.global.f32 [%rd13+4], %accA1;
DONE:
    ret;
}
"""


def _q4_v4_imma_body(tiles: tuple[str, ...]) -> str:
    """Shared 4-block interleaved 128-bit v4.u32 IMMA m8n8k16.u8.s8 inner unroll."""
    out = ""
    for bi in range(4):
        xlo = f"%x{(bi & 1) * 2}"
        xhi = f"%x{(bi & 1) * 2 + 1}"
        if bi in (0, 2):
            off = bi * 32
            out += (
                "\n    mov.b32 %x0, 0; mov.b32 %x1, 0; mov.b32 %x2, 0; mov.b32 %x3, 0;\n"
                f"    @%ptc ld.global.nc.v2.u32 {{%x0, %x1}}, [%rd7+{off}];\n"
                f"    @%ptc ld.global.nc.v2.u32 {{%x2, %x3}}, [%rd7+{off + 32}];"
            )
        hidx = bi >> 1
        hsel = "%h0" if (bi & 1) == 0 else "%h1"
        out += f"""
    mov.s32 %s0, 0; mov.s32 %s1, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%s0, %s1}}, {{%c_one}}, {{{xlo}}}, {{%s0, %s1}};
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%s0, %s1}}, {{%c_one}}, {{{xhi}}}, {{%s0, %s1}};
    shl.b32 %s0, %s0, 3; neg.s32 %s0, %s0; shl.b32 %s1, %s1, 3; neg.s32 %s1, %s1;"""
        for t in tiles:
            tl = t.lower()
            out += f"""
    and.b32 %w0, %w{tl}{bi}, %c_m15; shr.u32 %w1, %w{tl}{bi}, 4; and.b32 %w1, %w1, %c_m15;
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%d0, %d1}}, {{%w0}}, {{{xlo}}}, {{%s0, %s1}};
    mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {{%d0, %d1}}, {{%w1}}, {{{xhi}}}, {{%d0, %d1}};
    mov.b32 {{%h0, %h1}}, %hd{tl}{hidx}; cvt.f32.f16 %f1, {hsel};
    cvt.rn.f32.s32 %f3, %d0; mul.f32 %f5, %f1, %xd0{bi}; fma.rn.f32 %acc{t}0, %f5, %f3, %acc{t}0;
    cvt.rn.f32.s32 %f4, %d1; mul.f32 %f6, %f1, %xd1{bi}; fma.rn.f32 %acc{t}1, %f6, %f4, %acc{t}1;"""
    return out


def _gen_matmul_q4_0_b() -> str:
    """Universal 3-tier 4-block quad-interleaved 128-bit v4.u32 repacked Q4_0 x Q8_0 GEMM (ncols % 128 == 0).
    Packing from repack_q8_0_to_q4_0: quad q = blk >> 2, b = blk & 3, g = 0..3, i = 0..3:
      byte[q*64 + g*16 + b*4 + i] = q[blk*32 + g*8 + i] | (q[blk*32 + g*8 + 4 + i] << 4).
    Each group g stores [blk0.u32[g], blk1.u32[g], blk2.u32[g], blk3.u32[g]] as 16B-aligned v4.u32 (LDG.E.128)
    so 4 lanes load 64 contiguous bytes (2 full 32B GDDR6 sectors) in one instruction.
    - matmul_q4_0_dp4a_b: B=1 coalesced v4.u32 dp4a GEMV (336 GB/s) + B=2..=8 32r/CTA 4-warp IMMA (265-301 GB/s).
    - matmul_q4_0_dp4a_b_16r: B=2..=8 16r/CTA 4-warp IMMA (64 regs, 100% occ, optimal for 512 < nrows < 12288).
    - matmul_q4_0_dp4a_b_8r: B=2..=8 8r/CTA 8-warp (256t) IMMA (54 regs, 4.25x faster on hc_di 288x8192).
    """
    b1_body = "".join(f"""
    ld.global.nc.v2.u32 {{%x0, %x1}}, [%rd7+{bi*32}];
    and.b32 %w0, %wa{bi}, %c_m15; shr.u32 %w1, %wa{bi}, 4; and.b32 %w1, %w1, %c_m15;
    mov.s32 %d0, 0; dp4a.u32.s32 %d0, %w0, %x0, %d0; dp4a.u32.s32 %d0, %w1, %x1, %d0;
    mov.b32 {{%h0, %h1}}, %hda{bi>>1}; cvt.f32.f16 %f1, %h{bi&1};
    cvt.rn.f32.s32 %f3, %d0; mul.f32 %f5, %f1, %xd0{bi}; fma.rn.f32 %accA0, %f5, %f3, %accA0;
    @%p4 mul.f32 %f8, %f1, 0fc1000000; @%p4 fma.rn.f32 %accA0, %f8, %xd1{bi}, %accA0;
    and.b32 %w0, %wb{bi}, %c_m15; shr.u32 %w1, %wb{bi}, 4; and.b32 %w1, %w1, %c_m15;
    mov.s32 %d1, 0; dp4a.u32.s32 %d1, %w0, %x0, %d1; dp4a.u32.s32 %d1, %w1, %x1, %d1;
    mov.b32 {{%h0, %h1}}, %hdb{bi>>1}; cvt.f32.f16 %f2, %h{bi&1};
    cvt.rn.f32.s32 %f4, %d1; mul.f32 %f6, %f2, %xd0{bi}; fma.rn.f32 %accA1, %f6, %f4, %accA1;
    @%p4 mul.f32 %f8, %f2, 0fc1000000; @%p4 fma.rn.f32 %accA1, %f8, %xd1{bi}, %accA1;""" for bi in range(4))

    red_8w = "\n".join(
        f"    ld.shared.v2.f32 {{%f3, %f4}}, [%smp+{w*256}]; add.f32 %accA0, %accA0, %f3; add.f32 %accA1, %accA1, %f4;"
        for w in range(1, 8)
    )

    k32 = f"""
.visible .entry matmul_q4_0_dp4a_b(
    .param .u64 p_wqs,
    .param .u64 p_wds,
    .param .u64 p_xqs,
    .param .u64 p_xd,
    .param .u64 p_xdsum,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_ncols,
    .param .u32 p_btok
)
.maxntid 128, 1, 1
{{
    .shared .align 16 .f32 sm_red[512];
    .reg .pred %p<5>, %prA, %prB, %prC, %prD, %ptc, %pt0, %pt1;
    .reg .b16 %h0, %h1;
    .reg .b32 %r<19>, %wa<4>, %wb<4>, %wc<4>, %wd<4>, %hda<2>, %hdb<2>, %hdc<2>, %hdd<2>;
    .reg .b32 %w0, %w1, %x0, %x1, %x2, %x3, %btok, %c_m15, %c_one, %rloc, %ql, %smp;
    .reg .s32 %d0, %d1, %s0, %s1;
    .reg .f32 %f<10>, %xd00, %xd01, %xd02, %xd03, %xd10, %xd11, %xd12, %xd13;
    .reg .f32 %accA0, %accA1, %accB0, %accB1, %accC0, %accC1, %accD0, %accD1;
    .reg .b64 %rd<18>, %rdqC, %rdqD, %rddC, %rddD;

    ld.param.u32 %r1, [p_nrows];
    ld.param.u32 %r2, [p_ncols];
    ld.param.u32 %btok, [p_btok];
    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    shr.u32 %r7, %r2, 5;           // nblk (multiple of 4)
    shr.u32 %r14, %r2, 1;          // w_qs row bytes = ncols / 2
    min.u32 %c_one, %r1, 1;
    mul.lo.u32 %c_one, %c_one, 16843009;
    mul.lo.u32 %c_m15, %c_one, 15;
    setp.eq.u32 %p1, %btok, 1;
    @%p1 bra B1_PATH;

    shr.u32 %rloc, %r4, 2;
    and.b32 %ql, %r4, 3;
    shl.b32 %r8, %ql, 1;
    add.u32 %r13, %r8, 1;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 5; add.u32 %r6, %r6, %rloc;
    sub.u32 %r16, %r1, 1;
    add.u32 %r17, %r6, 8;  min.u32 %r17, %r17, %r16;
    add.u32 %r9,  %r6, 16; min.u32 %r9,  %r9,  %r16;
    add.u32 %r10, %r6, 24; min.u32 %r10, %r10, %r16;
    min.u32 %r16, %r6, %r16;
    setp.lt.u32 %ptc, %rloc, %btok;
    setp.lt.u32 %pt0, %r8,  %btok;
    setp.lt.u32 %pt1, %r13, %btok;

    shl.b32 %r11, %r5, 2;          // blk = warp * 4, step 16 (512 cols/iter)
    shl.b32 %r15, %r11, 4; shl.b32 %r18, %ql, 4; add.u32 %r15, %r15, %r18;
    ld.param.u64 %rd0, [p_wqs]; cvt.u64.u32 %rd3, %r15; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %r16, %r14; add.u64 %rd1,  %rd0, %rd2;
    mul.wide.u32 %rd2, %r17, %r14; add.u64 %rd5,  %rd0, %rd2;
    mul.wide.u32 %rd2, %r9,  %r14; add.u64 %rdqC, %rd0, %rd2;
    mul.wide.u32 %rd2, %r10, %r14; add.u64 %rdqD, %rd0, %rd2;

    ld.param.u64 %rd0, [p_wds]; mul.wide.u32 %rd3, %r11, 2; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %r16, %r7; shl.b64 %rd2, %rd2, 1; add.u64 %rd4,  %rd0, %rd2;
    mul.wide.u32 %rd2, %r17, %r7; shl.b64 %rd2, %rd2, 1; add.u64 %rd6,  %rd0, %rd2;
    mul.wide.u32 %rd2, %r9,  %r7; shl.b64 %rd2, %rd2, 1; add.u64 %rddC, %rd0, %rd2;
    mul.wide.u32 %rd2, %r10, %r7; shl.b64 %rd2, %rd2, 1; add.u64 %rddD, %rd0, %rd2;

    shl.b32 %r15, %r11, 5; shl.b32 %r18, %ql, 3; add.u32 %r15, %r15, %r18;
    ld.param.u64 %rd0, [p_xqs]; cvt.u64.u32 %rd3, %r15; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %rloc, %r2; add.u64 %rd7, %rd0, %rd2;

    shl.b32 %r12, %r7, 2;
    ld.param.u64 %rd0, [p_xd]; mul.wide.u32 %rd3, %r11, 4; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %r8,  %r12; add.u64 %rd8, %rd0, %rd2;
    mul.wide.u32 %rd2, %r13, %r12; add.u64 %rd9, %rd0, %rd2;

    mov.f32 %accA0, 0.0; mov.f32 %accA1, 0.0;
    mov.f32 %accB0, 0.0; mov.f32 %accB1, 0.0;
    mov.f32 %accC0, 0.0; mov.f32 %accC1, 0.0;
    mov.f32 %accD0, 0.0; mov.f32 %accD1, 0.0;
KL_IMMA:
    setp.ge.u32 %p2, %r11, %r7;
    @%p2 bra RED_IMMA;
    ld.global.cs.v4.u32 {{%wa0, %wa1, %wa2, %wa3}}, [%rd1];
    ld.global.cs.v4.u32 {{%wb0, %wb1, %wb2, %wb3}}, [%rd5];
    ld.global.cs.v4.u32 {{%wc0, %wc1, %wc2, %wc3}}, [%rdqC];
    ld.global.cs.v4.u32 {{%wd0, %wd1, %wd2, %wd3}}, [%rdqD];
    ld.global.nc.v2.u32 {{%hda0, %hda1}}, [%rd4];
    ld.global.nc.v2.u32 {{%hdb0, %hdb1}}, [%rd6];
    ld.global.nc.v2.u32 {{%hdc0, %hdc1}}, [%rddC];
    ld.global.nc.v2.u32 {{%hdd0, %hdd1}}, [%rddD];
    mov.f32 %xd00, 0.0; mov.f32 %xd01, 0.0; mov.f32 %xd02, 0.0; mov.f32 %xd03, 0.0;
    mov.f32 %xd10, 0.0; mov.f32 %xd11, 0.0; mov.f32 %xd12, 0.0; mov.f32 %xd13, 0.0;
    @%pt0 ld.global.nc.v4.f32 {{%xd00, %xd01, %xd02, %xd03}}, [%rd8];
    @%pt1 ld.global.nc.v4.f32 {{%xd10, %xd11, %xd12, %xd13}}, [%rd9];
{_q4_v4_imma_body(("A", "B", "C", "D"))}
    add.u64 %rd1,  %rd1,  256; add.u64 %rd5,  %rd5,  256;
    add.u64 %rdqC, %rdqC, 256; add.u64 %rdqD, %rdqD, 256;
    add.u64 %rd4,  %rd4,  32;  add.u64 %rd6,  %rd6,  32;
    add.u64 %rddC, %rddC, 32;  add.u64 %rddD, %rddD, 32;
    add.u64 %rd7,  %rd7,  512;
    add.u64 %rd8,  %rd8,  64;  add.u64 %rd9,  %rd9,  64;
    add.u32 %r11,  %r11,  16;
    bra KL_IMMA;

RED_IMMA:
    shl.b32 %r15, %r5, 7; shl.b32 %r16, %r4, 2; add.u32 %r15, %r15, %r16; shl.b32 %r15, %r15, 2;
    mov.u32 %smp, sm_red; add.u32 %smp, %smp, %r15;
    st.shared.v4.f32 [%smp], {{%accA0, %accA1, %accB0, %accB1}};
    bar.sync 0;
    setp.eq.u32 %p3, %r5, 0;
    @%p3 ld.shared.v4.f32 {{%f3, %f4, %f5, %f6}}, [%smp+512];  @%p3 add.f32 %accA0, %accA0, %f3; @%p3 add.f32 %accA1, %accA1, %f4; @%p3 add.f32 %accB0, %accB0, %f5; @%p3 add.f32 %accB1, %accB1, %f6;
    @%p3 ld.shared.v4.f32 {{%f3, %f4, %f5, %f6}}, [%smp+1024]; @%p3 add.f32 %accA0, %accA0, %f3; @%p3 add.f32 %accA1, %accA1, %f4; @%p3 add.f32 %accB0, %accB0, %f5; @%p3 add.f32 %accB1, %accB1, %f6;
    @%p3 ld.shared.v4.f32 {{%f3, %f4, %f5, %f6}}, [%smp+1536]; @%p3 add.f32 %accA0, %accA0, %f3; @%p3 add.f32 %accA1, %accA1, %f4; @%p3 add.f32 %accB0, %accB0, %f5; @%p3 add.f32 %accB1, %accB1, %f6;
    bar.sync 0;
    st.shared.v4.f32 [%smp], {{%accC0, %accC1, %accD0, %accD1}};
    bar.sync 0;
    @!%p3 bra DONE;
    ld.shared.v4.f32 {{%f3, %f4, %f5, %f6}}, [%smp+512];  add.f32 %accC0, %accC0, %f3; add.f32 %accC1, %accC1, %f4; add.f32 %accD0, %accD0, %f5; add.f32 %accD1, %accD1, %f6;
    ld.shared.v4.f32 {{%f3, %f4, %f5, %f6}}, [%smp+1024]; add.f32 %accC0, %accC0, %f3; add.f32 %accC1, %accC1, %f4; add.f32 %accD0, %accD0, %f5; add.f32 %accD1, %accD1, %f6;
    ld.shared.v4.f32 {{%f3, %f4, %f5, %f6}}, [%smp+1536]; add.f32 %accC0, %accC0, %f3; add.f32 %accC1, %accC1, %f4; add.f32 %accD0, %accD0, %f5; add.f32 %accD1, %accD1, %f6;
    ld.param.u64 %rd12, [p_out];
    ld.param.u32 %r1, [p_nrows];
    add.u32 %r9, %r6, 8; add.u32 %r10, %r6, 16; add.u32 %r14, %r6, 24;
    setp.lt.u32 %prA, %r6,  %r1;
    setp.lt.u32 %prB, %r9,  %r1;
    setp.lt.u32 %prC, %r10, %r1;
    setp.lt.u32 %prD, %r14, %r1;
    and.pred %p0, %prA, %pt0; @%p0 mad.lo.u32 %r12, %r8,  %r1, %r6;  @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accA0;
    and.pred %p0, %prA, %pt1; @%p0 mad.lo.u32 %r12, %r13, %r1, %r6;  @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accA1;
    and.pred %p0, %prB, %pt0; @%p0 mad.lo.u32 %r12, %r8,  %r1, %r9;  @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accB0;
    and.pred %p0, %prB, %pt1; @%p0 mad.lo.u32 %r12, %r13, %r1, %r9;  @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accB1;
    and.pred %p0, %prC, %pt0; @%p0 mad.lo.u32 %r12, %r8,  %r1, %r10; @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accC0;
    and.pred %p0, %prC, %pt1; @%p0 mad.lo.u32 %r12, %r13, %r1, %r10; @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accC1;
    and.pred %p0, %prD, %pt0; @%p0 mad.lo.u32 %r12, %r8,  %r1, %r14; @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accD0;
    and.pred %p0, %prD, %pt1; @%p0 mad.lo.u32 %r12, %r13, %r1, %r14; @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accD1;
    ret;

    // ---- B=1: 2-row/warp coalesced v4.u32 dp4a GEMV on interleaved quads (336 GB/s GDDR6) ----
B1_PATH:
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 3; shl.b32 %r16, %r5, 1; add.u32 %r6, %r6, %r16;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;
    add.u32 %r16, %r6, 1;
    setp.lt.u32 %p0, %r16, %r1;
    @!%p0 mov.u32 %r16, %r6;
    shr.u32 %r8, %r4, 2;           // quad 0..7 -> 32 blocks = 1024 cols/iter
    and.b32 %r13, %r4, 3;          // g = 0..3
    setp.eq.u32 %p4, %r13, 0;
    shl.b32 %r9, %r4, 4;           // quad*64 + g*16 == lane * 16
    ld.param.u64 %rd0, [p_wqs]; cvt.u64.u32 %rd3, %r9;
    mul.wide.u32 %rd2, %r6,  %r14; add.u64 %rd1, %rd0, %rd2; add.u64 %rd1, %rd1, %rd3;
    mul.wide.u32 %rd2, %r16, %r14; add.u64 %rd5, %rd0, %rd2; add.u64 %rd5, %rd5, %rd3;
    ld.param.u64 %rd0, [p_wds]; mul.wide.u32 %rd3, %r8, 8;
    mul.wide.u32 %rd2, %r6,  %r7; shl.b64 %rd2, %rd2, 1; add.u64 %rd4, %rd0, %rd2; add.u64 %rd4, %rd4, %rd3;
    mul.wide.u32 %rd2, %r16, %r7; shl.b64 %rd2, %rd2, 1; add.u64 %rd6, %rd0, %rd2; add.u64 %rd6, %rd6, %rd3;
    shl.b32 %r15, %r8, 7; shl.b32 %r17, %r13, 3; add.u32 %r15, %r15, %r17;
    ld.param.u64 %rd7, [p_xqs]; cvt.u64.u32 %rd3, %r15; add.u64 %rd7, %rd7, %rd3;
    ld.param.u64 %rd8, [p_xd];  mul.wide.u32 %rd3, %r8, 16; add.u64 %rd8, %rd8, %rd3;
    ld.param.u64 %rd9, [p_xdsum]; add.u64 %rd9, %rd9, %rd3;
    mov.f32 %accA0, 0.0; mov.f32 %accA1, 0.0;
    shl.b32 %r11, %r8, 7;
KL_B1:
    setp.ge.u32 %p2, %r11, %r2;
    @%p2 bra RED_B1;
    ld.global.cs.v4.u32 {{%wa0, %wa1, %wa2, %wa3}}, [%rd1];
    ld.global.cs.v4.u32 {{%wb0, %wb1, %wb2, %wb3}}, [%rd5];
    ld.global.nc.v2.u32 {{%hda0, %hda1}}, [%rd4];
    ld.global.nc.v2.u32 {{%hdb0, %hdb1}}, [%rd6];
    ld.global.nc.v4.f32 {{%xd00, %xd01, %xd02, %xd03}}, [%rd8];
    mov.f32 %xd10, 0.0; mov.f32 %xd11, 0.0; mov.f32 %xd12, 0.0; mov.f32 %xd13, 0.0;
    @%p4 ld.global.nc.v4.f32 {{%xd10, %xd11, %xd12, %xd13}}, [%rd9];
{b1_body}
    add.u64 %rd1, %rd1, 512; add.u64 %rd5, %rd5, 512;
    add.u64 %rd4, %rd4, 64;  add.u64 %rd6, %rd6, 64;
    add.u64 %rd7, %rd7, 1024; add.u64 %rd8, %rd8, 128; add.u64 %rd9, %rd9, 128;
    add.u32 %r11, %r11, 1024;
    bra KL_B1;
RED_B1:
    shfl.sync.bfly.b32 %f6, %accA0, 16, 31, 0xffffffff; add.f32 %accA0, %accA0, %f6;
    shfl.sync.bfly.b32 %f6, %accA0,  8, 31, 0xffffffff; add.f32 %accA0, %accA0, %f6;
    shfl.sync.bfly.b32 %f6, %accA0,  4, 31, 0xffffffff; add.f32 %accA0, %accA0, %f6;
    shfl.sync.bfly.b32 %f6, %accA0,  2, 31, 0xffffffff; add.f32 %accA0, %accA0, %f6;
    shfl.sync.bfly.b32 %f6, %accA0,  1, 31, 0xffffffff; add.f32 %accA0, %accA0, %f6;
    shfl.sync.bfly.b32 %f6, %accA1, 16, 31, 0xffffffff; add.f32 %accA1, %accA1, %f6;
    shfl.sync.bfly.b32 %f6, %accA1,  8, 31, 0xffffffff; add.f32 %accA1, %accA1, %f6;
    shfl.sync.bfly.b32 %f6, %accA1,  4, 31, 0xffffffff; add.f32 %accA1, %accA1, %f6;
    shfl.sync.bfly.b32 %f6, %accA1,  2, 31, 0xffffffff; add.f32 %accA1, %accA1, %f6;
    shfl.sync.bfly.b32 %f6, %accA1,  1, 31, 0xffffffff; add.f32 %accA1, %accA1, %f6;
    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra DONE;
    ld.param.u64 %rd12, [p_out];
    mul.wide.u32 %rd13, %r6, 4; add.u64 %rd13, %rd12, %rd13;
    st.global.f32 [%rd13], %accA0;
    @%p0 st.global.f32 [%rd13+4], %accA1;
DONE:
    ret;
}}
"""

    k16 = f"""
.visible .entry matmul_q4_0_dp4a_b_16r(
    .param .u64 p_wqs,
    .param .u64 p_wds,
    .param .u64 p_xqs,
    .param .u64 p_xd,
    .param .u64 p_xdsum,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_ncols,
    .param .u32 p_btok
)
.maxntid 128, 1, 1
.minnctapersm 8
{{
    .shared .align 16 .f32 sm_red[512];
    .reg .pred %p<5>, %prA, %prB, %ptc, %pt0, %pt1;
    .reg .b16 %h0, %h1;
    .reg .b32 %r<19>, %wa<4>, %wb<4>, %hda<2>, %hdb<2>;
    .reg .b32 %w0, %w1, %x0, %x1, %x2, %x3, %btok, %c_m15, %c_one, %rloc, %ql, %smp;
    .reg .s32 %d0, %d1, %s0, %s1;
    .reg .f32 %f<10>, %xd00, %xd01, %xd02, %xd03, %xd10, %xd11, %xd12, %xd13;
    .reg .f32 %accA0, %accA1, %accB0, %accB1;
    .reg .b64 %rd<14>;

    ld.param.u32 %r1, [p_nrows]; ld.param.u32 %r2, [p_ncols]; ld.param.u32 %btok, [p_btok];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    shr.u32 %r7, %r2, 5; shr.u32 %r14, %r2, 1;
    min.u32 %c_one, %r1, 1; mul.lo.u32 %c_one, %c_one, 16843009; mul.lo.u32 %c_m15, %c_one, 15;
    shr.u32 %rloc, %r4, 2; and.b32 %ql, %r4, 3; shl.b32 %r8, %ql, 1; add.u32 %r13, %r8, 1;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4; add.u32 %r6, %r6, %rloc;
    sub.u32 %r16, %r1, 1; add.u32 %r17, %r6, 8; min.u32 %r17, %r17, %r16; min.u32 %r16, %r6, %r16;
    setp.lt.u32 %ptc, %rloc, %btok; setp.lt.u32 %pt0, %r8, %btok; setp.lt.u32 %pt1, %r13, %btok;

    shl.b32 %r11, %r5, 2;
    shl.b32 %r15, %r11, 4; shl.b32 %r18, %ql, 4; add.u32 %r15, %r15, %r18;
    ld.param.u64 %rd0, [p_wqs]; cvt.u64.u32 %rd3, %r15; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %r16, %r14; add.u64 %rd1, %rd0, %rd2;
    mul.wide.u32 %rd2, %r17, %r14; add.u64 %rd5, %rd0, %rd2;
    ld.param.u64 %rd0, [p_wds]; mul.wide.u32 %rd3, %r11, 2; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %r16, %r7; shl.b64 %rd2, %rd2, 1; add.u64 %rd4, %rd0, %rd2;
    mul.wide.u32 %rd2, %r17, %r7; shl.b64 %rd2, %rd2, 1; add.u64 %rd6, %rd0, %rd2;
    shl.b32 %r15, %r11, 5; shl.b32 %r18, %ql, 3; add.u32 %r15, %r15, %r18;
    ld.param.u64 %rd0, [p_xqs]; cvt.u64.u32 %rd3, %r15; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %rloc, %r2; add.u64 %rd7, %rd0, %rd2;
    shl.b32 %r12, %r7, 2;
    ld.param.u64 %rd0, [p_xd]; mul.wide.u32 %rd3, %r11, 4; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %r8,  %r12; add.u64 %rd8, %rd0, %rd2;
    mul.wide.u32 %rd2, %r13, %r12; add.u64 %rd9, %rd0, %rd2;
    mov.f32 %accA0, 0.0; mov.f32 %accA1, 0.0; mov.f32 %accB0, 0.0; mov.f32 %accB1, 0.0;
KL:
    setp.ge.u32 %p2, %r11, %r7; @%p2 bra RED;
    ld.global.cs.v4.u32 {{%wa0, %wa1, %wa2, %wa3}}, [%rd1];
    ld.global.cs.v4.u32 {{%wb0, %wb1, %wb2, %wb3}}, [%rd5];
    ld.global.nc.v2.u32 {{%hda0, %hda1}}, [%rd4];
    ld.global.nc.v2.u32 {{%hdb0, %hdb1}}, [%rd6];
    mov.f32 %xd00, 0.0; mov.f32 %xd01, 0.0; mov.f32 %xd02, 0.0; mov.f32 %xd03, 0.0;
    mov.f32 %xd10, 0.0; mov.f32 %xd11, 0.0; mov.f32 %xd12, 0.0; mov.f32 %xd13, 0.0;
    @%pt0 ld.global.nc.v4.f32 {{%xd00, %xd01, %xd02, %xd03}}, [%rd8];
    @%pt1 ld.global.nc.v4.f32 {{%xd10, %xd11, %xd12, %xd13}}, [%rd9];
{_q4_v4_imma_body(("A", "B"))}
    add.u64 %rd1, %rd1, 256; add.u64 %rd5, %rd5, 256;
    add.u64 %rd4, %rd4, 32;  add.u64 %rd6, %rd6, 32;
    add.u64 %rd7, %rd7, 512; add.u64 %rd8, %rd8, 64; add.u64 %rd9, %rd9, 64;
    add.u32 %r11, %r11, 16; bra KL;
RED:
    shl.b32 %r15, %r5, 7; shl.b32 %r16, %r4, 2; add.u32 %r15, %r15, %r16; shl.b32 %r15, %r15, 2;
    mov.u32 %smp, sm_red; add.u32 %smp, %smp, %r15;
    st.shared.v4.f32 [%smp], {{%accA0, %accA1, %accB0, %accB1}};
    bar.sync 0;
    setp.ne.u32 %p3, %r5, 0; @%p3 bra DONE;
    ld.shared.v4.f32 {{%f3, %f4, %f5, %f6}}, [%smp+512];  add.f32 %accA0, %accA0, %f3; add.f32 %accA1, %accA1, %f4; add.f32 %accB0, %accB0, %f5; add.f32 %accB1, %accB1, %f6;
    ld.shared.v4.f32 {{%f3, %f4, %f5, %f6}}, [%smp+1024]; add.f32 %accA0, %accA0, %f3; add.f32 %accA1, %accA1, %f4; add.f32 %accB0, %accB0, %f5; add.f32 %accB1, %accB1, %f6;
    ld.shared.v4.f32 {{%f3, %f4, %f5, %f6}}, [%smp+1536]; add.f32 %accA0, %accA0, %f3; add.f32 %accA1, %accA1, %f4; add.f32 %accB0, %accB0, %f5; add.f32 %accB1, %accB1, %f6;
    ld.param.u64 %rd12, [p_out];
    add.u32 %r9, %r6, 8;
    setp.lt.u32 %prA, %r6, %r1; setp.lt.u32 %prB, %r9, %r1;
    and.pred %p0, %prA, %pt0; @%p0 mad.lo.u32 %r12, %r8,  %r1, %r6; @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accA0;
    and.pred %p0, %prA, %pt1; @%p0 mad.lo.u32 %r12, %r13, %r1, %r6; @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accA1;
    and.pred %p0, %prB, %pt0; @%p0 mad.lo.u32 %r12, %r8,  %r1, %r9; @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accB0;
    and.pred %p0, %prB, %pt1; @%p0 mad.lo.u32 %r12, %r13, %r1, %r9; @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accB1;
DONE:
    ret;
}}
"""

    k8 = f"""
.visible .entry matmul_q4_0_dp4a_b_8r(
    .param .u64 p_wqs,
    .param .u64 p_wds,
    .param .u64 p_xqs,
    .param .u64 p_xd,
    .param .u64 p_xdsum,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_ncols,
    .param .u32 p_btok
)
.maxntid 256, 1, 1
.minnctapersm 4
{{
    .shared .align 8 .f32 sm_red[512];
    .reg .pred %p<4>, %prA, %ptc, %pt0, %pt1;
    .reg .b16 %h0, %h1;
    .reg .b32 %r<19>, %wa<4>, %hda<2>, %w0, %w1, %x0, %x1, %x2, %x3;
    .reg .b32 %btok, %c_m15, %c_one, %rloc, %ql, %smp;
    .reg .s32 %d0, %d1, %s0, %s1;
    .reg .f32 %f<7>, %xd00, %xd01, %xd02, %xd03, %xd10, %xd11, %xd12, %xd13, %accA0, %accA1;
    .reg .b64 %rd<14>;

    ld.param.u32 %r1, [p_nrows]; ld.param.u32 %r2, [p_ncols]; ld.param.u32 %btok, [p_btok];
    mov.u32 %r3, %tid.x; and.b32 %r4, %r3, 31; shr.u32 %r5, %r3, 5;
    shr.u32 %r7, %r2, 5; shr.u32 %r14, %r2, 1;
    min.u32 %c_one, %r1, 1; mul.lo.u32 %c_one, %c_one, 16843009; mul.lo.u32 %c_m15, %c_one, 15;
    shr.u32 %rloc, %r4, 2; and.b32 %ql, %r4, 3; shl.b32 %r8, %ql, 1; add.u32 %r13, %r8, 1;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 3; add.u32 %r6, %r6, %rloc;
    sub.u32 %r16, %r1, 1; min.u32 %r16, %r6, %r16;
    setp.lt.u32 %ptc, %rloc, %btok; setp.lt.u32 %pt0, %r8, %btok; setp.lt.u32 %pt1, %r13, %btok;

    shl.b32 %r11, %r5, 2;
    shl.b32 %r15, %r11, 4; shl.b32 %r18, %ql, 4; add.u32 %r15, %r15, %r18;
    ld.param.u64 %rd0, [p_wqs]; cvt.u64.u32 %rd3, %r15; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %r16, %r14; add.u64 %rd1, %rd0, %rd2;
    ld.param.u64 %rd0, [p_wds]; mul.wide.u32 %rd3, %r11, 2; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %r16, %r7; shl.b64 %rd2, %rd2, 1; add.u64 %rd4, %rd0, %rd2;
    shl.b32 %r15, %r11, 5; shl.b32 %r18, %ql, 3; add.u32 %r15, %r15, %r18;
    ld.param.u64 %rd0, [p_xqs]; cvt.u64.u32 %rd3, %r15; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %rloc, %r2; add.u64 %rd7, %rd0, %rd2;
    shl.b32 %r12, %r7, 2;
    ld.param.u64 %rd0, [p_xd]; mul.wide.u32 %rd3, %r11, 4; add.u64 %rd0, %rd0, %rd3;
    mul.wide.u32 %rd2, %r8,  %r12; add.u64 %rd8, %rd0, %rd2;
    mul.wide.u32 %rd2, %r13, %r12; add.u64 %rd9, %rd0, %rd2;
    mov.f32 %accA0, 0.0; mov.f32 %accA1, 0.0;
KL:
    setp.ge.u32 %p2, %r11, %r7; @%p2 bra RED;
    ld.global.cs.v4.u32 {{%wa0, %wa1, %wa2, %wa3}}, [%rd1];
    ld.global.nc.v2.u32 {{%hda0, %hda1}}, [%rd4];
    mov.f32 %xd00, 0.0; mov.f32 %xd01, 0.0; mov.f32 %xd02, 0.0; mov.f32 %xd03, 0.0;
    mov.f32 %xd10, 0.0; mov.f32 %xd11, 0.0; mov.f32 %xd12, 0.0; mov.f32 %xd13, 0.0;
    @%pt0 ld.global.nc.v4.f32 {{%xd00, %xd01, %xd02, %xd03}}, [%rd8];
    @%pt1 ld.global.nc.v4.f32 {{%xd10, %xd11, %xd12, %xd13}}, [%rd9];
{_q4_v4_imma_body(("A",))}
    add.u64 %rd1, %rd1, 512; add.u64 %rd4, %rd4, 64;
    add.u64 %rd7, %rd7, 1024; add.u64 %rd8, %rd8, 128; add.u64 %rd9, %rd9, 128;
    add.u32 %r11, %r11, 32; bra KL;
RED:
    shl.b32 %r15, %r5, 6; shl.b32 %r16, %r4, 1; add.u32 %r15, %r15, %r16; shl.b32 %r15, %r15, 2;
    mov.u32 %smp, sm_red; add.u32 %smp, %smp, %r15;
    st.shared.v2.f32 [%smp], {{%accA0, %accA1}};
    bar.sync 0;
    setp.ne.u32 %p3, %r5, 0; @%p3 bra DONE;
{red_8w}
    ld.param.u64 %rd12, [p_out];
    setp.lt.u32 %prA, %r6, %r1;
    and.pred %p0, %prA, %pt0; @%p0 mad.lo.u32 %r12, %r8,  %r1, %r6; @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accA0;
    and.pred %p0, %prA, %pt1; @%p0 mad.lo.u32 %r12, %r13, %r1, %r6; @%p0 mul.wide.u32 %rd13, %r12, 4; @%p0 add.u64 %rd13, %rd12, %rd13; @%p0 st.global.f32 [%rd13], %accA1;
DONE:
    ret;
}}
"""
    return k32 + k16 + k8


def _gen_matmul_bf16_b() -> str:
    """Two-tier vectorized 2-row/warp BF16 GEMM (r2w4s1 direct + r2w4s4 4-way split-K with optional extra row)."""

    def emit_w_loads(step: int) -> str:
        out = ""
        for r in range(2):
            out += (
                f"    ld.global.cs.v2.u32 {{%rw0, %rw1}}, [%rdw{r}];\n"
                f"    shl.b32 %rt, %rw0, 16; mov.b32 %fw{r}_0, %rt;\n"
                f"    and.b32 %rt, %rw0, 0xffff0000; mov.b32 %fw{r}_1, %rt;\n"
                f"    shl.b32 %rt, %rw1, 16; mov.b32 %fw{r}_2, %rt;\n"
                f"    and.b32 %rt, %rw1, 0xffff0000; mov.b32 %fw{r}_3, %rt;\n"
                f"    add.u64 %rdw{r}, %rdw{r}, {step};\n"
            )
        return out

    def emit_fixed_fmas(ntok: int) -> str:
        s = "    mov.u64 %rd14, %rd7;\n"
        for t in range(ntok):
            s += "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd14];\n"
            if t + 1 < ntok:
                s += "    add.u64 %rd14, %rd14, %rd16;\n"
            for r in range(2):
                s += (
                    f"    fma.rn.f32 %acc{r}_{t}, %fw{r}_0, %fx0, %acc{r}_{t};\n"
                    f"    fma.rn.f32 %acc{r}_{t}, %fw{r}_1, %fx1, %acc{r}_{t};\n"
                    f"    fma.rn.f32 %acc{r}_{t}, %fw{r}_2, %fx2, %acc{r}_{t};\n"
                    f"    fma.rn.f32 %acc{r}_{t}, %fw{r}_3, %fx3, %acc{r}_{t};\n"
                )
        return s

    def emit_gen_fmas() -> str:
        s = "    mov.u64 %rd14, %rd7;\n"
        for t in range(8):
            s += (
                f"    setp.le.u32 %p5, %btok, {t};\n"
                f"    @%p5 bra GEND;\n"
                f"    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd14];\n"
            )
            if t < 7:
                s += "    add.u64 %rd14, %rd14, %rd16;\n"
            for r in range(2):
                s += (
                    f"    fma.rn.f32 %acc{r}_{t}, %fw{r}_0, %fx0, %acc{r}_{t};\n"
                    f"    fma.rn.f32 %acc{r}_{t}, %fw{r}_1, %fx1, %acc{r}_{t};\n"
                    f"    fma.rn.f32 %acc{r}_{t}, %fw{r}_2, %fx2, %acc{r}_{t};\n"
                    f"    fma.rn.f32 %acc{r}_{t}, %fw{r}_3, %fx3, %acc{r}_{t};\n"
                )
        return s

    def emit_loops(w_step: int, x_step: int, k_step: int) -> str:
        wl = emit_w_loads(w_step)
        return f"""    setp.eq.u32 %p3, %btok, 8;
    @!%p3 bra CHK_B5;
KL8:
    setp.ge.u32 %p2, %r11, %r2;
    @%p2 bra RED;
{wl}{emit_fixed_fmas(8)}    add.u64 %rd7, %rd7, {x_step};
    add.u32 %r11, %r11, {k_step};
    bra KL8;
CHK_B5:
    setp.eq.u32 %p3, %btok, 5;
    @!%p3 bra CHK_B1;
KL5:
    setp.ge.u32 %p2, %r11, %r2;
    @%p2 bra RED;
{wl}{emit_fixed_fmas(5)}    add.u64 %rd7, %rd7, {x_step};
    add.u32 %r11, %r11, {k_step};
    bra KL5;
CHK_B1:
    setp.eq.u32 %p3, %btok, 1;
    @!%p3 bra KLG;
KL1:
    setp.ge.u32 %p2, %r11, %r2;
    @%p2 bra RED;
{wl}{emit_fixed_fmas(1)}    add.u64 %rd7, %rd7, {x_step};
    add.u32 %r11, %r11, {k_step};
    bra KL1;
KLG:
    setp.ge.u32 %p2, %r11, %r2;
    @%p2 bra RED;
{wl}{emit_gen_fmas()}GEND:
    add.u64 %rd7, %rd7, {x_step};
    add.u32 %r11, %r11, {k_step};
    bra KLG;
"""

    acc_decls = ", ".join(f"%acc{r}_{t}" for r in range(2) for t in range(8))
    acc_zero = "".join(f"    mov.f32 %acc{r}_{t}, 0.0;\n" for r in range(2) for t in range(8))
    w_decls = ", ".join(f"%fw{r}_{j}" for r in range(2) for j in range(4))

    red_direct = "    ld.param.u64 %rd12, [p_out];\n"
    for t in range(8):
        red_direct += f"    setp.le.u32 %p5, %btok, {t};\n    @%p5 bra DONE;\n"
        for r in range(2):
            red_direct += (
                f"    shfl.sync.bfly.b32 %ft, %acc{r}_{t}, 16, 31, 0xffffffff; add.f32 %acc{r}_{t}, %acc{r}_{t}, %ft;\n"
                f"    shfl.sync.bfly.b32 %ft, %acc{r}_{t},  8, 31, 0xffffffff; add.f32 %acc{r}_{t}, %acc{r}_{t}, %ft;\n"
                f"    shfl.sync.bfly.b32 %ft, %acc{r}_{t},  4, 31, 0xffffffff; add.f32 %acc{r}_{t}, %acc{r}_{t}, %ft;\n"
                f"    shfl.sync.bfly.b32 %ft, %acc{r}_{t},  2, 31, 0xffffffff; add.f32 %acc{r}_{t}, %acc{r}_{t}, %ft;\n"
                f"    shfl.sync.bfly.b32 %ft, %acc{r}_{t},  1, 31, 0xffffffff; add.f32 %acc{r}_{t}, %acc{r}_{t}, %ft;\n"
            )
        red_direct += (
            f"    @!%p_l0 bra DSK_{t};\n"
            f"    mad.lo.u32 %r12, {t}, %r1, %row0;\n"
            f"    mul.wide.u32 %rd13, %r12, 4; add.u64 %rd13, %rd12, %rd13;\n"
            f"    st.global.f32 [%rd13], %acc0_{t};\n"
            f"    @%pr1 st.global.f32 [%rd13 + 4], %acc1_{t};\n"
            f"DSK_{t}:\n"
        )

    red_sk4 = "    mov.u32 %rsm, sm;\n    shl.b32 %r8, %r5, 6;\n    add.u32 %rsm, %rsm, %r8;\n"
    for t in range(8):
        red_sk4 += f"    setp.le.u32 %p5, %btok, {t};\n    @%p5 bra RSYNC;\n"
        for r in range(2):
            off = (r * 8 + t) * 4
            red_sk4 += (
                f"    shfl.sync.bfly.b32 %ft, %acc{r}_{t}, 16, 31, 0xffffffff; add.f32 %acc{r}_{t}, %acc{r}_{t}, %ft;\n"
                f"    shfl.sync.bfly.b32 %ft, %acc{r}_{t},  8, 31, 0xffffffff; add.f32 %acc{r}_{t}, %acc{r}_{t}, %ft;\n"
                f"    shfl.sync.bfly.b32 %ft, %acc{r}_{t},  4, 31, 0xffffffff; add.f32 %acc{r}_{t}, %acc{r}_{t}, %ft;\n"
                f"    shfl.sync.bfly.b32 %ft, %acc{r}_{t},  2, 31, 0xffffffff; add.f32 %acc{r}_{t}, %acc{r}_{t}, %ft;\n"
                f"    shfl.sync.bfly.b32 %ft, %acc{r}_{t},  1, 31, 0xffffffff; add.f32 %acc{r}_{t}, %acc{r}_{t}, %ft;\n"
                f"    @%p_l0 st.shared.f32 [%rsm + {off}], %acc{r}_{t};\n"
            )

    k_direct = f"""
// Direct 2-row/warp (8 rows/CTA) BF16 GEMM for short K (cols < 512) or wide nrows (>= 512).
// Launch: grid=div_ceil(nrows, 8), block=128.
.visible .entry matmul_bf16_b(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_nrows,
    .param .u32 p_ncols,
    .param .u32 p_btok
) {{
    .reg .pred %p<6>, %p_l0, %pr1;
    .reg .b32 %r<14>, %row0, %rw0, %rw1, %rt, %btok;
    .reg .f32 %fx<4>, %ft, {w_decls}, {acc_decls};
    .reg .b64 %rd<17>, %rdw0, %rdw1;

    ld.param.u32 %r1, [p_nrows];
    ld.param.u32 %r2, [p_ncols];
    ld.param.u32 %btok, [p_btok];
    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    setp.eq.u32 %p_l0, %r4, 0;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %row0, %r6, 3;
    mad.lo.u32 %row0, %r5, 2, %row0;
    setp.ge.u32 %p1, %row0, %r1;
    @%p1 bra DONE;

    shl.b32 %r7, %r4, 2;
    ld.param.u64 %rd1, [p_w];
    mul.wide.u32 %rd3, %r7, 2; add.u64 %rd1, %rd1, %rd3;
    mul.wide.u32 %rd2, %row0, %r2; shl.b64 %rd2, %rd2, 1;
    add.u64 %rdw0, %rd1, %rd2;
    add.u32 %rt, %row0, 1;
    setp.lt.u32 %pr1, %rt, %r1;
    mul.wide.u32 %rd4, %r2, 2;
    add.u64 %rdw1, %rdw0, %rd4;
    @!%pr1 mov.u64 %rdw1, %rdw0;

    ld.param.u64 %rd7, [p_x];
    mul.wide.u32 %rd3, %r7, 4; add.u64 %rd7, %rd7, %rd3;
    mul.wide.u32 %rd16, %r2, 4;
{acc_zero}    mov.u32 %r11, %r7;
{emit_loops(256, 512, 128)}RED:
{red_direct}DONE:
    ret;
}}
"""

    k_sk4 = f"""
// 4-way split-K 2-row/CTA BF16 GEMM (512 cols/iter) with optional fused single extra row (e.g. shexp_inp).
// Launch: grid=div_ceil(nrows, 2) + (w_extra != 0 ? 1 : 0), block=128.
.visible .entry matmul_bf16_b_sk4(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_w_extra,
    .param .u64 p_out_extra,
    .param .u32 p_nrows,
    .param .u32 p_ncols,
    .param .u32 p_btok
) {{
    .shared .align 16 .b8 sm[256];
    .reg .pred %p<6>, %p_l0, %pr1, %p_ex;
    .reg .b32 %r<14>, %row0, %rsm, %rw0, %rw1, %rt, %btok;
    .reg .f32 %fx<4>, %ft, %fs, {w_decls}, {acc_decls};
    .reg .b64 %rd<17>, %rdw0, %rdw1;

    ld.param.u32 %r1, [p_nrows];
    ld.param.u32 %r2, [p_ncols];
    ld.param.u32 %btok, [p_btok];
    mov.u32 %r6, %ctaid.x;
    shl.b32 %row0, %r6, 1;
    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    setp.eq.u32 %p_l0, %r4, 0;
    shl.b32 %r7, %r3, 2;
    mul.wide.u32 %rd3, %r7, 2;

    setp.ge.u32 %p1, %row0, %r1;
    @%p1 bra TRY_EX;
    setp.eq.u32 %p_ex, %r1, 0;
    ld.param.u64 %rd1, [p_w];
    add.u64 %rd1, %rd1, %rd3;
    mul.wide.u32 %rd2, %row0, %r2; shl.b64 %rd2, %rd2, 1;
    add.u64 %rdw0, %rd1, %rd2;
    add.u32 %rt, %row0, 1;
    setp.lt.u32 %pr1, %rt, %r1;
    mul.wide.u32 %rd4, %r2, 2;
    add.u64 %rdw1, %rdw0, %rd4;
    @!%pr1 mov.u64 %rdw1, %rdw0;
    bra SETUP_X;
TRY_EX:
    add.u32 %rt, %r1, 1;
    and.b32 %rt, %rt, -2;
    setp.ne.u32 %p2, %row0, %rt;
    @%p2 bra DONE;
    ld.param.u64 %rd1, [p_w_extra];
    setp.eq.u64 %p2, %rd1, 0;
    @%p2 bra DONE;
    add.u64 %rdw0, %rd1, %rd3;
    mov.u64 %rdw1, %rdw0;
    setp.ne.u64 %p_ex, %rd1, 0;
    setp.eq.u64 %pr1, %rd1, 0;
SETUP_X:
    ld.param.u64 %rd7, [p_x];
    mul.wide.u32 %rd3, %r7, 4; add.u64 %rd7, %rd7, %rd3;
    mul.wide.u32 %rd16, %r2, 4;
{acc_zero}    mov.u32 %r11, %r7;
{emit_loops(1024, 2048, 512)}RED:
{red_sk4}RSYNC:
    bar.sync 0;
    setp.ge.u32 %p4, %r3, 16;
    @%p4 bra DONE;
    shr.u32 %r9, %r3, 3;
    and.b32 %r10, %r3, 7;
    setp.ge.u32 %p4, %r10, %btok;
    @%p4 bra DONE;
    mov.u32 %rsm, sm;
    shl.b32 %r8, %r3, 2;
    add.u32 %rsm, %rsm, %r8;
    ld.shared.f32 %fs, [%rsm];
    ld.shared.f32 %ft, [%rsm + 64]; add.f32 %fs, %fs, %ft;
    ld.shared.f32 %ft, [%rsm + 128]; add.f32 %fs, %fs, %ft;
    ld.shared.f32 %ft, [%rsm + 192]; add.f32 %fs, %fs, %ft;
    @%p_ex bra ST_EX;
    add.u32 %rt, %row0, %r9;
    setp.ge.u32 %p4, %rt, %r1;
    @%p4 bra DONE;
    ld.param.u64 %rd12, [p_out];
    mad.lo.u32 %r12, %r10, %r1, %rt;
    mul.wide.u32 %rd13, %r12, 4; add.u64 %rd13, %rd12, %rd13;
    st.global.f32 [%rd13], %fs;
    bra DONE;
ST_EX:
    setp.ne.u32 %p4, %r9, 0;
    @%p4 bra DONE;
    ld.param.u64 %rd12, [p_out_extra];
    mul.wide.u32 %rd13, %r10, 4; add.u64 %rd13, %rd12, %rd13;
    st.global.f32 [%rd13], %fs;
DONE:
    ret;
}}
"""
    return k_direct + k_sk4


PTX_SOURCE = (
    r"""
.version 7.5
.target sm_75
.address_size 64

// 1. repack_q8_0_to_q4_0(src_qs: *i8, src_ds: *u16, dst_qs: *u8, dst_ds: *u16, n_blocks: u32)
// Symmetric 4-bit repack: d4 = (amax/7.0)*d8, q = clamp(rni(q8 * 7/amax), -8, 7) + 8.
// Packs lo[0..16] | (hi[16..32] << 4) into 16B per 32-weight block.
// Launch: grid=div_ceil(n_blocks, 4), block=128.
.visible .entry repack_q8_0_to_q4_0(
    .param .u64 p_sqs,
    .param .u64 p_sds,
    .param .u64 p_dqs,
    .param .u64 p_dds,
    .param .u32 p_nblk
) {
    .reg .pred %p<3>;
    .reg .b16 %h0, %h1;
    .reg .b32 %r<11>, %qlo, %qhi, %packed;
    .reg .s32 %s0, %sa, %sb;
    .reg .f32 %f<6>;
    .reg .b64 %rd<8>;

    ld.param.u32 %r1, [p_nblk];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;          // lane
    shr.u32 %r4, %r2, 5;           // warp
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r4; // blk
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_sqs];
    shl.b32 %r6, %r5, 5; add.u32 %r6, %r6, %r3;
    cvt.u64.u32 %rd2, %r6; add.u64 %rd1, %rd1, %rd2;
    ld.global.nc.s8 %s0, [%rd1];

    abs.s32 %sa, %s0;
    shfl.sync.bfly.b32 %sb, %sa, 16, 31, 0xffffffff; max.s32 %sa, %sa, %sb;
    shfl.sync.bfly.b32 %sb, %sa,  8, 31, 0xffffffff; max.s32 %sa, %sa, %sb;
    shfl.sync.bfly.b32 %sb, %sa,  4, 31, 0xffffffff; max.s32 %sa, %sa, %sb;
    shfl.sync.bfly.b32 %sb, %sa,  2, 31, 0xffffffff; max.s32 %sa, %sa, %sb;
    shfl.sync.bfly.b32 %sb, %sa,  1, 31, 0xffffffff; max.s32 %sa, %sa, %sb;

    ld.param.u64 %rd3, [p_sds];
    mul.wide.u32 %rd4, %r5, 2; add.u64 %rd3, %rd3, %rd4;
    ld.global.nc.u16 %h0, [%rd3];
    cvt.f32.f16 %f0, %h0;          // d8

    cvt.rn.f32.s32 %f1, %sa;       // amax (0..128)
    mov.f32 %f2, 0f40e00000;       // 7.0
    div.rn.f32 %f3, %f1, %f2;
    mul.f32 %f3, %f3, %f0;         // d4
    cvt.rn.f16.f32 %h1, %f3;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra SK_DS;
    ld.param.u64 %rd5, [p_dds]; add.u64 %rd5, %rd5, %rd4;
    st.global.u16 [%rd5], %h1;
SK_DS:
    setp.gt.s32 %p2, %sa, 0;
    mov.f32 %f4, 0.0;
    @%p2 div.rn.f32 %f4, %f2, %f1;
    cvt.rn.f32.s32 %f5, %s0;
    mul.f32 %f5, %f5, %f4;
    cvt.rni.s32.f32 %sb, %f5;
    max.s32 %sb, %sb, -8;
    min.s32 %sb, %sb, 7;
    add.s32 %sb, %sb, 8;
    mov.b32 %qlo, %sb;
    shfl.sync.down.b32 %qhi, %qlo, 4, 31, 0xffffffff;
    and.b32 %r8, %r3, 4;
    setp.eq.u32 %p2, %r8, 0;
    @!%p2 bra DONE;
    shl.b32 %qhi, %qhi, 4;
    or.b32 %packed, %qlo, %qhi;
    // Interleaved 4-block quads (requires n_blocks % 4 == 0): quad q = blk >> 2, b = blk & 3, g = lane >> 3, i = lane & 3
    // byte_off = (q << 6) | (g << 4) | (b << 2) | i -> [blk0.u32[g]..blk3.u32[g]] contiguous as 16B v4.u32!
    shr.u32 %r7, %r5, 2; shl.b32 %r7, %r7, 6;
    shr.u32 %r8, %r3, 3; shl.b32 %r8, %r8, 4; or.b32 %r7, %r7, %r8;
    and.b32 %r10, %r5, 3; shl.b32 %r10, %r10, 2; or.b32 %r7, %r7, %r10;
    and.b32 %r9, %r3, 3; or.b32 %r7, %r7, %r9;
    ld.param.u64 %rd6, [p_dqs];
    cvt.u64.u32 %rd7, %r7; add.u64 %rd6, %rd6, %rd7;
    st.global.u8 [%rd6], %packed;
DONE:
    ret;
}

// 2. q4_quant_q8_0_rows(src_f32, dst_qs, dst_d, dst_dsum, n_blocks)
// Quantizes n_blocks contiguous 32-float blocks to Q8_0 (dst_qs, dst_d) + optional dst_dsum = d*sum(q).
// Launch: grid=div_ceil(n_blocks, 4), block=128.
.visible .entry q4_quant_q8_0_rows(
    .param .u64 p_src,
    .param .u64 p_qs,
    .param .u64 p_d,
    .param .u64 p_dsum,
    .param .u32 p_nblk
) {
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .s32 %s0, %s1, %s2;
    .reg .f32 %f<8>;
    .reg .b64 %rd<8>;

    ld.param.u32 %r1, [p_nblk];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    shl.b32 %r6, %r5, 5; add.u32 %r6, %r6, %r3;
    ld.param.u64 %rd1, [p_src];
    mul.wide.u32 %rd2, %r6, 4; add.u64 %rd1, %rd1, %rd2;
    ld.global.nc.f32 %f0, [%rd1];

    abs.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; max.f32 %f1, %f1, %f2;

    mov.f32 %f3, 0f42fe0000;       // 127.0
    div.rn.f32 %f4, %f1, %f3;      // d
    setp.gt.f32 %p2, %f1, 0.0;
    mov.f32 %f5, 0.0;
    @%p2 div.rn.f32 %f5, %f3, %f1;

    mul.f32 %f6, %f0, %f5;
    cvt.rni.s32.f32 %s0, %f6;
    max.s32 %s0, %s0, -127;
    min.s32 %s0, %s0, 127;

    ld.param.u64 %rd3, [p_qs];
    cvt.u64.u32 %rd4, %r6; add.u64 %rd3, %rd3, %rd4;
    st.global.s8 [%rd3], %s0;

    mov.s32 %s1, %s0;
    shfl.sync.bfly.b32 %s2, %s1, 16, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    shfl.sync.bfly.b32 %s2, %s1,  8, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    shfl.sync.bfly.b32 %s2, %s1,  4, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    shfl.sync.bfly.b32 %s2, %s1,  2, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    shfl.sync.bfly.b32 %s2, %s1,  1, 31, 0xffffffff; add.s32 %s1, %s1, %s2;

    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd5, %r5, 4;
    ld.param.u64 %rd6, [p_d]; add.u64 %rd6, %rd6, %rd5;
    st.global.f32 [%rd6], %f4;

    ld.param.u64 %rd7, [p_dsum];
    setp.ne.u64 %p3, %rd7, 0;
    @!%p3 bra DONE;
    cvt.rn.f32.s32 %f7, %s1;
    mul.f32 %f7, %f7, %f4;
    add.u64 %rd7, %rd7, %rd5;
    st.global.f32 [%rd7], %f7;
DONE:
    ret;
}

// 3. q4_silu_mul_quant_slot(gate, up, out_qs, out_d, tok_mask, ff, b_tok, n_exp)
// Computes silu(gate) * up and quantizes to Q8_0 for active (e, t) rows where bit t of mask[e] is set.
// Launch: grid=(n_exp * b_tok * (ff/32) / 4), block=128. (ff=512 -> 16 blocks/row -> 4 CTAs/row)
.visible .entry q4_silu_mul_quant_slot(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_qs,
    .param .u64 p_d,
    .param .u64 p_mask,
    .param .u32 p_ff,
    .param .u32 p_btok,
    .param .u32 p_nexp
) {
    .reg .pred %p<4>;
    .reg .b32 %r<14>;
    .reg .s32 %s0;
    .reg .f32 %f<10>;
    .reg .b64 %rd<9>;

    ld.param.u32 %r1, [p_ff];
    ld.param.u32 %r2, [p_btok];
    ld.param.u32 %r3, [p_nexp];
    shr.u32 %r4, %r1, 5;           // blks_per_row
    mov.u32 %r5, %tid.x;
    and.b32 %r6, %r5, 31;          // lane
    shr.u32 %r7, %r5, 5;           // warp
    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r7; // global blk
    div.u32 %r9, %r8, %r4;         // row = e*btok + t
    mul.lo.u32 %r10, %r3, %r2;
    setp.ge.u32 %p1, %r9, %r10;
    @%p1 bra DONE;

    div.u32 %r11, %r9, %r2;        // e
    rem.u32 %r12, %r9, %r2;        // t
    ld.param.u64 %rd1, [p_mask];
    mul.wide.u32 %rd2, %r11, 4; add.u64 %rd2, %rd1, %rd2;
    ld.global.nc.u32 %r13, [%rd2];
    shr.u32 %r13, %r13, %r12;
    and.b32 %r13, %r13, 1;
    setp.eq.u32 %p1, %r13, 0;
    @%p1 bra DONE;

    shl.b32 %r10, %r8, 5; add.u32 %r10, %r10, %r6; // elem idx
    mul.wide.u32 %rd3, %r10, 4;
    ld.param.u64 %rd4, [p_gate]; add.u64 %rd4, %rd4, %rd3; ld.global.nc.f32 %f0, [%rd4];
    ld.param.u64 %rd5, [p_up];   add.u64 %rd5, %rd5, %rd3; ld.global.nc.f32 %f1, [%rd5];
    neg.f32 %f2, %f0; mul.f32 %f2, %f2, 0f3fb8aa3b; ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 1.0; div.rn.f32 %f0, %f0, %f2;
    mul.f32 %f0, %f0, %f1;

    abs.f32 %f3, %f0;
    shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  8, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  4, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  2, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  1, 31, 0xffffffff; max.f32 %f3, %f3, %f4;

    mov.f32 %f5, 0f42fe0000;
    div.rn.f32 %f6, %f3, %f5;
    setp.gt.f32 %p2, %f3, 0.0;
    mov.f32 %f7, 0.0;
    @%p2 div.rn.f32 %f7, %f5, %f3;

    setp.eq.u32 %p3, %r6, 0;
    @!%p3 bra SK_D;
    ld.param.u64 %rd6, [p_d]; mul.wide.u32 %rd7, %r8, 4; add.u64 %rd6, %rd6, %rd7;
    st.global.f32 [%rd6], %f6;
SK_D:
    mul.f32 %f0, %f0, %f7;
    cvt.rni.s32.f32 %s0, %f0;
    max.s32 %s0, %s0, -127;
    min.s32 %s0, %s0, 127;
    ld.param.u64 %rd8, [p_qs]; cvt.u64.u32 %rd7, %r10; add.u64 %rd8, %rd8, %rd7;
    st.global.s8 [%rd8], %s0;
DONE:
    ret;
}

// 4. q4_swiglu_interleaved_quant(gu, out_qs, out_d, out_dsum, zero_dst, zero_vec4, ff, b_tok)
// Reads token-interleaved [b_tok, 2*ff] f32 output from fused [gate; up] GEMM:
//   token t: gate = gu[t*2*ff .. t*2*ff + ff], up = gu[t*2*ff + ff .. t*2*ff + 2*ff].
// Writes Q8_0 [b_tok, ff] (out_qs, out_d) and optional out_dsum = d * sum(q) when out_dsum != 0.
// When zero_dst != 0, also zeroes zero_vec4 16-byte vectors at zero_dst (eliminates separate f32_zero QMD drain).
// Launch: grid=div_ceil(b_tok * (ff / 32), 4), block=128.
.visible .entry q4_swiglu_interleaved_quant(
    .param .u64 p_gu,
    .param .u64 p_qs,
    .param .u64 p_d,
    .param .u64 p_dsum,
    .param .u64 p_zero_dst,
    .param .u32 p_zero_vec4,
    .param .u32 p_ff,
    .param .u32 p_btok
) {
    .reg .pred %p<4>;
    .reg .b32 %r<13>;
    .reg .s32 %s0, %s1, %s2;
    .reg .f32 %f<10>;
    .reg .b64 %rd<9>;

    ld.param.u64 %rd1, [p_zero_dst];
    setp.eq.u64 %p1, %rd1, 0;
    @%p1 bra SKIP_ZERO;
    ld.param.u32 %r1, [p_zero_vec4];
    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r5, %tid.x; add.u32 %r2, %r2, %r5;
    mov.u32 %r3, %nctaid.x; shl.b32 %r3, %r3, 7;
ZLOOP:
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra SKIP_ZERO;
    mul.wide.u32 %rd2, %r2, 16; add.u64 %rd3, %rd1, %rd2;
    st.global.v4.u32 [%rd3], {0, 0, 0, 0};
    add.u32 %r2, %r2, %r3;
    bra ZLOOP;
SKIP_ZERO:
    ld.param.u32 %r1, [p_ff];
    ld.param.u32 %r2, [p_btok];
    shr.u32 %r3, %r1, 5;           // blks_per_row = ff / 32
    mul.lo.u32 %r4, %r2, %r3;      // total_blks = b_tok * blks_per_row
    mov.u32 %r5, %tid.x;
    and.b32 %r6, %r5, 31;          // lane
    shr.u32 %r7, %r5, 5;           // warp
    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r7; // global blk
    setp.ge.u32 %p1, %r8, %r4;
    @%p1 bra DONE;

    div.u32 %r9, %r8, %r3;         // token t
    rem.u32 %r10, %r8, %r3;        // local blk in row
    shl.b32 %r10, %r10, 5; add.u32 %r10, %r10, %r6; // col c in [0, ff)
    shl.b32 %r11, %r1, 1;          // 2 * ff
    mad.lo.u32 %r12, %r9, %r11, %r10; // t * 2 * ff + c
    ld.param.u64 %rd1, [p_gu];
    mul.wide.u32 %rd2, %r12, 4; add.u64 %rd3, %rd1, %rd2;
    ld.global.nc.f32 %f0, [%rd3];  // gate
    mul.wide.u32 %rd4, %r1, 4; add.u64 %rd3, %rd3, %rd4;
    ld.global.nc.f32 %f1, [%rd3];  // up

    neg.f32 %f2, %f0; mul.f32 %f2, %f2, 0f3fb8aa3b; ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 1.0; div.rn.f32 %f0, %f0, %f2;
    mul.f32 %f0, %f0, %f1;

    abs.f32 %f3, %f0;
    shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  8, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  4, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  2, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  1, 31, 0xffffffff; max.f32 %f3, %f3, %f4;

    mov.f32 %f5, 0f42fe0000;       // 127.0
    div.rn.f32 %f6, %f3, %f5;      // d
    setp.gt.f32 %p2, %f3, 0.0;
    mov.f32 %f7, 0.0;
    @%p2 div.rn.f32 %f7, %f5, %f3;

    mul.f32 %f0, %f0, %f7;
    cvt.rni.s32.f32 %s0, %f0;
    max.s32 %s0, %s0, -127;
    min.s32 %s0, %s0, 127;

    shl.b32 %r11, %r8, 5; add.u32 %r11, %r11, %r6;
    ld.param.u64 %rd5, [p_qs]; cvt.u64.u32 %rd6, %r11; add.u64 %rd5, %rd5, %rd6;
    st.global.s8 [%rd5], %s0;

    mov.s32 %s1, %s0;
    shfl.sync.bfly.b32 %s2, %s1, 16, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    shfl.sync.bfly.b32 %s2, %s1,  8, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    shfl.sync.bfly.b32 %s2, %s1,  4, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    shfl.sync.bfly.b32 %s2, %s1,  2, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    shfl.sync.bfly.b32 %s2, %s1,  1, 31, 0xffffffff; add.s32 %s1, %s1, %s2;

    setp.eq.u32 %p3, %r6, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd7, %r8, 4;
    ld.param.u64 %rd8, [p_d]; add.u64 %rd8, %rd8, %rd7;
    st.global.f32 [%rd8], %f6;

    ld.param.u64 %rd8, [p_dsum];
    setp.ne.u64 %p3, %rd8, 0;
    @!%p3 bra DONE;
    cvt.rn.f32.s32 %f8, %s1;
    mul.f32 %f8, %f8, %f6;
    add.u64 %rd8, %rd8, %rd7;
    st.global.f32 [%rd8], %f8;
DONE:
    ret;
}

// 5. q4_dflash2_conv(hidden, dyn, base, out, out_ds, dim, block_size, side)
// DFlash2 grouped 2-tap dynamic depthwise causal conv inside a block (group_size=16, kernel=2).
// - out_ds != 0: fused Q8_0 row quant (side=0 -> out=act_qs int8, out_ds=act_ds f32; requires dim % 32 == 0).
// - out_ds == 0 && side == 1: fused in-place residual add (out[idx] += conv_val).
// - out_ds == 0 && side == 0: plain f32 store (out[idx] = conv_val).
// Launch: grid=div_ceil(dim * block_size, 128), block=128.
.visible .entry q4_dflash2_conv(
    .param .u64 p_hid,
    .param .u64 p_dyn,
    .param .u64 p_base,
    .param .u64 p_out,
    .param .u64 p_out_ds,
    .param .u32 p_dim,
    .param .u32 p_bs,
    .param .u32 p_side
) {
    .reg .pred %p<5>;
    .reg .b32 %r<16>;
    .reg .s32 %s0;
    .reg .f32 %f<13>;
    .reg .b64 %rd<11>;

    ld.param.u32 %r1, [p_dim];
    ld.param.u32 %r2, [p_bs];
    ld.param.u32 %r3, [p_side];
    mul.lo.u32 %r4, %r1, %r2;
    mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ntid.x; mov.u32 %r7, %tid.x;
    mad.lo.u32 %r8, %r5, %r6, %r7;
    setp.ge.u32 %p1, %r8, %r4;
    @%p1 bra DONE;

    div.u32 %r9, %r8, %r1;         // t in 0..bs-1
    rem.u32 %r10, %r8, %r1;        // c in 0..dim-1
    shr.u32 %r11, %r1, 4;          // n_groups = dim/16
    shr.u32 %r12, %r10, 4;         // g = c/16

    // base index: (side*2 + tap)*dim + c
    shl.b32 %r13, %r3, 1; mul.lo.u32 %r13, %r13, %r1; add.u32 %r13, %r13, %r10;
    ld.param.u64 %rd1, [p_base];
    mul.wide.u32 %rd2, %r13, 4; add.u64 %rd2, %rd1, %rd2;
    ld.global.nc.f32 %f0, [%rd2];  // base[side, 0, c]
    mul.wide.u32 %rd3, %r1, 4; add.u64 %rd2, %rd2, %rd3;
    ld.global.nc.f32 %f1, [%rd2];  // base[side, 1, c]

    // dyn index: ((t*2 + side)*2 + tap)*n_groups + g
    shl.b32 %r14, %r9, 1; add.u32 %r14, %r14, %r3; shl.b32 %r14, %r14, 1;
    mul.lo.u32 %r14, %r14, %r11; add.u32 %r14, %r14, %r12;
    ld.param.u64 %rd4, [p_dyn];
    mul.wide.u32 %rd5, %r14, 4; add.u64 %rd5, %rd4, %rd5;
    ld.global.nc.f32 %f2, [%rd5];  // dyn[t, side, 0, g]
    mul.wide.u32 %rd6, %r11, 4; add.u64 %rd5, %rd5, %rd6;
    ld.global.nc.f32 %f3, [%rd5];  // dyn[t, side, 1, g]

    ld.param.u64 %rd7, [p_hid];
    mul.wide.u32 %rd8, %r8, 4; add.u64 %rd8, %rd7, %rd8;
    ld.global.nc.f32 %f4, [%rd8];  // x[t, c]
    add.f32 %f5, %f0, %f2;
    mul.f32 %f6, %f5, %f4;

    setp.gt.u32 %p2, %r9, 0;
    @!%p2 bra STORE;
    sub.u64 %rd8, %rd8, %rd3;
    ld.global.nc.f32 %f7, [%rd8];  // x[t-1, c]
    add.f32 %f8, %f1, %f3;
    fma.rn.f32 %f6, %f8, %f7, %f6;
STORE:
    ld.param.u64 %rd9, [p_out];
    ld.param.u64 %rd10, [p_out_ds];
    setp.ne.u64 %p3, %rd10, 0;
    @%p3 bra QUANT_ST;
    mul.wide.u32 %rd8, %r8, 4; add.u64 %rd9, %rd9, %rd8;
    setp.ne.u32 %p4, %r3, 0;
    @%p4 ld.global.f32 %f9, [%rd9];
    @%p4 add.f32 %f6, %f6, %f9;
    st.global.f32 [%rd9], %f6;
    ret;
QUANT_ST:
    abs.f32 %f9, %f6;
    shfl.sync.bfly.b32 %f10, %f9, 16, 31, 0xffffffff; max.f32 %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9,  8, 31, 0xffffffff; max.f32 %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9,  4, 31, 0xffffffff; max.f32 %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9,  2, 31, 0xffffffff; max.f32 %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9,  1, 31, 0xffffffff; max.f32 %f9, %f9, %f10;
    mov.f32 %f11, 0f42fe0000;      // 127.0
    div.rn.f32 %f12, %f9, %f11;    // scale d
    setp.gt.f32 %p4, %f9, 0.0;
    mov.f32 %f10, 0.0;
    @%p4 div.rn.f32 %f10, %f11, %f9;
    mul.f32 %f6, %f6, %f10;
    cvt.rni.s32.f32 %s0, %f6;
    max.s32 %s0, %s0, -127;
    min.s32 %s0, %s0, 127;
    cvt.u64.u32 %rd8, %r8; add.u64 %rd9, %rd9, %rd8;
    st.global.s8 [%rd9], %s0;
    and.b32 %r15, %r7, 31;
    setp.eq.u32 %p4, %r15, 0;
    @!%p4 bra DONE;
    shr.u32 %r15, %r8, 5;
    mul.wide.u32 %rd8, %r15, 4; add.u64 %rd10, %rd10, %rd8;
    st.global.f32 [%rd10], %f12;
DONE:
    ret;
}

// 6. q4_dflash2_attn_f16(q, k_cache, v_cache, k_cur, v_cur, out, out_ds, win_start, win_len, win_cap, b_tok, causal, scale)
// 16 Q heads, 2 KV heads, head_dim=128. 8 warps/CTA (256 threads, split-K over sliding window + block!).
// When out_ds != 0, quantizes output directly to Q8_0 (out=i8 qs, out_ds=f32 scales) via 8-lane sub-warp butterfly.
// Launch: grid=(b_tok * 16), block=256.
.visible .entry q4_dflash2_attn_f16(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_kcur,
    .param .u64 p_vcur,
    .param .u64 p_out,
    .param .u64 p_out_ds,
    .param .u32 p_wstart,
    .param .u32 p_wlen,
    .param .u32 p_wcap,
    .param .u32 p_btok,
    .param .u32 p_causal,
    .param .f32 p_scale
) {
    .shared .align 16 .f32 sm_m[8];
    .shared .align 16 .f32 sm_l[8];
    .shared .align 16 .f32 sm_o[1024]; // 8 warps * 128 floats = 4096B
    .reg .pred %p<5>;
    .reg .b16 %h<4>;
    .reg .b32 %r<20>, %smp;
    .reg .s32 %s<4>;
    .reg .f32 %q<4>, %o<4>, %k<4>, %v<4>, %f<14>;
    .reg .b64 %rd<11>;

    mov.u32 %r1, %ctaid.x;         // t*16 + hq
    shr.u32 %r2, %r1, 4;           // t
    and.b32 %r3, %r1, 15;          // hq
    shr.u32 %r4, %r3, 3;           // hkv = hq / 8 (0..1)
    mov.u32 %r16, %tid.x;          // 0..255
    and.b32 %r5, %r16, 31;         // lane 0..31
    shr.u32 %r17, %r16, 5;         // warp 0..7
    shl.b32 %r6, %r5, 2;           // lane*4

    ld.param.f32 %f0, [p_scale];
    ld.param.u64 %rd1, [p_q];
    mul.lo.u32 %r7, %r2, 2560; shl.b32 %r15, %r3, 7; add.u32 %r7, %r7, %r15; add.u32 %r7, %r7, %r6;
    mul.wide.u32 %rd2, %r7, 4; add.u64 %rd1, %rd1, %rd2;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%rd1];
    mul.f32 %q0, %q0, %f0; mul.f32 %q1, %q1, %f0;
    mul.f32 %q2, %q2, %f0; mul.f32 %q3, %q3, %f0;

    ld.param.u32 %r8, [p_wstart];
    ld.param.u32 %r9, [p_wlen];
    ld.param.u32 %r10, [p_wcap];
    ld.param.u32 %r11, [p_btok];
    ld.param.u32 %r12, [p_causal];
    ld.param.u64 %rd3, [p_kc];
    ld.param.u64 %rd4, [p_vc];
    ld.param.u64 %rd5, [p_kcur];
    ld.param.u64 %rd6, [p_vcur];

    mov.f32 %f1, 0fff800000;       // m = -inf
    mov.f32 %f2, 0.0;              // l = 0
    mov.f32 %o0, 0.0; mov.f32 %o1, 0.0; mov.f32 %o2, 0.0; mov.f32 %o3, 0.0;

    shl.b32 %r13, %r4, 7; add.u32 %r13, %r13, %r6; // hkv*128 + lane*4
    mov.u32 %r14, %r17;            // i = warp
    add.u32 %r18, %r8, %r17;
    rem.u32 %r18, %r18, %r10;      // ring slot (incremental wrap, no div inside loop!)
WL:
    setp.ge.u32 %p1, %r14, %r9;
    @%p1 bra CUR_PREP;
    shl.b32 %r15, %r18, 8; add.u32 %r15, %r15, %r13;
    mul.wide.u32 %rd7, %r15, 2;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.nc.v2.u32 {%r15, %r19}, [%rd8];
    mov.b32 {%h0, %h1}, %r15; mov.b32 {%h2, %h3}, %r19;
    cvt.f32.f16 %k0, %h0; cvt.f32.f16 %k1, %h1; cvt.f32.f16 %k2, %h2; cvt.f32.f16 %k3, %h3;
    mul.f32 %f3, %q0, %k0;
    fma.rn.f32 %f3, %q1, %k1, %f3;
    fma.rn.f32 %f3, %q2, %k2, %f3;
    fma.rn.f32 %f3, %q3, %k3, %f3;
    shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  8, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  4, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  2, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  1, 31, 0xffffffff; add.f32 %f3, %f3, %f4;

    max.f32 %f5, %f1, %f3;
    sub.f32 %f6, %f1, %f5; mul.f32 %f6, %f6, 0f3fb8aa3b; ex2.approx.f32 %f6, %f6;
    setp.eq.f32 %p2, %f2, 0.0; @%p2 mov.f32 %f6, 0.0;
    sub.f32 %f7, %f3, %f5; mul.f32 %f7, %f7, 0f3fb8aa3b; ex2.approx.f32 %f7, %f7;
    mov.f32 %f1, %f5;
    fma.rn.f32 %f2, %f2, %f6, %f7;

    add.u64 %rd8, %rd4, %rd7;
    ld.global.nc.v2.u32 {%r15, %r19}, [%rd8];
    mov.b32 {%h0, %h1}, %r15; mov.b32 {%h2, %h3}, %r19;
    cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1; cvt.f32.f16 %v2, %h2; cvt.f32.f16 %v3, %h3;
    mul.f32 %o0, %o0, %f6; fma.rn.f32 %o0, %f7, %v0, %o0;
    mul.f32 %o1, %o1, %f6; fma.rn.f32 %o1, %f7, %v1, %o1;
    mul.f32 %o2, %o2, %f6; fma.rn.f32 %o2, %f7, %v2, %o2;
    mul.f32 %o3, %o3, %f6; fma.rn.f32 %o3, %f7, %v3, %o3;
    add.u32 %r14, %r14, 8;
    add.u32 %r18, %r18, 8;
    setp.ge.u32 %p2, %r18, %r10;
    @%p2 sub.u32 %r18, %r18, %r10;
    bra WL;

CUR_PREP:
    setp.ne.u32 %p2, %r12, 0;
    add.u32 %r15, %r2, 1;
    @%p2 mov.u32 %r11, %r15;
    mov.u32 %r14, %r17;
CL:
    setp.ge.u32 %p1, %r14, %r11;
    @%p1 bra MERGE;
    mul.lo.u32 %r15, %r14, 2560; add.u32 %r15, %r15, %r13;
    mul.wide.u32 %rd7, %r15, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.nc.v4.f32 {%k0, %k1, %k2, %k3}, [%rd8];
    mul.f32 %f3, %q0, %k0;
    fma.rn.f32 %f3, %q1, %k1, %f3;
    fma.rn.f32 %f3, %q2, %k2, %f3;
    fma.rn.f32 %f3, %q3, %k3, %f3;
    shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  8, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  4, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  2, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  1, 31, 0xffffffff; add.f32 %f3, %f3, %f4;

    max.f32 %f5, %f1, %f3;
    sub.f32 %f6, %f1, %f5; mul.f32 %f6, %f6, 0f3fb8aa3b; ex2.approx.f32 %f6, %f6;
    setp.eq.f32 %p2, %f2, 0.0; @%p2 mov.f32 %f6, 0.0;
    sub.f32 %f7, %f3, %f5; mul.f32 %f7, %f7, 0f3fb8aa3b; ex2.approx.f32 %f7, %f7;
    mov.f32 %f1, %f5;
    fma.rn.f32 %f2, %f2, %f6, %f7;

    add.u64 %rd8, %rd6, %rd7;
    ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%rd8];
    mul.f32 %o0, %o0, %f6; fma.rn.f32 %o0, %f7, %v0, %o0;
    mul.f32 %o1, %o1, %f6; fma.rn.f32 %o1, %f7, %v1, %o1;
    mul.f32 %o2, %o2, %f6; fma.rn.f32 %o2, %f7, %v2, %o2;
    mul.f32 %o3, %o3, %f6; fma.rn.f32 %o3, %f7, %v3, %o3;
    add.u32 %r14, %r14, 8;
    bra CL;

MERGE:
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra ST_O;
    shl.b32 %r15, %r17, 2;
    mov.u32 %smp, sm_m; add.u32 %smp, %smp, %r15; st.shared.f32 [%smp], %f1;
    mov.u32 %smp, sm_l; add.u32 %smp, %smp, %r15; st.shared.f32 [%smp], %f2;
ST_O:
    shl.b32 %r15, %r17, 7; add.u32 %r15, %r15, %r6; shl.b32 %r15, %r15, 2;
    mov.u32 %smp, sm_o; add.u32 %smp, %smp, %r15;
    st.shared.v4.f32 [%smp], {%o0, %o1, %o2, %o3};
    bar.sync 0;

    setp.eq.u32 %p2, %r17, 0;
    @!%p2 bra EXIT;
    mov.f32 %f9, 0fff800000;
    mov.u32 %r14, 0;
MAX_W:
    setp.ge.u32 %p1, %r14, 32; @%p1 bra ACC_INIT;
    mov.u32 %smp, sm_m; add.u32 %smp, %smp, %r14; ld.shared.f32 %f10, [%smp];
    max.f32 %f9, %f9, %f10;
    add.u32 %r14, %r14, 4; bra MAX_W;
ACC_INIT:
    mov.f32 %f11, 0.0;
    mov.f32 %o0, 0.0; mov.f32 %o1, 0.0; mov.f32 %o2, 0.0; mov.f32 %o3, 0.0;
    mov.u32 %r14, 0;
ACC_W:
    setp.ge.u32 %p1, %r14, 8; @%p1 bra OUT_ST;
    shl.b32 %r15, %r14, 2;
    mov.u32 %smp, sm_l; add.u32 %smp, %smp, %r15; ld.shared.f32 %f12, [%smp];
    setp.eq.f32 %p2, %f12, 0.0; @%p2 bra ACC_WN;
    mov.u32 %smp, sm_m; add.u32 %smp, %smp, %r15; ld.shared.f32 %f10, [%smp];
    sub.f32 %f13, %f10, %f9; mul.f32 %f13, %f13, 0f3fb8aa3b; ex2.approx.f32 %f13, %f13;
    fma.rn.f32 %f11, %f12, %f13, %f11;
    shl.b32 %r15, %r14, 7; add.u32 %r15, %r15, %r6; shl.b32 %r15, %r15, 2;
    mov.u32 %smp, sm_o; add.u32 %smp, %smp, %r15;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%smp];
    fma.rn.f32 %o0, %v0, %f13, %o0;
    fma.rn.f32 %o1, %v1, %f13, %o1;
    fma.rn.f32 %o2, %v2, %f13, %o2;
    fma.rn.f32 %o3, %v3, %f13, %o3;
ACC_WN:
    add.u32 %r14, %r14, 1; bra ACC_W;

OUT_ST:
    rcp.rn.f32 %f8, %f11;
    mul.f32 %o0, %o0, %f8; mul.f32 %o1, %o1, %f8;
    mul.f32 %o2, %o2, %f8; mul.f32 %o3, %o3, %f8;
    ld.param.u64 %rd9, [p_out];
    ld.param.u64 %rd10, [p_out_ds];
    shl.b32 %r7, %r1, 7; add.u32 %r7, %r7, %r6;
    setp.ne.u64 %p3, %rd10, 0;
    @%p3 bra DF_QUANT;
    mul.wide.u32 %rd2, %r7, 4; add.u64 %rd9, %rd9, %rd2;
    st.global.v4.f32 [%rd9], {%o0, %o1, %o2, %o3};
    bra EXIT;
DF_QUANT:
    abs.f32 %f9, %o0; abs.f32 %f10, %o1; max.f32 %f9, %f9, %f10;
    abs.f32 %f10, %o2; max.f32 %f9, %f9, %f10;
    abs.f32 %f10, %o3; max.f32 %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 4, 31, 0xffffffff; max.f32 %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 2, 31, 0xffffffff; max.f32 %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 1, 31, 0xffffffff; max.f32 %f9, %f9, %f10;
    mov.f32 %f11, 0f42fe0000;
    div.rn.f32 %f12, %f9, %f11;
    setp.gt.f32 %p4, %f9, 0.0;
    mov.f32 %f10, 0.0;
    @%p4 div.rn.f32 %f10, %f11, %f9;
    mul.f32 %o0, %o0, %f10; cvt.rni.s32.f32 %s0, %o0; max.s32 %s0, %s0, -127; min.s32 %s0, %s0, 127;
    mul.f32 %o1, %o1, %f10; cvt.rni.s32.f32 %s1, %o1; max.s32 %s1, %s1, -127; min.s32 %s1, %s1, 127;
    mul.f32 %o2, %o2, %f10; cvt.rni.s32.f32 %s2, %o2; max.s32 %s2, %s2, -127; min.s32 %s2, %s2, 127;
    mul.f32 %o3, %o3, %f10; cvt.rni.s32.f32 %s3, %o3; max.s32 %s3, %s3, -127; min.s32 %s3, %s3, 127;
    and.b32 %r14, %s0, 0xff;
    and.b32 %r15, %s1, 0xff; shl.b32 %r15, %r15, 8;  or.b32 %r14, %r14, %r15;
    and.b32 %r15, %s2, 0xff; shl.b32 %r15, %r15, 16; or.b32 %r14, %r14, %r15;
    and.b32 %r15, %s3, 0xff; shl.b32 %r15, %r15, 24; or.b32 %r14, %r14, %r15;
    cvt.u64.u32 %rd2, %r7; add.u64 %rd9, %rd9, %rd2;
    st.global.u32 [%rd9], %r14;
    and.b32 %r15, %r5, 7;
    setp.eq.u32 %p4, %r15, 0;
    @!%p4 bra EXIT;
    shr.u32 %r14, %r7, 5;
    mul.wide.u32 %rd2, %r14, 4; add.u64 %rd10, %rd10, %rd2;
    st.global.f32 [%rd10], %f12;
EXIT:
    ret;
}

// 7. q4_topk16_stage1(logits, part_ids, part_vals, vocab, n_chunks)
// Each CTA (row * n_chunks + chunk) emits exact top-16 (id, val) from its vocab slice via iterative argmax.
// Launch: grid=(n_rows * n_chunks), block=256 (e.g. n_chunks=64).
.visible .entry q4_topk16_stage1(
    .param .u64 p_logits,
    .param .u64 p_pids,
    .param .u64 p_pvals,
    .param .u32 p_vocab,
    .param .u32 p_nchk
) {
    .shared .align 4 .f32 sm_v[8];
    .shared .align 4 .u32 sm_i[8];
    .shared .align 4 .u32 sm_sel[16];
    .reg .pred %p<5>;
    .reg .b32 %r<16>, %bi, %oi;
    .reg .f32 %bv, %ov, %v;
    .reg .b64 %rd<6>;
    .reg .u32 %smp;

    ld.param.u32 %r1, [p_vocab];
    ld.param.u32 %r2, [p_nchk];
    mov.u32 %r3, %ctaid.x;
    div.u32 %r4, %r3, %r2;         // row
    rem.u32 %r5, %r3, %r2;         // chunk
    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;
    shr.u32 %r8, %r6, 5;

    add.u32 %r9, %r1, %r2; sub.u32 %r9, %r9, 1; div.u32 %r9, %r9, %r2; // chunk_sz
    mul.lo.u32 %r10, %r5, %r9;     // beg
    add.u32 %r11, %r10, %r9; min.u32 %r11, %r11, %r1; // end

    ld.param.u64 %rd1, [p_logits];
    mul.wide.u32 %rd2, %r4, %r1; shl.b64 %rd2, %rd2, 2; add.u64 %rd1, %rd1, %rd2;

    mov.u32 %r12, 0;               // k = 0..15
KLOOP:
    setp.ge.u32 %p1, %r12, 16;
    @%p1 bra DONE;
    mov.f32 %bv, 0fff800000;
    mov.u32 %bi, 0xffffffff;
    add.u32 %r13, %r10, %r6;
SCAN:
    setp.ge.u32 %p2, %r13, %r11;
    @%p2 bra WRED;
    // Skip already chosen ids in sm_sel[0..k)
    mov.u32 %r14, 0;
CHK_PREV:
    setp.ge.u32 %p3, %r14, %r12;
    @%p3 bra DO_LD;
    shl.b32 %r15, %r14, 2;
    mov.u32 %smp, sm_sel; add.u32 %smp, %smp, %r15;
    ld.shared.u32 %oi, [%smp];
    setp.eq.u32 %p4, %r13, %oi;
    @%p4 bra NXT;
    add.u32 %r14, %r14, 1;
    bra CHK_PREV;
DO_LD:
    mul.wide.u32 %rd3, %r13, 4; add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.f32 %v, [%rd3];
    setp.gt.f32 %p3, %v, %bv;
    setp.eq.f32 %p4, %v, %bv;
    setp.lt.u32 %p2, %r13, %bi;
    and.pred %p4, %p4, %p2;
    or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %v;
    @%p3 mov.u32 %bi, %r13;
NXT:
    add.u32 %r13, %r13, 256;
    bra SCAN;
WRED:
    shfl.sync.bfly.b32 %ov, %bv, 16, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi, 16, 31, 0xffffffff;
    setp.gt.f32 %p3, %ov, %bv; setp.eq.f32 %p4, %ov, %bv; setp.lt.u32 %p2, %oi, %bi; and.pred %p4, %p4, %p2; or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %ov; @%p3 mov.u32 %bi, %oi;
    shfl.sync.bfly.b32 %ov, %bv,  8, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  8, 31, 0xffffffff;
    setp.gt.f32 %p3, %ov, %bv; setp.eq.f32 %p4, %ov, %bv; setp.lt.u32 %p2, %oi, %bi; and.pred %p4, %p4, %p2; or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %ov; @%p3 mov.u32 %bi, %oi;
    shfl.sync.bfly.b32 %ov, %bv,  4, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  4, 31, 0xffffffff;
    setp.gt.f32 %p3, %ov, %bv; setp.eq.f32 %p4, %ov, %bv; setp.lt.u32 %p2, %oi, %bi; and.pred %p4, %p4, %p2; or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %ov; @%p3 mov.u32 %bi, %oi;
    shfl.sync.bfly.b32 %ov, %bv,  2, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  2, 31, 0xffffffff;
    setp.gt.f32 %p3, %ov, %bv; setp.eq.f32 %p4, %ov, %bv; setp.lt.u32 %p2, %oi, %bi; and.pred %p4, %p4, %p2; or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %ov; @%p3 mov.u32 %bi, %oi;
    shfl.sync.bfly.b32 %ov, %bv,  1, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  1, 31, 0xffffffff;
    setp.gt.f32 %p3, %ov, %bv; setp.eq.f32 %p4, %ov, %bv; setp.lt.u32 %p2, %oi, %bi; and.pred %p4, %p4, %p2; or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %ov; @%p3 mov.u32 %bi, %oi;

    setp.eq.u32 %p2, %r7, 0;
    @!%p2 bra B_WAIT;
    shl.b32 %r15, %r8, 2;
    mov.u32 %smp, sm_v; add.u32 %smp, %smp, %r15;
    st.shared.f32 [%smp], %bv;
    mov.u32 %smp, sm_i; add.u32 %smp, %smp, %r15;
    st.shared.u32 [%smp], %bi;
B_WAIT:
    bar.sync 0;
    setp.ne.u32 %p2, %r6, 0;
    @%p2 bra B_WAIT2;
    ld.shared.f32 %bv, [sm_v+0]; ld.shared.u32 %bi, [sm_i+0];
    mov.u32 %r14, 1;
M8:
    setp.ge.u32 %p3, %r14, 8;
    @%p3 bra M8_D;
    shl.b32 %r15, %r14, 2;
    mov.u32 %smp, sm_v; add.u32 %smp, %smp, %r15;
    ld.shared.f32 %ov, [%smp];
    mov.u32 %smp, sm_i; add.u32 %smp, %smp, %r15;
    ld.shared.u32 %oi, [%smp];
    setp.gt.f32 %p3, %ov, %bv; setp.eq.f32 %p4, %ov, %bv; setp.lt.u32 %p2, %oi, %bi; and.pred %p4, %p4, %p2; or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %ov; @%p3 mov.u32 %bi, %oi;
    add.u32 %r14, %r14, 1;
    bra M8;
M8_D:
    shl.b32 %r15, %r12, 2;
    mov.u32 %smp, sm_sel; add.u32 %smp, %smp, %r15;
    st.shared.u32 [%smp], %bi;
    shl.b32 %r14, %r3, 4; add.u32 %r14, %r14, %r12;
    mul.wide.u32 %rd4, %r14, 4;
    ld.param.u64 %rd5, [p_pids];  add.u64 %rd5, %rd5, %rd4; st.global.u32 [%rd5], %bi;
    ld.param.u64 %rd5, [p_pvals]; add.u64 %rd5, %rd5, %rd4; st.global.f32 [%rd5], %bv;
B_WAIT2:
    bar.sync 0;
    add.u32 %r12, %r12, 1;
    bra KLOOP;
DONE:
    ret;
}

// 8. q4_topk16_stage2(part_ids, part_vals, out_ids, out_vals, n_items)
// Merges n_items = n_chunks * 16 pairs per row into final sorted top-16 (out_ids, out_vals).
// Launch: grid=(n_rows), block=32.
.visible .entry q4_topk16_stage2(
    .param .u64 p_pids,
    .param .u64 p_pvals,
    .param .u64 p_oids,
    .param .u64 p_ovals,
    .param .u32 p_n
) {
    .shared .align 4 .u32 sm_pos[16];
    .reg .pred %p<5>;
    .reg .b32 %r<12>, %bi, %oi, %bp, %op, %id;
    .reg .f32 %bv, %ov, %v;
    .reg .b64 %rd<6>;
    .reg .u32 %smp;

    mov.u32 %r1, %ctaid.x;         // row
    mov.u32 %r2, %tid.x;           // lane 0..31
    ld.param.u32 %r3, [p_n];
    mul.wide.u32 %rd1, %r1, %r3; shl.b64 %rd1, %rd1, 2;
    ld.param.u64 %rd2, [p_pids];  add.u64 %rd2, %rd2, %rd1;
    ld.param.u64 %rd3, [p_pvals]; add.u64 %rd3, %rd3, %rd1;

    mov.u32 %r4, 0;
KL:
    setp.ge.u32 %p1, %r4, 16;
    @%p1 bra DONE;
    mov.f32 %bv, 0fff800000;
    mov.u32 %bi, 0xffffffff;
    mov.u32 %bp, 0xffffffff;
    mov.u32 %r5, %r2;
SL:
    setp.ge.u32 %p2, %r5, %r3;
    @%p2 bra RED;
    mov.u32 %r6, 0;
CP:
    setp.ge.u32 %p3, %r6, %r4;
    @%p3 bra LD;
    shl.b32 %r7, %r6, 2;
    mov.u32 %smp, sm_pos; add.u32 %smp, %smp, %r7;
    ld.shared.u32 %op, [%smp];
    setp.eq.u32 %p4, %r5, %op;
    @%p4 bra SN;
    add.u32 %r6, %r6, 1;
    bra CP;
LD:
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd3, %rd4; ld.global.nc.f32 %v, [%rd5];
    add.u64 %rd5, %rd2, %rd4; ld.global.nc.u32 %id, [%rd5];
    setp.gt.f32 %p3, %v, %bv;
    setp.eq.f32 %p4, %v, %bv; setp.lt.u32 %p2, %id, %bi; and.pred %p4, %p4, %p2;
    or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %v; @%p3 mov.u32 %bi, %id; @%p3 mov.u32 %bp, %r5;
SN:
    add.u32 %r5, %r5, 32;
    bra SL;
RED:
    shfl.sync.bfly.b32 %ov, %bv, 16, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi, 16, 31, 0xffffffff; shfl.sync.bfly.b32 %op, %bp, 16, 31, 0xffffffff;
    setp.gt.f32 %p3, %ov, %bv; setp.eq.f32 %p4, %ov, %bv; setp.lt.u32 %p2, %oi, %bi; and.pred %p4, %p4, %p2; or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %ov; @%p3 mov.u32 %bi, %oi; @%p3 mov.u32 %bp, %op;
    shfl.sync.bfly.b32 %ov, %bv,  8, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  8, 31, 0xffffffff; shfl.sync.bfly.b32 %op, %bp,  8, 31, 0xffffffff;
    setp.gt.f32 %p3, %ov, %bv; setp.eq.f32 %p4, %ov, %bv; setp.lt.u32 %p2, %oi, %bi; and.pred %p4, %p4, %p2; or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %ov; @%p3 mov.u32 %bi, %oi; @%p3 mov.u32 %bp, %op;
    shfl.sync.bfly.b32 %ov, %bv,  4, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  4, 31, 0xffffffff; shfl.sync.bfly.b32 %op, %bp,  4, 31, 0xffffffff;
    setp.gt.f32 %p3, %ov, %bv; setp.eq.f32 %p4, %ov, %bv; setp.lt.u32 %p2, %oi, %bi; and.pred %p4, %p4, %p2; or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %ov; @%p3 mov.u32 %bi, %oi; @%p3 mov.u32 %bp, %op;
    shfl.sync.bfly.b32 %ov, %bv,  2, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  2, 31, 0xffffffff; shfl.sync.bfly.b32 %op, %bp,  2, 31, 0xffffffff;
    setp.gt.f32 %p3, %ov, %bv; setp.eq.f32 %p4, %ov, %bv; setp.lt.u32 %p2, %oi, %bi; and.pred %p4, %p4, %p2; or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %ov; @%p3 mov.u32 %bi, %oi; @%p3 mov.u32 %bp, %op;
    shfl.sync.bfly.b32 %ov, %bv,  1, 31, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  1, 31, 0xffffffff; shfl.sync.bfly.b32 %op, %bp,  1, 31, 0xffffffff;
    setp.gt.f32 %p3, %ov, %bv; setp.eq.f32 %p4, %ov, %bv; setp.lt.u32 %p2, %oi, %bi; and.pred %p4, %p4, %p2; or.pred %p3, %p3, %p4;
    @%p3 mov.f32 %bv, %ov; @%p3 mov.u32 %bi, %oi; @%p3 mov.u32 %bp, %op;

    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra SYNC;
    shl.b32 %r7, %r4, 2;
    mov.u32 %smp, sm_pos; add.u32 %smp, %smp, %r7;
    st.shared.u32 [%smp], %bp;
    shl.b32 %r8, %r1, 4; add.u32 %r8, %r8, %r4;
    mul.wide.u32 %rd4, %r8, 4;
    ld.param.u64 %rd5, [p_oids];  add.u64 %rd5, %rd5, %rd4; st.global.u32 [%rd5], %bi;
    ld.param.u64 %rd5, [p_ovals]; add.u64 %rd5, %rd5, %rd4; st.global.f32 [%rd5], %bv;
SYNC:
    bar.sync 0;
    add.u32 %r4, %r4, 1;
    bra KL;
DONE:
    ret;
}

// 9. q4_gdn_step_b(conv, z, ba, dt_bias, ssm_a, ssm_norm, state, out, out_ds, out_dsum, b_tok, commit_n, eps)
// Fast 16-warp single-read batched Gated DeltaNet across b_tok steps (1..=8) keeping state rows in regs!
// Hoists beta/decay once per CTA (32x fewer SFU ops!), scales by 1/sqrt(128) (bit-exact with v1!).
// If out == 0: fast commit-only mode (updates state through commit_n and skips Q dot + RMSNorm!).
// If out != 0 and out_ds != 0: quantizes directly to Q8_0 (out=i8 qs, out_ds=f32 scales, optional out_dsum).
// Launch: grid=(32), block=512 (16 warps, 8 rows/warp -> 4x higher SM occupancy on Turing!).
.visible .entry q4_gdn_step_b(
    .param .u64 p_conv,
    .param .u64 p_z,
    .param .u64 p_ba,
    .param .u64 p_dt,
    .param .u64 p_a,
    .param .u64 p_norm,
    .param .u64 p_state,
    .param .u64 p_out,
    .param .u64 p_out_ds,
    .param .u64 p_out_dsum,
    .param .u32 p_btok,
    .param .u32 p_commit,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 sm_out[1024]; // [8, 128]
    .shared .align 4 .f32 sm_ss[4];
    .shared .align 4 .f32 sm_beta[8];
    .shared .align 4 .f32 sm_decay[8];
    .reg .pred %p<6>;
    .reg .b32 %r<16>;
    .reg .s32 %s<3>;
    .reg .f32 %q<4>, %k<4>, %m<4>, %f<14>;
    .reg .b64 %rd<15>;
    .reg .u32 %smp;

    mov.u32 %r1, %ctaid.x;         // h 0..31
    and.b32 %r2, %r1, 15;          // hk = h % 16
    mov.u32 %r3, %tid.x;           // 0..511
    and.b32 %r4, %r3, 31;          // lane 0..31
    shr.u32 %r5, %r3, 5;           // warp 0..15
    shl.b32 %r6, %r4, 2;           // lane*4

    ld.param.u32 %r10, [p_btok];
    ld.param.u32 %r11, [p_commit];
    ld.param.u64 %rd1, [p_conv];
    ld.param.u64 %rd2, [p_ba];
    ld.param.u64 %rd3, [p_state];
    ld.param.u64 %rd14, [p_out];
    setp.ne.u64 %p0, %rd14, 0;     // want_out

    setp.lt.u32 %p1, %r3, %r10;
    @!%p1 bra HOIST_BAR;
    ld.param.u64 %rd4, [p_dt];
    ld.param.u64 %rd5, [p_a];
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd4, %rd4, %rd6; ld.global.nc.f32 %f10, [%rd4];
    add.u64 %rd5, %rd5, %rd6; ld.global.nc.f32 %f11, [%rd5];
    mul.wide.u32 %rd10, %r3, 256; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd6;
    ld.global.nc.f32 %f1, [%rd10];
    ld.global.nc.f32 %f2, [%rd10+128];
    neg.f32 %f3, %f1; mul.f32 %f3, %f3, 0f3fb8aa3b; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.rn.f32 %f1, %f3;
    add.f32 %f2, %f2, %f10;
    setp.gt.f32 %p3, %f2, 0f41a00000;
    mul.f32 %f4, %f2, 0f3fb8aa3b; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; lg2.approx.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3f317218;
    @%p3 mov.f32 %f4, %f2;
    mul.f32 %f4, %f4, %f11; mul.f32 %f4, %f4, 0f3fb8aa3b; ex2.approx.f32 %f2, %f4;
    shl.b32 %r14, %r3, 2;
    mov.u32 %smp, sm_beta;  add.u32 %smp, %smp, %r14; st.shared.f32 [%smp], %f1;
    mov.u32 %smp, sm_decay; add.u32 %smp, %smp, %r14; st.shared.f32 [%smp], %f2;
HOIST_BAR:
    bar.sync 0;

    @!%p0 mov.u32 %r10, %r11;

    shl.b32 %r7, %r1, 14; mul.wide.u32 %rd7, %r7, 4; add.u64 %rd3, %rd3, %rd7;
    shl.b32 %r8, %r2, 7; add.u32 %r8, %r8, %r6; mul.wide.u32 %rd8, %r8, 4;

    mov.u32 %r9, %r5;
ROW_L:
    setp.ge.u32 %p1, %r9, 128;
    @%p1 bra NORM_PHASE;
    shl.b32 %r12, %r9, 7; add.u32 %r12, %r12, %r6;
    mul.wide.u32 %rd9, %r12, 4; add.u64 %rd9, %rd3, %rd9;
    ld.global.v4.f32 {%m0, %m1, %m2, %m3}, [%rd9];

    mov.u32 %r13, 0;
TL:
    setp.ge.u32 %p2, %r13, %r10;
    @%p2 bra ROW_N;
    mul.wide.u32 %rd10, %r13, 32768;
    add.u64 %rd11, %rd1, %rd10;
    add.u64 %rd12, %rd11, %rd8;
    @%p0 ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%rd12];
    add.u64 %rd12, %rd12, 8192;
    ld.global.nc.v4.f32 {%k0, %k1, %k2, %k3}, [%rd12];

    shl.b32 %r14, %r1, 7; add.u32 %r14, %r14, %r9; add.u32 %r14, %r14, 4096;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd12, %rd11, %rd12;
    ld.global.nc.f32 %f0, [%rd12];

    shl.b32 %r14, %r13, 2;
    mov.u32 %smp, sm_beta;  add.u32 %smp, %smp, %r14; ld.shared.f32 %f1, [%smp];
    mov.u32 %smp, sm_decay; add.u32 %smp, %smp, %r14; ld.shared.f32 %f2, [%smp];

    mul.f32 %m0, %m0, %f2; mul.f32 %m1, %m1, %f2; mul.f32 %m2, %m2, %f2; mul.f32 %m3, %m3, %f2;
    mul.f32 %f5, %m0, %k0;
    fma.rn.f32 %f5, %m1, %k1, %f5;
    fma.rn.f32 %f5, %m2, %k2, %f5;
    fma.rn.f32 %f5, %m3, %k3, %f5;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  8, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  4, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  2, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  1, 31, 0xffffffff; add.f32 %f5, %f5, %f6;

    sub.f32 %f7, %f0, %f5;
    mul.f32 %f7, %f7, %f1;
    fma.rn.f32 %m0, %k0, %f7, %m0;
    fma.rn.f32 %m1, %k1, %f7, %m1;
    fma.rn.f32 %m2, %k2, %f7, %m2;
    fma.rn.f32 %m3, %k3, %f7, %m3;

    add.u32 %r14, %r13, 1;
    setp.eq.u32 %p3, %r14, %r11;
    @%p3 st.global.v4.f32 [%rd9], {%m0, %m1, %m2, %m3};

    @!%p0 bra TN;
    mul.f32 %f8, %m0, %q0;
    fma.rn.f32 %f8, %m1, %q1, %f8;
    fma.rn.f32 %f8, %m2, %q2, %f8;
    fma.rn.f32 %f8, %m3, %q3, %f8;
    shfl.sync.bfly.b32 %f6, %f8, 16, 31, 0xffffffff; add.f32 %f8, %f8, %f6;
    shfl.sync.bfly.b32 %f6, %f8,  8, 31, 0xffffffff; add.f32 %f8, %f8, %f6;
    shfl.sync.bfly.b32 %f6, %f8,  4, 31, 0xffffffff; add.f32 %f8, %f8, %f6;
    shfl.sync.bfly.b32 %f6, %f8,  2, 31, 0xffffffff; add.f32 %f8, %f8, %f6;
    shfl.sync.bfly.b32 %f6, %f8,  1, 31, 0xffffffff; add.f32 %f8, %f8, %f6;
    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra TN;
    mul.f32 %f8, %f8, 0f3db504f3;
    shl.b32 %r15, %r13, 7; add.u32 %r15, %r15, %r9; shl.b32 %r15, %r15, 2;
    mov.u32 %smp, sm_out; add.u32 %smp, %smp, %r15;
    st.shared.f32 [%smp], %f8;
TN:
    add.u32 %r13, %r13, 1;
    bra TL;
ROW_N:
    add.u32 %r9, %r9, 16;
    bra ROW_L;

NORM_PHASE:
    @!%p0 bra DONE;
    bar.sync 0;
    setp.lt.u32 %p4, %r3, 128;
    ld.param.u64 %rd10, [p_norm];
    ld.param.u64 %rd11, [p_z];
    ld.param.f32 %f12, [p_eps];
    @%p4 mul.wide.u32 %rd13, %r3, 4;
    @%p4 add.u64 %rd10, %rd10, %rd13;
    @%p4 ld.global.nc.f32 %f13, [%rd10];

    mov.u32 %r13, 0;
NT:
    setp.ge.u32 %p1, %r13, %r10;
    @%p1 bra DONE;
    @!%p4 bra NW;
    shl.b32 %r14, %r13, 7; add.u32 %r14, %r14, %r3; shl.b32 %r14, %r14, 2;
    mov.u32 %smp, sm_out; add.u32 %smp, %smp, %r14;
    ld.shared.f32 %f0, [%smp];
    mul.f32 %f1, %f0, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra NW;
    shl.b32 %r15, %r5, 2;
    mov.u32 %smp, sm_ss; add.u32 %smp, %smp, %r15;
    st.shared.f32 [%smp], %f1;
NW:
    bar.sync 0;
    @!%p4 bra NN;
    ld.shared.f32 %f3, [sm_ss+0];
    ld.shared.f32 %f4, [sm_ss+4];  add.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [sm_ss+8];  add.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [sm_ss+12]; add.f32 %f3, %f3, %f4;
    mul.f32 %f3, %f3, 0f3c000000;
    add.f32 %f3, %f3, %f12;
    sqrt.rn.f32 %f3, %f3; rcp.rn.f32 %f3, %f3;

    shl.b32 %r15, %r13, 12; shl.b32 %r14, %r1, 7; add.u32 %r15, %r15, %r14; add.u32 %r15, %r15, %r3;
    mul.wide.u32 %rd13, %r15, 4;
    add.u64 %rd9, %rd11, %rd13; ld.global.nc.f32 %f5, [%rd9];
    neg.f32 %f5, %f5; mul.f32 %f5, %f5, 0f3fb8aa3b; ex2.approx.f32 %f5, %f5; add.f32 %f5, %f5, 1.0; rcp.rn.f32 %f5, %f5;

    mul.f32 %f0, %f0, %f3;
    mul.f32 %f0, %f0, %f13;
    mul.f32 %f0, %f0, %f5;
    ld.param.u64 %rd9, [p_out_ds];
    setp.ne.u64 %p5, %rd9, 0;
    @%p5 bra GDN_QST;
    add.u64 %rd9, %rd14, %rd13;
    st.global.f32 [%rd9], %f0;
    bra NN;
GDN_QST:
    abs.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    mov.f32 %f4, 0f42fe0000;
    div.rn.f32 %f6, %f1, %f4;
    setp.gt.f32 %p5, %f1, 0.0;
    mov.f32 %f2, 0.0;
    @%p5 div.rn.f32 %f2, %f4, %f1;
    mul.f32 %f0, %f0, %f2;
    cvt.rni.s32.f32 %s0, %f0;
    max.s32 %s0, %s0, -127;
    min.s32 %s0, %s0, 127;
    cvt.u64.u32 %rd13, %r15; add.u64 %rd13, %rd14, %rd13;
    st.global.s8 [%rd13], %s0;
    mov.s32 %s1, %s0;
    shfl.sync.bfly.b32 %s2, %s1, 16, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    shfl.sync.bfly.b32 %s2, %s1,  8, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    shfl.sync.bfly.b32 %s2, %s1,  4, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    shfl.sync.bfly.b32 %s2, %s1,  2, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    shfl.sync.bfly.b32 %s2, %s1,  1, 31, 0xffffffff; add.s32 %s1, %s1, %s2;
    setp.eq.u32 %p5, %r4, 0;
    @!%p5 bra NN;
    shr.u32 %r14, %r15, 5;
    mul.wide.u32 %rd13, %r14, 4;
    add.u64 %rd9, %rd9, %rd13;
    st.global.f32 [%rd9], %f6;
    ld.param.u64 %rd9, [p_out_dsum];
    setp.ne.u64 %p5, %rd9, 0;
    @!%p5 bra NN;
    cvt.rn.f32.s32 %f1, %s1;
    mul.f32 %f1, %f1, %f6;
    add.u64 %rd9, %rd9, %rd13;
    st.global.f32 [%rd9], %f1;
NN:
    bar.sync 0;
    add.u32 %r13, %r13, 1;
    bra NT;
DONE:
    ret;
}

// 10. q4_f32_add_b(dst, src, n): dst[i] += src[i]
.visible .entry q4_f32_add_b(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .b32 %r<5>;
    .reg .f32 %f<3>;
    .reg .b64 %rd<4>;

    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;
    mul.wide.u32 %rd1, %r2, 4;
    ld.param.u64 %rd2, [p_dst]; add.u64 %rd2, %rd2, %rd1;
    ld.param.u64 %rd3, [p_src]; add.u64 %rd3, %rd3, %rd1;
    ld.global.f32 %f0, [%rd2];
    ld.global.nc.f32 %f1, [%rd3];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd2], %f2;
DONE:
    ret;
}
"""
    + _gen_matmul_q8_b()
    + _gen_matmul_q4_0_b()
    + _gen_matmul_bf16_b()
    + _gen_moe_q4k_kernel(False)
    + _gen_moe_q4k_kernel(True)
    + _gen_moe_q4k_kernel(False, is_q5=True)
    + _gen_moe_q4k_kernel(True, is_q5=True)
    + _gen_moe_q2k_kernel(False)
    + _gen_moe_q2k_kernel(True)
    + _gen_moe_q6k_kernel(False)
    + _gen_moe_q6k_kernel(True)
    + _gen_moe_q8raw_kernel(False)
    + _gen_moe_q8raw_kernel(True)
    + _gen_moe_iq4xs_kernel(False)
    + _gen_moe_iq4xs_kernel(True)
)


def f16_to_f32(u: int) -> float:
    return struct.unpack("<e", struct.pack("<H", u & 0xFFFF))[0]


def f32_to_f16(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def verify_and_bench_cuda(elf: bytes, kernel_names: list[str] | None = None) -> None:
    cu = ctypes.CDLL("/usr/lib/libcuda.so")
    def chk(rc: int, msg: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA error {rc} at {msg}")

    chk(cu.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    chk(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    ctx = ctypes.c_void_p()
    chk(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
    mod = ctypes.c_void_p()
    chk(cu.cuModuleLoadData(ctypes.byref(mod), elf), "cuModuleLoadData")

    def get_fn(name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        chk(cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()), f"get {name}")
        return fn

    # Bare-metal QMD does not allocate per-thread local spill stacks: require 0B local mem!
    for kn in kernel_names or []:
        loc = ctypes.c_int()
        chk(cu.cuFuncGetAttribute(ctypes.byref(loc), 3, get_fn(kn)), f"loc {kn}")
        assert loc.value == 0, f"Kernel {kn} spilled {loc.value}B to local memory!"
    if kernel_names:
        print(f"[OK] zero local register spills across {len(kernel_names)} kernels")

    def alloc(nbytes: int) -> ctypes.c_uint64:
        p = ctypes.c_uint64()
        chk(cu.cuMemAlloc_v2(ctypes.byref(p), max(16, nbytes)), f"alloc {nbytes}")
        return p

    def h2d(dst: ctypes.c_uint64, b: bytes) -> None:
        chk(cu.cuMemcpyHtoD_v2(dst, b, len(b)), "h2d")

    def d2h(src: ctypes.c_uint64, nbytes: int) -> bytes:
        buf = (ctypes.c_ubyte * nbytes)()
        chk(cu.cuMemcpyDtoH_v2(buf, src, nbytes), "d2h")
        return bytes(buf)

    def launch(fn, gx, bx, *args):
        cargs = [a if hasattr(a, "_type_") else ctypes.c_uint64(a) for a in args]
        ptrs = (ctypes.c_void_p * len(cargs))(*(ctypes.addressof(a) for a in cargs))
        chk(cu.cuLaunchKernel(fn, gx, 1, 1, bx, 1, 1, 0, None, ptrs, None), "launch")

    rng = random.Random(42)

    # 1. q4_quant_q8_0_rows + repack_q8_0_to_q4_0 + matmul_q8_0_dp4a_b + matmul_q4_0_dp4a_b
    nrows, ncols, btok = 64, 512, 8
    nblk_row = ncols // 32
    x_f32 = [rng.uniform(-1.5, 1.5) for _ in range(btok * ncols)]
    dx = alloc(len(x_f32) * 4); h2d(dx, struct.pack(f"<{len(x_f32)}f", *x_f32))
    dxq = alloc(btok * ncols); dxd = alloc(btok * nblk_row * 4); dxds = alloc(btok * nblk_row * 4)
    launch(get_fn("q4_quant_q8_0_rows"), (btok * nblk_row + 3) // 4, 128,
           dx, dxq, dxd, dxds, ctypes.c_uint32(btok * nblk_row))
    chk(cu.cuCtxSynchronize(), "quant")
    xq_got = struct.unpack(f"<{btok*ncols}b", d2h(dxq, btok * ncols))
    xd_got = struct.unpack(f"<{btok*nblk_row}f", d2h(dxd, btok * nblk_row * 4))
    xds_got = struct.unpack(f"<{btok*nblk_row}f", d2h(dxds, btok * nblk_row * 4))
    for b in range(btok * nblk_row):
        exp_ds = xd_got[b] * sum(xq_got[b*32:(b+1)*32])
        assert abs(xds_got[b] - exp_ds) < 1e-4, (b, xds_got[b], exp_ds)
    print("[OK] q4_quant_q8_0_rows")

    wqs_b = bytearray(); wds_b = bytearray()
    w_deq = []
    for r in range(nrows):
        for b in range(nblk_row):
            d = f16_to_f32(f32_to_f16(rng.uniform(0.002, 0.02)))
            wds_b += struct.pack("<H", f32_to_f16(d))
            for _ in range(32):
                q = rng.randint(-120, 120)
                wqs_b += struct.pack("<b", q)
                w_deq.append(q * d)
    dwqs = alloc(len(wqs_b)); h2d(dwqs, bytes(wqs_b))
    dwds = alloc(len(wds_b)); h2d(dwds, bytes(wds_b))
    dout = alloc(btok * nrows * 4)
    launch(get_fn("matmul_q8_0_dp4a_b"), (nrows + 15) // 16, 128,
           dwqs, dwds, dxq, dxd, dout, ctypes.c_uint32(nrows), ctypes.c_uint32(ncols), ctypes.c_uint32(btok))
    chk(cu.cuCtxSynchronize(), "mm_q8")
    got = struct.unpack(f"<{btok*nrows}f", d2h(dout, btok * nrows * 4))
    max_e = 0.0
    for t in range(btok):
        for r in range(nrows):
            ref = 0.0
            for b in range(nblk_row):
                wd = f16_to_f32(struct.unpack_from("<H", wds_b, (r*nblk_row+b)*2)[0])
                xd = xd_got[t*nblk_row+b]
                s = sum(struct.unpack_from("<b", wqs_b, (r*ncols+b*32+i))[0] * xq_got[t*ncols+b*32+i] for i in range(32))
                ref += wd * xd * s
            max_e = max(max_e, abs(got[t*nrows+r] - ref))
    assert max_e < 1e-4, f"mm_q8 err={max_e}"
    print(f"[OK] matmul_q8_0_dp4a_b (2row, B=8): err={max_e:.2e}")

    dw4q = alloc(nrows * ncols // 2); dw4d = alloc(nrows * nblk_row * 2)
    launch(get_fn("repack_q8_0_to_q4_0"), (nrows * nblk_row + 3) // 4, 128,
           dwqs, dwds, dw4q, dw4d, ctypes.c_uint32(nrows * nblk_row))
    chk(cu.cuCtxSynchronize(), "repack_q4")
    w4q_raw = d2h(dw4q, nrows * ncols // 2)
    w4d_raw = d2h(dw4d, nrows * nblk_row * 2)
    def _q4_ref(nr_, nc_, bt_):
        nb_ = nc_ // 32
        out_r = [0.0] * (bt_ * nr_)
        for t_ in range(bt_):
            for r_ in range(nr_):
                acc = 0.0
                for b_ in range(nb_):
                    wd = f16_to_f32(struct.unpack_from("<H", w4d_raw, (r_*nb_+b_)*2)[0])
                    xd = xd_got[t_*nb_+b_]
                    gb = r_ * nb_ + b_
                    q_off = (gb >> 2) * 64 + (gb & 3) * 4
                    s = 0
                    for g_ in range(4):
                        for j in range(4):
                            pb = w4q_raw[q_off + g_ * 16 + j]
                            s += ((pb & 15) - 8) * xq_got[t_*nc_+b_*32+g_*8+j]
                            s += ((pb >> 4) - 8) * xq_got[t_*nc_+b_*32+g_*8+4+j]
                    acc += wd * xd * s
                out_r[t_*nr_+r_] = acc
        return out_r
    ref_b8 = _q4_ref(nrows, ncols, btok)
    for kname, rpcta, bx in [
        ("matmul_q4_0_dp4a_b", 32, 128),
        ("matmul_q4_0_dp4a_b_16r", 16, 128),
        ("matmul_q4_0_dp4a_b_8r", 8, 256),
    ]:
        launch(get_fn(kname), (nrows + rpcta - 1) // rpcta, bx,
               dw4q, dw4d, dxq, dxd, dxds, dout, ctypes.c_uint32(nrows), ctypes.c_uint32(ncols), ctypes.c_uint32(btok))
        chk(cu.cuCtxSynchronize(), kname)
        got4 = struct.unpack(f"<{btok*nrows}f", d2h(dout, btok * nrows * 4))
        max_e4 = max(abs(a - b) for a, b in zip(got4, ref_b8))
        assert max_e4 < 1e-4, f"{kname} err={max_e4}"
    print(f"[OK] repack_q8_0_to_q4_0 (quad v4.u32) + matmul_q4_0 (32r/16r/8r IMMA, B=8): err={max_e4:.2e}")
    # Also verify odd nrows=63 + ncols=256 (hc.up) & ncols=128
    launch(get_fn("matmul_q4_0_dp4a_b"), (63 + 7) // 8, 128,
           dw4q, dw4d, dxq, dxd, dxds, dout, ctypes.c_uint32(63), ctypes.c_uint32(256), ctypes.c_uint32(1))
    chk(cu.cuCtxSynchronize(), "mm_q4_0_256")
    got256 = struct.unpack("<63f", d2h(dout, 63 * 4))
    e256 = max(abs(a - b) for a, b in zip(got256, _q4_ref(63, 256, 1)))
    assert e256 < 1e-4, f"mm_q4_0_256 err={e256}"
    ref_63_5 = _q4_ref(63, 256, 5)
    for kname, rpcta, bx in [
        ("matmul_q4_0_dp4a_b", 32, 128),
        ("matmul_q4_0_dp4a_b_16r", 16, 128),
        ("matmul_q4_0_dp4a_b_8r", 8, 256),
    ]:
        launch(get_fn(kname), (63 + rpcta - 1) // rpcta, bx,
               dw4q, dw4d, dxq, dxd, dxds, dout, ctypes.c_uint32(63), ctypes.c_uint32(256), ctypes.c_uint32(5))
        chk(cu.cuCtxSynchronize(), f"{kname}_256_b5")
        g5 = struct.unpack(f"<{5*63}f", d2h(dout, 5 * 63 * 4))
        e5 = max(abs(a - b) for a, b in zip(g5, ref_63_5))
        assert e5 < 1e-4, f"{kname}_256_b5 err={e5}"
    print(f"[OK] q4_f32_zero + matmul_q4_0 (32r/16r/8r, nrows=63, ncols=256, B=1/5): err={e256:.2e}/{e5:.2e}")

    # 2. matmul_bf16_b (r2w4s1) & matmul_bf16_b_sk4 (r2w4s4 + optional extra row) across B=1,3,5,8 and odd nrows
    max_eb = 0.0
    max_ex = 0.0
    for nr_t, nc_t in [(32, 256), (33, 1024), (64, 512)]:
        wf = [rng.uniform(-1, 1) for _ in range((nr_t + 1) * nc_t)]
        wbf = [struct.unpack("<I", struct.pack("<f", v))[0] >> 16 for v in wf]
        wbf_f = [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in wbf]
        dwbf = alloc(nr_t * nc_t * 2); h2d(dwbf, struct.pack(f"<{nr_t*nc_t}H", *wbf[:nr_t*nc_t]))
        dwex = alloc(nc_t * 2); h2d(dwex, struct.pack(f"<{nc_t}H", *wbf[nr_t*nc_t:]))
        xf = [rng.uniform(-1, 1) for _ in range(8 * nc_t)]
        dxf = alloc(len(xf) * 4); h2d(dxf, struct.pack(f"<{len(xf)}f", *xf))
        do_t = alloc(8 * nr_t * 4); do_ex = alloc(8 * 4)
        for bt_t in (1, 3, 5, 8):
            ref = [sum(wbf_f[r*nc_t+k]*xf[t*nc_t+k] for k in range(nc_t)) for t in range(bt_t) for r in range(nr_t)]
            ref_ex = [sum(wbf_f[nr_t*nc_t+k]*xf[t*nc_t+k] for k in range(nc_t)) for t in range(bt_t)]
            launch(get_fn("matmul_bf16_b"), (nr_t + 7) // 8, 128,
                   dwbf, dxf, do_t, ctypes.c_uint32(nr_t), ctypes.c_uint32(nc_t), ctypes.c_uint32(bt_t))
            chk(cu.cuCtxSynchronize(), "mm_bf16")
            g = struct.unpack(f"<{bt_t*nr_t}f", d2h(do_t, bt_t * nr_t * 4))
            max_eb = max(max_eb, max(abs(a - b) for a, b in zip(g, ref)))
            # sk4 without extra row
            launch(get_fn("matmul_bf16_b_sk4"), (nr_t + 1) // 2, 128,
                   dwbf, dxf, do_t, ctypes.c_uint64(0), ctypes.c_uint64(0),
                   ctypes.c_uint32(nr_t), ctypes.c_uint32(nc_t), ctypes.c_uint32(bt_t))
            chk(cu.cuCtxSynchronize(), "mm_bf16_sk4")
            g2 = struct.unpack(f"<{bt_t*nr_t}f", d2h(do_t, bt_t * nr_t * 4))
            max_eb = max(max_eb, max(abs(a - b) for a, b in zip(g2, ref)))
            # sk4 with fused extra row (shexp_inp)
            launch(get_fn("matmul_bf16_b_sk4"), (nr_t + 1) // 2 + 1, 128,
                   dwbf, dxf, do_t, dwex, do_ex,
                   ctypes.c_uint32(nr_t), ctypes.c_uint32(nc_t), ctypes.c_uint32(bt_t))
            chk(cu.cuCtxSynchronize(), "mm_bf16_sk4_ex")
            g3 = struct.unpack(f"<{bt_t*nr_t}f", d2h(do_t, bt_t * nr_t * 4))
            gex = struct.unpack(f"<{bt_t}f", d2h(do_ex, bt_t * 4))
            max_eb = max(max_eb, max(abs(a - b) for a, b in zip(g3, ref)))
            max_ex = max(max_ex, max(abs(a - b) for a, b in zip(gex, ref_ex)))
    assert max_eb < 2e-4 and max_ex < 2e-4, (max_eb, max_ex)
    print(f"[OK] matmul_bf16_b + matmul_bf16_b_sk4 (B=1,3,5,8, odd nrows, fused extra): err={max_eb:.2e}/{max_ex:.2e}")

    # 3. Verify indirect MoE slot kernels: Q4_K, Q2_K (8 rows/CTA IMMA), Q6_K, raw Q8_0 (4 rows/CTA)
    def test_moe(label, sb_bytes, gu_name, dn_name, deq_fn, n_sb_arg_mul=1, rpc=4, nr=16, bt=8):
        n_exp, nsb = 3, 2
        nc = nsb * 256
        nb32 = nc // 32
        x = [rng.uniform(-1, 1) for _ in range(bt * nc)]
        dx_ = alloc(len(x) * 4); h2d(dx_, struct.pack(f"<{len(x)}f", *x))
        dxq_ = alloc(bt * nc); dxd_ = alloc(bt * nb32 * 4)
        launch(get_fn("q4_quant_q8_0_rows"), (bt * nb32 + 3) // 4, 128,
               dx_, dxq_, dxd_, ctypes.c_uint64(0), ctypes.c_uint32(bt * nb32))
        chk(cu.cuCtxSynchronize(), f"q {label}")
        xq_ = struct.unpack(f"<{bt*nc}b", d2h(dxq_, bt * nc))
        xd_ = struct.unpack(f"<{bt*nb32}f", d2h(dxd_, bt * nb32 * 4))
        x_hat = [xq_[i] * xd_[i // 32] for i in range(bt * nc)]

        masks = [m & ((1 << bt) - 1) for m in (0b10100101, 0b01011001, 0b11110000)]
        tok_w = [[rng.uniform(0.05, 0.3) for _ in range(8)] for _ in range(n_exp)]
        exp_vas = []; exp_mats = []
        for e in range(n_exp):
            raw = bytearray()
            mat = []
            for r in range(nr):
                row_f = []
                for _ in range(nsb * n_sb_arg_mul):
                    blk, vals = deq_fn(rng)
                    raw += blk
                    row_f.extend(vals)
                mat.append(row_f)
            dp = alloc(len(raw)); h2d(dp, bytes(raw))
            exp_vas.append(dp.value); exp_mats.append(mat)
        dvas = alloc(n_exp * 8); h2d(dvas, struct.pack(f"<{n_exp}Q", *exp_vas))
        dmsk = alloc(n_exp * 4); h2d(dmsk, struct.pack(f"<{n_exp}I", *masks))
        dtw = alloc(n_exp * 8 * 4); h2d(dtw, struct.pack(f"<{n_exp*8}f", *[w for row in tok_w for w in row]))
        dgo = alloc(n_exp * bt * nr * 4)
        launch(get_fn(gu_name), ((nr + rpc - 1) // rpc) * n_exp, 128,
               dvas, dmsk, dxq_, dxd_, dgo, ctypes.c_uint32(nr), ctypes.c_uint32(nsb * n_sb_arg_mul), ctypes.c_uint32(bt))
        chk(cu.cuCtxSynchronize(), gu_name)
        gg = struct.unpack(f"<{n_exp*bt*nr}f", d2h(dgo, n_exp * bt * nr * 4))
        egu = 0.0
        for e in range(n_exp):
            for t in range(bt):
                if (masks[e] >> t) & 1:
                    for r in range(nr):
                        ref = sum(exp_mats[e][r][k] * x_hat[t*nc+k] for k in range(nc))
                        egu = max(egu, abs(gg[(e*bt+t)*nr+r] - ref))
        assert egu < 5e-4, f"{gu_name} err={egu}"

        # Test down_slot with per-(e,t) input buffer
        xdn_q = bytearray(); xdn_d = bytearray(); xdn_hat = []
        for e in range(n_exp):
            for t in range(bt):
                xdn_q += struct.pack(f"<{nc}b", *xq_[t*nc:(t+1)*nc])
                xdn_d += struct.pack(f"<{nb32}f", *xd_[t*nb32:(t+1)*nb32])
                xdn_hat.append(x_hat[t*nc:(t+1)*nc])
        ddq = alloc(len(xdn_q)); h2d(ddq, bytes(xdn_q))
        ddd = alloc(len(xdn_d)); h2d(ddd, bytes(xdn_d))
        ddo = alloc(bt * nr * 4); h2d(ddo, b"\x00" * (bt * nr * 4))
        launch(get_fn(dn_name), ((nr + rpc - 1) // rpc) * n_exp, 128,
               dvas, dmsk, dtw, ddq, ddd, ddo, ctypes.c_uint32(nr), ctypes.c_uint32(nsb * n_sb_arg_mul), ctypes.c_uint32(bt))
        chk(cu.cuCtxSynchronize(), dn_name)
        gd = struct.unpack(f"<{bt*nr}f", d2h(ddo, bt * nr * 4))
        edn = 0.0
        for t in range(bt):
            for r in range(nr):
                ref = 0.0
                for e in range(n_exp):
                    if (masks[e] >> t) & 1:
                        ref += tok_w[e][t] * sum(exp_mats[e][r][k] * xdn_hat[e*bt+t][k] for k in range(nc))
                edn = max(edn, abs(gd[t*nr+r] - ref))
        assert edn < 5e-4, f"{dn_name} err={edn}"
        print(f"[OK] {label:8s} slot gu={egu:.2e} dn={edn:.2e}")

    def mk_q4k(r):
        d = f16_to_f32(f32_to_f16(r.uniform(0.005, 0.03)))
        dm = f16_to_f32(f32_to_f16(r.uniform(0.002, 0.02)))
        sc = bytes(r.randint(0, 255) for _ in range(12))
        qs = bytes(r.randint(0, 255) for _ in range(128))
        blk = struct.pack("<HH", f32_to_f16(d), f32_to_f16(dm)) + sc + qs
        def get_sm(j):
            if j < 4: return sc[j] & 63, sc[j+4] & 63
            return (sc[j+4] & 15) | ((sc[j-4] >> 6) << 4), (sc[j+4] >> 4) | ((sc[j] >> 6) << 4)
        vals = []
        for j in range(4):
            s1, m1 = get_sm(2*j); s2, m2 = get_sm(2*j+1)
            for l in range(32): vals.append(d * s1 * (qs[j*32+l] & 15) - dm * m1)
            for l in range(32): vals.append(d * s2 * (qs[j*32+l] >> 4) - dm * m2)
        return blk, vals

    def mk_q2k(r):
        sc = bytes(r.randint(0, 255) for _ in range(16))
        qs = bytes(r.randint(0, 255) for _ in range(64))
        d = f16_to_f32(f32_to_f16(r.uniform(0.01, 0.05)))
        dm = f16_to_f32(f32_to_f16(r.uniform(0.005, 0.03)))
        blk = sc + qs + struct.pack("<HH", f32_to_f16(d), f32_to_f16(dm))
        vals = []
        is_ = 0
        for h in range(2):
            qh = qs[h*32:(h+1)*32]
            for sh in (0, 2, 4, 6):
                dl = d * (sc[is_] & 15); ml = dm * (sc[is_] >> 4); is_ += 1
                for l in range(16): vals.append(dl * ((qh[l] >> sh) & 3) - ml)
                dl = d * (sc[is_] & 15); ml = dm * (sc[is_] >> 4); is_ += 1
                for l in range(16): vals.append(dl * ((qh[l+16] >> sh) & 3) - ml)
        return blk, vals

    def mk_q6k(r):
        ql = bytes(r.randint(0, 255) for _ in range(128))
        qh = bytes(r.randint(0, 255) for _ in range(64))
        sc = [r.randint(-60, 60) for _ in range(16)]
        d = f16_to_f32(f32_to_f16(r.uniform(0.002, 0.02)))
        blk = ql + qh + struct.pack("<16b", *sc) + struct.pack("<H", f32_to_f16(d))
        vals = [0.0] * 256
        for h in range(2):
            for l in range(32):
                is_ = l // 16
                q1 = ((ql[h*64+l] & 15) | ((qh[h*32+l] & 3) << 4)) - 32
                q2 = ((ql[h*64+l+32] & 15) | (((qh[h*32+l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[h*64+l] >> 4) | (((qh[h*32+l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[h*64+l+32] >> 4) | (((qh[h*32+l] >> 6) & 3) << 4)) - 32
                vals[h*128+l]    = d * sc[h*8+is_] * q1
                vals[h*128+l+32] = d * sc[h*8+is_+2] * q2
                vals[h*128+l+64] = d * sc[h*8+is_+4] * q3
                vals[h*128+l+96] = d * sc[h*8+is_+6] * q4
        return blk, vals

    def mk_q8raw(r):
        d = f16_to_f32(f32_to_f16(r.uniform(0.002, 0.02)))
        qs = [r.randint(-120, 120) for _ in range(32)]
        return struct.pack("<H32b", f32_to_f16(d), *qs), [d * q for q in qs]

    def mk_q5k(r):
        d = f16_to_f32(f32_to_f16(r.uniform(0.005, 0.03)))
        dm = f16_to_f32(f32_to_f16(r.uniform(0.002, 0.02)))
        sc = bytes(r.randint(0, 255) for _ in range(12))
        qh = bytes(r.randint(0, 255) for _ in range(32))
        qs = bytes(r.randint(0, 255) for _ in range(128))
        blk = struct.pack("<HH", f32_to_f16(d), f32_to_f16(dm)) + sc + qh + qs
        def get_sm(j):
            if j < 4: return sc[j] & 63, sc[j+4] & 63
            return (sc[j+4] & 15) | ((sc[j-4] >> 6) << 4), (sc[j+4] >> 4) | ((sc[j] >> 6) << 4)
        vals = []
        for j in range(4):
            s1, m1 = get_sm(2*j); s2, m2 = get_sm(2*j+1)
            u1, u2 = 1 << (2*j), 1 << (2*j + 1)
            for l in range(32):
                vals.append(d * s1 * ((qs[j*32+l] & 15) + (16 if (qh[l] & u1) else 0)) - dm * m1)
            for l in range(32):
                vals.append(d * s2 * ((qs[j*32+l] >> 4) + (16 if (qh[l] & u2) else 0)) - dm * m2)
        return blk, vals

    test_moe("Q4_K", 144, "moe_q4_k_gu_slot", "moe_q4_k_dn_slot", mk_q4k, rpc=16)
    test_moe("Q4_K_odd", 144, "moe_q4_k_gu_slot", "moe_q4_k_dn_slot", mk_q4k, rpc=16, nr=21, bt=5)
    test_moe("Q5_K", 176, "moe_q5_k_gu_slot", "moe_q5_k_dn_slot", mk_q5k, rpc=16)
    test_moe("Q5_K_odd", 176, "moe_q5_k_gu_slot", "moe_q5_k_dn_slot", mk_q5k, rpc=16, nr=21, bt=5)
    test_moe("Q2_K", 84, "moe_q2_k_gu_slot", "moe_q2_k_dn_slot", mk_q2k, rpc=16)
    test_moe("Q2_K_odd", 84, "moe_q2_k_gu_slot", "moe_q2_k_dn_slot", mk_q2k, rpc=16, nr=21, bt=5)
    test_moe("Q6_K", 210, "moe_q6_k_gu_slot", "moe_q6_k_dn_slot", mk_q6k, rpc=4)
    def mk_iq4xs(r):
        kvals = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
        d = f16_to_f32(f32_to_f16(r.uniform(0.002, 0.01)))
        sh = r.randint(0, 65535)
        sl = bytes(r.randint(0, 255) for _ in range(4))
        qs = bytes(r.randint(0, 255) for _ in range(128))
        blk = struct.pack("<HH", f32_to_f16(d), sh) + sl + qs
        vals = [0.0] * 256
        for ib in range(8):
            ls = ((sl[ib // 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * (ls - 32)
            for j in range(16):
                b = qs[ib * 16 + j]
                vals[ib * 32 + j] = dl * kvals[b & 15]
                vals[ib * 32 + j + 16] = dl * kvals[b >> 4]
        return blk, vals

    test_moe("Q8_0_raw", 34, "moe_q8_0_raw_gu_slot", "moe_q8_0_raw_dn_slot", mk_q8raw, n_sb_arg_mul=8, rpc=4)
    test_moe("IQ4_XS", 136, "moe_iq4_xs_gu_slot", "moe_iq4_xs_dn_slot", mk_iq4xs, rpc=16)
    test_moe("IQ4_XS_odd", 136, "moe_iq4_xs_gu_slot", "moe_iq4_xs_dn_slot", mk_iq4xs, rpc=16, nr=21, bt=5)

    # 4. q4_swiglu_interleaved_quant (fused [gate; up] token-interleaved output, with & without dsum)
    ff_s, bt_s = 512, 5
    nb_s = bt_s * (ff_s // 32)
    gu_f = [rng.uniform(-2.0, 2.0) for _ in range(bt_s * 2 * ff_s)]
    dgu = alloc(len(gu_f) * 4); h2d(dgu, struct.pack(f"<{len(gu_f)}f", *gu_f))
    dsq = alloc(bt_s * ff_s); dsd = alloc(nb_s * 4); dsds = alloc(nb_s * 4)
    dz = alloc(bt_s * 2048 * 4); h2d(dz, b"\x7f" * (bt_s * 2048 * 4))
    launch(get_fn("q4_swiglu_interleaved_quant"), (nb_s + 3) // 4, 128,
           dgu, dsq, dsd, dsds, dz, ctypes.c_uint32((bt_s * 2048) // 4),
           ctypes.c_uint32(ff_s), ctypes.c_uint32(bt_s))
    chk(cu.cuCtxSynchronize(), "swiglu_ilv")
    assert all(v == 0 for v in d2h(dz, bt_s * 2048 * 4)), "swiglu fused zero failed"
    sq_g = struct.unpack(f"<{bt_s*ff_s}b", d2h(dsq, bt_s * ff_s))
    sd_g = struct.unpack(f"<{nb_s}f", d2h(dsd, nb_s * 4))
    sds_g = struct.unpack(f"<{nb_s}f", d2h(dsds, nb_s * 4))
    max_es = 0.0
    for t_ in range(bt_s):
        for bi in range(ff_s // 32):
            gb = t_ * (ff_s // 32) + bi
            vals = []
            for j in range(32):
                gv = gu_f[t_ * 2 * ff_s + bi * 32 + j]
                uv = gu_f[t_ * 2 * ff_s + ff_s + bi * 32 + j]
                vals.append((gv / (1.0 + math.exp(-gv))) * uv)
            amax = max(abs(v) for v in vals)
            d_ref = amax / 127.0
            max_es = max(max_es, abs(sd_g[gb] - d_ref))
            inv = (127.0 / amax) if amax > 0 else 0.0
            for j in range(32):
                deq_g = sq_g[gb * 32 + j] * sd_g[gb]
                deq_r = max(-127, min(127, round(vals[j] * inv))) * d_ref
                max_es = max(max_es, abs(deq_g - deq_r))
            exp_ds = sd_g[gb] * sum(sq_g[gb * 32:(gb + 1) * 32])
            assert abs(sds_g[gb] - exp_ds) < 1e-4, (gb, sds_g[gb], exp_ds)
    assert max_es < 1e-3, f"swiglu_ilv err={max_es}"
    launch(get_fn("q4_swiglu_interleaved_quant"), (nb_s + 3) // 4, 128,
           dgu, dsq, dsd, ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint32(0),
           ctypes.c_uint32(ff_s), ctypes.c_uint32(bt_s))
    chk(cu.cuCtxSynchronize(), "swiglu_ilv_nodsum")
    print(f"[OK] q4_swiglu_interleaved_quant (ff={ff_s}, B={bt_s}, dsum+null+fused_zero): err={max_es:.2e}")

    # 5. q4_dflash2_conv (plain side 0, fused Q8_0 quant side 0, fused residual-add side 1)
    dim, bs = 256, 8
    ng = dim // 16
    hid = [rng.uniform(-1, 1) for _ in range(bs * dim)]
    res0 = [rng.uniform(-1, 1) for _ in range(bs * dim)]
    dyn = [rng.uniform(-0.5, 0.5) for _ in range(bs * 2 * 2 * ng)]
    base = [rng.uniform(-0.5, 0.5) for _ in range(2 * 2 * dim)]
    dh = alloc(len(hid)*4); h2d(dh, struct.pack(f"<{len(hid)}f", *hid))
    dd = alloc(len(dyn)*4); h2d(dd, struct.pack(f"<{len(dyn)}f", *dyn))
    db = alloc(len(base)*4); h2d(db, struct.pack(f"<{len(base)}f", *base))
    do = alloc(len(hid)*4); do_qs = alloc(len(hid)); do_ds = alloc((len(hid)//32)*4)
    def _conv_ref(side_):
        out_ = [0.0] * (bs * dim)
        for t in range(bs):
            for c in range(dim):
                g = c // 16
                w0 = base[(side_*2+0)*dim+c] + dyn[((t*2+side_)*2+0)*ng+g]
                w1 = base[(side_*2+1)*dim+c] + dyn[((t*2+side_)*2+1)*ng+g]
                out_[t*dim+c] = w0 * hid[t*dim+c] + (w1 * hid[(t-1)*dim+c] if t > 0 else 0.0)
        return out_
    ref0 = _conv_ref(0)
    launch(get_fn("q4_dflash2_conv"), (dim * bs + 127) // 128, 128,
           dh, dd, db, do, ctypes.c_uint64(0), ctypes.c_uint32(dim), ctypes.c_uint32(bs), ctypes.c_uint32(0))
    chk(cu.cuCtxSynchronize(), "df2_conv0")
    ec = max(abs(a - b) for a, b in zip(struct.unpack(f"<{bs*dim}f", d2h(do, bs*dim*4)), ref0))
    assert ec < 1e-5, ec
    launch(get_fn("q4_dflash2_conv"), (dim * bs + 127) // 128, 128,
           dh, dd, db, do_qs, do_ds, ctypes.c_uint32(dim), ctypes.c_uint32(bs), ctypes.c_uint32(0))
    chk(cu.cuCtxSynchronize(), "df2_conv0_q")
    c_qs = struct.unpack(f"<{bs*dim}b", d2h(do_qs, bs*dim))
    c_ds = struct.unpack(f"<{bs*(dim//32)}f", d2h(do_ds, (bs*dim//32)*4))
    for blk_i in range(bs * dim // 32):
        sl = ref0[blk_i*32:(blk_i+1)*32]
        d_ref = max(abs(v) for v in sl) / 127.0
        assert abs(c_ds[blk_i] - d_ref) < 1e-5
        for j in range(32):
            assert abs(c_qs[blk_i*32+j] * c_ds[blk_i] - sl[j]) <= d_ref * 0.55 + 2e-5
    h2d(do, struct.pack(f"<{len(res0)}f", *res0))
    launch(get_fn("q4_dflash2_conv"), (dim * bs + 127) // 128, 128,
           dh, dd, db, do, ctypes.c_uint64(0), ctypes.c_uint32(dim), ctypes.c_uint32(bs), ctypes.c_uint32(1))
    chk(cu.cuCtxSynchronize(), "df2_conv1_add")
    ref1 = [a + b for a, b in zip(res0, _conv_ref(1))]
    ec1 = max(abs(a - b) for a, b in zip(struct.unpack(f"<{bs*dim}f", d2h(do, bs*dim*4)), ref1))
    assert ec1 < 1e-5, ec1
    print(f"[OK] q4_dflash2_conv (side0 plain+Q8_0 quant, side1 residual add): err={max(ec, ec1):.2e}")

    # 6. q4_dflash2_attn_f16 (fused [k(256); v(256); q(2048)] stride 2560, ring wrap + causal=1)
    wcap, wstart, wlen, bt = 32, 24, 20, 8
    scale = 1.0 / math.sqrt(128.0)
    q = [rng.uniform(-0.5, 0.5) for _ in range(bt * 16 * 128)]
    kc_f = [f16_to_f32(f32_to_f16(rng.uniform(-0.5, 0.5))) for _ in range(wcap * 2 * 128)]
    vc_f = [f16_to_f32(f32_to_f16(rng.uniform(-0.5, 0.5))) for _ in range(wcap * 2 * 128)]
    kcur = [rng.uniform(-0.5, 0.5) for _ in range(bt * 2 * 128)]
    vcur = [rng.uniform(-0.5, 0.5) for _ in range(bt * 2 * 128)]
    qkv_packed = [v for t in range(bt) for v in (kcur[t*256:(t+1)*256] + vcur[t*256:(t+1)*256] + q[t*2048:(t+1)*2048])]
    dqkv = alloc(len(qkv_packed)*4); h2d(dqkv, struct.pack(f"<{len(qkv_packed)}f", *qkv_packed))
    dkc = alloc(len(kc_f)*2); h2d(dkc, struct.pack(f"<{len(kc_f)}H", *[f32_to_f16(x) for x in kc_f]))
    dvc = alloc(len(vc_f)*2); h2d(dvc, struct.pack(f"<{len(vc_f)}H", *[f32_to_f16(x) for x in vc_f]))
    dao = alloc(len(q)*4)
    dao_qs = alloc(len(q)); dao_ds = alloc((len(q)//32)*4)
    launch(get_fn("q4_dflash2_attn_f16"), bt * 16, 256,
           ctypes.c_uint64(dqkv.value + 512*4), dkc, dvc, dqkv, ctypes.c_uint64(dqkv.value + 256*4), dao,
           ctypes.c_uint64(0),
           ctypes.c_uint32(wstart), ctypes.c_uint32(wlen), ctypes.c_uint32(wcap),
           ctypes.c_uint32(bt), ctypes.c_uint32(1), ctypes.c_float(scale))
    launch(get_fn("q4_dflash2_attn_f16"), bt * 16, 256,
           ctypes.c_uint64(dqkv.value + 512*4), dkc, dvc, dqkv, ctypes.c_uint64(dqkv.value + 256*4), dao_qs,
           dao_ds,
           ctypes.c_uint32(wstart), ctypes.c_uint32(wlen), ctypes.c_uint32(wcap),
           ctypes.c_uint32(bt), ctypes.c_uint32(1), ctypes.c_float(scale))
    chk(cu.cuCtxSynchronize(), "df2_attn")
    ga = struct.unpack(f"<{len(q)}f", d2h(dao, len(q) * 4))
    ref_qs, ref_ds = alloc(len(q)), alloc((len(q)//32)*4)
    launch(get_fn("q4_quant_q8_0_rows"), (len(q)//32 + 3)//4, 128,
           dao, ref_qs, ref_ds, ctypes.c_uint64(0), ctypes.c_uint32(len(q)//32))
    chk(cu.cuCtxSynchronize(), "df2_attn_qref")
    assert d2h(dao_qs, len(q)) == d2h(ref_qs, len(q)), "df2_attn fused Q8_0 qs mismatch"
    assert d2h(dao_ds, (len(q)//32)*4) == d2h(ref_ds, (len(q)//32)*4), "df2_attn fused Q8_0 ds mismatch"
    ea = 0.0
    for t in range(bt):
        for hq in (0, 7, 8, 15):
            hk = hq // 8
            qv = q[(t*16+hq)*128:(t*16+hq+1)*128]
            ks = [kc_f[(((wstart+i)%wcap)*2+hk)*128:(((wstart+i)%wcap)*2+hk+1)*128] for i in range(wlen)]
            vs = [vc_f[(((wstart+i)%wcap)*2+hk)*128:(((wstart+i)%wcap)*2+hk+1)*128] for i in range(wlen)]
            for j in range(t + 1):
                ks.append(kcur[(j*2+hk)*128:(j*2+hk+1)*128])
                vs.append(vcur[(j*2+hk)*128:(j*2+hk+1)*128])
            sc_l = [sum(a*b for a, b in zip(qv, kv)) * scale for kv in ks]
            mx = max(sc_l); ex = [math.exp(s - mx) for s in sc_l]; sm = sum(ex)
            for d in range(128):
                ref = sum(ex[i] * vs[i][d] for i in range(len(vs))) / sm
                ea = max(ea, abs(ga[(t*16+hq)*128+d] - ref))
    assert ea < 1e-4, ea
    print(f"[OK] q4_dflash2_attn_f16 (ring+causal+bit-exact Q8_0 quant): err={ea:.2e}")

    # 7. q4_topk16_stage1 + stage2 (248,320 vocab x 7 rows!)
    vocab, nr_t, nchk = 248320, 7, 64
    lg = [rng.uniform(-10.0, 10.0) for _ in range(nr_t * vocab)]
    for r in range(nr_t):
        for k in range(20):
            lg[r*vocab + k * 7919 + r * 31] = 15.0 + k * 0.25
    dlg = alloc(len(lg)*4); h2d(dlg, struct.pack(f"<{len(lg)}f", *lg))
    dpi = alloc(nr_t*nchk*16*4); dpv = alloc(nr_t*nchk*16*4)
    doi = alloc(nr_t*16*4); dov = alloc(nr_t*16*4)
    launch(get_fn("q4_topk16_stage1"), nr_t * nchk, 256,
           dlg, dpi, dpv, ctypes.c_uint32(vocab), ctypes.c_uint32(nchk))
    launch(get_fn("q4_topk16_stage2"), nr_t, 32,
           dpi, dpv, doi, dov, ctypes.c_uint32(nchk * 16))
    chk(cu.cuCtxSynchronize(), "topk16")
    gi = struct.unpack(f"<{nr_t*16}I", d2h(doi, nr_t*16*4))
    for r in range(nr_t):
        row = lg[r*vocab:(r+1)*vocab]
        ref_top = sorted(range(vocab), key=lambda i: (-row[i], i))[:16]
        assert list(gi[r*16:(r+1)*16]) == ref_top, (r, list(gi[r*16:(r+1)*16])[:5], ref_top[:5])
    print("[OK] q4_topk16_stage1+2 (7 x 248,320 exact)")

    # 8. q4_gdn_step_b (verify read-only commit=0 AND selective commit=3 vs CPU!)
    bt = 4
    conv = [rng.uniform(-0.3, 0.3) for _ in range(bt * 8192)]
    zv = [rng.uniform(-1, 1) for _ in range(bt * 4096)]
    ba = [rng.uniform(-1, 1) for _ in range(bt * 64)]
    dt_b = [rng.uniform(-0.5, 0.5) for _ in range(32)]
    sa = [rng.uniform(-1.0, -0.05) for _ in range(32)]
    sn = [rng.uniform(0.5, 1.5) for _ in range(128)]
    st0 = [rng.uniform(-0.1, 0.1) for _ in range(32 * 128 * 128)]
    dcv = alloc(len(conv)*4); h2d(dcv, struct.pack(f"<{len(conv)}f", *conv))
    dz = alloc(len(zv)*4); h2d(dz, struct.pack(f"<{len(zv)}f", *zv))
    dba = alloc(len(ba)*4); h2d(dba, struct.pack(f"<{len(ba)}f", *ba))
    ddt = alloc(32*4); h2d(ddt, struct.pack("<32f", *dt_b))
    dsa = alloc(32*4); h2d(dsa, struct.pack("<32f", *sa))
    dsn = alloc(128*4); h2d(dsn, struct.pack("<128f", *sn))
    dst = alloc(len(st0)*4); h2d(dst, struct.pack(f"<{len(st0)}f", *st0))
    dgo = alloc(bt * 4096 * 4)
    dgo_qs = alloc(bt * 4096); dgo_ds = alloc(bt * 128 * 4); dgo_dsum = alloc(bt * 128 * 4)
    eps = 1e-6
    launch(get_fn("q4_gdn_step_b"), 32, 512,
           dcv, dz, dba, ddt, dsa, dsn, dst, dgo, ctypes.c_uint64(0), ctypes.c_uint64(0),
           ctypes.c_uint32(bt), ctypes.c_uint32(0), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "gdn_ro")
    assert d2h(dst, 128*128*4) == struct.pack(f"<{128*128}f", *st0[:128*128]), "commit=0 mutated state!"
    launch(get_fn("q4_gdn_step_b"), 32, 512,
           dcv, dz, dba, ddt, dsa, dsn, dst, dgo_qs, dgo_ds, dgo_dsum,
           ctypes.c_uint32(bt), ctypes.c_uint32(0), ctypes.c_float(eps))
    gr_qs, gr_ds, gr_dsum = alloc(bt * 4096), alloc(bt * 128 * 4), alloc(bt * 128 * 4)
    launch(get_fn("q4_quant_q8_0_rows"), (bt * 128 + 3)//4, 128,
           dgo, gr_qs, gr_ds, gr_dsum, ctypes.c_uint32(bt * 128))
    chk(cu.cuCtxSynchronize(), "gdn_qref")
    assert d2h(dgo_qs, bt * 4096) == d2h(gr_qs, bt * 4096), "gdn fused Q8_0 qs mismatch"
    assert d2h(dgo_ds, bt * 128 * 4) == d2h(gr_ds, bt * 128 * 4), "gdn fused Q8_0 ds mismatch"
    assert d2h(dgo_dsum, bt * 128 * 4) == d2h(gr_dsum, bt * 128 * 4), "gdn fused Q8_0 dsum mismatch"
    launch(get_fn("q4_gdn_step_b"), 32, 512,
           dcv, dz, dba, ddt, dsa, dsn, dst, dgo, ctypes.c_uint64(0), ctypes.c_uint64(0),
           ctypes.c_uint32(bt), ctypes.c_uint32(3), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "gdn_c3")
    gout = struct.unpack(f"<{bt*4096}f", d2h(dgo, bt*4096*4))
    gst_h0 = struct.unpack(f"<{128*128}f", d2h(dst, 128*128*4))
    # Verify commit-only (p_out == 0) matches state identically!
    h2d(dst, struct.pack(f"<{len(st0)}f", *st0))
    launch(get_fn("q4_gdn_step_b"), 32, 512,
           dcv, dz, dba, ddt, dsa, dsn, dst, ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
           ctypes.c_uint32(bt), ctypes.c_uint32(3), ctypes.c_float(eps))
    chk(cu.cuCtxSynchronize(), "gdn_co")
    gst_co = struct.unpack(f"<{128*128}f", d2h(dst, 128*128*4))
    assert max(abs(a - b) for a, b in zip(gst_h0, gst_co)) < 1e-6, "commit_only mismatch"
    S = [list(st0[r*128:(r+1)*128]) for r in range(128)]
    eg = 0.0; S_c3 = None
    inv_sqrt_128 = 1.0 / math.sqrt(128.0)
    for t in range(bt):
        qv = conv[t*8192:t*8192+128]; kv = conv[t*8192+2048:t*8192+2176]; vv = conv[t*8192+4096:t*8192+4224]
        beta = 1.0 / (1.0 + math.exp(-ba[t*64]))
        ax = ba[t*64+32] + dt_b[0]
        sp = ax if ax > 20 else math.log1p(math.exp(ax))
        dec = math.exp(sp * sa[0])
        oo = []
        for r in range(128):
            S[r] = [v * dec for v in S[r]]
            km = sum(S[r][c]*kv[c] for c in range(128))
            dl = beta * (vv[r] - km)
            S[r] = [S[r][c] + kv[c]*dl for c in range(128)]
            oo.append(sum(S[r][c]*qv[c] for c in range(128)) * inv_sqrt_128)
        if t == 2:
            S_c3 = [v for row in S for v in row]
        inv = 1.0 / math.sqrt(sum(v*v for v in oo) / 128.0 + eps)
        for r in range(128):
            sig = 1.0 / (1.0 + math.exp(-zv[t*4096+r]))
            eg = max(eg, abs(gout[t*4096+r] - oo[r] * inv * sn[r] * sig))
    es = max(abs(a - b) for a, b in zip(gst_h0, S_c3))
    assert eg < 1e-5 and es < 1e-5, (eg, es)
    print(f"[OK] q4_gdn_step_b (ro+commit=3+bit-exact Q8_0+dsum quant): out={eg:.2e} state={es:.2e}")

    # 9. Quick GB/s microbenchmarks at real Qwen4 sizes (lm_head / dense / Q4_K / Q2_K B=1 vs B=8)
    for tag, nr_b, nc_b in [("dense 6144x2048", 6144, 2048), ("lm_head 248320x2048", 248320, 2048)]:
        nb_ = nr_b * (nc_b // 32)
        dq8 = alloc(nr_b * nc_b); dd8 = alloc(nb_ * 2)
        dq4 = alloc(nr_b * nc_b // 2); dd4 = alloc(nb_ * 2)
        dxq_ = alloc(8 * nc_b); dxd_ = alloc(8 * (nc_b // 32) * 4); dxds_ = alloc(8 * (nc_b // 32) * 4)
        do_ = alloc(8 * nr_b * 4)
        for bt_ in (1, 8):
            fn8 = get_fn("matmul_q8_0_dp4a_b")
            fn4 = get_fn("matmul_q4_0_dp4a_b")
            iters = 40 if nr_b < 50000 else 10
            gx_ = nr_b // (8 if bt_ == 1 else 16)
            gx4_ = nr_b // (8 if bt_ == 1 else 32)
            for _ in range(3):
                launch(fn8, gx_, 128, dq8, dd8, dxq_, dxd_, do_, ctypes.c_uint32(nr_b), ctypes.c_uint32(nc_b), ctypes.c_uint32(bt_))
            chk(cu.cuCtxSynchronize(), "w8")
            t0 = time.perf_counter()
            for _ in range(iters):
                launch(fn8, gx_, 128, dq8, dd8, dxq_, dxd_, do_, ctypes.c_uint32(nr_b), ctypes.c_uint32(nc_b), ctypes.c_uint32(bt_))
            chk(cu.cuCtxSynchronize(), "b8")
            dt8 = (time.perf_counter() - t0) / iters
            for _ in range(3):
                launch(fn4, gx4_, 128, dq4, dd4, dxq_, dxd_, dxds_, do_, ctypes.c_uint32(nr_b), ctypes.c_uint32(nc_b), ctypes.c_uint32(bt_))
            chk(cu.cuCtxSynchronize(), "w4")
            t0 = time.perf_counter()
            for _ in range(iters):
                launch(fn4, gx4_, 128, dq4, dd4, dxq_, dxd_, dxds_, do_, ctypes.c_uint32(nr_b), ctypes.c_uint32(nc_b), ctypes.c_uint32(bt_))
            chk(cu.cuCtxSynchronize(), "b4")
            dt4 = (time.perf_counter() - t0) / iters
            b8 = nr_b * (nc_b + nc_b // 16)
            b4 = nr_b * (nc_b // 2 + nc_b // 16)
            print(f"[BENCH] {tag:20s} B={bt_}: Q8_0={dt8*1e6:6.0f}us ({b8/dt8/1e9:5.1f} GB/s) | Q4_0={dt4*1e6:6.0f}us ({b4/dt4/1e9:5.1f} GB/s)")
        cu.cuMemFree_v2(dq8); cu.cuMemFree_v2(dd8); cu.cuMemFree_v2(dq4); cu.cuMemFree_v2(dd4)
        cu.cuMemFree_v2(dxq_); cu.cuMemFree_v2(dxd_); cu.cuMemFree_v2(dxds_); cu.cuMemFree_v2(do_)

    # MoE Q4_K / Q2_K & GDN B=1/B=8 + DFlash2 attn @ win=2048 timings
    d_sva = alloc(64 * 8); d_msk = alloc(64 * 4); d_tw = alloc(64 * 8 * 4)
    d_mxq = alloc(64 * 8 * 2048); d_mxd = alloc(64 * 8 * 64 * 4); d_mout = alloc(64 * 8 * 2048 * 4)
    for tag_m, gu_n, dn_n, sb_b in [("Q4_K", "moe_q4_k_gu_slot", "moe_q4_k_dn_slot", 144),
                                    ("Q5_K", "moe_q5_k_gu_slot", "moe_q5_k_dn_slot", 176),
                                    ("Q2_K", "moe_q2_k_gu_slot", "moe_q2_k_dn_slot", 84),
                                    ("IQ4_XS", "moe_iq4_xs_gu_slot", "moe_iq4_xs_dn_slot", 136)]:
        eb_gu = 512 * 8 * sb_b
        eb_dn = 2048 * 2 * sb_b
        d_ew = alloc(24 * max(eb_gu, eb_dn))
        for bt_m, ne_m, msk_v in [(1, 8, 1), (8, 24, 0x07)]:
            h2d(d_sva, struct.pack(f"<{ne_m}Q", *[d_ew.value + e * eb_gu for e in range(ne_m)]))
            h2d(d_msk, struct.pack(f"<{ne_m}I", *([msk_v] * ne_m)))
            fgu = get_fn(gu_n); fdn = get_fn(dn_n)
            for _ in range(3):
                launch(fgu, (512 // 16) * ne_m, 128, d_sva, d_msk, d_mxq, d_mxd, d_mout, ctypes.c_uint32(512), ctypes.c_uint32(8), ctypes.c_uint32(bt_m))
            chk(cu.cuCtxSynchronize(), "wmgu")
            t0 = time.perf_counter()
            for _ in range(40):
                launch(fgu, (512 // 16) * ne_m, 128, d_sva, d_msk, d_mxq, d_mxd, d_mout, ctypes.c_uint32(512), ctypes.c_uint32(8), ctypes.c_uint32(bt_m))
            chk(cu.cuCtxSynchronize(), "bmgu")
            dt_gu = (time.perf_counter() - t0) / 40
            h2d(d_sva, struct.pack(f"<{ne_m}Q", *[d_ew.value + e * eb_dn for e in range(ne_m)]))
            for _ in range(3):
                launch(fdn, (2048 // 16) * ne_m, 128, d_sva, d_msk, d_tw, d_mxq, d_mxd, d_mout, ctypes.c_uint32(2048), ctypes.c_uint32(2), ctypes.c_uint32(bt_m))
            chk(cu.cuCtxSynchronize(), "wmdn")
            t0 = time.perf_counter()
            for _ in range(40):
                launch(fdn, (2048 // 16) * ne_m, 128, d_sva, d_msk, d_tw, d_mxq, d_mxd, d_mout, ctypes.c_uint32(2048), ctypes.c_uint32(2), ctypes.c_uint32(bt_m))
            chk(cu.cuCtxSynchronize(), "bmdn")
            dt_dn = (time.perf_counter() - t0) / 40
            tot40 = (2 * dt_gu + dt_dn) * 40 * 1e3
            print(f"[BENCH] moe {tag_m} B={bt_m} ne={ne_m:2d}: gu={dt_gu*1e6:5.1f}us ({ne_m*eb_gu/dt_gu/1e9:5.1f} GB/s) dn={dt_dn*1e6:5.1f}us ({ne_m*eb_dn/dt_dn/1e9:5.1f} GB/s) | 40L={tot40:5.2f}ms")
        cu.cuMemFree_v2(d_ew)
    d_cv8 = alloc(8 * 8192 * 4); d_z8 = alloc(8 * 4096 * 4); d_ba8 = alloc(8 * 64 * 4); d_go8 = alloc(8 * 4096 * 4)
    fgdn = get_fn("q4_gdn_step_b")
    for tag_g, bt_g, cm_g, out_p in [("B=1", 1, 1, d_go8), ("B=8 ro", 8, 0, d_go8), ("B=8 c8", 8, 8, d_go8), ("commit=5", 5, 5, ctypes.c_uint64(0))]:
        for _ in range(5):
            launch(fgdn, 32, 512, d_cv8, d_z8, d_ba8, ddt, dsa, dsn, dst, out_p, ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint32(bt_g), ctypes.c_uint32(cm_g), ctypes.c_float(eps))
        chk(cu.cuCtxSynchronize(), "wg")
        t0 = time.perf_counter()
        for _ in range(50):
            launch(fgdn, 32, 512, d_cv8, d_z8, d_ba8, ddt, dsa, dsn, dst, out_p, ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint32(bt_g), ctypes.c_uint32(cm_g), ctypes.c_float(eps))
        chk(cu.cuCtxSynchronize(), "bg")
        dt_g = (time.perf_counter() - t0) / 50
        print(f"[BENCH] q4_gdn_step_b {tag_g:8s}: {dt_g*1e6:5.1f}us | 30L={dt_g*30*1e3:4.2f}ms")
    dkc2 = alloc(2048 * 256 * 2); dvc2 = alloc(2048 * 256 * 2); dqdf = alloc(8 * 2560 * 4); dodf = alloc(8 * 2048 * 4)
    fdf = get_fn("q4_dflash2_attn_f16")
    for wl in (128, 2048):
        for _ in range(3):
            launch(fdf, 8 * 16, 256, ctypes.c_uint64(dqdf.value + 512*4), dkc2, dvc2, dqdf, ctypes.c_uint64(dqdf.value + 256*4), dodf, ctypes.c_uint64(0), ctypes.c_uint32(0), ctypes.c_uint32(wl), ctypes.c_uint32(2048), ctypes.c_uint32(8), ctypes.c_uint32(1), ctypes.c_float(1.0 / math.sqrt(128.0)))
        chk(cu.cuCtxSynchronize(), "wdf")
        t0 = time.perf_counter()
        for _ in range(50):
            launch(fdf, 8 * 16, 256, ctypes.c_uint64(dqdf.value + 512*4), dkc2, dvc2, dqdf, ctypes.c_uint64(dqdf.value + 256*4), dodf, ctypes.c_uint64(0), ctypes.c_uint32(0), ctypes.c_uint32(wl), ctypes.c_uint32(2048), ctypes.c_uint32(8), ctypes.c_uint32(1), ctypes.c_float(1.0 / math.sqrt(128.0)))
        chk(cu.cuCtxSynchronize(), "bdf")
        dt_d = (time.perf_counter() - t0) / 50
        print(f"[BENCH] q4_dflash2_attn_f16 win={wl:4d} B=8: {dt_d*1e6:5.1f}us | 5L={dt_d*5*1e3:4.2f}ms")


def emit_rust(kernels: dict[str, dict], out_path: Path) -> None:
    lines = [
        "//! Precompiled native NVIDIA Turing (`sm_75`) SASS v0.14 kernels for Qwen4-35B-A3B.",
        "//! Generated by `scripts/compile_nv_qwen4_v2_kernels.py` via `libnvidia-ptxjitcompiler.so`",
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
    ap.add_argument("--out", type=Path, default=Path("crates/cranos-kernel/src/nvgpu_qwen4_v2_kernels.rs"))
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    elf = compile_ptx_to_cubin(PTX_SOURCE.encode(), "sm_75")
    kernels = parse_cubin(elf)
    for name in sorted(kernels):
        k = kernels[name]
        print(
            f"  {name:26s} code={len(k['code']):5d}B nregs={k['nregs']:2d} nbar={k['nbar']} "
            f"shmem={k['shmem']:4d}B cbuf0={k['cbuf0_size']:3d}B params={k['param_off']:#x}+{k['param_sz']}"
        )
    if not args.no_verify:
        verify_and_bench_cuda(elf, sorted(kernels))
    emit_rust(kernels, args.out)


if __name__ == "__main__":
    main()
