#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation host-side hot-path helpers for CranOS's bare-metal RTX 2070
//! Turing driver and GPU LLM engines (`nvgpu`, `nvgpu_card`, `nvgpu_exec`, `nvgpu_ui`,
//! `nvgpu_llm`, `nvgpu_qwen4`, `nvgpu_dflash2`, `nvgpu_qwen4_cache`).

use alloc::string::String;
use alloc::vec::Vec;

use crate::openai_sse::{push_i32_dec, push_json_escape_strict, push_u64_dec};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn push_bool_json(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_hex_u8_2(out: &mut String, v: u8) {
    let buf = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_prefixed_u64(out: &mut String, mut val: u64) {
    out.push_str("0x");
    if val == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    while val > 0 {
        i -= 1;
        buf[i] = HEX_LOWER[(val & 0x0F) as usize];
        val >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_fixed1(out: &mut String, x10: u64) {
    push_u64_dec(out, x10 / 10);
    out.push('.');
    push_u64_dec(out, x10 % 10);
}

#[inline]
fn write_u32_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

/// Encodes an NVIDIA GSP r570 `RPC_FN_SET_REGISTRY` DWORD table directly into caller buffer
/// `out` with zero heap allocations, returning total written byte length or `None` if `out`
/// is too small or lengths overflow `u32`.
pub fn encode_gsp_registry_table_into(entries: &[(&str, u32)], out: &mut [u8]) -> Option<usize> {
    let hdr_sz = 8usize;
    let ent_sz = 16usize.checked_mul(entries.len())?;
    let mut names_sz = 0usize;
    for &(k, _) in entries {
        names_sz = names_sz.checked_add(k.len())?.checked_add(1)?;
    }
    let total = hdr_sz.checked_add(ent_sz)?.checked_add(names_sz)?;
    if total > out.len() || total > u32::MAX as usize || entries.len() > u32::MAX as usize {
        return None;
    }
    write_u32_le(out, 0, total as u32);
    write_u32_le(out, 4, entries.len() as u32);
    let mut name_cur = hdr_sz + ent_sz;
    for (i, &(k, v)) in entries.iter().enumerate() {
        let eoff = hdr_sz + i * 16;
        out[eoff..eoff + 16].fill(0);
        write_u32_le(out, eoff, name_cur as u32);
        out[eoff + 4] = 1; // REGISTRY_TABLE_ENTRY_TYPE_DWORD
        write_u32_le(out, eoff + 8, v);
        write_u32_le(out, eoff + 12, 4);
        let kb = k.as_bytes();
        out[name_cur..name_cur + kb.len()].copy_from_slice(kb);
        out[name_cur + kb.len()] = 0;
        name_cur += kb.len() + 1;
    }
    Some(total)
}

/// Formats the active GPU summary line (`"{name} ready ({vram_mib} MiB GDDR6, {temp_c}C, GSP 570.144)"`)
/// directly into `out`.
pub fn write_nvgpu_summary_ready_into(
    out: &mut String,
    gpu_name: &str,
    vram_mib: u64,
    temp_c: i32,
) {
    out.clear();
    out.push_str(gpu_name);
    out.push_str(" ready (");
    push_u64_dec(out, vram_mib);
    out.push_str(" MiB GDDR6, ");
    push_i32_dec(out, temp_c);
    out.push_str("C, GSP 570.144)");
}

/// Formats the idle Turing GPU summary line
/// (`"TU106M {:02x}:{:02x}.{func} detected (idle, POST /gpu/init)"`) directly into `out`.
pub fn write_nvgpu_summary_idle_into(out: &mut String, bus: u8, dev: u8, func: u8) {
    out.clear();
    out.push_str("TU106M ");
    push_hex_u8_2(out, bus);
    out.push(':');
    push_hex_u8_2(out, dev);
    out.push('.');
    push_u64_dec(out, u64::from(func));
    out.push_str(" detected (idle, POST /gpu/init)");
}

/// Snapshot of GSP/SEC2/WPR2/queue register values for single-buffer diagnostic formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvGpuDiagSnapshot {
    /// Whether the GSP RISC-V core is active.
    pub riscv_active: bool,
    /// `NV_PGSP_FALCON_CPUCTL` value.
    pub gsp_cpuctl: u32,
    /// `NV_PGSP_FALCON_MAILBOX0` value.
    pub gsp_mb0: u32,
    /// `NV_PGSP_FALCON_MAILBOX1` value.
    pub gsp_mb1: u32,
    /// `NV_PSEC_FALCON_MAILBOX0` value.
    pub sec2_mb0: u32,
    /// `NV_PFB_PRI_MMU_WPR2_ADDR_LO` value.
    pub wpr2_lo: u32,
    /// `NV_PFB_PRI_MMU_WPR2_ADDR_HI` value.
    pub wpr2_hi: u32,
    /// WPR metadata verified field.
    pub meta_verified: u64,
    /// Command queue write pointer.
    pub cmdq_wptr: u32,
    /// Command queue read pointer.
    pub cmdq_rptr: u32,
    /// Message queue write pointer.
    pub msgq_wptr: u32,
    /// Message queue read pointer.
    pub msgq_rptr: u32,
    /// Message queue `entryOff` header field.
    pub msgq_entry_off: u32,
    /// `loginit` put pointer.
    pub loginit_pp: u64,
    /// `logintr` put pointer.
    pub logintr_pp: u64,
    /// `logrm` put pointer.
    pub logrm_pp: u64,
    /// Executed CPU sequencer count.
    pub seq_count: u32,
}

/// Formats `NvGpuState::diag_string()` directly into `out` with zero `fmt::Arguments` overhead.
pub fn write_nvgpu_diag_into(out: &mut String, s: &NvGpuDiagSnapshot) {
    out.clear();
    out.push_str("riscv=");
    push_bool_json(out, s.riscv_active);
    out.push_str(" gsp_cpuctl=");
    push_hex_prefixed_u64(out, u64::from(s.gsp_cpuctl));
    out.push_str(" gsp_mb0=");
    push_hex_prefixed_u64(out, u64::from(s.gsp_mb0));
    out.push_str(" gsp_mb1=");
    push_hex_prefixed_u64(out, u64::from(s.gsp_mb1));
    out.push_str(" sec2_mb0=");
    push_hex_prefixed_u64(out, u64::from(s.sec2_mb0));
    out.push_str(" wpr2=");
    push_hex_prefixed_u64(out, u64::from(s.wpr2_lo));
    out.push_str("..");
    push_hex_prefixed_u64(out, u64::from(s.wpr2_hi));
    out.push_str(" meta_ver=");
    push_hex_prefixed_u64(out, s.meta_verified);
    out.push_str(" cmdq=");
    push_u64_dec(out, u64::from(s.cmdq_wptr));
    out.push('/');
    push_u64_dec(out, u64::from(s.cmdq_rptr));
    out.push_str(" msgq=");
    push_u64_dec(out, u64::from(s.msgq_wptr));
    out.push('/');
    push_u64_dec(out, u64::from(s.msgq_rptr));
    out.push_str(" entryOff=");
    push_hex_prefixed_u64(out, u64::from(s.msgq_entry_off));
    out.push_str(" logs=(");
    push_u64_dec(out, s.loginit_pp);
    out.push(',');
    push_u64_dec(out, s.logintr_pp);
    out.push(',');
    push_u64_dec(out, s.logrm_pp);
    out.push_str(") seq=");
    push_u64_dec(out, u64::from(s.seq_count));
}

/// Snapshot of fixed shared-card GPU VA regions for fault diagnostic formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardVaSummary {
    /// Open ring GPU VA.
    pub open_va: u64,
    /// Local memory GPU VA.
    pub local_va: u64,
    /// Code memory base GPU VA.
    pub code_va: u64,
    /// Current code upload cursor offset.
    pub code_cur: u64,
    /// Staging memory GPU VA.
    pub stage_va: u64,
    /// Active weights ReadWindow GPU VA (`0` if unmapped).
    pub win_va: u64,
    /// Number of tracked VRAM allocations.
    pub vram_count: usize,
    /// Number of tracked system-memory allocations.
    pub sys_count: usize,
}

/// Formats `SharedCard::debug_va_summary()` directly into `out`.
pub fn write_card_va_summary_into(out: &mut String, s: &CardVaSummary) {
    out.clear();
    out.push_str("open=");
    push_hex_prefixed_u64(out, s.open_va);
    out.push_str(" lmem=");
    push_hex_prefixed_u64(out, s.local_va);
    out.push_str(" code=");
    push_hex_prefixed_u64(out, s.code_va);
    out.push('+');
    push_hex_prefixed_u64(out, s.code_cur);
    out.push_str(" stage=");
    push_hex_prefixed_u64(out, s.stage_va);
    out.push_str(" win=");
    push_hex_prefixed_u64(out, s.win_va);
    out.push_str(" vram=");
    push_u64_dec(out, s.vram_count as u64);
    out.push_str(" sys=");
    push_u64_dec(out, s.sys_count as u64);
}

/// Appends one space-separated Turing FIFO engine entry (`"{eng_type}:r{rl_id}"`) directly into
/// `out` without intermediate allocations.
pub fn push_fifo_engine_entry_into(out: &mut String, eng_type: u32, rl_id: u32) {
    if !out.is_empty() {
        out.push(' ');
    }
    push_u64_dec(out, u64::from(eng_type));
    out.push_str(":r");
    push_u64_dec(out, u64::from(rl_id));
}

/// Decoded Turing MMU page-table walk outcome for diagnostic formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PteDiagKind {
    /// Shared-card virtual address space (host has no direct PRAMIN walk).
    Shared,
    /// Missing level-0 PDE3 entry.
    MissingL0(u64),
    /// Missing level-1 PDE2 entry.
    MissingL1(u64),
    /// Missing level-2 PDE1 entry.
    MissingL2(u64),
    /// Large 2 MiB leaf entry.
    Leaf2M(u64),
    /// Missing level-3 PDE0 entry `(lo, hi)`.
    MissingL3(u64, u64),
    /// Leaf 4 KiB PTE entry.
    Leaf4K(u64),
}

/// Formats `ComputeState::pte_diag(va)` directly into `out`.
pub fn write_pte_diag_into(out: &mut String, va: u64, kind: PteDiagKind) {
    out.clear();
    push_hex_prefixed_u64(out, va);
    match kind {
        PteDiagKind::Shared => out.push_str(":shared"),
        PteDiagKind::MissingL0(v) => {
            out.push_str(":L0=");
            push_hex_prefixed_u64(out, v);
        }
        PteDiagKind::MissingL1(v) => {
            out.push_str(":L1=");
            push_hex_prefixed_u64(out, v);
        }
        PteDiagKind::MissingL2(v) => {
            out.push_str(":L2=");
            push_hex_prefixed_u64(out, v);
        }
        PteDiagKind::Leaf2M(v) => {
            out.push_str(":2M=");
            push_hex_prefixed_u64(out, v);
        }
        PteDiagKind::MissingL3(lo, hi) => {
            out.push_str(":L3=(");
            push_hex_prefixed_u64(out, lo);
            out.push(',');
            push_hex_prefixed_u64(out, hi);
            out.push(')');
        }
        PteDiagKind::Leaf4K(v) => {
            out.push_str(":4K=");
            push_hex_prefixed_u64(out, v);
        }
    }
}

/// Hardware display head VSync probe reading for zero-alloc `GET /gpu/vsync` JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VsyncStatusSnapshot<'a> {
    /// Probe source identifier (`"nvgpu"` or `"pci_bar0"`).
    pub source: &'a str,
    /// Display head index.
    pub head: u32,
    /// First vertical scanline reading.
    pub vline_a: u32,
    /// First horizontal pixel reading.
    pub hline_a: u32,
    /// Second vertical scanline reading after 2 ms wait.
    pub vline_b: u32,
    /// Second horizontal pixel reading after 2 ms wait.
    pub hline_b: u32,
    /// Whether scanout coordinates advanced between samples.
    pub moving: bool,
    /// Vertical total lines.
    pub vtotal: u32,
    /// Vertical blank start line.
    pub vblanks: u32,
    /// Vertical blank end line.
    pub vblanke: u32,
    /// Active head pixel clock in Hz.
    pub pixel_clock_hz: u64,
    /// Whether sample B occurred during vertical blanking.
    pub in_vblank: bool,
}

/// Streams `GET /gpu/vsync` JSON directly into `out` with zero `fmt::Arguments` overhead.
pub fn write_vsync_status_json_into(
    out: &mut String,
    snap: Option<&VsyncStatusSnapshot<'_>>,
    presents: u64,
    vsync_deferred: u64,
) {
    out.clear();
    let Some(s) = snap else {
        out.push_str("{\"ok\":false,\"hw_head\":false,\"source\":\"none\",\"presents\":");
        push_u64_dec(out, presents);
        out.push_str(",\"vsync_deferred\":");
        push_u64_dec(out, vsync_deferred);
        out.push_str("}\n");
        return;
    };
    out.push_str("{\"ok\":true,\"hw_head\":true,\"source\":\"");
    push_json_escape_strict(out, s.source);
    out.push_str("\",\"head\":");
    push_u64_dec(out, u64::from(s.head));
    out.push_str(",\"vline_a\":");
    push_u64_dec(out, u64::from(s.vline_a));
    out.push_str(",\"hline_a\":");
    push_u64_dec(out, u64::from(s.hline_a));
    out.push_str(",\"vline_b\":");
    push_u64_dec(out, u64::from(s.vline_b));
    out.push_str(",\"hline_b\":");
    push_u64_dec(out, u64::from(s.hline_b));
    out.push_str(",\"moving\":");
    push_bool_json(out, s.moving);
    out.push_str(",\"vtotal\":");
    push_u64_dec(out, u64::from(s.vtotal));
    out.push_str(",\"vblanks\":");
    push_u64_dec(out, u64::from(s.vblanks));
    out.push_str(",\"vblanke\":");
    push_u64_dec(out, u64::from(s.vblanke));
    out.push_str(",\"pixel_clock_hz\":");
    push_u64_dec(out, s.pixel_clock_hz);
    out.push_str(",\"in_vblank\":");
    push_bool_json(out, s.in_vblank);
    out.push_str(",\"presents\":");
    push_u64_dec(out, presents);
    out.push_str(",\"vsync_deferred\":");
    push_u64_dec(out, vsync_deferred);
    out.push_str("}\n");
}

/// Snapshot of paired UI present & aurora shader benchmark metrics for `POST /gpu/ui_bench`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiBenchSnapshot<'a> {
    /// Active present mode label.
    pub mode: &'a str,
    /// Whether the GPU UI engine is attached.
    pub gpu_attached: bool,
    /// Whether host CPU supports AVX2.
    pub avx2: bool,
    /// Framebuffer width in pixels.
    pub width: u32,
    /// Framebuffer height in pixels.
    pub height: u32,
    /// Total frame size in bytes.
    pub bytes: u64,
    /// Scalar CPU BAR1 copy time in microseconds.
    pub scalar_us: u64,
    /// Scalar CPU BAR1 throughput in MB/s.
    pub scalar_mbs: u64,
    /// AVX2 WC copy time in microseconds.
    pub avx2_us: u64,
    /// AVX2 WC throughput in MB/s.
    pub avx2_mbs: u64,
    /// AVX2 speedup over scalar scaled by 10.
    pub speedup_avx2_x10: u64,
    /// GPU 2D-pitch DMA time in microseconds.
    pub gpu_dma_us: u64,
    /// GPU 2D-pitch DMA throughput in MB/s.
    pub gpu_dma_mbs: u64,
    /// GPU DMA speedup over scalar scaled by 10.
    pub speedup_dma_x10: u64,
    /// Aurora shader frame time in microseconds.
    pub aurora_us: u64,
    /// Aurora shader throughput in frames/s.
    pub aurora_fps: u64,
    /// Aurora shader memory bandwidth in GB/s scaled by 10.
    pub aurora_gbs_x10: u64,
    /// Most recent live present duration in microseconds.
    pub last_us: u64,
    /// Running average present duration in microseconds.
    pub avg_us: u64,
    /// Total GPU blits recorded.
    pub gpu_blits: u64,
    /// Total CPU blits recorded.
    pub cpu_blits: u64,
}

/// Streams `POST /gpu/ui_bench` JSON directly into `out` with zero `fmt::Arguments` overhead.
pub fn write_ui_bench_json_into(out: &mut String, s: &UiBenchSnapshot<'_>) {
    out.clear();
    out.push_str("{\"ok\":true,\"mode\":\"");
    push_json_escape_strict(out, s.mode);
    out.push_str("\",\"gpu_attached\":");
    push_bool_json(out, s.gpu_attached);
    out.push_str(",\"avx2\":");
    push_bool_json(out, s.avx2);
    out.push_str(",\"width\":");
    push_u64_dec(out, u64::from(s.width));
    out.push_str(",\"height\":");
    push_u64_dec(out, u64::from(s.height));
    out.push_str(",\"bytes\":");
    push_u64_dec(out, s.bytes);
    out.push_str(",\"scalar_us\":");
    push_u64_dec(out, s.scalar_us);
    out.push_str(",\"scalar_mbs\":");
    push_u64_dec(out, s.scalar_mbs);
    out.push_str(",\"avx2_us\":");
    push_u64_dec(out, s.avx2_us);
    out.push_str(",\"avx2_mbs\":");
    push_u64_dec(out, s.avx2_mbs);
    out.push_str(",\"speedup_avx2\":");
    push_fixed1(out, s.speedup_avx2_x10);
    out.push_str(",\"gpu_dma_us\":");
    push_u64_dec(out, s.gpu_dma_us);
    out.push_str(",\"gpu_dma_mbs\":");
    push_u64_dec(out, s.gpu_dma_mbs);
    out.push_str(",\"speedup_dma\":");
    push_fixed1(out, s.speedup_dma_x10);
    out.push_str(",\"aurora_us\":");
    push_u64_dec(out, s.aurora_us);
    out.push_str(",\"aurora_fps\":");
    push_u64_dec(out, s.aurora_fps);
    out.push_str(",\"aurora_gbs\":");
    push_fixed1(out, s.aurora_gbs_x10);
    out.push_str(",\"last_us\":");
    push_u64_dec(out, s.last_us);
    out.push_str(",\"avg_us\":");
    push_u64_dec(out, s.avg_us);
    out.push_str(",\"gpu_blits\":");
    push_u64_dec(out, s.gpu_blits);
    out.push_str(",\"cpu_blits\":");
    push_u64_dec(out, s.cpu_blits);
    out.push_str("}\n");
}

/// One kernel row in `GET /gpu/qmd_prof` GPU hardware timestamp profiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmdProfKernel<'a> {
    /// Kernel name.
    pub name: &'a str,
    /// Total dispatch count.
    pub calls: u64,
    /// Cumulative GPU elapsed nanoseconds.
    pub total_ns: u64,
}

fn push_qmd_kernel_row_json(out: &mut String, k: QmdProfKernel<'_>, total_ns: u64) {
    let c = k.calls.max(1);
    let pct_x10 = if total_ns > 0 {
        (u128::from(k.total_ns) * 1000 / u128::from(total_ns)) as u64
    } else {
        0
    };
    let avg_x10 = (u128::from(k.total_ns) / (u128::from(c) * 100)) as u64;
    out.push_str("{\"name\":\"");
    push_json_escape_strict(out, k.name);
    out.push_str("\",\"calls\":");
    push_u64_dec(out, k.calls);
    out.push_str(",\"total_us\":");
    push_u64_dec(out, k.total_ns / 1000);
    out.push_str(",\"avg_us\":");
    push_fixed1(out, avg_x10);
    out.push_str(",\"pct\":");
    push_fixed1(out, pct_x10);
    out.push('}');
}

/// Streams `GET /gpu/qmd_prof` JSON directly into `out`, sorting kernels descending by `total_ns`
/// (preserving original relative order on ties) using an inline 64-entry stack index table with
/// zero heap allocations for up to 64 kernels.
pub fn write_qmd_prof_json_into(
    out: &mut String,
    enabled: bool,
    active: bool,
    batches: u64,
    tokens: u64,
    kernels: &[QmdProfKernel<'_>],
) {
    out.clear();
    if !active {
        out.push_str("{\"ok\":true,\"enabled\":");
        push_bool_json(out, enabled);
        out.push_str(
            ",\"active\":false,\"batches\":0,\"tokens\":0,\"total_us\":0,\"kernels\":[]}\n",
        );
        return;
    }
    let total_ns: u64 = kernels.iter().map(|k| k.total_ns).sum();
    out.push_str("{\"ok\":true,\"enabled\":");
    push_bool_json(out, enabled);
    out.push_str(",\"active\":true,\"batches\":");
    push_u64_dec(out, batches);
    out.push_str(",\"tokens\":");
    push_u64_dec(out, tokens);
    out.push_str(",\"total_us\":");
    push_u64_dec(out, total_ns / 1000);
    out.push_str(",\"kernels\":[");

    if kernels.len() <= 64 {
        let mut idx = [0usize; 64];
        for (i, slot) in idx.iter_mut().enumerate().take(kernels.len()) {
            *slot = i;
        }
        // Stable descending insertion sort on <=64 indices (0 heap allocations).
        for i in 1..kernels.len() {
            let cur = idx[i];
            let cur_ns = kernels[cur].total_ns;
            let mut j = i;
            while j > 0 && kernels[idx[j - 1]].total_ns < cur_ns {
                idx[j] = idx[j - 1];
                j -= 1;
            }
            idx[j] = cur;
        }
        for (pos, &ki) in idx[..kernels.len()].iter().enumerate() {
            if pos > 0 {
                out.push(',');
            }
            push_qmd_kernel_row_json(out, kernels[ki], total_ns);
        }
    } else {
        let mut idx: Vec<usize> = (0..kernels.len()).collect();
        idx.sort_by(|&a, &b| kernels[b].total_ns.cmp(&kernels[a].total_ns));
        for (pos, &ki) in idx.iter().enumerate() {
            if pos > 0 {
                out.push(',');
            }
            push_qmd_kernel_row_json(out, kernels[ki], total_ns);
        }
    }
    out.push_str("]}\n");
}

/// Optional speculative drafter summary appended to `nvgpu_qwen4::prof_line()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4DrafterProf {
    /// No active drafter stats.
    None,
    /// DFlash2 block-diffusion drafter stats.
    DFlash2 {
        /// Whether drafter weights are Q4_0 (`true`) or Q8_0 (`false`).
        is_q4: bool,
        /// Per-token inject microseconds.
        inj_us: u64,
        /// Per-call draft microseconds.
        dft_us: u64,
        /// Total draft calls.
        calls: u64,
    },
    /// Multi-token prediction head stats.
    Mtp {
        /// Configured draft depth `k`.
        k: usize,
        /// Per-token observe microseconds.
        obs_us: u64,
        /// Per-call draft microseconds.
        dft_us: u64,
        /// Total draft calls.
        calls: u64,
    },
}

/// Snapshot of Qwen4 hybrid GPU+CPU MoE profiler counters for `nvgpu_qwen4::prof_line()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4ProfSnapshot {
    /// Whether dense layers use Q4_0 (`true`) or Q8_0 (`false`).
    pub dense_q4: bool,
    /// Expert cache hits.
    pub hits: u64,
    /// Expert cache misses.
    pub misses: u64,
    /// Cache hit rate percentage scaled by 10.
    pub hit_x10: u32,
    /// Expert cache promotions.
    pub promotions: u64,
    /// Expert cache in-flight misses.
    pub inflight_misses: u64,
    /// Percentage of layers executed completely on GPU.
    pub all_gpu_pct: u64,
    /// Total active expert cache slots.
    pub total_slots: usize,
    /// Total active expert cache MiB.
    pub total_mib: u64,
    /// Embedding stage us/token.
    pub emb_us: u64,
    /// Patch DMA stage us/token.
    pub dma_us: u64,
    /// GPU pre-MoE stage us/token.
    pub pre_us: u64,
    /// CPU-overlap MoE miss stage us/token.
    pub cpu_us: u64,
    /// Overlap wait stage us/token.
    pub wait_us: u64,
    /// Tail stage us/token.
    pub tail_us: u64,
    /// Commit stage us/token.
    pub commit_us: u64,
    /// Total batches executed.
    pub batches: u64,
    /// Total graph rebuilds.
    pub rebuilds: u64,
    /// Total sparse-attention tokens.
    pub sparse_tokens: u64,
    /// Optional drafter telemetry tail.
    pub drafter: Qwen4DrafterProf,
}

/// Formats `nvgpu_qwen4::prof_line()` directly into `out` with zero nested allocations.
pub fn write_qwen4_prof_line_into(out: &mut String, s: &Qwen4ProfSnapshot) {
    out.clear();
    out.push_str("dense=");
    out.push_str(if s.dense_q4 { "Q4_0" } else { "Q8_0" });
    out.push_str(" cache=");
    push_u64_dec(out, s.hits);
    out.push('/');
    push_u64_dec(out, s.hits.saturating_add(s.misses));
    out.push_str(" (");
    push_fixed1(out, u64::from(s.hit_x10));
    out.push_str("% hit, prom=");
    push_u64_dec(out, s.promotions);
    out.push_str(", inflight=");
    push_u64_dec(out, s.inflight_misses);
    out.push_str(", allgpu=");
    push_u64_dec(out, s.all_gpu_pct);
    out.push_str("% | ");
    push_u64_dec(out, s.total_slots as u64);
    out.push_str(" slots ");
    push_u64_dec(out, s.total_mib);
    out.push_str("MiB) us/tok[emb=");
    push_u64_dec(out, s.emb_us);
    out.push_str(" dma=");
    push_u64_dec(out, s.dma_us);
    out.push_str(" pre=");
    push_u64_dec(out, s.pre_us);
    out.push_str(" cpu=");
    push_u64_dec(out, s.cpu_us);
    out.push_str(" wait=");
    push_u64_dec(out, s.wait_us);
    out.push_str(" tail=");
    push_u64_dec(out, s.tail_us);
    out.push_str(" cmt=");
    push_u64_dec(out, s.commit_us);
    out.push_str("] b=");
    push_u64_dec(out, s.batches);
    out.push_str(" rb=");
    push_u64_dec(out, s.rebuilds);
    out.push_str(" sparse=");
    push_u64_dec(out, s.sparse_tokens);
    match s.drafter {
        Qwen4DrafterProf::None => {}
        Qwen4DrafterProf::DFlash2 {
            is_q4,
            inj_us,
            dft_us,
            calls,
        } => {
            out.push_str(" df2[");
            out.push_str(if is_q4 { "Q4" } else { "Q8" });
            out.push_str(" inj=");
            push_u64_dec(out, inj_us);
            out.push_str("us dft=");
            push_u64_dec(out, dft_us);
            out.push_str("us/c calls=");
            push_u64_dec(out, calls);
            out.push(']');
        }
        Qwen4DrafterProf::Mtp {
            k,
            obs_us,
            dft_us,
            calls,
        } => {
            out.push_str(" mtp[k=");
            push_u64_dec(out, k as u64);
            out.push_str(" obs=");
            push_u64_dec(out, obs_us);
            out.push_str("us dft=");
            push_u64_dec(out, dft_us);
            out.push_str("us/c calls=");
            push_u64_dec(out, calls);
            out.push(']');
        }
    }
}

/// Snapshot of active Qwen4 status for `nvgpu_qwen4::status_line()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4StatusSnapshot {
    /// Total transformer layers.
    pub n_layers: usize,
    /// Whether dense weights use Q4_0 (`true`) or Q8_0 (`false`).
    pub dense_q4: bool,
    /// Cached expert slots.
    pub total_slots: usize,
    /// Cached expert MiB.
    pub total_mib: u64,
    /// Cache hit rate percentage scaled by 10.
    pub hit_x10: u32,
    /// Optional DFlash2 drafter `(is_q4, vram_mib)`.
    pub dflash2: Option<(bool, u64)>,
    /// Maximum context length.
    pub max_seq_len: usize,
    /// Total VRAM used in MiB.
    pub vram_used_mib: u64,
    /// Model upload duration in milliseconds.
    pub upload_ms: u64,
}

/// Formats `nvgpu_qwen4::status_line()` directly into `out`.
pub fn write_qwen4_status_line_into(out: &mut String, s: &Qwen4StatusSnapshot) {
    out.clear();
    out.push_str("active hybrid qwen4exp (");
    push_u64_dec(out, s.n_layers as u64);
    out.push_str("L, dense=");
    out.push_str(if s.dense_q4 { "Q4_0" } else { "Q8_0" });
    out.push_str(", ");
    push_u64_dec(out, s.total_slots as u64);
    out.push_str(" cached exp slots [");
    push_u64_dec(out, s.total_mib);
    out.push_str("MiB, ");
    push_fixed1(out, u64::from(s.hit_x10));
    out.push_str("% hit]");
    if let Some((is_q4, vram_mib)) = s.dflash2 {
        out.push_str(", dflash2=");
        out.push_str(if is_q4 { "Q4_0" } else { "Q8_0" });
        out.push('/');
        push_u64_dec(out, vram_mib);
        out.push_str("MiB");
    }
    out.push_str(", ctx=");
    push_u64_dec(out, s.max_seq_len as u64);
    out.push_str(", ");
    push_u64_dec(out, s.vram_used_mib);
    out.push_str("MiB VRAM, upload=");
    push_u64_dec(out, s.upload_ms);
    out.push_str("ms)");
}

/// Formats `nvgpu_llm::status_line()` for dense GPU LLMs directly into `out`.
pub fn write_dense_llm_status_line_into(
    out: &mut String,
    n_layers: usize,
    vram_used_mib: u64,
    upload_ms: u64,
) {
    out.clear();
    out.push_str("active (");
    push_u64_dec(out, n_layers as u64);
    out.push_str("L, ");
    push_u64_dec(out, vram_used_mib);
    out.push_str("MiB VRAM, upload=");
    push_u64_dec(out, upload_ms);
    out.push_str("ms)");
}

/// Copies up to 64 missed expert IDs into `order` and performs exact partial descending selection
/// of the hottest `top_k` entries by `layer_freq[eid]` (strict `>` tie-breaking, zero heap
/// allocations, bounds-safe against out-of-range expert IDs). Returns candidate count written.
pub fn select_top_missed_experts_by_freq(
    miss_eids: &[usize],
    layer_freq: &[u16],
    top_k: usize,
    order: &mut [usize; 64],
) -> usize {
    let n_cand = miss_eids.len().min(64);
    order[..n_cand].copy_from_slice(&miss_eids[..n_cand]);
    let limit = n_cand.min(top_k);
    for i in 0..limit {
        let mut best = i;
        let mut bf = layer_freq.get(order[i]).copied().unwrap_or(0);
        for (j, &eid) in order[..n_cand].iter().enumerate().skip(i + 1) {
            let fj = layer_freq.get(eid).copied().unwrap_or(0);
            if fj > bf {
                bf = fj;
                best = j;
            }
        }
        order.swap(i, best);
    }
    n_cand
}
