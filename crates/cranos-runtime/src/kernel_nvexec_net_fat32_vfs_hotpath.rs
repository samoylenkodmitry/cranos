//! Zero-allocation hot-path helpers for bare-metal `nvgpu_exec`, `net`, `fat32`, `vfs_ro`,
//! and `open_wait` kernel modules.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{Debug, Display, Write as _};
use core::ops::Deref;

use crate::openai_sse::{push_json_escape_loose, push_json_escape_strict, push_u64_dec};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn push_i32_dec(v: i32, out: &mut String) {
    if v < 0 {
        out.push('-');
    }
    push_u64_dec(out, u64::from(v.unsigned_abs()));
}

#[inline]
fn push_hex_prefixed_u64(v: u64, out: &mut String) {
    out.push_str("0x");
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut idx = 16usize;
    let mut n = v;
    while n > 0 {
        idx -= 1;
        buf[idx] = HEX_LOWER[(n & 0xF) as usize];
        n >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[idx..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_prefixed_u32(v: u32, out: &mut String) {
    push_hex_prefixed_u64(u64::from(v), out);
}

#[inline]
fn push_u64_2digits(v: u64, out: &mut String) {
    let clamped = v % 100;
    let buf = [b'0' + (clamped / 10) as u8, b'0' + (clamped % 10) as u8];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_ipv4_dec(ip: [u8; 4], out: &mut String) {
    push_u64_dec(out, u64::from(ip[0]));
    out.push('.');
    push_u64_dec(out, u64::from(ip[1]));
    out.push('.');
    push_u64_dec(out, u64::from(ip[2]));
    out.push('.');
    push_u64_dec(out, u64::from(ip[3]));
}

#[inline]
fn push_mac_colon(mac: [u8; 6], out: &mut String) {
    let mut buf = [0u8; 17];
    let mut pos = 0usize;
    for (idx, &b) in mac.iter().enumerate() {
        if idx > 0 {
            buf[pos] = b':';
            pos += 1;
        }
        buf[pos] = HEX_LOWER[(b >> 4) as usize];
        buf[pos + 1] = HEX_LOWER[(b & 0x0F) as usize];
        pos += 2;
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_debug_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        if ch == '\'' {
            out.push('\'');
        } else {
            for esc in ch.escape_debug() {
                out.push(esc);
            }
        }
    }
    out.push('"');
}

#[inline]
fn push_debug_str_slice<S: AsRef<str>>(items: &[S], out: &mut String) {
    out.push('[');
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        push_debug_str(item.as_ref(), out);
    }
    out.push(']');
}

// ============================================================================
// 1. nvgpu_exec.rs — zero-alloc diagnostics, summaries, and Turing 3D JSON
// ============================================================================

/// Parameters describing a failed `VramLayout::compute` call in `nvgpu_exec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvexecVramLayoutErrArgs {
    /// Framebuffer offset in VRAM.
    pub fb_off: u64,
    /// Scanout pitch in bytes.
    pub pitch_bytes: u64,
    /// Number of visible scanout rows.
    pub scanout_rows: u64,
}

/// Appends the `VramLayout::compute failed (...)` error message from a pre-formatted `&str`
/// without clearing `out` or invoking `core::fmt`.
#[inline]
pub fn append_nvexec_vram_layout_str_err_into(
    err: &str,
    args: NvexecVramLayoutErrArgs,
    out: &mut String,
) {
    out.reserve(96 + err.len());
    out.push_str("VramLayout::compute failed (");
    out.push_str(err);
    out.push_str(") for off=");
    push_hex_prefixed_u64(args.fb_off, out);
    out.push_str(" pitch=");
    push_u64_dec(out, args.pitch_bytes);
    out.push_str(" rows=");
    push_u64_dec(out, args.scanout_rows);
}

/// Appends the `VramLayout::compute failed (...)` error message without clearing `out`.
#[inline]
pub fn append_nvexec_vram_layout_err_into<E: Debug>(
    err: &E,
    args: NvexecVramLayoutErrArgs,
    out: &mut String,
) {
    out.reserve(96);
    out.push_str("VramLayout::compute failed (");
    let _ = out.write_fmt(format_args!("{err:?}"));
    out.push_str(") for off=");
    push_hex_prefixed_u64(args.fb_off, out);
    out.push_str(" pitch=");
    push_u64_dec(out, args.pitch_bytes);
    out.push_str(" rows=");
    push_u64_dec(out, args.scanout_rows);
}

/// Writes the `VramLayout::compute failed (...)` error message into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_vram_layout_err_into<E: Debug>(
    err: &E,
    args: NvexecVramLayoutErrArgs,
    out: &mut String,
) {
    out.clear();
    append_nvexec_vram_layout_err_into(err, args, out);
}

/// Appends the VRAM exhaustion diagnostic without clearing `out`.
#[inline]
pub fn append_nvexec_vram_exhausted_err_into(need_mib: u64, avail_mib: u64, out: &mut String) {
    out.push_str("VRAM exhausted: need ");
    push_u64_dec(out, need_mib);
    out.push_str(" MiB, only ");
    push_u64_dec(out, avail_mib);
    out.push_str(" MiB left");
}

/// Writes the VRAM exhaustion diagnostic into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_vram_exhausted_err_into(need_mib: u64, avail_mib: u64, out: &mut String) {
    out.clear();
    append_nvexec_vram_exhausted_err_into(need_mib, avail_mib, out);
}

/// Appends the coherent sysmem allocation failure message without clearing `out`.
#[inline]
pub fn append_nvexec_sysmem_alloc_err_into(kib: u64, out: &mut String) {
    out.push_str("alloc ");
    push_u64_dec(out, kib);
    out.push_str(" KiB coherent sysmem failed");
}

/// Writes the coherent sysmem allocation failure message into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_sysmem_alloc_err_into(kib: u64, out: &mut String) {
    out.clear();
    append_nvexec_sysmem_alloc_err_into(kib, out);
}

/// Full hardware snapshot captured on a `GpChannel::wait_sem_at` timeout.
#[derive(Clone, Copy, Debug)]
pub struct NvexecTimeoutDiag<'a> {
    /// Human-readable operation label.
    pub label: &'a str,
    /// Current semaphore value observed in sysmem.
    pub cur: u32,
    /// Expected semaphore target value.
    pub target: u32,
    /// Hardware GPGet index read from USERD.
    pub gp_get: u32,
    /// Hardware GPPut index read from USERD.
    pub gp_put: u32,
    /// Hardware channel ID.
    pub chid: u32,
    /// Work submit doorbell token.
    pub token: u32,
    /// Channel CCSR word 0.
    pub ccsr0: u32,
    /// Channel CCSR word 1.
    pub ccsr1: u32,
    /// RAMFC USERD address.
    pub r_userd: u64,
    /// Expected USERD VRAM physical address.
    pub want_userd: u64,
    /// RAMFC GPFIFO base address.
    pub r_gp: u64,
    /// RAMFC GPFIFO state word.
    pub r_gpos: u64,
    /// RAMFC channel ID.
    pub r_cid: u32,
    /// PFIFO interrupt register.
    pub pfifo_intr: u32,
    /// PBDMA0 interrupt register.
    pub pbdma0_intr: u32,
    /// PGRAPH interrupt register.
    pub pgr_intr: u32,
    /// PGRAPH exception register.
    pub pgr_exc: u32,
    /// PGRAPH class error register.
    pub pgr_clserr: u32,
    /// PGRAPH status register.
    pub pgr_stat: u32,
    /// PGRAPH trapped address register.
    pub pgr_taddr: u32,
    /// PGRAPH trapped data register.
    pub pgr_tdata: u32,
    /// SM global exception status register.
    pub sm_gesr: u32,
    /// SM warp exception status register.
    pub sm_wesr: u32,
    /// SM warp PC register.
    pub sm_wpc: u32,
    /// TEX exception status register.
    pub tex_esr: u32,
    /// MMU fault register 0 (`0x100E4C`).
    pub fault0: u32,
    /// MMU fault register 1 (`0x100E50`).
    pub fault1: u32,
    /// MMU fault status register (`0x100E60`).
    pub fault_st: u32,
    /// Formatted MMU fault buffer summary.
    pub fb_dump: &'a str,
}

/// Appends the full `GpChannel::wait_sem_at` timeout diagnostic without clearing `out`.
pub fn append_nvexec_timeout_diag_into<S: AsRef<str>>(
    d: &NvexecTimeoutDiag<'_>,
    errs: &[S],
    out: &mut String,
) {
    out.push_str(d.label);
    out.push_str(" timeout: sem=");
    push_u64_dec(out, u64::from(d.cur));
    out.push_str(" want=");
    push_u64_dec(out, u64::from(d.target));
    out.push_str(" GPGet=");
    push_u64_dec(out, u64::from(d.gp_get));
    out.push_str(" GPPut=");
    push_u64_dec(out, u64::from(d.gp_put));
    out.push_str(" chid=");
    push_u64_dec(out, u64::from(d.chid));
    out.push_str(" tok=");
    push_hex_prefixed_u32(d.token, out);
    out.push_str(" ccsr=(");
    push_hex_prefixed_u32(d.ccsr0, out);
    out.push(',');
    push_hex_prefixed_u32(d.ccsr1, out);
    out.push_str(") r_userd=");
    push_hex_prefixed_u64(d.r_userd, out);
    out.push_str("(want=");
    push_hex_prefixed_u64(d.want_userd, out);
    out.push_str(") r_gp=");
    push_hex_prefixed_u64(d.r_gp, out);
    out.push_str(" r_gpos=");
    push_hex_prefixed_u64(d.r_gpos, out);
    out.push_str(" r_cid=");
    push_u64_dec(out, u64::from(d.r_cid));
    out.push_str(" intr=(");
    push_hex_prefixed_u32(d.pfifo_intr, out);
    out.push(',');
    push_hex_prefixed_u32(d.pbdma0_intr, out);
    out.push_str(") pgr=(intr=");
    push_hex_prefixed_u32(d.pgr_intr, out);
    out.push_str(",exc=");
    push_hex_prefixed_u32(d.pgr_exc, out);
    out.push_str(",cls=");
    push_hex_prefixed_u32(d.pgr_clserr, out);
    out.push_str(",st=");
    push_hex_prefixed_u32(d.pgr_stat, out);
    out.push_str(",mthd=");
    push_hex_prefixed_u32(d.pgr_taddr & 0x3FFC, out);
    out.push_str(",ta=");
    push_hex_prefixed_u32(d.pgr_taddr, out);
    out.push_str(",td=");
    push_hex_prefixed_u32(d.pgr_tdata, out);
    out.push_str(",sm=");
    push_hex_prefixed_u32(d.sm_gesr, out);
    out.push('/');
    push_hex_prefixed_u32(d.sm_wesr, out);
    out.push('@');
    push_hex_prefixed_u32(d.sm_wpc, out);
    out.push_str(",tex=");
    push_hex_prefixed_u32(d.tex_esr, out);
    out.push_str(") fault=(");
    push_hex_prefixed_u32(d.fault0, out);
    out.push(',');
    push_hex_prefixed_u32(d.fault1, out);
    out.push_str(",st=");
    push_hex_prefixed_u32(d.fault_st, out);
    out.push(',');
    out.push_str(d.fb_dump);
    out.push_str(") errs=");
    push_debug_str_slice(errs, out);
}

/// Writes the full `GpChannel::wait_sem_at` timeout diagnostic into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_timeout_diag_into<S: AsRef<str>>(
    d: &NvexecTimeoutDiag<'_>,
    errs: &[S],
    out: &mut String,
) {
    out.clear();
    append_nvexec_timeout_diag_into(d, errs, out);
}

/// Appends the `map_vram_fixed*` out-of-reserve error message without clearing `out`.
#[inline]
pub fn append_nvexec_fixed_range_err_into(
    fn_name: &str,
    phys: u64,
    sz: u64,
    limit: u64,
    out: &mut String,
) {
    out.push_str(fn_name);
    out.push_str(" out of UI reserve: phys=");
    push_hex_prefixed_u64(phys, out);
    out.push_str(" sz=");
    push_hex_prefixed_u64(sz, out);
    out.push_str(" limit=");
    push_hex_prefixed_u64(limit, out);
}

/// Writes the `map_vram_fixed*` out-of-reserve error message into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_fixed_range_err_into(
    fn_name: &str,
    phys: u64,
    sz: u64,
    limit: u64,
    out: &mut String,
) {
    out.clear();
    append_nvexec_fixed_range_err_into(fn_name, phys, sz, limit, out);
}

/// Appends the model fence busy error message without clearing `out`.
#[inline]
pub fn append_nvexec_fence_busy_err_into(label: &str, out: &mut String) {
    out.push_str(label);
    out.push_str(": model fence busy or out of sequence");
}

/// Writes the model fence busy error message into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_fence_busy_err_into(label: &str, out: &mut String) {
    out.clear();
    append_nvexec_fence_busy_err_into(label, out);
}

/// Appends the native model compute timeout error message without clearing `out`.
#[inline]
pub fn append_nvexec_compute_timeout_err_into(label: &str, target: u32, out: &mut String) {
    out.push_str(label);
    out.push_str(": native model compute timeout (target=");
    push_u64_dec(out, u64::from(target));
    out.push(')');
}

/// Writes the native model compute timeout error message into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_compute_timeout_err_into(label: &str, target: u32, out: &mut String) {
    out.clear();
    append_nvexec_compute_timeout_err_into(label, target, out);
}

/// Native GPU VAS summary fields formatted by `ComputeState::debug_va_summary`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvexecDebugVaSummary {
    /// Root page directory physical address in VRAM.
    pub root_pdb: u64,
    /// Optional registered VAS raw identifier.
    pub vas_id_raw: Option<u64>,
    /// Active VAS count.
    pub active_vases: usize,
    /// Total active mapping count.
    pub total_active_mappings: usize,
    /// Pending TLB invalidation tickets.
    pub pending_tlb_tickets: usize,
}

/// Appends the `native(pdb=...,vas_id=...,...)` summary without clearing `out`.
#[inline]
pub fn append_nvexec_debug_va_summary_into(s: NvexecDebugVaSummary, out: &mut String) {
    out.push_str("native(pdb=");
    push_hex_prefixed_u64(s.root_pdb, out);
    out.push_str(",vas_id=");
    match s.vas_id_raw {
        Some(raw) => {
            out.push_str("Some(");
            push_u64_dec(out, raw);
            out.push(')');
        }
        None => out.push_str("None"),
    }
    out.push_str(",active_vases=");
    push_u64_dec(out, s.active_vases as u64);
    out.push_str(",mappings=");
    push_u64_dec(out, s.total_active_mappings as u64);
    out.push_str(",pending_tlb=");
    push_u64_dec(out, s.pending_tlb_tickets as u64);
    out.push(')');
}

/// Writes the `native(pdb=...,vas_id=...,...)` summary into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_debug_va_summary_into(s: NvexecDebugVaSummary, out: &mut String) {
    out.clear();
    append_nvexec_debug_va_summary_into(s, out);
}

/// Appends the missing golden buffer error message in `promote_ctx` without clearing `out`.
#[inline]
pub fn append_nvexec_promote_missing_err_into(label: &str, buf_id: u16, out: &mut String) {
    out.push_str("promote_ctx(");
    out.push_str(label);
    out.push_str("): missing golden buf ");
    push_u64_dec(out, u64::from(buf_id));
}

/// Writes the missing golden buffer error message into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_promote_missing_err_into(label: &str, buf_id: u16, out: &mut String) {
    out.clear();
    append_nvexec_promote_missing_err_into(label, buf_id, out);
}

/// Appends the `promote_ctx` RM control failure message without clearing `out`.
#[inline]
pub fn append_nvexec_promote_fail_err_into(label: &str, count: u32, err: &str, out: &mut String) {
    out.push_str("promote_ctx(");
    out.push_str(label);
    out.push_str(", n=");
    push_u64_dec(out, u64::from(count));
    out.push_str("): ");
    out.push_str(err);
}

/// Writes the `promote_ctx` RM control failure message into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_promote_fail_err_into(label: &str, count: u32, err: &str, out: &mut String) {
    out.clear();
    append_nvexec_promote_fail_err_into(label, count, err, out);
}

/// Appends the `init_compute` error + drained GSP events suffix without clearing `out`.
#[inline]
pub fn append_nvexec_gsp_events_err_into<S: AsRef<str>>(
    err: &str,
    gsp_events: &[S],
    out: &mut String,
) {
    out.push_str(err);
    out.push_str(" | gsp_events=");
    push_debug_str_slice(gsp_events, out);
}

/// Writes the `init_compute` error + drained GSP events suffix into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_gsp_events_err_into<S: AsRef<str>>(
    err: &str,
    gsp_events: &[S],
    out: &mut String,
) {
    out.clear();
    append_nvexec_gsp_events_err_into(err, gsp_events, out);
}

/// Appends a prefixed `&str` error message without clearing `out` or invoking `core::fmt`.
#[inline]
pub fn append_nvexec_prefixed_str_err_into(prefix: &str, err: &str, out: &mut String) {
    out.reserve(prefix.len() + err.len());
    out.push_str(prefix);
    out.push_str(err);
}

/// Appends a prefixed `Display` error message (e.g. `invalid root PDB: ...`) without clearing `out`.
#[inline]
pub fn append_nvexec_prefixed_display_err_into<E: Display>(
    prefix: &str,
    err: &E,
    out: &mut String,
) {
    out.reserve(prefix.len() + 32);
    out.push_str(prefix);
    let _ = out.write_fmt(format_args!("{err}"));
}

/// Writes a prefixed `Display` error message into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_prefixed_display_err_into<E: Display>(prefix: &str, err: &E, out: &mut String) {
    out.clear();
    append_nvexec_prefixed_display_err_into(prefix, err, out);
}

/// Summary fields formatted at the end of `nvgpu_exec::init_compute_inner`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvexecInitNote {
    /// Compute channel submit token.
    pub compute_token: u32,
    /// Compute channel GPGet value.
    pub compute_gp_get: u32,
    /// Copy channel submit token.
    pub copy_token: u32,
    /// Copy channel GPGet value.
    pub copy_gp_get: u32,
    /// Initial GPU pstate value.
    pub pstate_init: u32,
    /// Free GDDR6 VRAM in MiB.
    pub free_mib: u64,
}

/// Appends the `init_compute_inner` readiness note without clearing `out`.
#[inline]
pub fn append_nvexec_init_note_into(note: NvexecInitNote, out: &mut String) {
    out.push_str("compute=0xC5C0(tok=");
    push_hex_prefixed_u32(note.compute_token, out);
    out.push_str(",get=");
    push_u64_dec(out, u64::from(note.compute_gp_get));
    out.push_str(") copy=0xC5B5(tok=");
    push_hex_prefixed_u32(note.copy_token, out);
    out.push_str(",get=");
    push_u64_dec(out, u64::from(note.copy_gp_get));
    out.push_str(") pstate=");
    push_hex_prefixed_u32(note.pstate_init, out);
    out.push_str(" free_vram=");
    push_u64_dec(out, note.free_mib);
    out.push_str("MiB kernels=12");
}

/// Writes the `init_compute_inner` readiness note into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_init_note_into(note: NvexecInitNote, out: &mut String) {
    out.clear();
    append_nvexec_init_note_into(note, out);
}

/// Appends the dual `0xC597` allocation error message without clearing `out`.
#[inline]
pub fn append_nvexec_turing_3d_dual_err_into(first_err: &str, priv_err: &str, out: &mut String) {
    out.push_str("user 0xC597 failed (");
    out.push_str(first_err);
    out.push_str("); golden 0xC597 failed (");
    out.push_str(priv_err);
    out.push(')');
}

/// Writes the dual `0xC597` allocation error message into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_turing_3d_dual_err_into(first_err: &str, priv_err: &str, out: &mut String) {
    out.clear();
    append_nvexec_turing_3d_dual_err_into(first_err, priv_err, out);
}

/// Appends the `0xC597` user-retry failure message without clearing `out`.
#[inline]
pub fn append_nvexec_turing_3d_retry_err_into(user_err: &str, out: &mut String) {
    out.push_str("golden 0xC597 ok, user retry failed (");
    out.push_str(user_err);
    out.push(')');
}

/// Writes the `0xC597` user-retry failure message into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_turing_3d_retry_err_into(user_err: &str, out: &mut String) {
    out.clear();
    append_nvexec_turing_3d_retry_err_into(user_err, out);
}

/// Appends the oversized single NVM packet error message without clearing `out`.
#[inline]
pub fn append_nvexec_packet_exceeds_err_into(
    label: &str,
    step: usize,
    max_dwords: usize,
    out: &mut String,
) {
    out.push_str(label);
    out.push_str(": single NVM packet (");
    push_u64_dec(out, step as u64);
    out.push_str(" dwords) exceeds ");
    push_u64_dec(out, max_dwords as u64);
}

/// Writes the oversized single NVM packet error message into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_packet_exceeds_err_into(
    label: &str,
    step: usize,
    max_dwords: usize,
    out: &mut String,
) {
    out.clear();
    append_nvexec_packet_exceeds_err_into(label, step, max_dwords, out);
}

/// Fields serialized into the `probe_turing_3d` JSON response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvexecProbe3dJson {
    /// Allocated `TURING_A` RM object handle.
    pub obj: u32,
    /// Whether the golden GR context had to be primed first.
    pub golden_primed: bool,
    /// Semaphore sequence value observed.
    pub sem: u32,
    /// Hardware GPGet index after completion.
    pub gp_get: u32,
}

/// Appends the `probe_turing_3d` JSON object (no trailing newline) without clearing `out`,
/// safe for embedding inside a larger JSON envelope.
#[inline]
pub fn append_nvexec_probe_3d_json_obj_into(p: NvexecProbe3dJson, out: &mut String) {
    out.push_str("{\"ok\":true,\"class\":\"0xC597\",\"subchannel\":0,\"obj\":\"");
    push_hex_prefixed_u32(p.obj, out);
    out.push_str("\",\"golden_primed\":");
    out.push_str(if p.golden_primed { "true" } else { "false" });
    out.push_str(",\"sem\":");
    push_u64_dec(out, u64::from(p.sem));
    out.push_str(",\"gp_get\":");
    push_u64_dec(out, u64::from(p.gp_get));
    out.push('}');
}

/// Appends the `probe_turing_3d` JSON response line (including trailing `\n`) without clearing `out`.
#[inline]
pub fn append_nvexec_probe_3d_json_into(p: NvexecProbe3dJson, out: &mut String) {
    append_nvexec_probe_3d_json_obj_into(p, out);
    out.push('\n');
}

/// Writes the `probe_turing_3d` JSON response line into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_probe_3d_json_into(p: NvexecProbe3dJson, out: &mut String) {
    out.clear();
    append_nvexec_probe_3d_json_into(p, out);
}

/// Appends the DMA verification mismatch error message without clearing `out`.
#[inline]
pub fn append_nvexec_dma_mismatch_err_into(index: usize, got: u32, want: u32, out: &mut String) {
    out.push_str("DMA verify mismatch at ");
    push_u64_dec(out, index as u64);
    out.push_str(": got ");
    push_hex_prefixed_u32(got, out);
    out.push_str(" want ");
    push_hex_prefixed_u32(want, out);
}

/// Writes the DMA verification mismatch error message into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_dma_mismatch_err_into(index: usize, got: u32, want: u32, out: &mut String) {
    out.clear();
    append_nvexec_dma_mismatch_err_into(index, got, want, out);
}

#[inline]
fn push_f32_display_fast(v: f32, out: &mut String) {
    if v.is_nan() {
        out.push_str("NaN");
        return;
    }
    if v.is_infinite() {
        out.push_str(if v.is_sign_negative() { "-inf" } else { "inf" });
        return;
    }
    if v == 0.0 {
        out.push_str(if v.is_sign_negative() { "-0" } else { "0" });
        return;
    }
    let bits = v.to_bits();
    let neg = (bits >> 31) != 0;
    let exp_raw = ((bits >> 23) & 0xff) as i32;
    if (1..=254).contains(&exp_raw) {
        let unbiased = exp_raw - 127;
        let sig = (1u32 << 23) | (bits & 0x7f_ffff);
        let tz = sig.trailing_zeros() as i32;
        let sig_odd = u64::from(sig >> tz);
        let shift = unbiased - 23 + tz;
        if shift >= 0 && unbiased <= 23 {
            if neg {
                out.push('-');
            }
            push_u64_dec(out, sig_odd << shift);
            return;
        }
        if (-4..0).contains(&shift) && unbiased <= 8 {
            let k = (-shift) as u32;
            let int_part = sig_odd >> k;
            let rem = sig_odd & ((1u64 << k) - 1);
            let scale = 5u64.pow(k);
            let frac = rem * scale;
            if neg {
                out.push('-');
            }
            push_u64_dec(out, int_part);
            out.push('.');
            let mut fbuf = [b'0'; 4];
            let mut tmp = frac;
            for idx in (0..k as usize).rev() {
                fbuf[idx] = b'0' + (tmp % 10) as u8;
                tmp /= 10;
            }
            if let Ok(s) = core::str::from_utf8(&fbuf[..k as usize]) {
                out.push_str(s);
            }
            return;
        }
    }
    let _ = out.write_fmt(format_args!("{v}"));
}

/// Appends a floating-point kernel verification mismatch error (`vec_add` or `qmd_chain`) without
/// clearing `out`.
#[inline]
pub fn append_nvexec_f32_mismatch_err_into(
    kind: &str,
    index: usize,
    got: f32,
    want: f32,
    out: &mut String,
) {
    out.reserve(kind.len() + 64);
    out.push_str(kind);
    out.push_str(" mismatch at ");
    push_u64_dec(out, index as u64);
    out.push_str(": got ");
    push_f32_display_fast(got, out);
    out.push_str(" want ");
    push_f32_display_fast(want, out);
}

/// Writes a floating-point kernel verification mismatch error into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_f32_mismatch_err_into(
    kind: &str,
    index: usize,
    got: f32,
    want: f32,
    out: &mut String,
) {
    out.clear();
    append_nvexec_f32_mismatch_err_into(kind, index, got, want, out);
}

/// Throughput and thermal metrics formatted by `nvgpu_exec::run_bench_inner`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvexecBenchSummary<'a> {
    /// Execution backend mode (`"native"` or `"shared"`).
    pub mode: &'a str,
    /// Host-to-device DMA throughput in tenths of GB/s.
    pub h2d_gbs_x10: u64,
    /// Device-to-host DMA throughput in tenths of GB/s.
    pub d2h_gbs_x10: u64,
    /// GDDR6 streaming read throughput in tenths of GB/s.
    pub gddr_gbs_x10: u64,
    /// Single-launch `matvec_q8_0_dp4a` throughput in tenths of GB/s.
    pub mv_gbs_x10: u64,
    /// Chained 16-QMD `matvec_q8_0_dp4a` throughput in tenths of GB/s.
    pub mc_gbs_x10: u64,
    /// Current GPU pstate value.
    pub pstate_now: u32,
    /// Current GPU temperature in degrees Celsius.
    pub temp_c: i32,
}

#[inline]
fn push_tenths_gbs(x10: u64, out: &mut String) {
    push_u64_dec(out, x10 / 10);
    out.push('.');
    push_u64_dec(out, x10 % 10);
    out.push_str("GB/s");
}

/// Appends the `nvgpu-bench` summary line without clearing `out`.
#[inline]
pub fn append_nvexec_bench_summary_into(s: &NvexecBenchSummary<'_>, out: &mut String) {
    out.push_str("mode=");
    out.push_str(s.mode);
    out.push_str(" dma_h2d=");
    push_tenths_gbs(s.h2d_gbs_x10, out);
    out.push_str(" dma_d2h=");
    push_tenths_gbs(s.d2h_gbs_x10, out);
    out.push_str(" vec_add=ok(262144) qmd_chain=ok bw_read=");
    push_tenths_gbs(s.gddr_gbs_x10, out);
    out.push_str(" matvec_dp4a=");
    push_tenths_gbs(s.mv_gbs_x10, out);
    out.push_str(" matvec_chain16=");
    push_tenths_gbs(s.mc_gbs_x10, out);
    out.push_str(" pstate=");
    push_hex_prefixed_u32(s.pstate_now, out);
    out.push_str(" temp=");
    push_i32_dec(s.temp_c, out);
    out.push('C');
}

/// Writes the `nvgpu-bench` summary line into `out`, replacing prior content.
#[inline]
pub fn write_nvexec_bench_summary_into(s: &NvexecBenchSummary<'_>, out: &mut String) {
    out.clear();
    append_nvexec_bench_summary_into(s, out);
}

// ============================================================================
// 2. net.rs — zero-alloc JSON, status summaries, ping/SYN scan, TCP errors
// ============================================================================

/// Appends the boot-disk persistence failure JSON object (no trailing newline) without clearing `out`.
#[inline]
pub fn append_net_boot_disk_err_json_obj_into(why: &str, out: &mut String) {
    out.push_str("{\"ok\":false,\"error\":\"the boot disk did not take the change (");
    push_json_escape_strict(out, why);
    out.push_str(")\"}");
}

/// Appends the boot-disk persistence failure JSON response line (`\n`-terminated) without clearing `out`.
#[inline]
pub fn append_net_boot_disk_err_json_into(why: &str, out: &mut String) {
    append_net_boot_disk_err_json_obj_into(why, out);
    out.push('\n');
}

/// Writes the boot-disk persistence failure JSON response line into `out`, replacing prior content.
#[inline]
pub fn write_net_boot_disk_err_json_into(why: &str, out: &mut String) {
    out.clear();
    append_net_boot_disk_err_json_into(why, out);
}

/// Appends `{"ok":true,"generation":<g>}` (no trailing newline) without clearing `out`.
#[inline]
pub fn append_net_clipboard_gen_json_obj_into(generation: u64, out: &mut String) {
    out.push_str("{\"ok\":true,\"generation\":");
    push_u64_dec(out, generation);
    out.push('}');
}

/// Appends the clipboard generation JSON response line (`\n`-terminated) without clearing `out`.
#[inline]
pub fn append_net_clipboard_gen_json_into(generation: u64, out: &mut String) {
    append_net_clipboard_gen_json_obj_into(generation, out);
    out.push('\n');
}

/// Writes the clipboard generation JSON response line into `out`, replacing prior content.
#[inline]
pub fn write_net_clipboard_gen_json_into(generation: u64, out: &mut String) {
    out.clear();
    append_net_clipboard_gen_json_into(generation, out);
}

/// Appends `{"ok":true,"generation":<g>,"container":"<escaped>"}` without clearing `out`.
#[inline]
pub fn append_net_clipboard_approve_json_obj_into(
    generation: u64,
    container_label: &str,
    out: &mut String,
) {
    out.push_str("{\"ok\":true,\"generation\":");
    push_u64_dec(out, generation);
    out.push_str(",\"container\":\"");
    push_json_escape_loose(out, container_label);
    out.push_str("\"}");
}

/// Appends the clipboard approve JSON response line (`\n`-terminated) without clearing `out`.
#[inline]
pub fn append_net_clipboard_approve_json_into(
    generation: u64,
    container_label: &str,
    out: &mut String,
) {
    append_net_clipboard_approve_json_obj_into(generation, container_label, out);
    out.push('\n');
}

/// Writes the clipboard approve JSON response line into `out`, replacing prior content.
#[inline]
pub fn write_net_clipboard_approve_json_into(
    generation: u64,
    container_label: &str,
    out: &mut String,
) {
    out.clear();
    append_net_clipboard_approve_json_into(generation, container_label, out);
}

/// Appends `{"ok":true,"policy":"<mode>","container":"<escaped>"}` without clearing `out`.
#[inline]
pub fn append_net_clipboard_policy_json_obj_into(
    mode: &str,
    container_label: &str,
    out: &mut String,
) {
    out.push_str("{\"ok\":true,\"policy\":\"");
    out.push_str(mode);
    out.push_str("\",\"container\":\"");
    push_json_escape_loose(out, container_label);
    out.push_str("\"}");
}

/// Appends the clipboard policy JSON response line (`\n`-terminated) without clearing `out`.
#[inline]
pub fn append_net_clipboard_policy_json_into(mode: &str, container_label: &str, out: &mut String) {
    append_net_clipboard_policy_json_obj_into(mode, container_label, out);
    out.push('\n');
}

/// Writes the clipboard policy JSON response line into `out`, replacing prior content.
#[inline]
pub fn write_net_clipboard_policy_json_into(mode: &str, container_label: &str, out: &mut String) {
    out.clear();
    append_net_clipboard_policy_json_into(mode, container_label, out);
}

/// Fields describing a routable primary interface for `net::summary_line`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetRoutableSummary<'a> {
    /// Hardware NIC driver name.
    pub drv: &'a str,
    /// Negotiated link speed in Mbps.
    pub speed_mbps: u32,
    /// Primary IPv4 address.
    pub ip: [u8; 4],
    /// HTTP KVM/API listen port.
    pub api_port: u16,
    /// VNC listen port.
    pub vnc_port: u16,
    /// Number of additional routable interfaces.
    pub extra_ifaces: usize,
}

/// Appends the routable `net::summary_line` string without clearing `out`.
#[inline]
pub fn append_net_summary_routable_into(s: &NetRoutableSummary<'_>, out: &mut String) {
    out.push_str(s.drv);
    out.push(' ');
    push_u64_dec(out, u64::from(s.speed_mbps));
    out.push_str("Mbps | ");
    push_ipv4_dec(s.ip, out);
    out.push(':');
    push_u64_dec(out, u64::from(s.api_port));
    out.push_str(" KVM/API | :");
    push_u64_dec(out, u64::from(s.vnc_port));
    out.push_str(" VNC");
    if s.extra_ifaces > 0 {
        out.push_str(" (+");
        push_u64_dec(out, s.extra_ifaces as u64);
        out.push_str(" iface)");
    }
}

/// Writes the routable `net::summary_line` string into `out`, replacing prior content.
#[inline]
pub fn write_net_summary_routable_into(s: &NetRoutableSummary<'_>, out: &mut String) {
    out.clear();
    append_net_summary_routable_into(s, out);
}

/// Appends the non-routable (link UP/no DHCP or link DOWN) `net::summary_line` string without
/// clearing `out`.
#[inline]
pub fn append_net_summary_unroutable_into(
    drv: &str,
    link_up: bool,
    mac: [u8; 6],
    out: &mut String,
) {
    out.push_str(drv);
    out.push_str(if link_up {
        " (link UP, no DHCP) | MAC "
    } else {
        " (link DOWN) | MAC "
    });
    push_mac_colon(mac, out);
}

/// Writes the non-routable `net::summary_line` string into `out`, replacing prior content.
#[inline]
pub fn write_net_summary_unroutable_into(drv: &str, link_up: bool, mac: [u8; 6], out: &mut String) {
    out.clear();
    append_net_summary_unroutable_into(drv, link_up, mac, out);
}

/// Appends the ICMP `ping_host` summary line over a stack slice of microsecond RTTs without
/// clearing `out`.
#[inline]
pub fn append_net_ping_summary_into(
    target: &str,
    dst_ip: [u8; 4],
    n_pings: usize,
    rtts_us: &[u64],
    out: &mut String,
) {
    out.push_str("ping ");
    out.push_str(target);
    out.push_str(" (");
    push_ipv4_dec(dst_ip, out);
    out.push_str("): ");
    if rtts_us.is_empty() {
        out.push_str("0/");
        push_u64_dec(out, n_pings as u64);
        out.push_str(" replies (100% loss)");
        return;
    }
    let mut min_v = u64::MAX;
    let mut max_v = 0u64;
    let mut sum_v = 0u128;
    for &rtt in rtts_us {
        if rtt < min_v {
            min_v = rtt;
        }
        if rtt > max_v {
            max_v = rtt;
        }
        sum_v += u128::from(rtt);
    }
    let avg = (sum_v / (rtts_us.len() as u128)) as u64;
    push_u64_dec(out, rtts_us.len() as u64);
    out.push('/');
    push_u64_dec(out, n_pings as u64);
    out.push_str(" replies | rtt min=");
    push_u64_dec(out, min_v);
    out.push_str("us avg=");
    push_u64_dec(out, avg);
    out.push_str("us max=");
    push_u64_dec(out, max_v);
    out.push_str("us (");
    push_u64_dec(out, avg / 1000);
    out.push('.');
    push_u64_2digits((avg % 1000) / 10, out);
    out.push_str("ms avg)");
}

/// Writes the ICMP `ping_host` summary line into `out`, replacing prior content.
#[inline]
pub fn write_net_ping_summary_into(
    target: &str,
    dst_ip: [u8; 4],
    n_pings: usize,
    rtts_us: &[u64],
    out: &mut String,
) {
    out.clear();
    append_net_ping_summary_into(target, dst_ip, n_pings, rtts_us, out);
}

/// Appends the `tcp_port_scan` summary line over a stack slice of open ports without clearing `out`.
#[inline]
pub fn append_net_tcp_scan_summary_into(
    target: &str,
    dst_ip: [u8; 4],
    open_ports: &[u16],
    closed: usize,
    filtered: usize,
    out: &mut String,
) {
    out.push_str("TCP SYN scan ");
    out.push_str(target);
    out.push_str(" (");
    push_ipv4_dec(dst_ip, out);
    out.push_str("): open=[");
    for (idx, &port) in open_ports.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        push_u64_dec(out, u64::from(port));
    }
    out.push_str("] | closed=");
    push_u64_dec(out, closed as u64);
    out.push_str(" filtered=");
    push_u64_dec(out, filtered as u64);
}

/// Writes the `tcp_port_scan` summary line into `out`, replacing prior content.
#[inline]
pub fn write_net_tcp_scan_summary_into(
    target: &str,
    dst_ip: [u8; 4],
    open_ports: &[u16],
    closed: usize,
    filtered: usize,
    out: &mut String,
) {
    out.clear();
    append_net_tcp_scan_summary_into(target, dst_ip, open_ports, closed, filtered, out);
}

/// Appends an HTTP/1.1 GET request for long URLs exceeding the 1 KiB stack buffer without clearing `out`.
#[inline]
pub fn append_net_http_get_fallback_into(path: &str, host: &str, out: &mut String) {
    out.push_str("GET ");
    out.push_str(path);
    out.push_str(" HTTP/1.1\r\nHost: ");
    out.push_str(host);
    out.push_str("\r\nUser-Agent: CranOS/0.9\r\nConnection: close\r\n\r\n");
}

/// Writes an HTTP/1.1 GET request into `out`, replacing prior content.
#[inline]
pub fn write_net_http_get_fallback_into(path: &str, host: &str, out: &mut String) {
    out.clear();
    append_net_http_get_fallback_into(path, host, out);
}

/// Appends the `ARP resolve failed for <ip>` error message without clearing `out`.
#[inline]
pub fn append_net_arp_resolve_err_into(dst_ip: [u8; 4], out: &mut String) {
    out.push_str("ARP resolve failed for ");
    push_ipv4_dec(dst_ip, out);
}

/// Writes the `ARP resolve failed for <ip>` error message into `out`, replacing prior content.
#[inline]
pub fn write_net_arp_resolve_err_into(dst_ip: [u8; 4], out: &mut String) {
    out.clear();
    append_net_arp_resolve_err_into(dst_ip, out);
}

/// Appends the `TCP connection refused by <ip>:<port>` error message without clearing `out`.
#[inline]
pub fn append_net_tcp_refused_err_into(dst_ip: [u8; 4], dport: u16, out: &mut String) {
    out.push_str("TCP connection refused by ");
    push_ipv4_dec(dst_ip, out);
    out.push(':');
    push_u64_dec(out, u64::from(dport));
}

/// Writes the `TCP connection refused by <ip>:<port>` error message into `out`, replacing prior content.
#[inline]
pub fn write_net_tcp_refused_err_into(dst_ip: [u8; 4], dport: u16, out: &mut String) {
    out.clear();
    append_net_tcp_refused_err_into(dst_ip, dport, out);
}

/// Appends the `TCP connect timeout to <ip>:<port>` error message without clearing `out`.
#[inline]
pub fn append_net_tcp_timeout_err_into(dst_ip: [u8; 4], dport: u16, out: &mut String) {
    out.push_str("TCP connect timeout to ");
    push_ipv4_dec(dst_ip, out);
    out.push(':');
    push_u64_dec(out, u64::from(dport));
}

/// Writes the `TCP connect timeout to <ip>:<port>` error message into `out`, replacing prior content.
#[inline]
pub fn write_net_tcp_timeout_err_into(dst_ip: [u8; 4], dport: u16, out: &mut String) {
    out.clear();
    append_net_tcp_timeout_err_into(dst_ip, dport, out);
}

// ============================================================================
// 3. fat32.rs — stack-inline cluster chain buffer + exact FAT scan sizing
// ============================================================================

/// Stack-inline FAT32 cluster chain buffer holding up to `INLINE` cluster numbers without
/// heap allocation, spilling losslessly to a `Vec<u32>` only when a file exceeds `INLINE` clusters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fat32ClusterChainBuf<const INLINE: usize> {
    inline: [u32; INLINE],
    inline_len: usize,
    overflow: Vec<u32>,
}

impl<const INLINE: usize> Default for Fat32ClusterChainBuf<INLINE> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const INLINE: usize> Fat32ClusterChainBuf<INLINE> {
    /// Creates an empty stack-inline cluster chain buffer with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [0u32; INLINE],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    /// Appends one cluster index, staying on the stack while `len <= INLINE`.
    #[inline]
    pub fn push(&mut self, cluster: u32) {
        if self.overflow.is_empty() && self.inline_len < INLINE {
            self.inline[self.inline_len] = cluster;
            self.inline_len += 1;
        } else {
            if self.overflow.is_empty() {
                let cap = INLINE.saturating_mul(2).max(16);
                self.overflow.reserve(cap);
                self.overflow
                    .extend_from_slice(&self.inline[..self.inline_len]);
            }
            self.overflow.push(cluster);
        }
    }

    /// Resets the buffer to empty while preserving any existing overflow capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.overflow.clear();
    }

    /// Returns the recorded clusters as a contiguous slice.
    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        if self.overflow.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.overflow
        }
    }

    /// Returns the number of clusters in the chain.
    #[inline]
    pub fn len(&self) -> usize {
        if self.overflow.is_empty() {
            self.inline_len
        } else {
            self.overflow.len()
        }
    }

    /// Returns `true` when the chain contains zero clusters.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when all clusters reside in stack storage with zero heap spill.
    #[inline]
    pub fn is_inline(&self) -> bool {
        self.overflow.is_empty()
    }
}

impl<const INLINE: usize> Deref for Fat32ClusterChainBuf<INLINE> {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<'a, const INLINE: usize> IntoIterator for &'a Fat32ClusterChainBuf<INLINE> {
    type Item = &'a u32;
    type IntoIter = core::slice::Iter<'a, u32>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// Owning iterator over a [`Fat32ClusterChainBuf`] without requiring a heap allocation for inline
/// chains.
pub struct Fat32ClusterChainIntoIter<const INLINE: usize> {
    buf: Fat32ClusterChainBuf<INLINE>,
    pos: usize,
}

impl<const INLINE: usize> Iterator for Fat32ClusterChainIntoIter<INLINE> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        let slice = self.buf.as_slice();
        if self.pos < slice.len() {
            let val = slice[self.pos];
            self.pos += 1;
            Some(val)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.buf.len().saturating_sub(self.pos);
        (rem, Some(rem))
    }
}

impl<const INLINE: usize> ExactSizeIterator for Fat32ClusterChainIntoIter<INLINE> {}

impl<const INLINE: usize> IntoIterator for Fat32ClusterChainBuf<INLINE> {
    type Item = u32;
    type IntoIter = Fat32ClusterChainIntoIter<INLINE>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        Fat32ClusterChainIntoIter { buf: self, pos: 0 }
    }
}

/// Computes the exact FAT32 scan window buffer length in bytes, avoiding over-allocation on small
/// ESP volumes while never exceeding `max_scan` (and staying 4-byte aligned, minimum 4 bytes).
#[inline]
pub const fn fat32_scan_buf_len(total_clusters: u32, max_scan: usize) -> usize {
    let entries = (total_clusters as u64).saturating_add(2);
    let needed = entries.saturating_mul(4);
    let cap = max_scan & !3;
    if cap == 0 {
        return 0;
    }
    let clamped = if needed > cap as u64 {
        cap
    } else {
        needed as usize
    };
    if clamped < 4 { 4 } else { clamped }
}

// ============================================================================
// 4. vfs_ro.rs — zero-alloc u64 stack formatter & root/ram sizing helpers
// ============================================================================

/// Formats an unsigned 64-bit integer into a 20-byte stack buffer and returns the decimal `&str`
/// slice with zero heap allocation.
#[inline]
pub fn format_u64_stack(mut value: u64, buf: &mut [u8; 20]) -> &str {
    if value == 0 {
        buf[19] = b'0';
        return core::str::from_utf8(&buf[19..]).unwrap_or("0");
    }
    let mut idx = 20usize;
    while value > 0 {
        idx -= 1;
        buf[idx] = b'0' + (value % 10) as u8;
        value /= 10;
    }
    core::str::from_utf8(&buf[idx..]).unwrap_or("0")
}

/// Returns the exact decimal digit length (`1..=20`) of an unsigned 64-bit integer in O(1).
#[inline]
pub const fn vfs_u64_dec_len(mut value: u64) -> usize {
    let mut digits = 1usize;
    while value >= 10 {
        value /= 10;
        digits += 1;
    }
    digits
}

/// Computes the pre-sized capacity for `vfs_ro::ambient_root_entries` from mounted volume counts.
#[inline]
pub const fn vfs_ambient_root_capacity(
    ext4_count: usize,
    ntfs_count: usize,
    exfat_count: usize,
    iso_count: usize,
    usb_stick_count: usize,
    has_esp: bool,
    has_data: bool,
) -> usize {
    ext4_count
        .saturating_add(ntfs_count)
        .saturating_add(exfat_count)
        .saturating_add(iso_count)
        .saturating_add(usb_stick_count)
        .saturating_add(if has_esp { 1 } else { 0 })
        .saturating_add(if has_data { 1 } else { 0 })
        .saturating_add(1) // "ram"
        .saturating_add(4) // headroom for btrfs/xfs/vfat/f2fs service volumes
}

/// Computes the exact number of synthetic root entries (`home`, `grants`, `mounts`) appended to
/// `ScopedVfsTarget::ScopedRoot`.
#[inline]
pub const fn vfs_scoped_root_extra_len(
    has_home: bool,
    has_grants: bool,
    has_mounts: bool,
) -> usize {
    (if has_home { 1 } else { 0 })
        + (if has_grants { 1 } else { 0 })
        + (if has_mounts { 1 } else { 0 })
}

/// Strips any repeated leading `"/ram/"` prefixes from a RAM filesystem entry name, matching
/// `str::trim_start_matches("/ram/")` with zero allocation.
#[inline]
pub fn vfs_ram_entry_name(raw: &str) -> &str {
    raw.trim_start_matches("/ram/")
}

// ============================================================================
// 5. open_wait.rs — stack-inline ready queue + zero-alloc user notices
// ============================================================================

/// Stack-inline FIFO queue for ready `open_wait` entries (up to `CAP` entries with zero heap
/// allocation, spilling losslessly to a `Vec<T>` only if more than `CAP` opens complete at once).
pub struct OpenWaitReadyBuf<T, const CAP: usize> {
    inline: [Option<T>; CAP],
    inline_len: usize,
    overflow: Vec<T>,
}

impl<T, const CAP: usize> Default for OpenWaitReadyBuf<T, CAP> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const CAP: usize> OpenWaitReadyBuf<T, CAP> {
    /// Creates an empty stack-inline ready buffer with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [const { None }; CAP],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    /// Pushes one ready item in FIFO order, using stack storage for the first `CAP` items.
    #[inline]
    pub fn push(&mut self, item: T) {
        if self.inline_len < CAP {
            self.inline[self.inline_len] = Some(item);
            self.inline_len += 1;
        } else {
            self.overflow.push(item);
        }
    }

    /// Returns the total number of queued items across stack and overflow storage.
    #[inline]
    pub fn len(&self) -> usize {
        self.inline_len + self.overflow.len()
    }

    /// Returns `true` when zero items are queued.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.overflow.is_empty()
    }

    /// Returns `true` when all queued items fit in stack storage without heap spill.
    #[inline]
    pub fn is_inline(&self) -> bool {
        self.overflow.is_empty()
    }

    /// Drains all queued items in exact FIFO order into `visitor`, leaving the buffer empty.
    #[inline]
    pub fn drain_into<F: FnMut(T)>(&mut self, mut visitor: F) {
        let count = self.inline_len;
        self.inline_len = 0;
        for slot in &mut self.inline[..count] {
            if let Some(item) = slot.take() {
                visitor(item);
            }
        }
        for item in self.overflow.drain(..) {
            visitor(item);
        }
    }
}

/// Appends the `open_wait::hold` status text without clearing `out`.
#[inline]
pub fn append_open_wait_hold_msg_into(what: &str, label: &str, out: &mut String) {
    out.push_str(what);
    out.push_str(" opens in ");
    out.push_str(label);
    out.push_str(" as soon as the storage service runs.");
}

/// Writes the `open_wait::hold` status text into `out`, replacing prior content.
#[inline]
pub fn write_open_wait_hold_msg_into(what: &str, label: &str, out: &mut String) {
    out.clear();
    append_open_wait_hold_msg_into(what, label, out);
}

/// Appends the `open_wait::poll` failure toast message without clearing `out`.
#[inline]
pub fn append_open_wait_failed_toast_into(reason: &str, out: &mut String) {
    out.push_str("The file did not open: ");
    out.push_str(reason);
}

/// Writes the `open_wait::poll` failure toast message into `out`, replacing prior content.
#[inline]
pub fn write_open_wait_failed_toast_into(reason: &str, out: &mut String) {
    out.clear();
    append_open_wait_failed_toast_into(reason, out);
}
