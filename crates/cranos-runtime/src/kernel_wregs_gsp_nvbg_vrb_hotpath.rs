#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path helpers for bare-metal CranOS kernel
//! hardware/diagnostic modules:
//! - `vr_bench`: tiled BGRX8 synthetic NVENC frame generation, stack-sorted
//!   latency scoring, and zero-`fmt` error composition
//! - `demo_host`: branch-lean BGRA pixel summarization and direct-streamed
//!   `wgpu` probe JSON encoding
//! - `smp_selftest`: direct-streamed `%fs:` TLS check and full SMP selftest JSON
//! - `memory_check`: stack-allocated `/esp/<file>` path construction
//! - `wifi/regs`: AX200 CSR interrupt, RX MPDU status, TX offload, and FH frame
//!   length bitfield decoding
//! - `gsp_autostart`: atomic tri-state flag encoding/decoding and status JSON
//! - `nvme/background`: NVMe admin log validation, CDW10 encoding, page-aligned
//!   transfer bounds validation, and slow-I/O detection
//! - `hw_watchdog`: status projection, S3 re-arm decision, and status JSON

use alloc::string::String;
use alloc::vec::Vec;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Maximum inline buffer capacity for a stack-formatted `/esp/<file>` path.
pub const ESP_PATH_STACK_CAP: usize = 96;

/// NVMe background page size in bytes.
pub const NVME_BG_PAGE_BYTES: usize = 4096;

/// Maximum per-command chunk size in bytes for NVMe background transfers.
pub const NVME_BG_MAX_CHUNK_BYTES: usize = 128 * 1024;

/// Intel AX200 CSR interrupt bit: FH RX frame received.
pub const AX200_CSR_INT_FH_RX: u32 = 1 << 31;
/// Intel AX200 CSR interrupt bit: hardware error.
pub const AX200_CSR_INT_HW_ERR: u32 = 1 << 29;
/// Intel AX200 CSR interrupt bit: periodic RX timer.
pub const AX200_CSR_INT_RX_PERIODIC: u32 = 1 << 28;
/// Intel AX200 CSR interrupt bit: FH TX completion.
pub const AX200_CSR_INT_FH_TX: u32 = 1 << 27;
/// Intel AX200 CSR interrupt bit: firmware software error.
pub const AX200_CSR_INT_SW_ERR: u32 = 1 << 25;
/// Intel AX200 CSR interrupt bit: RF-kill switch state change.
pub const AX200_CSR_INT_RF_KILL: u32 = 1 << 7;
/// Intel AX200 CSR interrupt bit: software RX notification.
pub const AX200_CSR_INT_SW_RX: u32 = 1 << 3;
/// Intel AX200 CSR interrupt bit: NIC wakeup complete.
pub const AX200_CSR_INT_WAKEUP: u32 = 1 << 1;
/// Intel AX200 CSR interrupt bit: firmware ALIVE notification.
pub const AX200_CSR_INT_ALIVE: u32 = 1 << 0;

/// Intel AX200 RX MPDU descriptor status bit: CRC check passed.
pub const AX200_RX_MPDU_CRC_OK: u32 = 1 << 0;
/// Intel AX200 RX MPDU descriptor status bit: no FIFO overrun.
pub const AX200_RX_MPDU_OVERRUN_OK: u32 = 1 << 1;
/// Intel AX200 RX MPDU descriptor status bit: MIC verified.
pub const AX200_RX_MPDU_MIC_OK: u32 = 1 << 6;
/// Intel AX200 RX MPDU descriptor security mode: CCMP encrypted.
pub const AX200_RX_MPDU_SEC_CCM_ENC: u32 = 2 << 8;
/// Intel AX200 RX MPDU descriptor security mode bitmask.
pub const AX200_RX_MPDU_SEC_ENC_MSK: u32 = 7 << 8;
/// Intel AX200 RX MPDU descriptor status bit: hardware decryption done.
pub const AX200_RX_MPDU_DEC_DONE: u32 = 1 << 11;
/// Intel AX200 RX MPDU `mac_flags2` bit: 2-byte alignment pad present.
pub const AX200_RX_MPDU_MFLG2_PAD: u8 = 0x20;
/// Intel AX200 RX MPDU `mac_flags2` bit: A-MSDU aggregate frame.
pub const AX200_RX_MPDU_MFLG2_AMSDU: u8 = 0x40;
/// Intel AX200 RX MPDU A-MSDU subframe index bitmask.
pub const AX200_RX_MPDU_AMSDU_SUBFRAME_MSK: u8 = 0x7F;
/// Intel AX200 TX command offload MAC header word-count bitmask.
pub const AX200_TX_CMD_OFFLD_MH_MASK: u16 = 0x1F;
/// Intel AX200 FH RSCSR frame length mask.
pub const AX200_FH_RSCSR_FRAME_SIZE_MSK: u32 = 0x0000_3FFF;
/// Intel AX200 FH RSCSR invalid/unwritten descriptor sentinel.
pub const AX200_FH_RSCSR_FRAME_INVALID: u32 = 0x5555_0000;

fn push_u64(out: &mut String, mut val: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_usize(out: &mut String, val: usize) {
    push_u64(out, val as u64);
}

fn push_bool(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

fn push_hex_u64_prefixed(out: &mut String, mut val: u64) {
    out.push_str("0x");
    if val == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut pos = buf.len();
    while val != 0 {
        pos -= 1;
        buf[pos] = HEX_LOWER[(val & 0xF) as usize];
        val >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_hex_u64_018(out: &mut String, mut val: u64) {
    let mut buf = [0u8; 18];
    buf[0] = b'0';
    buf[1] = b'x';
    for idx in (2..18).rev() {
        buf[idx] = HEX_LOWER[(val & 0xF) as usize];
        val >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn push_hex_u8_2(out: &mut String, val: u8) {
    let buf = [
        HEX_LOWER[((val >> 4) & 0xF) as usize],
        HEX_LOWER[(val & 0xF) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn push_strip_dquotes(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' {
            if start < i {
                out.push_str(&s[start..i]);
            }
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

fn push_dquote_as_squote(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' {
            if start < i {
                out.push_str(&s[start..i]);
            }
            out.push('\'');
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

fn push_backslash_and_dquote_as_squote(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\\' || b == b'"' {
            if start < i {
                out.push_str(&s[start..i]);
            }
            if b == b'\\' {
                out.push_str("\\\\");
            } else {
                out.push('\'');
            }
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

// ============================================================================
// 1. vr_bench: Synthetic BGRX8 Frame Fill, Stack Latency Summary & Errors
// ============================================================================

/// Summary statistics for a completed NVENC benchmark profile run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EncodeScoreSummary {
    /// Mean encode duration in milliseconds.
    pub mean_ms: f64,
    /// 95th-percentile encode duration in milliseconds.
    pub p95_ms: f64,
    /// Theoretical maximum frames per second from mean encode duration.
    pub max_fps: f64,
    /// Average encoded frame bitstream size in KiB.
    pub avg_kb: f64,
}

/// Fills a tiled high-contrast synthetic BGRX8 frame into `buf` with zero heap
/// allocations and zero per-pixel bounds checks, exploiting the exact 256×256
/// pattern periodicity to replace most per-pixel arithmetic with slice copies.
///
/// Returns the exact number of bytes written (`width * height * 4`), or `0` if
/// dimensions are zero, overflow, or exceed `buf.len()`.
pub fn fill_synthetic_nvenc_frame_bgrx8(buf: &mut [u8], width: usize, height: usize) -> usize {
    if width == 0 || height == 0 {
        return 0;
    }
    let Some(row_bytes) = width.checked_mul(4) else {
        return 0;
    };
    let Some(total_bytes) = row_bytes.checked_mul(height) else {
        return 0;
    };
    if total_bytes > buf.len() {
        return 0;
    }

    let target = &mut buf[..total_bytes];
    let unique_rows = height.min(256);
    let band_bytes = unique_rows * row_bytes;
    let (first_band, rest_bands) = target.split_at_mut(band_bytes);

    let tile_w = width.min(256);
    let tile_bytes = tile_w * 4;

    for (y, row) in first_band.chunks_exact_mut(row_bytes).enumerate() {
        let gy = (y & 0xFF) as u8;
        let y_tile = (y >> 4) & 1;
        let (first_tile, rest_row) = row.split_at_mut(tile_bytes);
        let (pixels, _) = first_tile.as_chunks_mut::<4>();

        let mut x = 0usize;
        for tile_px in pixels.chunks_mut(16) {
            let checker = if (((x >> 4) ^ y_tile) & 1) == 0 {
                40u8
            } else {
                190u8
            };
            let g_val = gy.wrapping_add(checker >> 1);
            for (dx, px) in tile_px.iter_mut().enumerate() {
                let gx = ((x + dx) & 0xFF) as u8;
                px[0] = gx.wrapping_add(checker);
                px[1] = g_val;
                px[2] = (gx ^ gy).wrapping_add(32);
                px[3] = 255;
            }
            x += tile_px.len();
        }

        for dst in rest_row.chunks_mut(tile_bytes) {
            dst.copy_from_slice(&first_tile[..dst.len()]);
        }
    }

    if !rest_bands.is_empty() {
        for dst in rest_bands.chunks_mut(band_bytes) {
            dst.copy_from_slice(&first_band[..dst.len()]);
        }
    }

    total_bytes
}

/// Computes NVENC benchmark summary metrics from per-frame encode durations in
/// nanoseconds without heap allocation for up to 32 samples.
pub fn summarize_encode_durations_ns(durations_ns: &[u64], total_bytes: u64) -> EncodeScoreSummary {
    let count = durations_ns.len().max(1);
    let mut sum_ns: u128 = 0;
    for &d in durations_ns {
        sum_ns += u128::from(d);
    }
    let mean_ms = (sum_ns as f64) / (count as f64) / 1_000_000.0;

    let p95_ns = if durations_ns.is_empty() {
        1_000_000u64
    } else if durations_ns.len() <= 32 {
        let mut stack = [0u64; 32];
        let slice = &mut stack[..durations_ns.len()];
        slice.copy_from_slice(durations_ns);
        slice.sort_unstable();
        let p95_idx = ((slice.len() * 95) / 100).min(slice.len() - 1);
        slice[p95_idx]
    } else {
        let mut sorted: Vec<u64> = durations_ns.to_vec();
        sorted.sort_unstable();
        let p95_idx = ((sorted.len() * 95) / 100).min(sorted.len() - 1);
        sorted[p95_idx]
    };

    let p95_ms = (p95_ns as f64) / 1_000_000.0;
    let max_fps = if mean_ms > 0.05 {
        1000.0 / mean_ms
    } else {
        1000.0
    };
    let avg_kb = (total_bytes as f64) / (count as f64) / 1024.0;
    EncodeScoreSummary {
        mean_ms,
        p95_ms,
        max_fps,
        avg_kb,
    }
}

/// Formats a `vr_bench` error message directly into `out` without `alloc::format!`.
pub fn write_vr_bench_err_into(
    out: &mut String,
    prefix: &str,
    profile_id: Option<&str>,
    err: &str,
) {
    out.clear();
    let extra = profile_id.map_or(0, |id| id.len() + 2);
    out.reserve(prefix.len() + extra + err.len());
    out.push_str(prefix);
    if let Some(id) = profile_id {
        out.push_str(id);
        out.push_str(": ");
    }
    out.push_str(err);
}

// ============================================================================
// 2. demo_host: BGRA Frame Summary & Direct-Streamed Wgpu Probe JSON
// ============================================================================

/// Summary pixel probe for a captured BGRA8 framebuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BgraFrameSummary {
    /// Count of 4-byte pixels with at least one non-zero channel.
    pub non_zero_px: u64,
    /// Top-left pixel `[B, G, R, A]`, or `[0; 4]` when out of range.
    pub corner: [u8; 4],
    /// Center pixel `[B, G, R, A]`, or `[0; 4]` when out of range.
    pub center: [u8; 4],
}

/// Counts non-zero BGRA pixels and extracts corner and center pixels with zero
/// heap allocations and checked offset arithmetic.
pub fn summarize_bgra_frame(bgra: &[u8], width: u32, height: u32) -> BgraFrameSummary {
    let (pixels, _) = bgra.as_chunks::<4>();
    let mut non_zero_px = 0u64;
    for &px in pixels {
        if u32::from_ne_bytes(px) != 0 {
            non_zero_px += 1;
        }
    }

    let corner = match pixels.first() {
        Some(&px) => px,
        None => [0; 4],
    };

    let center = (height as usize / 2)
        .checked_mul(width as usize)
        .and_then(|row| row.checked_add(width as usize / 2))
        .and_then(|idx| idx.checked_mul(4))
        .and_then(|off| bgra.get(off..off + 4))
        .map_or([0; 4], |s| [s[0], s[1], s[2], s[3]]);

    BgraFrameSummary {
        non_zero_px,
        corner,
        center,
    }
}

/// Borrowed view of a `demo_host` `wgpu` probe run for direct JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct WgpuDemoProbeView<'a> {
    /// Whether frames drew cleanly with an empty render error string.
    pub ok: bool,
    /// Whether hardware `0xC597` Turing compute was active.
    pub hw: bool,
    /// Requested demo tab slug, or `None` for `"default"`.
    pub tab_slug: Option<&'a str>,
    /// Render target width in pixels.
    pub w: u32,
    /// Render target height in pixels.
    pub h: u32,
    /// Number of rendered frames.
    pub drew_frames: u32,
    /// Cumulative swapchain flips.
    pub flips: u64,
    /// Whether presentation targeted GOP scanout.
    pub present_gop: bool,
    /// Presentation duration in microseconds.
    pub present_us: u64,
    /// Monotonic presentation sequence number.
    pub present_seq: u64,
    /// Whether presentation skipped a busy flip.
    pub skipped_busy: bool,
    /// Total probe runtime in milliseconds.
    pub elapsed_ms: u64,
    /// Number of shader entries loaded from the CRNP pack.
    pub pack_entries: usize,
    /// Shader pack source identifier.
    pub pack_source: &'a str,
    /// Shader modules compiled during the probe.
    pub shaders: u64,
    /// Shaders lowered through Naga during the probe.
    pub naga_shaders: u64,
    /// Pipelines created during the probe.
    pub pipelines: u64,
    /// Render passes executed during the probe.
    pub render_passes: u64,
    /// Draw calls issued during the probe.
    pub draws: u64,
    /// Shader pack cache hits.
    pub pack_hits: u64,
    /// Shader pack cache misses.
    pub pack_misses: u64,
    /// Captured framebuffer pixel summary.
    pub frame: BgraFrameSummary,
    /// 64-bit FNV-1a digest of the captured BGRA buffer.
    pub fnv1a64: u64,
    /// Last render error string, if any.
    pub render_err: &'a str,
}

/// Encodes the `demo_host::run_wgpu_demo_probe` JSON line directly into `out`
/// with zero intermediate `Vec` or `String` allocations.
pub fn write_wgpu_demo_probe_json_into<M: AsRef<str>>(
    out: &mut String,
    view: &WgpuDemoProbeView<'_>,
    misses: &[M],
) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, view.ok);
    out.push_str(",\"hw_0xc597\":");
    push_bool(out, view.hw);
    out.push_str(",\"tab\":\"");
    push_strip_dquotes(out, view.tab_slug.unwrap_or("default"));
    out.push_str("\",\"size\":\"");
    push_u64(out, u64::from(view.w));
    out.push('x');
    push_u64(out, u64::from(view.h));
    out.push_str("\",\"drew_frames\":");
    push_u64(out, u64::from(view.drew_frames));
    out.push_str(",\"flips\":");
    push_u64(out, view.flips);
    out.push_str(",\"present_gop\":");
    push_bool(out, view.present_gop);
    out.push_str(",\"present_us\":");
    push_u64(out, view.present_us);
    out.push_str(",\"present_seq\":");
    push_u64(out, view.present_seq);
    out.push_str(",\"skipped_busy\":");
    push_bool(out, view.skipped_busy);
    out.push_str(",\"elapsed_ms\":");
    push_u64(out, view.elapsed_ms);
    out.push_str(",\"pack_entries\":");
    push_usize(out, view.pack_entries);
    out.push_str(",\"pack_source\":\"");
    out.push_str(view.pack_source);
    out.push_str("\",\"shaders\":");
    push_u64(out, view.shaders);
    out.push_str(",\"naga_shaders\":");
    push_u64(out, view.naga_shaders);
    out.push_str(",\"pipelines\":");
    push_u64(out, view.pipelines);
    out.push_str(",\"render_passes\":");
    push_u64(out, view.render_passes);
    out.push_str(",\"draws\":");
    push_u64(out, view.draws);
    out.push_str(",\"pack_hits\":");
    push_u64(out, view.pack_hits);
    out.push_str(",\"pack_misses\":");
    push_u64(out, view.pack_misses);
    out.push_str(",\"misses\":[");
    for (idx, miss) in misses.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('"');
        push_dquote_as_squote(out, miss.as_ref());
        out.push('"');
    }
    out.push_str("],\"non_zero_px\":");
    push_u64(out, view.frame.non_zero_px);
    out.push_str(",\"corner\":[");
    push_u64(out, u64::from(view.frame.corner[0]));
    out.push(',');
    push_u64(out, u64::from(view.frame.corner[1]));
    out.push(',');
    push_u64(out, u64::from(view.frame.corner[2]));
    out.push(',');
    push_u64(out, u64::from(view.frame.corner[3]));
    out.push_str("],\"center\":[");
    push_u64(out, u64::from(view.frame.center[0]));
    out.push(',');
    push_u64(out, u64::from(view.frame.center[1]));
    out.push(',');
    push_u64(out, u64::from(view.frame.center[2]));
    out.push(',');
    push_u64(out, u64::from(view.frame.center[3]));
    out.push_str("],\"fnv1a64\":\"");
    push_hex_u64_018(out, view.fnv1a64);
    out.push_str("\",\"err\":\"");
    push_backslash_and_dquote_as_squote(out, view.render_err);
    out.push_str("\"}\n");
}

// ============================================================================
// 3. smp_selftest: Direct-Streamed TLS Check & Full SMP Selftest JSON
// ============================================================================

/// Snapshot of BSP `%fs:` TLS diagnostics for `GET /smp/tls_check`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlsCheckView {
    /// Whether all TLS invariants hold.
    pub ok: bool,
    /// Current `IA32_FS_BASE` address.
    pub fs_base: u64,
    /// Self-pointer read from `*(fs_base as *const u64)`.
    pub self_ptr: u64,
    /// Address of the thread-local scratch cell.
    pub scratch_addr: u64,
    /// Current value stored in the thread-local scratch cell.
    pub scratch_val: u64,
    /// Whether `.tdata` initialized sentinel matches expected magic.
    pub tdata_ok: bool,
    /// Whether `.tbss` zeroed sentinel equals zero.
    pub tbss_ok: bool,
    /// `PT_TLS` file size in bytes.
    pub pt_tls_filesz: usize,
    /// `PT_TLS` memory size in bytes.
    pub pt_tls_memsz: usize,
    /// `PT_TLS` alignment in bytes.
    pub pt_tls_align: usize,
    /// Offset from TLS block start to the TCB pointer.
    pub tcb_offset: usize,
    /// Number of currently parked futex waiters.
    pub active_futex_waiters: usize,
}

/// Encodes `GET /smp/tls_check` JSON directly into `out` without `alloc::format!`.
pub fn write_tls_check_json_into(out: &mut String, view: &TlsCheckView) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, view.ok);
    out.push_str(",\"fs_base\":\"");
    push_hex_u64_prefixed(out, view.fs_base);
    out.push_str("\",\"self_ptr\":\"");
    push_hex_u64_prefixed(out, view.self_ptr);
    out.push_str("\",\"scratch_addr\":\"");
    push_hex_u64_prefixed(out, view.scratch_addr);
    out.push_str("\",\"scratch_val\":\"");
    push_hex_u64_prefixed(out, view.scratch_val);
    out.push_str("\",\"tdata_ok\":");
    push_bool(out, view.tdata_ok);
    out.push_str(",\"tbss_ok\":");
    push_bool(out, view.tbss_ok);
    out.push_str(",\"pt_tls_filesz\":");
    push_usize(out, view.pt_tls_filesz);
    out.push_str(",\"pt_tls_memsz\":");
    push_usize(out, view.pt_tls_memsz);
    out.push_str(",\"pt_tls_align\":");
    push_usize(out, view.pt_tls_align);
    out.push_str(",\"tcb_offset\":");
    push_usize(out, view.tcb_offset);
    out.push_str(",\"active_futex_waiters\":");
    push_usize(out, view.active_futex_waiters);
    out.push_str("}\n");
}

/// Wake-from-deep-idle sub-report for `POST /smp/selftest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmpWakesView {
    /// Whether all wake assertions passed.
    pub ok: bool,
    /// Whether APs sleep until interrupt on this host.
    pub by_interrupt: bool,
    /// Number of APs observed asleep simultaneously.
    pub asleep: usize,
    /// Number of parallel wake jobs completed.
    pub jobs: usize,
    /// Count of jobs missing at least one core.
    pub short_jobs: usize,
    /// Longest wake latency in microseconds.
    pub longest_us: u64,
    /// Count of device-interrupt wakeups verified.
    pub device: usize,
    /// Count of spare-work wakeups verified.
    pub spare: usize,
    /// Measured AP one-shot timer sleep duration in microseconds.
    pub timer_us: u64,
}

/// Full SMP synchronization, TLS, trap, SVM, and idle-wake selftest report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmpSelftestView<'a> {
    /// Overall pass/fail status.
    pub ok: bool,
    /// Total physical CPU cores detected.
    pub physical_cores: usize,
    /// Cores participating in the parallel selftest run.
    pub ran_cores: usize,
    /// Whether every participating core had a distinct `%fs:` base.
    pub distinct_fs: bool,
    /// Whether every participating core had a distinct TLS scratch address.
    pub distinct_tls: bool,
    /// Total TLS invariant violations observed.
    pub tls_errors: usize,
    /// Accumulated `std::sync::Mutex` counter sum.
    pub std_mutex_sum: u64,
    /// Accumulated `SpinMutex` counter sum.
    pub spin_mutex_sum: u64,
    /// Expected mutex sum (`ran_cores * ITERS`).
    pub expected_mutex: u64,
    /// Accumulated `RwLock` write sum.
    pub rw_sum: u64,
    /// Expected `RwLock` sum (`ran_cores * RW_ITERS`).
    pub expected_rw: u64,
    /// Observed `OnceLock` initialization count.
    pub once_inits: usize,
    /// Accumulated `Arc` atomic sum.
    pub arc_sum: u64,
    /// Remaining `Arc` strong reference count.
    pub arc_strong: usize,
    /// Cross-core `Condvar::wait_timeout` check result.
    pub cond_timeout_ok: bool,
    /// Cross-core `Condvar` cancellation check result.
    pub cond_cancel_ok: bool,
    /// Cross-core `Condvar` publication check result.
    pub cond_publish_ok: bool,
    /// Unchanged-word futex wakeup check result.
    pub futex_unchanged_ok: bool,
    /// Number of waiters woken by `sys_futex_wake`.
    pub futex_wake_ret: u32,
    /// Cross-core recovery ownership isolation probe result.
    pub recovery_ownership_ok: bool,
    /// Non-owner AP MSR preservation check result.
    pub ap_msr_ok: bool,
    /// Ring-0 `ud2` and Ring-3 `iretq #GP` TLS preservation check result.
    pub fault_tls_ok: bool,
    /// Whether AMD SVM `VMSAVE`/`VMLOAD` probe ran.
    pub svm_tested: bool,
    /// Whether AMD SVM TLS preservation passed (or was skipped cleanly).
    pub svm_tls_ok: bool,
    /// Diagnostic note for the SVM probe.
    pub svm_note: &'a str,
    /// Deep-idle AP wake telemetry.
    pub wakes: SmpWakesView,
    /// Active futex waiters remaining after selftest completion.
    pub active_futex_waiters: usize,
}

/// Encodes `POST /smp/selftest` JSON directly into `out` with zero temporary
/// string allocations.
pub fn write_smp_selftest_json_into(out: &mut String, view: &SmpSelftestView<'_>) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, view.ok);
    out.push_str(",\"physical_cores\":");
    push_usize(out, view.physical_cores);
    out.push_str(",\"ran_cores\":");
    push_usize(out, view.ran_cores);
    out.push_str(",\"distinct_fs\":");
    push_bool(out, view.distinct_fs);
    out.push_str(",\"distinct_tls\":");
    push_bool(out, view.distinct_tls);
    out.push_str(",\"tls_errors\":");
    push_usize(out, view.tls_errors);
    out.push_str(",\"std_mutex_sum\":");
    push_u64(out, view.std_mutex_sum);
    out.push_str(",\"spin_mutex_sum\":");
    push_u64(out, view.spin_mutex_sum);
    out.push_str(",\"expected_mutex\":");
    push_u64(out, view.expected_mutex);
    out.push_str(",\"rw_sum\":");
    push_u64(out, view.rw_sum);
    out.push_str(",\"expected_rw\":");
    push_u64(out, view.expected_rw);
    out.push_str(",\"once_inits\":");
    push_usize(out, view.once_inits);
    out.push_str(",\"arc_sum\":");
    push_u64(out, view.arc_sum);
    out.push_str(",\"arc_strong\":");
    push_usize(out, view.arc_strong);
    out.push_str(",\"cond_timeout_ok\":");
    push_bool(out, view.cond_timeout_ok);
    out.push_str(",\"cond_cancel_ok\":");
    push_bool(out, view.cond_cancel_ok);
    out.push_str(",\"cond_publish_ok\":");
    push_bool(out, view.cond_publish_ok);
    out.push_str(",\"futex_unchanged_ok\":");
    push_bool(out, view.futex_unchanged_ok);
    out.push_str(",\"futex_wake_ret\":");
    push_u64(out, u64::from(view.futex_wake_ret));
    out.push_str(",\"recovery_ownership_ok\":");
    push_bool(out, view.recovery_ownership_ok);
    out.push_str(",\"ap_msr_ok\":");
    push_bool(out, view.ap_msr_ok);
    out.push_str(",\"fault_tls_ok\":");
    push_bool(out, view.fault_tls_ok);
    out.push_str(",\"svm_tested\":");
    push_bool(out, view.svm_tested);
    out.push_str(",\"svm_tls_ok\":");
    push_bool(out, view.svm_tls_ok);
    out.push_str(",\"svm_note\":\"");
    push_dquote_as_squote(out, view.svm_note);
    out.push_str("\",\"wakes\":{\"ok\":");
    push_bool(out, view.wakes.ok);
    out.push_str(",\"by_interrupt\":");
    push_bool(out, view.wakes.by_interrupt);
    out.push_str(",\"asleep\":");
    push_usize(out, view.wakes.asleep);
    out.push_str(",\"jobs\":");
    push_usize(out, view.wakes.jobs);
    out.push_str(",\"short_jobs\":");
    push_usize(out, view.wakes.short_jobs);
    out.push_str(",\"longest_us\":");
    push_u64(out, view.wakes.longest_us);
    out.push_str(",\"device\":");
    push_usize(out, view.wakes.device);
    out.push_str(",\"spare\":");
    push_usize(out, view.wakes.spare);
    out.push_str(",\"timer_us\":");
    push_u64(out, view.wakes.timer_us);
    out.push_str("},\"active_futex_waiters\":");
    push_usize(out, view.active_futex_waiters);
    out.push_str("}\n");
}

// ============================================================================
// 4. memory_check: Stack-Backed `/esp/<file>` Path Builder
// ============================================================================

/// Fixed-capacity UTF-8 stack buffer holding an `/esp/<file>` path with zero
/// heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EspPathBuf {
    buf: [u8; ESP_PATH_STACK_CAP],
    len: u8,
}

impl EspPathBuf {
    /// Returns the formatted path as a `&str`.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..usize::from(self.len)]).unwrap_or("")
    }

    /// Returns the formatted path byte length.
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` when the path is empty.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Formats `"/esp/{file}"` directly onto the stack when the combined length
/// fits in [`ESP_PATH_STACK_CAP`] bytes. Returns `None` when `file` is too long
/// for the stack buffer so callers can fall back cleanly via [`write_esp_path_into`].
pub fn format_esp_path_stack(file: &str) -> Option<EspPathBuf> {
    const PREFIX: &[u8] = b"/esp/";
    let total = PREFIX.len().checked_add(file.len())?;
    if total > ESP_PATH_STACK_CAP {
        return None;
    }
    let mut buf = [0u8; ESP_PATH_STACK_CAP];
    buf[..PREFIX.len()].copy_from_slice(PREFIX);
    buf[PREFIX.len()..total].copy_from_slice(file.as_bytes());
    Some(EspPathBuf {
        buf,
        len: total as u8,
    })
}

/// Writes `"/esp/{file}"` into a reusable `String` buffer.
pub fn write_esp_path_into(out: &mut String, file: &str) {
    out.clear();
    out.reserve(5 + file.len());
    out.push_str("/esp/");
    out.push_str(file);
}

// ============================================================================
// 5. wifi/regs: AX200 CSR Interrupt, RX MPDU, TX Offload & FH Length Codecs
// ============================================================================

/// Encodes the AX200 Gen2 TX command offload MAC header size field from 16-bit
/// header word count.
pub const fn ax200_tx_cmd_offld_mh_size(hdr_words: u16) -> u16 {
    (hdr_words & AX200_TX_CMD_OFFLD_MH_MASK) << 8
}

/// Decoded Intel AX200 `CSR_INT` register summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ax200CsrIntSummary {
    /// Raw `CSR_INT` register value.
    pub raw: u32,
    /// FH RX interrupt asserted.
    pub fh_rx: bool,
    /// Hardware error interrupt asserted.
    pub hw_err: bool,
    /// Periodic RX timer interrupt asserted.
    pub rx_periodic: bool,
    /// FH TX interrupt asserted.
    pub fh_tx: bool,
    /// Firmware software error interrupt asserted.
    pub sw_err: bool,
    /// RF-kill switch interrupt asserted.
    pub rf_kill: bool,
    /// Software RX interrupt asserted.
    pub sw_rx: bool,
    /// Wakeup interrupt asserted.
    pub wakeup: bool,
    /// ALIVE notification interrupt asserted.
    pub alive: bool,
    /// Unrecognized bits outside the known AX200 interrupt mask.
    pub unknown_bits: u32,
}

impl Ax200CsrIntSummary {
    /// Returns `true` if either a hardware error or firmware SW error fired.
    pub const fn has_fatal_err(&self) -> bool {
        self.hw_err || self.sw_err
    }

    /// Returns `true` if any RX-ring draining interrupt bit is set.
    pub const fn has_rx_work(&self) -> bool {
        self.fh_rx || self.sw_rx || self.rx_periodic
    }
}

/// Decodes an Intel AX200 `CSR_INT` word into structured flags.
pub const fn decode_ax200_csr_int(csr_int: u32) -> Ax200CsrIntSummary {
    let known_mask = AX200_CSR_INT_FH_RX
        | AX200_CSR_INT_HW_ERR
        | AX200_CSR_INT_RX_PERIODIC
        | AX200_CSR_INT_FH_TX
        | AX200_CSR_INT_SW_ERR
        | AX200_CSR_INT_RF_KILL
        | AX200_CSR_INT_SW_RX
        | AX200_CSR_INT_WAKEUP
        | AX200_CSR_INT_ALIVE;
    Ax200CsrIntSummary {
        raw: csr_int,
        fh_rx: (csr_int & AX200_CSR_INT_FH_RX) != 0,
        hw_err: (csr_int & AX200_CSR_INT_HW_ERR) != 0,
        rx_periodic: (csr_int & AX200_CSR_INT_RX_PERIODIC) != 0,
        fh_tx: (csr_int & AX200_CSR_INT_FH_TX) != 0,
        sw_err: (csr_int & AX200_CSR_INT_SW_ERR) != 0,
        rf_kill: (csr_int & AX200_CSR_INT_RF_KILL) != 0,
        sw_rx: (csr_int & AX200_CSR_INT_SW_RX) != 0,
        wakeup: (csr_int & AX200_CSR_INT_WAKEUP) != 0,
        alive: (csr_int & AX200_CSR_INT_ALIVE) != 0,
        unknown_bits: csr_int & !known_mask,
    }
}

/// Encodes a compact AX200 `CSR_INT` JSON diagnostic directly into `out`.
pub fn write_ax200_csr_int_json_into(out: &mut String, csr_int: u32) {
    let s = decode_ax200_csr_int(csr_int);
    out.clear();
    out.push_str("{\"raw\":\"");
    push_hex_u64_prefixed(out, u64::from(s.raw));
    out.push_str("\",\"fh_rx\":");
    push_bool(out, s.fh_rx);
    out.push_str(",\"sw_rx\":");
    push_bool(out, s.sw_rx);
    out.push_str(",\"rx_periodic\":");
    push_bool(out, s.rx_periodic);
    out.push_str(",\"fh_tx\":");
    push_bool(out, s.fh_tx);
    out.push_str(",\"hw_err\":");
    push_bool(out, s.hw_err);
    out.push_str(",\"sw_err\":");
    push_bool(out, s.sw_err);
    out.push_str(",\"rf_kill\":");
    push_bool(out, s.rf_kill);
    out.push_str(",\"wakeup\":");
    push_bool(out, s.wakeup);
    out.push_str(",\"alive\":");
    push_bool(out, s.alive);
    out.push_str(",\"fatal\":");
    push_bool(out, s.has_fatal_err());
    out.push_str(",\"unknown\":\"");
    push_hex_u64_prefixed(out, u64::from(s.unknown_bits));
    out.push_str("\"}");
}

/// Decoded Intel AX200 RX MPDU descriptor status and A-MSDU metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ax200RxMpduStatus {
    /// Hardware CRC check succeeded.
    pub crc_ok: bool,
    /// Receive FIFO did not overrun.
    pub overrun_ok: bool,
    /// Security MIC verified by hardware.
    pub mic_ok: bool,
    /// Frame used hardware CCMP encryption.
    pub ccmp_encrypted: bool,
    /// Hardware decryption completed.
    pub decrypt_done: bool,
    /// Two-byte header alignment pad is present.
    pub padded: bool,
    /// Frame is an A-MSDU aggregate.
    pub is_amsdu: bool,
    /// Subframe index within an A-MSDU aggregate.
    pub amsdu_subframe_idx: u8,
}

impl Ax200RxMpduStatus {
    /// Returns `true` when CRC and FIFO overrun checks passed and any CCMP
    /// encrypted frame completed decryption with a valid MIC.
    pub const fn is_valid_frame(&self) -> bool {
        if !self.crc_ok || !self.overrun_ok {
            return false;
        }
        if self.ccmp_encrypted {
            self.decrypt_done && self.mic_ok
        } else {
            true
        }
    }
}

/// Decodes AX200 `RxMpduDescV1` status, `mac_flags2`, and `amsdu_info` fields.
pub const fn decode_ax200_rx_mpdu_status(
    status: u32,
    mac_flags2: u8,
    amsdu_info: u8,
) -> Ax200RxMpduStatus {
    Ax200RxMpduStatus {
        crc_ok: (status & AX200_RX_MPDU_CRC_OK) != 0,
        overrun_ok: (status & AX200_RX_MPDU_OVERRUN_OK) != 0,
        mic_ok: (status & AX200_RX_MPDU_MIC_OK) != 0,
        ccmp_encrypted: (status & AX200_RX_MPDU_SEC_ENC_MSK) == AX200_RX_MPDU_SEC_CCM_ENC,
        decrypt_done: (status & AX200_RX_MPDU_DEC_DONE) != 0,
        padded: (mac_flags2 & AX200_RX_MPDU_MFLG2_PAD) != 0,
        is_amsdu: (mac_flags2 & AX200_RX_MPDU_MFLG2_AMSDU) != 0,
        amsdu_subframe_idx: amsdu_info & AX200_RX_MPDU_AMSDU_SUBFRAME_MSK,
    }
}

/// Decodes an AX200 FH RX buffer length word, rejecting unwritten sentinel
/// (`0x5555_0000`) and zero-length frames.
pub const fn decode_ax200_fh_rscsr_len(raw: u32) -> Option<usize> {
    if raw == AX200_FH_RSCSR_FRAME_INVALID {
        return None;
    }
    let len = (raw & AX200_FH_RSCSR_FRAME_SIZE_MSK) as usize;
    if len == 0 { None } else { Some(len) }
}

// ============================================================================
// 6. gsp_autostart: Atomic Tri-State Flag Codec & Status JSON
// ============================================================================

/// Decodes an atomic tri-state cache byte (`0 = unknown, 1 = false, 2 = true`).
pub const fn decode_tristate_flag(raw: u8) -> Option<bool> {
    match raw {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// Encodes a boolean into the atomic tri-state cache representation (`1 = false, 2 = true`).
pub const fn encode_tristate_flag(val: bool) -> u8 {
    if val { 2 } else { 1 }
}

/// Diagnostic snapshot for `gsp_autostart` policy state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspAutostartStatusView<'a> {
    /// Current controller phase label (e.g. `"waiting"`, `"ready"`).
    pub phase: &'a str,
    /// Cached `gpu-service` boot-asset probe result.
    pub image_available: Option<bool>,
    /// Cached AMD-Vi IVRS availability probe result.
    pub ivrs_available: Option<bool>,
    /// Whether the native GSP crash mark was observed on the ESP.
    pub crash_mark_present: bool,
}

/// Encodes a `gsp_autostart` diagnostic JSON object directly into `out`.
pub fn write_gsp_autostart_status_json_into(out: &mut String, view: &GspAutostartStatusView<'_>) {
    out.clear();
    out.push_str("{\"phase\":\"");
    push_dquote_as_squote(out, view.phase);
    out.push_str("\",\"image_available\":");
    match view.image_available {
        Some(v) => push_bool(out, v),
        None => out.push_str("null"),
    }
    out.push_str(",\"ivrs_available\":");
    match view.ivrs_available {
        Some(v) => push_bool(out, v),
        None => out.push_str("null"),
    }
    out.push_str(",\"crash_mark_present\":");
    push_bool(out, view.crash_mark_present);
    out.push('}');
}

// ============================================================================
// 7. nvme/background: Admin Log & Page-Aligned Transfer Validation
// ============================================================================

/// Validates an NVMe Admin `Get Log Page` transfer length in bytes.
pub const fn validate_nvme_admin_log_len(len: usize, max_bytes: usize) -> Result<(), &'static str> {
    if len == 0 || len > max_bytes || !len.is_multiple_of(4) {
        return Err("invalid NVMe admin log length");
    }
    Ok(())
}

/// Encodes NVMe Admin `Get Log Page` `CDW10` (`NUMDL` in bits 31..16, `LID` in bits 7..0),
/// returning `None` for invalid/unaligned byte lengths.
pub const fn nvme_admin_get_log_cdw10(lid: u8, len: usize, max_bytes: usize) -> Option<u32> {
    if len == 0 || len > max_bytes || !len.is_multiple_of(4) {
        return None;
    }
    let dwords_minus_one = (len / 4) - 1;
    if dwords_minus_one > (u16::MAX as usize) {
        return None;
    }
    Some(((dwords_minus_one as u32) << 16) | (lid as u32))
}

/// Validates a dedicated-volume NVMe background page transfer and returns the
/// page-aligned per-command chunk size in bytes.
pub const fn validate_nvme_page_transfer(
    sector: usize,
    offset: usize,
    data_len: usize,
    max_xfer_bytes: usize,
) -> Result<usize, &'static str> {
    if !matches!(sector, 512 | 4096)
        || !offset.is_multiple_of(NVME_BG_PAGE_BYTES)
        || data_len == 0
        || !data_len.is_multiple_of(NVME_BG_PAGE_BYTES)
    {
        return Err("invalid NVMe page range");
    }
    let capped = if max_xfer_bytes < NVME_BG_MAX_CHUNK_BYTES {
        max_xfer_bytes
    } else {
        NVME_BG_MAX_CHUNK_BYTES
    };
    let chunk = (capped / NVME_BG_PAGE_BYTES) * NVME_BG_PAGE_BYTES;
    if chunk == 0 {
        return Err("invalid NVMe transfer limit");
    }
    Ok(chunk)
}

/// Returns `true` when an in-flight NVMe I/O command has elapsed at least
/// `slow_limit_ns` nanoseconds.
pub const fn nvme_io_is_slow(started_ns: u64, now_ns: u64, slow_limit_ns: u64) -> bool {
    now_ns.saturating_sub(started_ns) >= slow_limit_ns
}

// ============================================================================
// 8. hw_watchdog: Status Projection, S3 Re-Arm Decision & JSON Encoder
// ============================================================================

/// Pure-safe hardware watchdog status projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HwWatchdogStatusView {
    /// Hardware watchdog driver kind (`"i6300esb"`, `"acpi-wdat"`, or `"none"`).
    pub kind: &'static str,
    /// PCI `(bus, device, function)` tuple when a PCI-backed hardware device is bound.
    pub bdf: Option<(u8, u8, u8)>,
    /// Whether the hardware timer is currently armed.
    pub armed: bool,
    /// Whether the previous boot ended via hardware watchdog timeout.
    pub fired_prev: bool,
    /// Hardware timer timeout in seconds.
    pub hw_timeout_secs: u32,
    /// Effective active policy timeout in seconds.
    pub active_timeout_secs: u32,
    /// Explicit unattended ESP watchdog timeout in seconds.
    pub explicit_timeout_secs: u32,
    /// Active Slot B trial timeout in seconds (`0` when no trial is active).
    pub trial_timeout_secs: u32,
    /// Cumulative watchdog pet count since boot.
    pub pets: u64,
}

/// Raw kernel watchdog state passed to [`project_hw_watchdog_status`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HwWatchdogStateSnapshot {
    /// PCI `(bus, device, function)` tuple when a PCI-backed hardware device is bound.
    pub bdf: Option<(u8, u8, u8)>,
    /// Whether the hardware timer is currently armed.
    pub armed: bool,
    /// Whether the previous boot ended via hardware watchdog timeout.
    pub fired_prev: bool,
    /// Hardware timer timeout in seconds.
    pub hw_timeout_secs: u32,
    /// Effective active policy timeout in seconds.
    pub active_timeout_secs: u32,
    /// Explicit unattended ESP watchdog timeout in seconds.
    pub explicit_timeout_secs: u32,
    /// Active Slot B trial timeout in seconds (`0` when no trial is active).
    pub trial_timeout_secs: u32,
    /// Cumulative watchdog pet count since boot.
    pub pets: u64,
}

/// Projects kernel watchdog state into a [`HwWatchdogStatusView`] using an explicit
/// hardware driver `kind` (`Some("i6300esb")`, `Some("acpi-wdat")`, or `None`), masking
/// device-backed fields to inactive defaults when no hardware device is present.
pub const fn project_hw_watchdog_status_with_kind(
    kind: Option<&'static str>,
    snapshot: &HwWatchdogStateSnapshot,
) -> HwWatchdogStatusView {
    match kind {
        Some(driver_kind) => HwWatchdogStatusView {
            kind: driver_kind,
            bdf: snapshot.bdf,
            armed: snapshot.armed,
            fired_prev: snapshot.fired_prev,
            hw_timeout_secs: snapshot.hw_timeout_secs,
            active_timeout_secs: snapshot.active_timeout_secs,
            explicit_timeout_secs: snapshot.explicit_timeout_secs,
            trial_timeout_secs: snapshot.trial_timeout_secs,
            pets: snapshot.pets,
        },
        None => HwWatchdogStatusView {
            kind: "none",
            bdf: None,
            armed: false,
            fired_prev: false,
            hw_timeout_secs: 0,
            active_timeout_secs: snapshot.active_timeout_secs,
            explicit_timeout_secs: snapshot.explicit_timeout_secs,
            trial_timeout_secs: snapshot.trial_timeout_secs,
            pets: 0,
        },
    }
}

/// Projects kernel watchdog state into a [`HwWatchdogStatusView`], masking
/// device-backed fields to inactive defaults when no PCI hardware device is present.
pub const fn project_hw_watchdog_status(
    snapshot: &HwWatchdogStateSnapshot,
) -> HwWatchdogStatusView {
    project_hw_watchdog_status_with_kind(
        if snapshot.bdf.is_some() {
            Some("i6300esb")
        } else {
            None
        },
        snapshot,
    )
}

/// Returns `true` when `hw_watchdog::resume_after_s3` must re-arm and pet the
/// hardware timer upon exiting ACPI S3 sleep.
pub const fn should_rearm_watchdog_after_s3(
    suspended_armed: bool,
    armed: bool,
    effective_secs: u32,
) -> bool {
    (suspended_armed || armed) && effective_secs > 0
}

/// Encodes a [`HwWatchdogStatusView`] as compact JSON directly into `out`.
pub fn write_hw_watchdog_status_json_into(out: &mut String, status: &HwWatchdogStatusView) {
    out.clear();
    out.push_str("{\"kind\":\"");
    out.push_str(status.kind);
    out.push_str("\",\"bdf\":");
    match status.bdf {
        Some((bus, dev, func)) => {
            out.push('"');
            push_hex_u8_2(out, bus);
            out.push(':');
            push_hex_u8_2(out, dev);
            out.push('.');
            push_u64(out, u64::from(func));
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"armed\":");
    push_bool(out, status.armed);
    out.push_str(",\"fired_prev\":");
    push_bool(out, status.fired_prev);
    out.push_str(",\"hw_timeout_secs\":");
    push_u64(out, u64::from(status.hw_timeout_secs));
    out.push_str(",\"active_timeout_secs\":");
    push_u64(out, u64::from(status.active_timeout_secs));
    out.push_str(",\"explicit_timeout_secs\":");
    push_u64(out, u64::from(status.explicit_timeout_secs));
    out.push_str(",\"trial_timeout_secs\":");
    push_u64(out, u64::from(status.trial_timeout_secs));
    out.push_str(",\"pets\":");
    push_u64(out, status.pets);
    out.push('}');
}
