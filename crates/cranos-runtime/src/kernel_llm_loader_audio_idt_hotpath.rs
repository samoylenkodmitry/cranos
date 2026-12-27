#![forbid(unsafe_code)]
//! Pure-safe, non-clearing hot-path formatters, streaming SHA-256 hasher, and capacity planners
//! for Stream 314's 8 kernel target modules (`nvgpu_llm`, `model_loader`, `vr_menu`,
//! `old_memory`, `local_time`, `audio`, `idt`, and `svm_uefi::stored`).

use alloc::string::String;
use sha2::{Digest, Sha256};

use crate::openai_sse::push_u64_dec;
use crate::time_zone::{ClockStyle, DateTime};

#[inline]
fn push_u8_2d(out: &mut String, v: u8) {
    let bytes = [b'0' + (v / 10) % 10, b'0' + (v % 10)];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

#[inline]
fn append_clock_time_into(clock: ClockStyle, at: &DateTime, out: &mut String) {
    match clock {
        ClockStyle::Hours24 => {
            push_u8_2d(out, at.hour);
            out.push(':');
            push_u8_2d(out, at.minute);
        }
        ClockStyle::Hours12 => {
            let hour = if at.hour.is_multiple_of(12) {
                12
            } else {
                at.hour % 12
            };
            push_u64_dec(out, u64::from(hour));
            out.push(':');
            push_u8_2d(out, at.minute);
            out.push_str(if at.hour < 12 { " AM" } else { " PM" });
        }
    }
}

// ============================================================================
// 1. nvgpu_llm.rs (Dense Q8_0 Validation & VRAM Shortfall Formatters)
// ============================================================================

/// Appends `"invalid Q8_0 byte length {raw_len}"` directly onto `out` without `core::fmt` or
/// clearing existing contents.
#[inline]
pub fn append_invalid_q8_len_err_into(raw_len: usize, out: &mut String) {
    out.push_str("invalid Q8_0 byte length ");
    push_u64_dec(out, raw_len as u64);
}

/// Appends `"model needs ~{need_mib} MiB VRAM, only {free_mib} MiB free (ui_reserve={ui_reserve_mib}MiB)"`
/// directly onto `out` without `core::fmt` or clearing existing contents.
#[inline]
pub fn append_vram_shortfall_err_into(
    need_mib: u64,
    free_mib: u64,
    ui_reserve_mib: u64,
    out: &mut String,
) {
    out.push_str("model needs ~");
    push_u64_dec(out, need_mib);
    out.push_str(" MiB VRAM, only ");
    push_u64_dec(out, free_mib);
    out.push_str(" MiB free (ui_reserve=");
    push_u64_dec(out, ui_reserve_mib);
    out.push_str("MiB)");
}

// ============================================================================
// 2. local_time.rs (Zero-Intermediate-String Source Text Formatter)
// ============================================================================

/// Appends the formatted settings time-source description directly onto `out` without `core::fmt`,
/// temporary heap strings, or clearing existing contents.
pub fn append_local_time_source_text_into(
    on: bool,
    servers: bool,
    answer_local: Option<&DateTime>,
    clock: ClockStyle,
    out: &mut String,
) {
    match (on && servers, answer_local) {
        (true, Some(dt)) => {
            out.push_str("Time from the network, last at ");
            append_clock_time_into(clock, dt, out);
        }
        (true, None) => {
            out.push_str("Time from the clock of the computer, no answer yet");
        }
        (false, Some(dt)) => {
            out.push_str("CranOS asks no time server. The last answer came at ");
            append_clock_time_into(clock, dt, out);
            out.push('.');
        }
        (false, None) if on => {
            out.push_str(
                "Time from the clock of the computer. The file NET.CFG turns the time servers off.",
            );
        }
        (false, None) => {
            out.push_str("Time from the clock of the computer");
        }
    }
}

// ============================================================================
// 3. svm_uefi/stored.rs (Zero-Alloc Streaming SHA-256)
// ============================================================================

/// Incremental pure-safe SHA-256 accumulator eliminating giant concatenated `Vec<u8>` buffers
/// when fingerprinting stored Windows disks and snapshot chunks.
#[derive(Clone, Debug)]
pub struct WinSnapshotSha256(Sha256);

impl Default for WinSnapshotSha256 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl WinSnapshotSha256 {
    /// Initializes an empty SHA-256 digest state with zero heap allocations.
    #[inline]
    pub fn new() -> Self {
        Self(Sha256::new())
    }

    /// Feeds `bytes` into the running SHA-256 digest with zero heap allocations.
    #[inline]
    pub fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    /// Finalizes and returns the 32-byte SHA-256 digest.
    #[inline]
    pub fn finalize(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

// ============================================================================
// 4. vr_menu.rs (Menu JSON Buffer Capacity Sizing)
// ============================================================================

/// Computes initial `Vec<u8>` buffer capacity for `vr_menu::build_menu_json` to avoid repeated
/// geometric buffer doublings in `serde_json::to_writer`.
#[inline]
pub const fn vr_menu_json_buffer_cap(
    has_pending_approval: bool,
    games_len: usize,
    windows_len: usize,
) -> usize {
    4096usize
        .saturating_add(games_len.saturating_mul(192))
        .saturating_add(windows_len.saturating_mul(160))
        .saturating_add(if has_pending_approval { 1024 } else { 0 })
}
