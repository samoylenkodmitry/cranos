#![forbid(unsafe_code)]
//! Pure-safe (`#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`) zero-allocation hot-path helpers
//! shared between `cranos-kernel` and host integration tests across three kernel subsystems:
//! 1. Persistent system configuration errors and container share paths (`system_config.rs`)
//! 2. UEFI / Windows vCPU core policy and canonical zero-DOM `/vm/uefi/status` `processors` JSON
//!    streaming (`svm_uefi/processors.rs`)
//! 3. Stored Windows base lifecycle message formatting and inline stack text snapshot
//!    (`svm_uefi/windows_base.rs`)

use alloc::string::String;
use core::fmt;

use crate::openai_sse::{push_json_escape_strict, push_u64_dec};
use crate::windows_container::CORES_FOR_MORE;

#[inline]
fn ensure_spare(out: &mut String, additional: usize) {
    if out.capacity() - out.len() < additional {
        out.reserve(additional);
    }
}

#[inline]
fn push_fmt_u64<W: fmt::Write>(out: &mut W, mut val: u64) -> fmt::Result {
    if val == 0 {
        return out.write_str("0");
    }
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    while val > 0 {
        i -= 1;
        buf[i] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    let s = core::str::from_utf8(&buf[i..]).map_err(|_| fmt::Error)?;
    out.write_str(s)
}

#[inline]
fn push_fmt_opt_usize<W: fmt::Write>(out: &mut W, val: Option<usize>) -> fmt::Result {
    match val {
        Some(n) => push_fmt_u64(out, n as u64),
        None => out.write_str("null"),
    }
}

fn push_fmt_json_escaped<W: fmt::Write>(out: &mut W, s: &str) -> fmt::Result {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let rep: Option<&str> = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x08 => Some("\\b"),
            0x0C => Some("\\f"),
            0..=0x1F => {
                if start < i {
                    out.write_str(&s[start..i])?;
                }
                let seq = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0F) as usize],
                ];
                let hex_str = core::str::from_utf8(&seq).map_err(|_| fmt::Error)?;
                out.write_str(hex_str)?;
                start = i + 1;
                i += 1;
                continue;
            }
            _ => None,
        };
        if let Some(esc) = rep {
            if start < i {
                out.write_str(&s[start..i])?;
            }
            out.write_str(esc)?;
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        out.write_str(&s[start..])?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. System Config Error & Share Path Builders (`system_config.rs`)
// ---------------------------------------------------------------------------

/// Writes `"the boot disk did not take the settings file ({err})"` directly into `out`.
#[inline]
pub fn write_boot_disk_settings_err_into(out: &mut String, err: &str) {
    const PREFIX: &str = "the boot disk did not take the settings file (";
    out.clear();
    ensure_spare(out, PREFIX.len() + err.len() + 1);
    out.push_str(PREFIX);
    out.push_str(err);
    out.push(')');
}

/// Formats `"the boot disk did not take the settings file ({err})"` in one allocation.
#[inline]
pub fn format_boot_disk_settings_err(err: &str) -> String {
    let mut out = String::new();
    write_boot_disk_settings_err_into(&mut out, err);
    out
}

/// Formats `"The app is saved. Its place in the dock and its startup choice are not: {err}"`
/// directly into `out`.
#[inline]
pub fn write_saved_app_dock_err_into(out: &mut String, err: &str) {
    const PREFIX: &str = "The app is saved. Its place in the dock and its startup choice are not: ";
    out.clear();
    ensure_spare(out, PREFIX.len() + err.len());
    out.push_str(PREFIX);
    out.push_str(err);
}

/// Formats the dock-save follow-up error message in one allocation.
#[inline]
pub fn format_saved_app_dock_err(err: &str) -> String {
    let mut out = String::new();
    write_saved_app_dock_err_into(&mut out, err);
    out
}

/// Writes `"vol{volume}:/home"` into reusable `out` without `core::fmt`.
#[inline]
pub fn write_vol_home_dir_into(out: &mut String, volume: usize) {
    out.clear();
    ensure_spare(out, 3 + 20 + 6);
    out.push_str("vol");
    push_u64_dec(out, volume as u64);
    out.push_str(":/home");
}

/// Formats a container home mount alias (`"home"` for index `1`, `"home{n}"` otherwise).
#[inline]
pub fn format_home_share_alias(homes: usize) -> String {
    if homes == 1 {
        return String::from("home");
    }
    let mut out = String::with_capacity(24);
    out.push_str("home");
    push_u64_dec(&mut out, homes as u64);
    out
}

/// Formats `"/vol{volume}/home/{name}"` in a single exact-capacity allocation.
#[inline]
pub fn format_vol_home_mount_path(volume: usize, name: &str) -> String {
    let mut out = String::with_capacity(11 + 20 + name.len());
    out.push_str("/vol");
    push_u64_dec(&mut out, volume as u64);
    out.push_str("/home/");
    out.push_str(name);
    out
}

/// Formats `"{prefix}{index}"` in a single exact-capacity allocation.
#[inline]
pub fn format_indexed_mount_name(prefix: &str, index: usize) -> String {
    let mut out = String::with_capacity(prefix.len() + 20);
    out.push_str(prefix);
    push_u64_dec(&mut out, index as u64);
    out
}

/// Formats `"/{prefix}{index}"` in a single exact-capacity allocation.
#[inline]
pub fn format_indexed_mount_path(prefix: &str, index: usize) -> String {
    let mut out = String::with_capacity(1 + prefix.len() + 20);
    out.push('/');
    out.push_str(prefix);
    push_u64_dec(&mut out, index as u64);
    out
}

// ---------------------------------------------------------------------------
// 2. UEFI Processors Core Policy & Zero-DOM Status JSON (`processors.rs`)
// ---------------------------------------------------------------------------

/// Computes the effective Windows vCPU count from `wanted` and `guest_aps` with zero allocations.
#[inline]
pub const fn windows_processor_count_for_cores(wanted: usize, guest_aps: usize) -> usize {
    if wanted > 1 && guest_aps < CORES_FOR_MORE {
        1
    } else {
        wanted
    }
}

/// Streams the exact `windows_container::too_few_cores(wanted, cores)` diagnostic text into `out`
/// when `wanted > 1 && cores < CORES_FOR_MORE` with zero intermediate allocations.
#[inline]
pub fn write_too_few_cores_reason<W: fmt::Write>(
    out: &mut W,
    wanted: usize,
    cores: usize,
) -> fmt::Result {
    if !(wanted > 1 && cores < CORES_FOR_MORE) {
        return Ok(());
    }
    out.write_str("this computer has ")?;
    match cores {
        0 => out.write_str("no core")?,
        1 => out.write_str("one core")?,
        n => {
            push_fmt_u64(out, n as u64)?;
            out.write_str(" cores")?;
        }
    }
    out.write_str(" for containers, so Windows gets one processor and not ")?;
    push_fmt_u64(out, wanted as u64)
}

/// Formats the `too_few_cores` message only when cores are insufficient (single allocation).
#[inline]
pub fn format_too_few_cores_reason(wanted: usize, cores: usize) -> Option<String> {
    if !(wanted > 1 && cores < CORES_FOR_MORE) {
        return None;
    }
    let mut out = String::with_capacity(96);
    let _ = write_too_few_cores_reason(&mut out, wanted, cores);
    Some(out)
}

/// Stack-inline small string snapshot avoiding heap allocation for short strings up to `N` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineSmallText<const N: usize> {
    buf: [u8; N],
    len: usize,
    overflow: Option<String>,
}

impl<const N: usize> Default for InlineSmallText<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> InlineSmallText<N> {
    /// Creates an empty inline-first string buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
            overflow: None,
        }
    }

    /// Captures `text` inline on the stack when `text.len() <= N`, spilling to `String` otherwise.
    #[inline]
    pub fn from_str_slice(text: &str) -> Self {
        let mut out = Self::new();
        out.set(text);
        out
    }

    /// Replaces the stored text with `text`.
    #[inline]
    pub fn set(&mut self, text: &str) {
        let bytes = text.as_bytes();
        if bytes.len() <= N {
            self.buf[..bytes.len()].copy_from_slice(bytes);
            self.len = bytes.len();
            self.overflow = None;
        } else {
            self.len = 0;
            self.overflow = Some(String::from(text));
        }
    }

    /// Returns the stored string slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        if let Some(ref s) = self.overflow {
            s.as_str()
        } else {
            core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
        }
    }
}

/// Borrowed snapshot of all fields serialized under `"processors"` in `GET /vm/uefi/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UefiProcessorsStatusView<'a> {
    /// Currently running guest vCPU count (`None` when stopped).
    pub count: Option<usize>,
    /// Processor count recorded inside the stored Windows copy.
    pub stored: Option<usize>,
    /// Configured processor setting from `system_config`.
    pub setting: usize,
    /// Effective processor count for the next start.
    pub next: usize,
    /// Available host guest AP count for inline `too_few_cores` formatting.
    pub guest_aps: usize,
    /// Status string of the last Windows base preparation run.
    pub preparation: &'a str,
    /// Total cross-vCPU guest lock waits observed.
    pub lock_waits: u64,
    /// Cumulative lock wait microseconds.
    pub lock_wait_us: u64,
    /// Longest single lock wait in microseconds.
    pub longest_lock_wait_us: u64,
}

/// Streams the canonical alphabetical-key `"processors"` JSON object into any `fmt::Write` target,
/// matching `serde_json::json!({...}).to_string()` byte-for-byte with zero DOM allocations.
pub fn write_uefi_processors_status_json_fmt<W: fmt::Write>(
    out: &mut W,
    view: &UefiProcessorsStatusView<'_>,
) -> fmt::Result {
    out.write_str("{\"count\":")?;
    push_fmt_opt_usize(out, view.count)?;
    out.write_str(",\"lock_wait_us\":")?;
    push_fmt_u64(out, view.lock_wait_us)?;
    out.write_str(",\"lock_waits\":")?;
    push_fmt_u64(out, view.lock_waits)?;
    out.write_str(",\"longest_lock_wait_us\":")?;
    push_fmt_u64(out, view.longest_lock_wait_us)?;
    out.write_str(",\"next\":")?;
    push_fmt_u64(out, view.next as u64)?;
    out.write_str(",\"preparation\":\"")?;
    push_fmt_json_escaped(out, view.preparation)?;
    out.write_str("\",\"setting\":")?;
    push_fmt_u64(out, view.setting as u64)?;
    out.write_str(",\"stored\":")?;
    push_fmt_opt_usize(out, view.stored)?;
    out.write_str(",\"too_few_cores\":\"")?;
    write_too_few_cores_reason(out, view.setting, view.guest_aps)?;
    out.write_str("\"}")
}

/// Streams the canonical alphabetical-key `"processors"` JSON object directly into reusable `out`.
pub fn write_uefi_processors_status_json_into(
    out: &mut String,
    view: &UefiProcessorsStatusView<'_>,
) {
    out.clear();
    ensure_spare(out, 220 + view.preparation.len());
    out.push_str("{\"count\":");
    match view.count {
        Some(n) => push_u64_dec(out, n as u64),
        None => out.push_str("null"),
    }
    out.push_str(",\"lock_wait_us\":");
    push_u64_dec(out, view.lock_wait_us);
    out.push_str(",\"lock_waits\":");
    push_u64_dec(out, view.lock_waits);
    out.push_str(",\"longest_lock_wait_us\":");
    push_u64_dec(out, view.longest_lock_wait_us);
    out.push_str(",\"next\":");
    push_u64_dec(out, view.next as u64);
    out.push_str(",\"preparation\":\"");
    push_json_escape_strict(out, view.preparation);
    out.push_str("\",\"setting\":");
    push_u64_dec(out, view.setting as u64);
    out.push_str(",\"stored\":");
    match view.stored {
        Some(n) => push_u64_dec(out, n as u64),
        None => out.push_str("null"),
    }
    out.push_str(",\"too_few_cores\":\"");
    let _ = write_too_few_cores_reason(out, view.setting, view.guest_aps);
    out.push_str("\"}");
}

// ---------------------------------------------------------------------------
// 3. Stored Windows Base Error Formatters (`windows_base.rs`)
// ---------------------------------------------------------------------------

/// Writes `"Windows ended before it was ready: {why}"` directly into `out`.
#[inline]
pub fn write_windows_ended_before_ready_into(out: &mut String, why: &str) {
    const PREFIX: &str = "Windows ended before it was ready: ";
    out.clear();
    ensure_spare(out, PREFIX.len() + why.len());
    out.push_str(PREFIX);
    out.push_str(why);
}

/// Formats `"Windows ended before it was ready: {why}"` in one exact-capacity allocation.
#[inline]
pub fn format_windows_ended_before_ready(why: &str) -> String {
    let mut out = String::new();
    write_windows_ended_before_ready_into(&mut out, why);
    out
}
