//! Cross-reboot crash log persistence to `\EFI\cranos\LASTCRASH.TXT`.
//!
//! Captures Rust panics and fatal CPU exceptions together with the tail of the kernel log ring
//! so an offline self-bootstrapping agent can diagnose a failed Slot B trial after rollback.

use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::openai_sse::push_u64_dec;

use crate::boot_slots;
use crate::cpu;
use crate::fat32;
use crate::serial;

const CRASH_PATH: &str = "/esp/EFI/cranos/LASTCRASH.TXT";
const MAX_SERIAL_TAIL: usize = 12 * 1024;
const MAX_READ_BYTES: usize = 24 * 1024;

static WRITING: AtomicBool = AtomicBool::new(false);

/// Persists `summary` plus the trailing kernel ring buffer once per crash (re-entrancy safe).
pub fn record(summary: &str) {
    if WRITING.swap(true, Ordering::AcqRel) {
        return;
    }
    let tail = serial::recent_logs(MAX_SERIAL_TAIL);
    let uptime_ms = cpu::now_nanos() / 1_000_000;
    let slot = boot_slots::active_slot_label();
    let mut report = String::with_capacity(64 + slot.len() + summary.len() + tail.len());
    report.push_str("slot=");
    report.push_str(slot);
    report.push_str(" uptime_ms=");
    push_u64_dec(&mut report, uptime_ms);
    report.push('\n');
    report.push_str(summary);
    report.push_str("\n--- serial tail ---\n");
    report.push_str(&tail);
    report.push('\n');
    let _ = fat32::write_after_fault(CRASH_PATH, report.as_bytes());
}

/// Reads the persisted crash report from the previous failed boot, if present.
pub fn read_last() -> String {
    match fat32::read_file(CRASH_PATH, MAX_READ_BYTES) {
        Ok(bytes) if !bytes.is_empty() => String::from_utf8_lossy(&bytes).into_owned(),
        Ok(_) => String::from("no recorded crash report"),
        Err(_) => String::from("no recorded crash report at /esp/EFI/cranos/LASTCRASH.TXT"),
    }
}
