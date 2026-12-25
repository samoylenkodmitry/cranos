//! Bounded line ring and alert filter for the GPU-service micro-VM's serial console (`ttyS0`).
//!
//! Captures recent kernel log lines (such as `NVRM: Xid` MMU faults and `cranos_pfnmap` errors)
//! while the service is running so CranOS can surface faults immediately in its kernel log and
//! `/gpu/probe` without tearing down the service VM.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

/// Maximum number of recent completed serial lines kept in memory.
pub const MAX_RECENT_LINES: usize = 32;
/// Maximum byte length of one captured serial line before truncation.
pub const MAX_LINE_BYTES: usize = 256;
/// Maximum alert lines echoed per service start to prevent runaway log storms.
pub const MAX_ALERT_ECHOES: usize = 64;

const ALERT_MARKERS: [&str; 10] = [
    "NVRM: Xid",
    "Xid (",
    "NVRM: GPU",
    "NVRM: RmInitAdapter",
    "cranos_pfnmap",
    "BUG:",
    "Oops:",
    "Call Trace:",
    "Kernel panic",
    "kernel panic",
];

/// Returns `true` when a GPU-service Linux console line reports an Xid fault, driver failure,
/// `cranos_pfnmap` error, or kernel oops that should be echoed immediately to the CranOS log.
pub fn is_alert_line(line: &str) -> bool {
    ALERT_MARKERS.iter().any(|marker| line.contains(marker))
}

/// Bounded serial line accumulator for the GPU-service micro-VM.
pub struct ServiceSerialRing {
    lines: VecDeque<String>,
    pending: String,
    truncated: bool,
    echoed: usize,
}

impl Default for ServiceSerialRing {
    fn default() -> Self {
        Self::new()
    }
}

impl ServiceSerialRing {
    /// Creates an empty serial ring.
    pub const fn new() -> Self {
        Self {
            lines: VecDeque::new(),
            pending: String::new(),
            truncated: false,
            echoed: 0,
        }
    }

    /// Clears all buffered lines and resets the per-boot alert echo budget.
    pub fn reset(&mut self) {
        self.lines.clear();
        self.pending.clear();
        self.truncated = false;
        self.echoed = 0;
    }

    /// Feeds raw UART output bytes and appends any alert lines that should be echoed immediately.
    pub fn push_bytes(&mut self, bytes: &[u8], alerts_out: &mut Vec<String>) {
        for &b in bytes {
            if b == b'\r' {
                continue;
            }
            if b == b'\n' {
                self.finish_line(alerts_out);
                continue;
            }
            if self.truncated {
                continue;
            }
            let ch = if b == b'\t' {
                ' '
            } else if (0x20..=0x7E).contains(&b) {
                b as char
            } else {
                continue;
            };
            if self.pending.len() >= MAX_LINE_BYTES {
                self.truncated = true;
            } else {
                self.pending.push(ch);
            }
        }
    }

    /// Returns a snapshot of the most recent console lines (oldest first), including any
    /// non-empty partial line buffered at the tail so late fault output is never hidden before `\n`.
    pub fn recent_lines(&self) -> Vec<String> {
        let mut out: Vec<String> = self.lines.iter().cloned().collect();
        let pending = self.pending.trim();
        if !pending.is_empty() {
            if out.len() >= MAX_RECENT_LINES {
                out.remove(0);
            }
            out.push(String::from(pending));
        }
        out
    }

    fn finish_line(&mut self, alerts_out: &mut Vec<String>) {
        self.truncated = false;
        let trimmed = self.pending.trim();
        if trimmed.is_empty() {
            self.pending.clear();
            return;
        }
        let line = String::from(trimmed);
        self.pending.clear();
        if self.lines.len() >= MAX_RECENT_LINES {
            self.lines.pop_front();
        }
        if is_alert_line(&line) && self.echoed < MAX_ALERT_ECHOES {
            self.echoed += 1;
            alerts_out.push(line.clone());
        }
        self.lines.push_back(line);
    }
}
