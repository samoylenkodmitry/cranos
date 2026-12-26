//! Bounded line ring and alert filter for the GPU-service micro-VM's serial console (`ttyS0`).
//!
//! Captures recent kernel log lines (such as `NVRM: Xid` MMU faults and `cranos_pfnmap` errors)
//! while the service is running so CranOS can surface faults immediately in its kernel log and
//! `/gpu/probe` without tearing down the service VM.

use crate::acpi_fields::find_byte;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

/// Maximum number of recent completed serial lines kept in memory.
pub const MAX_RECENT_LINES: usize = 32;
/// Maximum byte length of one captured serial line before truncation.
pub const MAX_LINE_BYTES: usize = 256;
/// Maximum alert lines echoed per service start to prevent runaway log storms.
pub const MAX_ALERT_ECHOES: usize = 64;

/// Returns `true` when a GPU-service Linux console line reports an Xid fault, driver failure,
/// `cranos_pfnmap` error, or kernel oops that should be echoed immediately to the CranOS log.
pub fn is_alert_line(line: &str) -> bool {
    let bytes = line.as_bytes();
    if bytes.len() < 4 {
        return false;
    }
    let limit = bytes.len() - 4;
    for i in 0..=limit {
        let rest = &bytes[i..];
        let matched = match bytes[i] {
            b'N' => {
                rest.starts_with(b"NVRM: ")
                    && (rest[6..].starts_with(b"Xid")
                        || rest[6..].starts_with(b"GPU")
                        || rest[6..].starts_with(b"RmInitAdapter"))
            }
            b'X' => rest.starts_with(b"Xid ("),
            b'c' => rest.starts_with(b"cranos_pfnmap"),
            b'B' => rest.starts_with(b"BUG:"),
            b'O' => rest.starts_with(b"Oops:"),
            b'C' => rest.starts_with(b"Call Trace:"),
            b'K' | b'k' => rest.get(1..12) == Some(b"ernel panic".as_slice()),
            _ => false,
        };
        if matched {
            return true;
        }
    }
    false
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

    #[inline]
    fn reserve_pending(&mut self) {
        if self.pending.capacity() < MAX_LINE_BYTES {
            self.pending.reserve(MAX_LINE_BYTES - self.pending.len());
        }
    }

    /// Feeds raw UART output bytes and passes each alert `&str` to `on_alert` with zero extra allocations.
    pub fn push_bytes_with(&mut self, bytes: &[u8], mut on_alert: impl FnMut(&str)) {
        let mut i = 0usize;
        while i < bytes.len() {
            if self.truncated {
                if let Some(nl) = find_byte(&bytes[i..], b'\n') {
                    i += nl;
                    self.finish_line_with(&mut on_alert);
                    i += 1;
                    continue;
                }
                break;
            }
            let b = bytes[i];
            if (0x20..=0x7E).contains(&b) {
                let rem = MAX_LINE_BYTES - self.pending.len();
                if rem == 0 {
                    self.truncated = true;
                    i += 1;
                    continue;
                }
                let start = i;
                let max_end = bytes.len().min(start + rem);
                let mut end = start + 1;
                while end < max_end && (0x20..=0x7E).contains(&bytes[end]) {
                    end += 1;
                }
                self.reserve_pending();
                if let Ok(chunk) = core::str::from_utf8(&bytes[start..end]) {
                    self.pending.push_str(chunk);
                }
                i = end;
                continue;
            }
            match b {
                b'\r' => {}
                b'\n' => self.finish_line_with(&mut on_alert),
                b'\t' => {
                    if self.pending.len() >= MAX_LINE_BYTES {
                        self.truncated = true;
                    } else {
                        self.reserve_pending();
                        self.pending.push(' ');
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }

    /// Feeds raw UART output bytes and appends any alert lines that should be echoed immediately.
    pub fn push_bytes(&mut self, bytes: &[u8], alerts_out: &mut Vec<String>) {
        self.push_bytes_with(bytes, |line| alerts_out.push(String::from(line)));
    }

    /// Visits the most recent console lines (oldest first), including any partial tail line, with zero allocations.
    pub fn visit_recent_lines(&self, mut f: impl FnMut(&str)) {
        let pending = self.pending.trim();
        let skip_first = !pending.is_empty() && self.lines.len() >= MAX_RECENT_LINES;
        let start = usize::from(skip_first);
        for line in self.lines.iter().skip(start) {
            f(line.as_str());
        }
        if !pending.is_empty() {
            f(pending);
        }
    }

    /// Writes a snapshot of the most recent console lines into `out`, reusing existing `String` slot buffers.
    pub fn recent_lines_into(&self, out: &mut Vec<String>) {
        let mut written = 0usize;
        self.visit_recent_lines(|line| {
            if let Some(slot) = out.get_mut(written) {
                slot.clear();
                slot.push_str(line);
            } else {
                let mut slot = String::with_capacity(MAX_LINE_BYTES);
                slot.push_str(line);
                out.push(slot);
            }
            written += 1;
        });
        out.truncate(written);
    }

    /// Returns a snapshot of the most recent console lines (oldest first), including any
    /// non-empty partial line buffered at the tail so late fault output is never hidden before `\n`.
    pub fn recent_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        self.visit_recent_lines(|line| out.push(String::from(line)));
        out
    }

    fn finish_line_with(&mut self, on_alert: &mut impl FnMut(&str)) {
        self.truncated = false;
        let trimmed = self.pending.trim();
        if trimmed.is_empty() {
            self.pending.clear();
            return;
        }
        let line = if self.lines.len() >= MAX_RECENT_LINES
            && let Some(mut reused) = self.lines.pop_front()
        {
            reused.clear();
            if reused.capacity() < MAX_LINE_BYTES {
                reused.reserve(MAX_LINE_BYTES);
            }
            reused.push_str(trimmed);
            reused
        } else {
            if self.lines.capacity() < MAX_RECENT_LINES {
                self.lines
                    .reserve_exact(MAX_RECENT_LINES - self.lines.len());
            }
            let mut slot = String::with_capacity(MAX_LINE_BYTES);
            slot.push_str(trimmed);
            slot
        };
        self.pending.clear();
        if is_alert_line(&line) && self.echoed < MAX_ALERT_ECHOES {
            self.echoed += 1;
            on_alert(&line);
        }
        self.lines.push_back(line);
    }
}
