//! BSP-only measurements. Collect raw ticks even before calibration. Serial
//! output comes after the measured initialization and the first dispatch.
use crate::kprintln;
use cranos_boot_info::timing::{Handoff, elapsed_us, stamp};

pub struct Trace {
    handoff: Option<Handoff>,
    entry: u64,
    marks: [(&'static str, u64); 32],
    len: usize,
    last_dispatch: u64,
    max_gap: u64,
    responded: bool,
}

impl Trace {
    pub fn new(tag: u64, loader: u64, exit: u64) -> Self {
        let entry = stamp();
        Self {
            handoff: Handoff::decode(tag, loader, exit, entry),
            entry,
            marks: [("", 0); 32],
            len: 0,
            last_dispatch: 0,
            max_gap: 0,
            responded: false,
        }
    }

    pub fn mark(&mut self, name: &'static str) {
        if let Some(slot) = self.marks.get_mut(self.len) {
            *slot = (name, stamp());
            self.len += 1;
        }
    }

    // Called immediately before draining input in the regular desktop loop.
    pub fn dispatch(&mut self) {
        if self.responded {
            return;
        }
        let now = stamp();
        if self.last_dispatch == 0 {
            self.mark("dispatch");
        } else {
            self.max_gap = self.max_gap.max(now.saturating_sub(self.last_dispatch));
        }
        self.last_dispatch = now;
    }

    pub fn report(&mut self, hz: u64, source: &str, pci_buses: usize) {
        if self.len == 0 {
            return;
        }
        let mut line = alloc::format!("[BOOT_US] clock={source} hz={hz}");
        use core::fmt::Write;
        let mut field = |name: &str, start, end| {
            if let Some(us) = elapsed_us(start, end, hz) {
                let _ = write!(line, " {name}={us}");
            }
        };
        let base = if let Some(h) = self.handoff {
            field("loader", h.loader, h.exit);
            field("entry", h.exit, self.entry);
            h.exit
        } else {
            self.entry
        };
        for &(name, end) in &self.marks[..self.len] {
            field(name, base, end);
        }
        kprintln!("{} pci_buses={}", line, pci_buses);
        self.len = 0;
    }

    // Only the same input batch can claim a completed framebuffer update.
    // The caller excludes idle paints, cursor motion and the demo surface.
    pub fn presented(&mut self, started: Option<u64>, hz: u64) {
        let Some(started) = started else { return };
        if self.responded {
            return;
        }
        let end = stamp();
        self.responded = true;
        let gap = self.max_gap.max(end.saturating_sub(self.last_dispatch));
        if let (Some(elapsed), Some(max_gap)) =
            (elapsed_us(started, end, hz), elapsed_us(0, gap, hz))
        {
            kprintln!(
                "[BOOT_INPUT_US] dispatch_to_frame={} max_dispatch_gap={}",
                elapsed,
                max_gap
            );
        }
    }
}
