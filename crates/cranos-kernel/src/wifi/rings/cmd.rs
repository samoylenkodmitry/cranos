use super::index::ring_next;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmdSlot {
    Free,
    Live { group: u8, opcode: u8, sync: bool },
    Quarantined { group: u8, opcode: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmdComplete {
    Matched { sync: bool },
    ReleasedQuarantined,
    Unexpected,
}

/// Tracks Intel Gen2 Q0 command-ring slot occupancy, response validation, and timeout quarantine.
/// Timed-out slots remain quarantined (never overwritten) until a matching completion arrives
/// from firmware or the ring is reset with hardware stopped.
pub struct CmdRingState<const N: usize> {
    cur: usize,
    queued: usize,
    quarantined: usize,
    slots: [CmdSlot; N],
}

impl<const N: usize> CmdRingState<N> {
    pub const fn new() -> Self {
        Self {
            cur: 0,
            queued: 0,
            quarantined: 0,
            slots: [CmdSlot::Free; N],
        }
    }

    pub fn reset(&mut self) {
        self.cur = 0;
        self.queued = 0;
        self.quarantined = 0;
        self.slots = [CmdSlot::Free; N];
    }

    pub const fn cur(&self) -> usize {
        self.cur
    }

    pub const fn queued(&self) -> usize {
        self.queued
    }

    pub const fn quarantined(&self) -> usize {
        self.quarantined
    }

    pub fn slot(&self, idx: usize) -> Option<CmdSlot> {
        self.slots.get(idx).copied()
    }

    /// Reserves the next sequential Q0 slot (`cur`) only if it is strictly `Free`.
    pub fn alloc_slot(&mut self, group: u8, opcode: u8, sync: bool) -> Result<usize, &'static str> {
        let idx = self.cur;
        match self.slots[idx] {
            CmdSlot::Free => {}
            CmdSlot::Live { .. } => return Err("AX200 command ring full (slot still in flight)"),
            CmdSlot::Quarantined { .. } => {
                return Err("AX200 command ring slot quarantined after prior timeout");
            }
        }
        self.slots[idx] = CmdSlot::Live {
            group,
            opcode,
            sync,
        };
        self.cur = ring_next::<N>(idx);
        self.queued = self.queued.saturating_add(1);
        Ok(idx)
    }

    /// Quarantines a live slot whose synchronous wait timed out so its DMA buffer cannot be
    /// overwritten until firmware returns its late completion or the device resets.
    pub fn quarantine(&mut self, idx: usize) {
        if idx >= N {
            return;
        }
        if let CmdSlot::Live { group, opcode, .. } = self.slots[idx] {
            self.slots[idx] = CmdSlot::Quarantined { group, opcode };
            self.queued = self.queued.saturating_sub(1);
            self.quarantined = self.quarantined.saturating_add(1);
        }
    }

    /// Validates an incoming Q0 command completion `(idx, group, opcode)` against the slot table
    /// before reclaiming the descriptor slot.
    pub fn complete(&mut self, idx: usize, group: u8, opcode: u8) -> CmdComplete {
        if idx >= N {
            return CmdComplete::Unexpected;
        }
        match self.slots[idx] {
            CmdSlot::Live {
                group: g,
                opcode: o,
                sync,
            } if g == group && o == opcode => {
                self.slots[idx] = CmdSlot::Free;
                self.queued = self.queued.saturating_sub(1);
                CmdComplete::Matched { sync }
            }
            CmdSlot::Quarantined {
                group: g,
                opcode: o,
            } if g == group && o == opcode => {
                self.slots[idx] = CmdSlot::Free;
                self.quarantined = self.quarantined.saturating_sub(1);
                CmdComplete::ReleasedQuarantined
            }
            _ => CmdComplete::Unexpected,
        }
    }
}
