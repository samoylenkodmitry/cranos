use super::index::{ring_distance, ring_next};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxAdvance {
    Reclaimed(usize),
    DuplicateOrNoop,
    OutOfBounds,
    InvalidSsn,
}

/// Tracks Intel Gen2 Q1 management/data TX ring occupancy and bounds SSN-based reclamation
/// strictly by `queued` so duplicate or out-of-range SSNs can never underflow or walk past head.
pub struct TxRingState<const N: usize> {
    cur: usize,
    tail: usize,
    queued: usize,
}

impl<const N: usize> TxRingState<N> {
    pub const fn new() -> Self {
        Self {
            cur: 0,
            tail: 0,
            queued: 0,
        }
    }

    pub fn reset(&mut self) {
        self.cur = 0;
        self.tail = 0;
        self.queued = 0;
    }

    pub const fn cur(&self) -> usize {
        self.cur
    }

    pub const fn tail(&self) -> usize {
        self.tail
    }

    pub const fn queued(&self) -> usize {
        self.queued
    }

    pub fn has_space(&self, reserve: usize) -> bool {
        self.queued.saturating_add(reserve) < N
    }

    pub fn enqueue(&mut self) -> Result<usize, &'static str> {
        if self.queued >= N {
            return Err("AX200 TX ring full");
        }
        let idx = self.cur;
        self.cur = ring_next::<N>(idx);
        self.queued = self.queued.saturating_add(1);
        Ok(idx)
    }

    /// Decodes the 12-bit Gen2 SCD SSN index from the 32-bit `TX_RESP` SSN field.
    pub const fn decode_ssn(raw_ssn: u32) -> Option<usize> {
        let idx = (raw_ssn & 0x0FFF) as usize;
        if idx < N { Some(idx) } else { None }
    }

    /// Reclaims slots from `tail` up to `ssn` (non-inclusive), bounded strictly by `queued`.
    pub fn complete_to_ssn<F>(&mut self, raw_ssn: u32, mut on_reclaim: F) -> TxAdvance
    where
        F: FnMut(usize),
    {
        let Some(ssn) = Self::decode_ssn(raw_ssn) else {
            return TxAdvance::InvalidSsn;
        };
        let delta = ring_distance::<N>(ssn, self.tail);
        if delta == 0 {
            return TxAdvance::DuplicateOrNoop;
        }
        if delta > self.queued {
            return TxAdvance::OutOfBounds;
        }
        for _ in 0..delta {
            let slot = self.tail;
            on_reclaim(slot);
            self.tail = ring_next::<N>(slot);
            self.queued -= 1;
        }
        TxAdvance::Reclaimed(delta)
    }
}
