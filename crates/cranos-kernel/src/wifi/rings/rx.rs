use super::index::{ring_advance, ring_next};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RxBufOwner {
    /// Currently published past `published_widx` and owned by RFH DMA hardware.
    InHw,
    /// Popped from `rx_used_desc` (or unprimed reserve) and owned by the host CPU.
    HostOwned,
    /// Written into `rx_free_desc` beyond `published_widx`, awaiting an 8-aligned doorbell.
    PendingPublish,
}

/// Tracks Intel Gen2 RFH RX buffer ownership across `rx_used_desc` (device -> host),
/// `rx_free_desc` (host -> device), and 8-aligned `RFH_Q0_FRBDCB_WIDX_TRG` publication.
///
/// Returned buffer IDs stay non-`InHw` through the entire drain snapshot and across pending
/// unaligned suffixes until an 8-aligned doorbell actually covers their free-ring slot.
pub struct RxRingState<const N: usize> {
    used_cur: usize,
    free_wr: usize,
    published_widx: usize,
    pending_count: usize,
    owner: [RxBufOwner; N],
    pending_rbid: [Option<u16>; N],
    pub invalid_returns: u64,
}

impl<const N: usize> RxRingState<N> {
    pub const fn new() -> Self {
        Self {
            used_cur: 0,
            free_wr: 0,
            published_widx: 0,
            pending_count: 0,
            owner: [RxBufOwner::HostOwned; N],
            pending_rbid: [None; N],
            invalid_returns: 0,
        }
    }

    /// Primes the Gen2 RFH free ring after ALIVE with `N - 8` buffers (`0..N-8`, 248 for a
    /// 256-slot ring and 8 for a 16-slot ring), leaving an 8-slot guard band so `WIDX` never
    /// collides with `RIDX` and every `InHw` buffer matches the published aligned write index.
    ///
    /// Returns the exact 8-aligned `RFH_Q0_FRBDCB_WIDX_TRG` doorbell value to write.
    pub fn prime<W>(&mut self, mut write_free: W) -> u32
    where
        W: FnMut(usize, usize),
    {
        assert!(N >= 16 && N.is_multiple_of(8));
        self.reset_empty();
        let initial_count = N - 8;
        for (i, slot) in self.owner[..initial_count].iter_mut().enumerate() {
            write_free(i, i);
            *slot = RxBufOwner::InHw;
        }
        self.free_wr = initial_count;
        self.published_widx = initial_count;
        initial_count as u32
    }

    pub fn reset_empty(&mut self) {
        self.used_cur = 0;
        self.free_wr = 0;
        self.published_widx = 0;
        self.pending_count = 0;
        self.owner = [RxBufOwner::HostOwned; N];
        self.pending_rbid = [None; N];
    }

    pub const fn used_cur(&self) -> usize {
        self.used_cur
    }

    pub const fn free_wr(&self) -> usize {
        self.free_wr
    }

    pub const fn published_widx(&self) -> usize {
        self.published_widx
    }

    pub const fn pending_count(&self) -> usize {
        self.pending_count
    }

    pub fn owner(&self, rbid: usize) -> Option<RxBufOwner> {
        self.owner.get(rbid).copied()
    }

    pub fn is_in_hw(&self, rbid: usize) -> bool {
        rbid < N && self.owner[rbid] == RxBufOwner::InHw
    }

    /// Pops the next validated completed buffer ID from `used_cur..hw_idx`, transferring
    /// ownership from hardware (`InHw` -> `HostOwned`) before returning `Some(rbid)`.
    /// Invalid, unprimed, pending-publish, or duplicate buffer IDs increment `invalid_returns`
    /// and are skipped.
    pub fn pop_used<R>(&mut self, hw_idx: usize, mut read_used: R) -> Option<usize>
    where
        R: FnMut(usize) -> u32,
    {
        if hw_idx >= N {
            return None;
        }
        while self.used_cur != hw_idx {
            let used_slot = self.used_cur;
            self.used_cur = ring_next::<N>(used_slot);

            let rbid = (read_used(used_slot) & 0x0FFF) as usize;
            if rbid >= N || self.owner[rbid] != RxBufOwner::InHw {
                self.invalid_returns = self.invalid_returns.saturating_add(1);
                continue;
            }
            self.owner[rbid] = RxBufOwner::HostOwned;
            return Some(rbid);
        }
        None
    }

    /// Stages a host-owned buffer `rbid` into `free_desc[free_wr]` and marks it `PendingPublish`.
    /// Ownership does NOT return to `InHw` until `publish_pending` covers this slot with an
    /// 8-aligned `RFH_Q0_FRBDCB_WIDX_TRG` doorbell.
    pub fn stage_repost<W>(&mut self, rbid: usize, write_free: W)
    where
        W: FnOnce(usize, usize),
    {
        if rbid >= N || self.owner[rbid] != RxBufOwner::HostOwned || self.pending_count >= N {
            debug_assert!(
                false,
                "stage_repost requires HostOwned buffer and ring space"
            );
            return;
        }
        let free_slot = self.free_wr;
        write_free(free_slot, rbid);
        self.pending_rbid[free_slot] = Some(rbid as u16);
        self.owner[rbid] = RxBufOwner::PendingPublish;
        self.free_wr = ring_next::<N>(free_slot);
        self.pending_count += 1;
    }

    /// Publishes only the largest multiple-of-8 prefix of staged free descriptors (`pending & !7`).
    /// Moves ONLY the buffer IDs covered by the new aligned write index from `PendingPublish` to
    /// `InHw`, preserving any trailing `pending_count % 8` suffix as `PendingPublish` until its
    /// own aligned publication.
    pub fn publish_pending<D>(&mut self, write_doorbell: D) -> Option<u32>
    where
        D: FnOnce(u32),
    {
        let publish_count = self.pending_count & !7;
        if publish_count == 0 {
            return None;
        }
        let new_widx = ring_advance::<N>(self.published_widx, publish_count);
        write_doorbell(new_widx as u32);
        for _ in 0..publish_count {
            let slot = self.published_widx;
            if let Some(rbid) = self.pending_rbid[slot].take() {
                self.owner[rbid as usize] = RxBufOwner::InHw;
            }
            self.published_widx = ring_next::<N>(slot);
        }
        self.pending_count -= publish_count;
        Some(new_widx as u32)
    }

    /// Drains completed entries from `used_cur` up to `hw_idx`, stages reposts without
    /// prematurely restoring `InHw`, and publishes any complete 8-slot groups afterward.
    /// Caller must issue an `Acquire` fence AFTER reading `closed_rb_num` and BEFORE calling.
    pub fn consume_used<R, P, W, D>(
        &mut self,
        hw_idx: usize,
        mut read_used: R,
        mut on_buf: P,
        mut write_free: W,
        write_doorbell: D,
    ) -> Option<u32>
    where
        R: FnMut(usize) -> u32,
        P: FnMut(usize),
        W: FnMut(usize, usize),
        D: FnOnce(u32),
    {
        while let Some(rbid) = self.pop_used(hw_idx, &mut read_used) {
            on_buf(rbid);
            self.stage_repost(rbid, &mut write_free);
        }
        self.publish_pending(write_doorbell)
    }
}
