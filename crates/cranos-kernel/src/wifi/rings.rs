//! Pure, host-testable ring ownership state machines (RX used/free rings, Q0 command ring
//! occupancy & timeout quarantine, Q1 TX SSN ring advance) and CCMP-128 key/replay tracking
//! for the Intel AX200 Gen2 wireless driver.

#![allow(dead_code)]

pub const FC_TO_DS: u16 = 0x0100;
pub const FC_FROM_DS: u16 = 0x0200;

/// Computes the byte offset of the 2-byte QoS Control field in an 802.11 QoS Data MAC header.
/// 4-address (WDS) frames carry a 6-byte Addr4 at bytes 24..30, placing QoS Control at offset 30;
/// standard 3-address STA/AP frames place QoS Control at offset 24.
pub const fn qos_control_offset(fc: u16) -> usize {
    if (fc & (FC_TO_DS | FC_FROM_DS)) == (FC_TO_DS | FC_FROM_DS) {
        30
    } else {
        24
    }
}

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
        for i in 0..initial_count {
            write_free(i, i);
            self.owner[i] = RxBufOwner::InHw;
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
            self.used_cur = (self.used_cur + 1) % N;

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
        self.free_wr = (self.free_wr + 1) % N;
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
        let new_widx = (self.published_widx + publish_count) % N;
        write_doorbell(new_widx as u32);
        for _ in 0..publish_count {
            let slot = self.published_widx;
            if let Some(rbid) = self.pending_rbid[slot].take() {
                self.owner[rbid as usize] = RxBufOwner::InHw;
            }
            self.published_widx = (self.published_widx + 1) % N;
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
        self.cur = (self.cur + 1) % N;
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
        self.cur = (self.cur + 1) % N;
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
        let delta = (ssn + N - self.tail) % N;
        if delta == 0 {
            return TxAdvance::DuplicateOrNoop;
        }
        if delta > self.queued {
            return TxAdvance::OutOfBounds;
        }
        for _ in 0..delta {
            let slot = self.tail;
            on_reclaim(slot);
            self.tail = (self.tail + 1) % N;
            self.queued -= 1;
        }
        TxAdvance::Reclaimed(delta)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CcmpReplayError {
    UninstalledKey,
    Replay,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AmsduContinuation {
    is_mcast: bool,
    key_id: u8,
    tid: u8,
    seq_num: u16,
    pn: u64,
    last_subframe: u8,
}

/// Tracks installed CCMP-128 key identities (PTK key 0 + GTK keys 0..3) and per-key, per-TID
/// 48-bit receive replay counters, initialized from authenticated EAPOL Key RSCs, plus strict
/// continuation verification for deaggregated A-MSDU subframes sharing a PN.
pub struct CcmpReplayState {
    ptk_installed: bool,
    ptk_pn: [u64; 16],
    gtk_installed: [bool; 4],
    gtk_pn: [[u64; 16]; 4],
    last_amsdu: Option<AmsduContinuation>,
}

impl CcmpReplayState {
    pub const fn new() -> Self {
        Self {
            ptk_installed: false,
            ptk_pn: [0; 16],
            gtk_installed: [false; 4],
            gtk_pn: [[0; 16]; 4],
            last_amsdu: None,
        }
    }

    pub const fn is_ptk_installed(&self) -> bool {
        self.ptk_installed
    }

    pub fn is_gtk_installed(&self) -> bool {
        self.gtk_installed.iter().any(|&v| v)
    }

    pub fn is_gtk_key_id_installed(&self, key_id: u8) -> bool {
        self.gtk_installed[(key_id & 3) as usize]
    }

    pub fn install_ptk(&mut self) {
        self.ptk_installed = true;
        self.ptk_pn = [0; 16];
        self.last_amsdu = None;
    }

    /// Installs a GTK for `key_id` (0..3) and seeds all 16 per-TID receive replay counters from
    /// the authenticated 48-bit little-endian Key RSC delivered in EAPOL M3 / Group Key M1.
    pub fn install_gtk(&mut self, key_id: u8, rsc: [u8; 6]) {
        let kid = (key_id & 3) as usize;
        let init_pn = u64::from_le_bytes([rsc[0], rsc[1], rsc[2], rsc[3], rsc[4], rsc[5], 0, 0]);
        self.gtk_installed[kid] = true;
        self.gtk_pn[kid] = [init_pn; 16];
        self.last_amsdu = None;
    }

    pub fn clear(&mut self) {
        self.ptk_installed = false;
        self.ptk_pn = [0; 16];
        self.gtk_installed = [false; 4];
        self.gtk_pn = [[0; 16]; 4];
        self.last_amsdu = None;
    }

    pub fn break_amsdu_chain(&mut self) {
        self.last_amsdu = None;
    }

    pub fn check_and_advance(
        &mut self,
        is_mcast: bool,
        key_id: u8,
        tid: u8,
        pn: u64,
        seq_num: u16,
        amsdu_subframe: Option<u8>,
    ) -> Result<(), CcmpReplayError> {
        let kid = key_id & 3;
        let tid_idx = (tid & 0x0F) as usize;

        if is_mcast {
            if !self.gtk_installed[kid as usize] {
                self.last_amsdu = None;
                return Err(CcmpReplayError::UninstalledKey);
            }
        } else if !self.ptk_installed || kid != 0 {
            self.last_amsdu = None;
            return Err(CcmpReplayError::UninstalledKey);
        }

        let slot = if is_mcast {
            &mut self.gtk_pn[kid as usize][tid_idx]
        } else {
            &mut self.ptk_pn[tid_idx]
        };

        if pn > *slot {
            *slot = pn;
            self.last_amsdu = amsdu_subframe.map(|sub| AmsduContinuation {
                is_mcast,
                key_id: kid,
                tid: tid & 0x0F,
                seq_num,
                pn,
                last_subframe: sub,
            });
            return Ok(());
        }

        if pn == *slot
            && let Some(sub) = amsdu_subframe
            && sub > 0
            && let Some(prev) = self.last_amsdu.as_mut()
            && prev.is_mcast == is_mcast
            && prev.key_id == kid
            && prev.tid == (tid & 0x0F)
            && prev.seq_num == seq_num
            && prev.pn == pn
            && sub > prev.last_subframe
        {
            prev.last_subframe = sub;
            return Ok(());
        }

        self.last_amsdu = None;
        Err(CcmpReplayError::Replay)
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use alloc::vec::Vec;

    use super::*;

    #[test]
    fn rx_ring_prime_same_batch_duplicate_short_batches_and_aligned_suffix() {
        // 1. Prime on N=16 publishes exactly 8 buffers (0..8) with initial trigger 8;
        //    unprimed reserve IDs (8..16) remain HostOwned and cannot be accepted.
        let mut ring = RxRingState::<16>::new();
        let mut primed = Vec::new();
        let init_trg = ring.prime(|slot, id| primed.push((slot, id)));
        assert_eq!(init_trg, 8);
        assert_eq!(primed.len(), 8);
        assert_eq!(ring.published_widx(), 8);
        assert_eq!(ring.free_wr(), 8);
        assert_eq!(ring.pending_count(), 0);
        for id in 0..8 {
            assert_eq!(ring.owner(id), Some(RxBufOwner::InHw));
        }
        for id in 8..16 {
            assert_eq!(ring.owner(id), Some(RxBufOwner::HostOwned));
        }

        // 2. Duplicate rbid inside the SAME batch ([3, 1, 3]) must execute only [3, 1] once,
        //    count 1 invalid return, NOT ring doorbell (< 8 pending), and keep [3, 1] PendingPublish.
        let mut used = [0u32; 16];
        used[0] = 3 | (1 << 16);
        used[1] = 1;
        used[2] = 3;
        let mut parsed = Vec::new();
        let mut staged = Vec::new();
        let mut doorbells = Vec::new();
        let trg = ring.consume_used(
            3,
            |slot| used[slot],
            |rbid| parsed.push(rbid),
            |free_slot, rbid| staged.push((free_slot, rbid)),
            |widx| doorbells.push(widx),
        );
        assert_eq!(parsed, [3, 1]);
        assert_eq!(staged, [(8, 3), (9, 1)]);
        assert_eq!(ring.invalid_returns, 1);
        assert_eq!(trg, None);
        assert!(doorbells.is_empty());
        assert_eq!(ring.published_widx(), 8);
        assert_eq!(ring.free_wr(), 10);
        assert_eq!(ring.pending_count(), 2);
        assert_eq!(ring.owner(3), Some(RxBufOwner::PendingPublish));
        assert_eq!(ring.owner(1), Some(RxBufOwner::PendingPublish));

        // 3. Cross-batch duplicate across pending publication + unprimed ID (9) + out-of-range ID
        //    must all be rejected while valid IDs accumulate toward the 8-aligned boundary.
        used[3] = 3; // still PendingPublish -> rejected
        used[4] = 9; // unprimed HostOwned -> rejected
        used[5] = 0x0FFF; // out of range -> rejected
        used[6] = 5; // valid
        used[7] = 0; // valid
        parsed.clear();
        staged.clear();
        let trg2 = ring.consume_used(
            8,
            |slot| used[slot],
            |rbid| parsed.push(rbid),
            |free_slot, rbid| staged.push((free_slot, rbid)),
            |widx| doorbells.push(widx),
        );
        assert_eq!(parsed, [5, 0]);
        assert_eq!(staged, [(10, 5), (11, 0)]);
        assert_eq!(ring.invalid_returns, 4);
        assert_eq!(trg2, None);
        assert_eq!(ring.pending_count(), 4);

        // 4. Complete the remaining 4 primed IDs [2, 4, 6, 7] -> pending reaches 8 -> publishes
        //    doorbell 0 (wrapping 8 + 8 -> 0) and moves all 8 back to InHw.
        used[8] = 2;
        used[9] = 4;
        used[10] = 6;
        used[11] = 7;
        parsed.clear();
        staged.clear();
        let trg3 = ring.consume_used(
            12,
            |slot| used[slot],
            |rbid| parsed.push(rbid),
            |free_slot, rbid| staged.push((free_slot, rbid)),
            |widx| doorbells.push(widx),
        );
        assert_eq!(parsed, [2, 4, 6, 7]);
        assert_eq!(staged, [(12, 2), (13, 4), (14, 6), (15, 7)]);
        assert_eq!(trg3, Some(0));
        assert_eq!(doorbells, [0]);
        assert_eq!(ring.published_widx(), 0);
        assert_eq!(ring.free_wr(), 0);
        assert_eq!(ring.pending_count(), 0);
        for id in 0..8 {
            assert_eq!(ring.owner(id), Some(RxBufOwner::InHw));
        }

        // 5. Larger ring (N=32, primed 0..24, published_widx=24): a single batch of 11 valid
        //    buffers + 1 same-batch duplicate of buffer 0 AFTER 8 staged entries must reject the
        //    same-batch duplicate, publish ONLY the first 8 (0..8) at doorbell 0, and keep the
        //    trailing 3-buffer suffix (8, 9, 10) PendingPublish until their own aligned publish.
        let mut big = RxRingState::<32>::new();
        assert_eq!(big.prime(|_, _| {}), 24);
        let mut used32 = [0u32; 32];
        for i in 0..8 {
            used32[i] = i as u32;
        }
        used32[8] = 0; // same-batch duplicate after 8 staged entries (still not published!)
        used32[9] = 8;
        used32[10] = 9;
        used32[11] = 10;
        parsed.clear();
        doorbells.clear();
        let trg_big = big.consume_used(
            12,
            |slot| used32[slot],
            |rbid| parsed.push(rbid),
            |_, _| {},
            |widx| doorbells.push(widx),
        );
        assert_eq!(parsed, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        assert_eq!(big.invalid_returns, 1);
        assert_eq!(trg_big, Some(0));
        assert_eq!(doorbells, [0]);
        assert_eq!(big.published_widx(), 0);
        assert_eq!(big.free_wr(), 3);
        assert_eq!(big.pending_count(), 3);
        for id in 0..8 {
            assert_eq!(big.owner(id), Some(RxBufOwner::InHw));
        }
        for id in 8..11 {
            assert_eq!(big.owner(id), Some(RxBufOwner::PendingPublish));
        }

        // Returning buffer 7 (published) succeeds while returning suffix buffer 8 (still pending)
        // is rejected until 5 more buffers advance free_wr past 8.
        used32[12] = 7;
        used32[13] = 8; // still PendingPublish -> rejected
        used32[14] = 11;
        used32[15] = 12;
        used32[16] = 13;
        used32[17] = 14;
        parsed.clear();
        doorbells.clear();
        let trg_big2 = big.consume_used(
            18,
            |slot| used32[slot],
            |rbid| parsed.push(rbid),
            |_, _| {},
            |widx| doorbells.push(widx),
        );
        assert_eq!(parsed, [7, 11, 12, 13, 14]);
        assert_eq!(big.invalid_returns, 2);
        assert_eq!(trg_big2, Some(8));
        assert_eq!(doorbells, [8]);
        assert_eq!(big.published_widx(), 8);
        assert_eq!(big.free_wr(), 8);
        assert_eq!(big.pending_count(), 0);
        for id in [8, 9, 10, 7, 11, 12, 13, 14] {
            assert_eq!(big.owner(id), Some(RxBufOwner::InHw));
        }

        // 6. Production ring size N=256 primes 248 descriptors (0..248) with initial trigger 248.
        let mut prod = RxRingState::<256>::new();
        assert_eq!(prod.prime(|_, _| {}), 248);
        assert_eq!(prod.published_widx(), 248);
        assert_eq!(prod.free_wr(), 248);
        assert!(prod.is_in_hw(247));
        assert!(!prod.is_in_hw(248));
    }

    #[test]
    fn q0_cmd_ring_occupancy_matching_and_timeout_quarantine() {
        let mut q0 = CmdRingState::<4>::new();
        let s0 = q0.alloc_slot(1, 0x0C, true).unwrap();
        let s1 = q0.alloc_slot(5, 0x17, false).unwrap();
        assert_eq!((s0, s1), (0, 1));
        assert_eq!(q0.queued(), 2);

        // Mismatched opcode or group must not reclaim the live slot
        assert_eq!(q0.complete(0, 1, 0x99), CmdComplete::Unexpected);
        assert_eq!(q0.complete(0, 5, 0x0C), CmdComplete::Unexpected);
        assert_eq!(q0.queued(), 2);

        // Timeout quarantines slot 0 instead of freeing it
        q0.quarantine(0);
        assert_eq!(q0.queued(), 1);
        assert_eq!(q0.quarantined(), 1);

        // Fill remaining free slots 2 and 3; wrapping onto quarantined slot 0 must fail closed
        assert_eq!(q0.alloc_slot(1, 0x0D, false).unwrap(), 2);
        assert_eq!(q0.alloc_slot(1, 0x0E, false).unwrap(), 3);
        assert!(q0.alloc_slot(1, 0x0F, true).is_err());

        // Async completion matches slot 1
        assert_eq!(
            q0.complete(1, 5, 0x17),
            CmdComplete::Matched { sync: false }
        );
        // Late completion for quarantined slot 0 releases quarantine without waking a new waiter
        assert_eq!(q0.complete(0, 1, 0x0C), CmdComplete::ReleasedQuarantined);
        assert_eq!(q0.quarantined(), 0);
        // Slot 0 is now reusable
        assert_eq!(q0.alloc_slot(1, 0x18, true).unwrap(), 0);
        assert_eq!(q0.complete(0, 1, 0x18), CmdComplete::Matched { sync: true });
    }

    #[test]
    fn q1_tx_ring_wrap_delayed_and_duplicate_ssn() {
        let mut q1 = TxRingState::<8>::new();
        // Enqueue 6 slots (0..6)
        for expected in 0..6 {
            assert_eq!(q1.enqueue().unwrap(), expected);
        }
        assert_eq!(q1.queued(), 6);

        // Delayed batched completion up to SSN 4 (reclaims 0, 1, 2, 3)
        let mut reclaimed = Vec::new();
        assert_eq!(
            q1.complete_to_ssn(0x8000_0004, |s| reclaimed.push(s)),
            TxAdvance::Reclaimed(4)
        );
        assert_eq!(reclaimed, [0, 1, 2, 3]);
        assert_eq!(q1.tail(), 4);
        assert_eq!(q1.queued(), 2);

        // Duplicate SSN 4 -> noop
        reclaimed.clear();
        assert_eq!(
            q1.complete_to_ssn(4, |s| reclaimed.push(s)),
            TxAdvance::DuplicateOrNoop
        );
        assert!(reclaimed.is_empty());

        // Stale SSN 2 behind tail (delta = 6 > queued 2) -> out of bounds, never walks past queued
        assert_eq!(
            q1.complete_to_ssn(2, |s| reclaimed.push(s)),
            TxAdvance::OutOfBounds
        );
        assert_eq!(q1.queued(), 2);

        // Enqueue 5 more to wrap cur past 8: slots 6, 7, 0, 1, 2 -> cur=3, tail=4, queued=7
        for expected in [6, 7, 0, 1, 2] {
            assert_eq!(q1.enqueue().unwrap(), expected);
        }
        assert_eq!(q1.queued(), 7);
        assert_eq!(q1.cur(), 3);

        // Wraparound completion to SSN 2 reclaims 4, 5, 6, 7, 0, 1 (6 slots)
        reclaimed.clear();
        assert_eq!(
            q1.complete_to_ssn(2, |s| reclaimed.push(s)),
            TxAdvance::Reclaimed(6)
        );
        assert_eq!(reclaimed, [4, 5, 6, 7, 0, 1]);
        assert_eq!(q1.tail(), 2);
        assert_eq!(q1.queued(), 1);

        // Invalid SSN >= N rejected
        assert_eq!(
            q1.complete_to_ssn(9, |s| reclaimed.push(s)),
            TxAdvance::InvalidSsn
        );
    }

    #[test]
    fn ccmp_replay_gtk_rsc_per_tid_and_verified_amsdu_continuation() {
        let mut st = CcmpReplayState::new();
        // Reject uninstalled PTK and GTK keys
        assert_eq!(
            st.check_and_advance(false, 0, 0, 1, 10, None),
            Err(CcmpReplayError::UninstalledKey)
        );
        assert_eq!(
            st.check_and_advance(true, 1, 0, 1, 10, None),
            Err(CcmpReplayError::UninstalledKey)
        );

        st.install_ptk();
        // Wrong unicast key_id rejected
        assert_eq!(
            st.check_and_advance(false, 1, 0, 1, 10, None),
            Err(CcmpReplayError::UninstalledKey)
        );

        // Install GTK key_id 2 with authenticated RSC = 100 (LE)
        st.install_gtk(2, [100, 0, 0, 0, 0, 0]);
        // Uninstalled GTK key_id 1 rejected
        assert_eq!(
            st.check_and_advance(true, 1, 0, 200, 1, None),
            Err(CcmpReplayError::UninstalledKey)
        );
        // PN <= RSC (100) rejected as replay on every TID
        assert_eq!(
            st.check_and_advance(true, 2, 0, 100, 1, None),
            Err(CcmpReplayError::Replay)
        );
        assert_eq!(
            st.check_and_advance(true, 2, 5, 99, 1, None),
            Err(CcmpReplayError::Replay)
        );
        // Independent per-TID tracking on GTK key_id 2: TID 0 advances to 150, TID 5 still accepts 101
        assert_eq!(st.check_and_advance(true, 2, 0, 150, 1, None), Ok(()));
        assert_eq!(st.check_and_advance(true, 2, 5, 101, 2, None), Ok(()));

        // Verified A-MSDU continuation: subframe 0 sets PN=10, subframe 1 and 2 with same (kid,tid,seq,pn) succeed
        assert_eq!(st.check_and_advance(false, 0, 3, 10, 42, Some(0)), Ok(()));
        assert_eq!(st.check_and_advance(false, 0, 3, 10, 42, Some(1)), Ok(()));
        assert_eq!(st.check_and_advance(false, 0, 3, 10, 42, Some(2)), Ok(()));
        // Duplicate subframe index 2 rejected
        assert_eq!(
            st.check_and_advance(false, 0, 3, 10, 42, Some(2)),
            Err(CcmpReplayError::Replay)
        );
        // Forged A-MSDU continuation with different seq_num or after chain broken is rejected
        assert_eq!(st.check_and_advance(false, 0, 3, 11, 43, Some(0)), Ok(()));
        assert_eq!(
            st.check_and_advance(false, 0, 3, 11, 44, Some(1)),
            Err(CcmpReplayError::Replay)
        );
        assert_eq!(st.check_and_advance(false, 0, 3, 12, 45, Some(0)), Ok(()));
        st.break_amsdu_chain();
        assert_eq!(
            st.check_and_advance(false, 0, 3, 12, 45, Some(1)),
            Err(CcmpReplayError::Replay)
        );

        // QoS control offset helper: 3-addr vs 4-addr
        assert_eq!(qos_control_offset(FC_FROM_DS), 24);
        assert_eq!(qos_control_offset(FC_TO_DS | FC_FROM_DS), 30);
    }
}
