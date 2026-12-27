//! Pure, host-testable ring ownership state machines (RX used/free rings, Q0 command ring
//! occupancy & timeout quarantine, Q1 TX SSN ring advance) and CCMP-128 key/replay tracking
//! for the Intel AX200 Gen2 wireless driver.

#![allow(dead_code)]

pub const FC_TO_DS: u16 = 0x0100;
pub const FC_FROM_DS: u16 = 0x0200;

#[inline]
const fn ring_next<const N: usize>(idx: usize) -> usize {
    let next = idx + 1;
    if next >= N { 0 } else { next }
}

#[inline]
const fn ring_advance<const N: usize>(idx: usize, step: usize) -> usize {
    let next = idx + step;
    if next >= N { next - N } else { next }
}

#[inline]
const fn ring_distance<const N: usize>(head: usize, tail: usize) -> usize {
    if head >= tail {
        head - tail
    } else {
        head + N - tail
    }
}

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

/// Slot index for non-QoS Data frames in [`CcmpReplayState`], separate from QoS TIDs `0..=15`
/// per IEEE 802.11-2020 Table 12-5.
pub const NON_QOS_TID: u8 = 16;
pub const CCMP_REPLAY_SLOTS: usize = 17;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CcmpReplayError {
    UninstalledKey,
    Replay,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AmsduContinuation {
    is_mcast: bool,
    key_id: u8,
    tid_slot: u8,
    seq_num: u16,
    pn: u64,
    last_subframe: u8,
}

/// Tracks installed CCMP-128 key identities (PTK key 0 + GTK keys 0..3) and per-key, per-TID
/// 48-bit receive replay counters (16 QoS TIDs + 1 non-QoS slot per IEEE 802.11-2020 Table 12-5),
/// initialized from authenticated EAPOL Key RSCs, plus strict continuation verification for
/// deaggregated A-MSDU subframes sharing a PN.
pub struct CcmpReplayState {
    ptk_installed: bool,
    ptk_pn: [u64; CCMP_REPLAY_SLOTS],
    ptk_last_seq: [u16; CCMP_REPLAY_SLOTS],
    gtk_installed: [bool; 4],
    gtk_pn: [[u64; CCMP_REPLAY_SLOTS]; 4],
    gtk_last_seq: [[u16; CCMP_REPLAY_SLOTS]; 4],
    last_amsdu: Option<AmsduContinuation>,
}

impl CcmpReplayState {
    pub const fn new() -> Self {
        Self {
            ptk_installed: false,
            ptk_pn: [0; CCMP_REPLAY_SLOTS],
            ptk_last_seq: [u16::MAX; CCMP_REPLAY_SLOTS],
            gtk_installed: [false; 4],
            gtk_pn: [[0; CCMP_REPLAY_SLOTS]; 4],
            gtk_last_seq: [[u16::MAX; CCMP_REPLAY_SLOTS]; 4],
            last_amsdu: None,
        }
    }

    const fn tid_slot(tid: u8) -> usize {
        if tid < 16 {
            tid as usize
        } else {
            NON_QOS_TID as usize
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
        self.ptk_pn = [0; CCMP_REPLAY_SLOTS];
        self.ptk_last_seq = [u16::MAX; CCMP_REPLAY_SLOTS];
        self.last_amsdu = None;
    }

    /// Installs a GTK for `key_id` (0..3) and seeds all 17 per-TID/non-QoS receive replay counters
    /// from the authenticated 48-bit little-endian Key RSC delivered in EAPOL M3 / Group Key M1.
    pub fn install_gtk(&mut self, key_id: u8, rsc: [u8; 6]) {
        let kid = (key_id & 3) as usize;
        let init_pn = u64::from_le_bytes([rsc[0], rsc[1], rsc[2], rsc[3], rsc[4], rsc[5], 0, 0]);
        self.gtk_installed[kid] = true;
        self.gtk_pn[kid] = [init_pn; CCMP_REPLAY_SLOTS];
        self.gtk_last_seq[kid] = [u16::MAX; CCMP_REPLAY_SLOTS];
        self.last_amsdu = None;
    }

    pub fn clear(&mut self) {
        self.ptk_installed = false;
        self.ptk_pn = [0; CCMP_REPLAY_SLOTS];
        self.ptk_last_seq = [u16::MAX; CCMP_REPLAY_SLOTS];
        self.gtk_installed = [false; 4];
        self.gtk_pn = [[0; CCMP_REPLAY_SLOTS]; 4];
        self.gtk_last_seq = [[u16::MAX; CCMP_REPLAY_SLOTS]; 4];
        self.last_amsdu = None;
    }

    pub fn break_amsdu_chain(&mut self) {
        self.last_amsdu = None;
    }

    /// Returns the last accepted `(pn, seq_num)` for diagnostic classification of rejected replays.
    pub fn last_accepted(&self, is_mcast: bool, key_id: u8, tid: u8) -> Option<(u64, u16)> {
        let kid = (key_id & 3) as usize;
        let slot = Self::tid_slot(tid);
        if is_mcast {
            if !self.gtk_installed[kid] {
                return None;
            }
            Some((self.gtk_pn[kid][slot], self.gtk_last_seq[kid][slot]))
        } else {
            if !self.ptk_installed || kid != 0 {
                return None;
            }
            Some((self.ptk_pn[slot], self.ptk_last_seq[slot]))
        }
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
        let tid_idx = Self::tid_slot(tid);

        if is_mcast {
            if !self.gtk_installed[kid as usize] {
                self.last_amsdu = None;
                return Err(CcmpReplayError::UninstalledKey);
            }
        } else if !self.ptk_installed || kid != 0 {
            self.last_amsdu = None;
            return Err(CcmpReplayError::UninstalledKey);
        }

        let (slot, last_seq) = if is_mcast {
            (
                &mut self.gtk_pn[kid as usize][tid_idx],
                &mut self.gtk_last_seq[kid as usize][tid_idx],
            )
        } else {
            (&mut self.ptk_pn[tid_idx], &mut self.ptk_last_seq[tid_idx])
        };

        if pn > *slot {
            *slot = pn;
            *last_seq = seq_num;
            self.last_amsdu = amsdu_subframe.map(|sub| AmsduContinuation {
                is_mcast,
                key_id: kid,
                tid_slot: tid_idx as u8,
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
            && prev.tid_slot == tid_idx as u8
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

/// Computes the Intel Gen2 PHY control-channel position (`PHY_VHT_CTRL_POS_*`) relative to the
/// 80 MHz / 160 MHz center channel index (matching OpenBSD `iwx_get_vht_ctrl_pos`).
pub const fn vht_ctrl_pos_for_center(primary_chan: u8, center_chan: u8) -> u8 {
    match (primary_chan as i16) - (center_chan as i16) {
        -14 => 0x3, // 4_BELOW
        -10 => 0x2, // 3_BELOW
        -6 => 0x1,  // 2_BELOW
        -2 => 0x0,  // 1_BELOW
        2 => 0x4,   // 1_ABOVE
        6 => 0x5,   // 2_ABOVE
        10 => 0x6,  // 3_ABOVE
        14 => 0x7,  // 4_ABOVE
        _ => 0x0,   // default 1_BELOW
    }
}

/// Converts a 2-bit IEEE 802.11ac VHT MCS map entry for spatial stream `nss` (`1` or `2`) into
/// the `TlcConfigCmd` `ht_rates` bitmask, clearing MCS 9 on 20 MHz per IEEE 802.11ac.
pub const fn vht_mcs_mask_for_nss(vht_rx_mcs_map: u16, nss: u8, is_20mhz: bool) -> u16 {
    if nss == 0 || nss > 2 {
        return 0;
    }
    let code = (vht_rx_mcs_map >> (2 * (nss - 1))) & 0x3;
    let mut mask: u16 = match code {
        0 => 0x00FF, // MCS 0..7
        1 => 0x01FF, // MCS 0..8
        2 => 0x03FF, // MCS 0..9
        _ => 0,      // Not supported
    };
    if is_20mhz {
        mask &= !(1u16 << 9);
    }
    mask
}

static MCS_RATE_MBPS: [[u32; 10]; 8] = [
    [7, 13, 20, 26, 39, 52, 59, 65, 78, 87],
    [7, 14, 22, 29, 43, 58, 65, 72, 87, 96],
    [14, 27, 41, 54, 81, 108, 122, 135, 162, 180],
    [15, 30, 45, 60, 90, 120, 135, 150, 180, 200],
    [29, 59, 88, 117, 176, 234, 263, 293, 351, 390],
    [33, 65, 98, 130, 195, 260, 293, 325, 390, 433],
    [59, 117, 176, 234, 351, 468, 527, 585, 702, 780],
    [65, 130, 195, 260, 390, 520, 585, 650, 780, 867],
];
static OFDM_RATE_MBPS: [u32; 8] = [6, 9, 12, 18, 24, 36, 48, 54];
static CCK_RATE_MBPS: [u32; 4] = [1, 2, 6, 11];

/// Decodes an Intel AX200 `rate_n_flags` word (v1 or v2 format) from `TLC_MNG_UPDATE_NOTIF` into
/// a physical link rate in Mbps.
#[inline]
pub fn decode_iwl_rate_mbps(rate_n_flags: u32, is_v2: bool) -> Option<u32> {
    let lookup_mcs = |mcs: usize, nss: u32, bw: u32, sgi: bool| -> Option<u32> {
        if mcs >= 10 || nss == 0 || bw >= 4 {
            return None;
        }
        let row = ((bw as usize) << 1) | usize::from(sgi);
        Some(MCS_RATE_MBPS[row][mcs] * nss)
    };

    if is_v2 {
        let mod_type = (rate_n_flags >> 8) & 0x7;
        let bw = (rate_n_flags >> 11) & 0x7;
        let sgi = (rate_n_flags & (1 << 20)) != 0;
        match mod_type {
            0 => CCK_RATE_MBPS.get((rate_n_flags & 0x3) as usize).copied(),
            1 => OFDM_RATE_MBPS.get((rate_n_flags & 0x7) as usize).copied(),
            2 => {
                let mcs = (rate_n_flags & 0x7) as usize;
                let nss = ((rate_n_flags >> 4) & 0x1) + 1;
                lookup_mcs(mcs, nss, bw, sgi)
            }
            3 => {
                let mcs = (rate_n_flags & 0xF) as usize;
                let nss = ((rate_n_flags >> 4) & 0x1) + 1;
                lookup_mcs(mcs, nss, bw, sgi)
            }
            _ => None,
        }
    } else {
        let bw = (rate_n_flags >> 11) & 0x3;
        let sgi = (rate_n_flags & (1 << 13)) != 0;
        if (rate_n_flags & (1 << 26)) != 0 {
            let mcs = (rate_n_flags & 0xF) as usize;
            let nss = ((rate_n_flags >> 4) & 0x3) + 1;
            lookup_mcs(mcs, nss, bw, sgi)
        } else if (rate_n_flags & (1 << 8)) != 0 {
            let mcs = (rate_n_flags & 0x7) as usize;
            let nss = ((rate_n_flags >> 3) & 0x3) + 1;
            lookup_mcs(mcs, nss, bw, sgi)
        } else if (rate_n_flags & (1 << 10)) != 0 {
            match rate_n_flags & 0xFF {
                10 => Some(1),
                20 => Some(2),
                55 => Some(6),
                110 => Some(11),
                _ => None,
            }
        } else {
            match rate_n_flags & 0xFF {
                0x0D => Some(6),
                0x0F => Some(9),
                0x05 => Some(12),
                0x07 => Some(18),
                0x09 => Some(24),
                0x0B => Some(36),
                0x01 => Some(48),
                0x03 => Some(54),
                _ => None,
            }
        }
    }
}

#[cfg(test)]
#[path = "tests/rings_tests.rs"]
mod tests;
