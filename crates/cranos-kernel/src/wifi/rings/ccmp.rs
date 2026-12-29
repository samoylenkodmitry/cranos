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
