//! Pure `no_std + alloc` IEEE 802.11i EAPOL-Key (EtherType `0x888E`) 4-Way Handshake
//! and Group Key Handshake state machine for WPA2-PSK CCMP-128.

use alloc::vec::Vec;

use crate::wifi::crypto::{Ptk, Sha1, aes_key_unwrap, ct_eq, derive_ptk, hmac_sha1_128};

pub const EAPOL_TYPE_KEY: u8 = 3;
pub const EAPOL_DESC_TYPE_RSN: u8 = 2;

pub const KEY_INFO_VERSION_MASK: u16 = 0x0007;
pub const KEY_INFO_VERSION_HMAC_SHA1_AES: u16 = 2;
pub const KEY_INFO_PAIRWISE: u16 = 0x0008;
pub const KEY_INFO_INSTALL: u16 = 0x0040;
pub const KEY_INFO_ACK: u16 = 0x0080;
pub const KEY_INFO_MIC: u16 = 0x0100;
pub const KEY_INFO_SECURE: u16 = 0x0200;
pub const KEY_INFO_ERROR: u16 = 0x0400;
pub const KEY_INFO_REQUEST: u16 = 0x0800;
pub const KEY_INFO_ENC_KEY_DATA: u16 = 0x1000;

const EAPOL_KEY_FIXED_LEN: usize = 99; // 4-byte EAPOL header + 95-byte EAPOL-Key fixed body

fn hmac_sha1_128_eapol_zeroed_mic(kck: &[u8; 16], pdu: &[u8]) -> [u8; 16] {
    if pdu.len() <= 256 {
        let mut masked = [0u8; 256];
        masked[..pdu.len()].copy_from_slice(pdu);
        masked[81..97].fill(0);
        return hmac_sha1_128(kck, &masked[..pdu.len()]);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..16 {
        ipad[i] ^= kck[i];
        opad[i] ^= kck[i];
    }
    let mut inner = Sha1::new();
    inner.update(&ipad);
    inner.update(&pdu[..81]);
    inner.update(&[0u8; 16]);
    inner.update(&pdu[97..]);
    let inner_hash = inner.finalize();

    let mut outer = Sha1::new();
    outer.update(&opad);
    outer.update(&inner_hash);
    let full = outer.finalize();
    let mut mic = [0u8; 16];
    mic.copy_from_slice(&full[..16]);
    mic
}

/// Borrowed zero-allocation view of a parsed IEEE 802.11i EAPOL-Key frame.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct EapolKeyFrameRef<'a> {
    pub version: u8,
    pub desc_type: u8,
    pub key_info: u16,
    pub key_len: u16,
    pub replay_counter: u64,
    pub nonce: [u8; 32],
    pub key_iv: [u8; 16],
    pub key_rsc: [u8; 8],
    pub key_mic: [u8; 16],
    pub key_data: &'a [u8],
}

impl<'a> EapolKeyFrameRef<'a> {
    /// Parses an EAPOL-Key frame without copying `key_data` onto the heap.
    pub fn parse(raw: &'a [u8]) -> Option<Self> {
        if raw.len() < EAPOL_KEY_FIXED_LEN {
            return None;
        }
        let version = raw[0];
        let pkt_type = raw[1];
        if pkt_type != EAPOL_TYPE_KEY {
            return None;
        }
        let body_len = u16::from_be_bytes([raw[2], raw[3]]) as usize;
        if body_len < 95 || 4 + body_len > raw.len() {
            return None;
        }
        let desc_type = raw[4];
        let key_info = u16::from_be_bytes([raw[5], raw[6]]);
        let key_len = u16::from_be_bytes([raw[7], raw[8]]);
        let replay_counter = u64::from_be_bytes([
            raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15], raw[16],
        ]);
        let mut nonce = [0u8; 32];
        nonce.copy_from_slice(&raw[17..49]);
        let mut key_iv = [0u8; 16];
        key_iv.copy_from_slice(&raw[49..65]);
        let mut key_rsc = [0u8; 8];
        key_rsc.copy_from_slice(&raw[65..73]);
        let mut key_mic = [0u8; 16];
        key_mic.copy_from_slice(&raw[81..97]);
        let key_data_len = u16::from_be_bytes([raw[97], raw[98]]) as usize;
        if 95 + key_data_len > body_len || EAPOL_KEY_FIXED_LEN + key_data_len > raw.len() {
            return None;
        }
        Some(Self {
            version,
            desc_type,
            key_info,
            key_len,
            replay_counter,
            nonce,
            key_iv,
            key_rsc,
            key_mic,
            key_data: &raw[EAPOL_KEY_FIXED_LEN..EAPOL_KEY_FIXED_LEN + key_data_len],
        })
    }

    /// Serializes this EAPOL-Key frame directly into `out`, reusing `out` capacity with zero
    /// scratch allocations.
    pub fn serialize_into(&self, kck: Option<&[u8; 16]>, out: &mut Vec<u8>) {
        let body_len = 95 + self.key_data.len();
        let total = 4 + body_len;
        out.clear();
        out.resize(total, 0);
        out[0] = self.version;
        out[1] = EAPOL_TYPE_KEY;
        out[2..4].copy_from_slice(&(body_len as u16).to_be_bytes());
        out[4] = self.desc_type;
        out[5..7].copy_from_slice(&self.key_info.to_be_bytes());
        out[7..9].copy_from_slice(&self.key_len.to_be_bytes());
        out[9..17].copy_from_slice(&self.replay_counter.to_be_bytes());
        out[17..49].copy_from_slice(&self.nonce);
        out[49..65].copy_from_slice(&self.key_iv);
        out[65..73].copy_from_slice(&self.key_rsc);
        out[97..99].copy_from_slice(&(self.key_data.len() as u16).to_be_bytes());
        out[99..total].copy_from_slice(self.key_data);
        if let Some(kck) = kck {
            let mic = hmac_sha1_128(kck, out);
            out[81..97].copy_from_slice(&mic);
        } else {
            out[81..97].copy_from_slice(&self.key_mic);
        }
    }

    /// Verifies the HMAC-SHA1-128 MIC over `raw` with zero heap allocations.
    pub fn verify_mic(&self, raw: &[u8], kck: &[u8; 16]) -> bool {
        if raw.len() < EAPOL_KEY_FIXED_LEN {
            return false;
        }
        let body_len = u16::from_be_bytes([raw[2], raw[3]]) as usize;
        if body_len < 95 || 4 + body_len > raw.len() {
            return false;
        }
        let expected = hmac_sha1_128_eapol_zeroed_mic(kck, &raw[..4 + body_len]);
        ct_eq(&self.key_mic, &expected)
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct EapolKeyFrame {
    pub version: u8,
    pub desc_type: u8,
    pub key_info: u16,
    pub key_len: u16,
    pub replay_counter: u64,
    pub nonce: [u8; 32],
    pub key_iv: [u8; 16],
    pub key_rsc: [u8; 8],
    pub key_mic: [u8; 16],
    pub key_data: Vec<u8>,
}

impl core::fmt::Debug for EapolKeyFrame {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EapolKeyFrame")
            .field("version", &self.version)
            .field("desc_type", &self.desc_type)
            .field("key_info", &self.key_info)
            .field("key_len", &self.key_len)
            .field("replay_counter", &self.replay_counter)
            .field("key_data_len", &self.key_data.len())
            .field("payload", &"[REDACTED]")
            .finish()
    }
}

impl EapolKeyFrame {
    pub fn parse(raw: &[u8]) -> Option<Self> {
        let r = EapolKeyFrameRef::parse(raw)?;
        Some(Self {
            version: r.version,
            desc_type: r.desc_type,
            key_info: r.key_info,
            key_len: r.key_len,
            replay_counter: r.replay_counter,
            nonce: r.nonce,
            key_iv: r.key_iv,
            key_rsc: r.key_rsc,
            key_mic: r.key_mic,
            key_data: r.key_data.to_vec(),
        })
    }

    fn as_ref(&self) -> EapolKeyFrameRef<'_> {
        EapolKeyFrameRef {
            version: self.version,
            desc_type: self.desc_type,
            key_info: self.key_info,
            key_len: self.key_len,
            replay_counter: self.replay_counter,
            nonce: self.nonce,
            key_iv: self.key_iv,
            key_rsc: self.key_rsc,
            key_mic: self.key_mic,
            key_data: &self.key_data,
        }
    }

    /// Serializes the EAPOL-Key frame directly into `out`, reusing `out` capacity.
    pub fn serialize_into(&self, kck: Option<&[u8; 16]>, out: &mut Vec<u8>) {
        self.as_ref().serialize_into(kck, out);
    }

    /// Serializes the EAPOL-Key frame and, when `kck` is provided, computes and writes the
    /// 16-byte HMAC-SHA1-128 MIC over the full EAPOL PDU.
    pub fn serialize(&self, kck: Option<&[u8; 16]>) -> Vec<u8> {
        let mut buf = Vec::new();
        self.serialize_into(kck, &mut buf);
        buf
    }

    pub fn verify_mic(&self, raw: &[u8], kck: &[u8; 16]) -> bool {
        self.as_ref().verify_mic(raw, kck)
    }
}

/// Extracted Group Temporal Key (GTK) from decrypted RSN Key Data KDEs plus its
/// authenticated 48-bit little-endian Receive Sequence Counter (Key RSC from EAPOL).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct GtkKey {
    pub key_id: u8,
    pub key: [u8; 16],
    pub rsc: [u8; 6],
}

impl core::fmt::Debug for GtkKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GtkKey")
            .field("key_id", &self.key_id)
            .field("rsc", &self.rsc)
            .field("key", &"[REDACTED]")
            .finish()
    }
}

/// Parses IEEE 802.11i Key Data Encapsulations (KDEs) to locate the CCMP-128 GTK KDE
/// (`dd <len> 00:0f:ac:01 <key_id> <reserved> <16-byte GTK>`).
pub fn parse_gtk_kde(key_data: &[u8]) -> Option<GtkKey> {
    let mut off = 0usize;
    while off < key_data.len() {
        let tag = key_data[off];
        if tag == 0xDD && off + 1 < key_data.len() && key_data[off + 1] == 0 {
            // IEEE 802.11i Key Data padding terminator (0xdd 0x00 ...)
            break;
        }
        if off + 2 > key_data.len() {
            break;
        }
        let len = key_data[off + 1] as usize;
        if off + 2 + len > key_data.len() {
            break;
        }
        let body = &key_data[off + 2..off + 2 + len];
        if tag == 0xDD && body.len() >= 22 && body[0..4] == [0x00, 0x0F, 0xAC, 0x01] {
            let key_id = body[4] & 0x03;
            let mut key = [0u8; 16];
            key.copy_from_slice(&body[6..22]);
            return Some(GtkKey {
                key_id,
                key,
                rsc: [0; 6],
            });
        }
        off += 2 + len;
    }
    None
}

/// Compact event variant returned alongside an outgoing EAPOL-Key frame written into a
/// caller-supplied `Vec<u8>` by [`FourWayHandshake::on_eapol_frame_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandshakeEvent {
    SendM2,
    Complete {
        ptk_tk: [u8; 16],
        gtk: Option<GtkKey>,
    },
    RetransmitM4,
    GroupKeyRotated {
        gtk: GtkKey,
    },
    RetransmitGroupM2,
}

/// Actions emitted by [`FourWayHandshake`] for the caller/driver to execute.
#[derive(Clone, PartialEq, Eq)]
pub enum HandshakeOutput {
    /// Transmit Message 2 (`EAPOL-Key`) to the AP.
    SendM2(Vec<u8>),
    /// Transmit Message 4, install pairwise + group CCMP keys, and open the 802.1X data port.
    Complete {
        m4_frame: Vec<u8>,
        ptk_tk: [u8; 16],
        gtk: Option<GtkKey>,
    },
    /// Acknowledge a validated Message 3 retransmission without reinstalling already-installed keys.
    RetransmitM4(Vec<u8>),
    /// Transmit Group Key Message 2 and install the rotated GTK.
    GroupKeyRotated { m2_frame: Vec<u8>, gtk: GtkKey },
    /// Acknowledge a validated Group Key Message 1 retransmission without reinstalling the same GTK.
    RetransmitGroupM2(Vec<u8>),
}

impl core::fmt::Debug for HandshakeOutput {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::SendM2(frame) => f
                .debug_struct("SendM2")
                .field("len", &frame.len())
                .field("payload", &"[REDACTED]")
                .finish(),
            Self::Complete { m4_frame, gtk, .. } => f
                .debug_struct("Complete")
                .field("m4_len", &m4_frame.len())
                .field("ptk_tk", &"[REDACTED]")
                .field("gtk", gtk)
                .finish(),
            Self::RetransmitM4(frame) => f
                .debug_struct("RetransmitM4")
                .field("len", &frame.len())
                .field("payload", &"[REDACTED]")
                .finish(),
            Self::GroupKeyRotated { m2_frame, gtk } => f
                .debug_struct("GroupKeyRotated")
                .field("m2_len", &m2_frame.len())
                .field("gtk", gtk)
                .finish(),
            Self::RetransmitGroupM2(frame) => f
                .debug_struct("RetransmitGroupM2")
                .field("len", &frame.len())
                .field("payload", &"[REDACTED]")
                .finish(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandshakeError {
    MalformedFrame,
    UnsupportedDescriptor,
    UnexpectedState,
    ReplayCounterRegression,
    NonceMismatch,
    InvalidMic,
    KeyUnwrapFailed,
    RsnIeMismatch,
    MissingGtk,
}

fn find_rsn_ie(key_data: &[u8]) -> Option<&[u8]> {
    let mut off = 0usize;
    while off < key_data.len() {
        let tag = key_data[off];
        if tag == 0xDD && off + 1 < key_data.len() && key_data[off + 1] == 0 {
            break;
        }
        if off + 2 > key_data.len() {
            break;
        }
        let len = key_data[off + 1] as usize;
        if off + 2 + len > key_data.len() {
            break;
        }
        if tag == 48 {
            return Some(&key_data[off..off + 2 + len]);
        }
        off += 2 + len;
    }
    None
}

struct PendingRekey {
    anonce: [u8; 32],
    snonce: [u8; 32],
    ptk: Ptk,
}

/// Pure IEEE 802.11i WPA2-PSK 4-Way and Group Key Handshake engine.
pub struct FourWayHandshake {
    pmk: [u8; 32],
    aa: [u8; 6],
    spa: [u8; 6],
    next_snonce: [u8; 32],
    sta_rsn_ie: Vec<u8>,
    ap_rsn_ie: Vec<u8>,
    installed_ptk: Option<Ptk>,
    installed_anonce: Option<[u8; 32]>,
    installed_gtk: Option<GtkKey>,
    pending: Option<PendingRekey>,
    last_replay: Option<u64>,
}

impl core::fmt::Debug for FourWayHandshake {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FourWayHandshake")
            .field("authorized", &self.is_authorized())
            .field("rekey_pending", &self.pending.is_some())
            .field("last_replay", &self.last_replay)
            .field("keys", &"[REDACTED]")
            .finish()
    }
}

impl FourWayHandshake {
    pub fn new(
        pmk: [u8; 32],
        aa: [u8; 6],
        spa: [u8; 6],
        snonce: [u8; 32],
        sta_rsn_ie: Vec<u8>,
        ap_rsn_ie: Vec<u8>,
    ) -> Self {
        Self {
            pmk,
            aa,
            spa,
            next_snonce: snonce,
            sta_rsn_ie,
            ap_rsn_ie,
            installed_ptk: None,
            installed_anonce: None,
            installed_gtk: None,
            pending: None,
            last_replay: None,
        }
    }

    fn derive_next_snonce(&mut self, replay: u64, anonce: &[u8; 32]) -> [u8; 32] {
        let mut h1 = Sha1::new();
        h1.update(&self.next_snonce);
        h1.update(&replay.to_be_bytes());
        h1.update(anonce);
        let d1 = h1.finalize();
        let mut h2 = Sha1::new();
        h2.update(&d1);
        h2.update(&self.next_snonce);
        let d2 = h2.finalize();
        let mut out = [0u8; 32];
        out[..20].copy_from_slice(&d1);
        out[20..32].copy_from_slice(&d2[..12]);
        self.next_snonce = out;
        out
    }

    pub const fn is_authorized(&self) -> bool {
        self.installed_ptk.is_some()
    }

    pub const fn has_pending_rekey(&self) -> bool {
        self.pending.is_some()
    }

    /// Returns the currently installed (verified) PTK; never exposes an unverified pending PTK.
    pub fn ptk(&self) -> Option<Ptk> {
        self.installed_ptk
    }

    fn write_m4(version: u8, replay_counter: u64, kck: &[u8; 16], out: &mut Vec<u8>) {
        EapolKeyFrameRef {
            version,
            desc_type: EAPOL_DESC_TYPE_RSN,
            key_info: KEY_INFO_VERSION_HMAC_SHA1_AES
                | KEY_INFO_PAIRWISE
                | KEY_INFO_MIC
                | KEY_INFO_SECURE,
            key_len: 0,
            replay_counter,
            nonce: [0; 32],
            key_iv: [0; 16],
            key_rsc: [0; 8],
            key_mic: [0; 16],
            key_data: &[],
        }
        .serialize_into(Some(kck), out);
    }

    fn validate_m3_body(
        &self,
        frame: &EapolKeyFrameRef<'_>,
        raw: &[u8],
        ptk: &Ptk,
    ) -> Result<GtkKey, HandshakeError> {
        if !frame.verify_mic(raw, &ptk.kck) {
            return Err(HandshakeError::InvalidMic);
        }
        let unwrapped = aes_key_unwrap(&ptk.kek, frame.key_data)
            .map_err(|_| HandshakeError::KeyUnwrapFailed)?;
        if !self.ap_rsn_ie.is_empty() && find_rsn_ie(&unwrapped) != Some(self.ap_rsn_ie.as_slice())
        {
            return Err(HandshakeError::RsnIeMismatch);
        }
        let mut gtk = parse_gtk_kde(&unwrapped).ok_or(HandshakeError::MissingGtk)?;
        gtk.rsc.copy_from_slice(&frame.key_rsc[..6]);
        Ok(gtk)
    }

    /// Processes an incoming EAPOL-Key frame and writes the outgoing response PDU into `out_frame`
    /// without scratch frame/MIC allocations (`0` heap allocations on M1 -> M2).
    pub fn on_eapol_frame_into(
        &mut self,
        raw: &[u8],
        out_frame: &mut Vec<u8>,
    ) -> Result<HandshakeEvent, HandshakeError> {
        let frame = EapolKeyFrameRef::parse(raw).ok_or(HandshakeError::MalformedFrame)?;
        if frame.desc_type != EAPOL_DESC_TYPE_RSN
            || (frame.key_info & KEY_INFO_VERSION_MASK) != KEY_INFO_VERSION_HMAC_SHA1_AES
        {
            return Err(HandshakeError::UnsupportedDescriptor);
        }
        if (frame.key_info & KEY_INFO_ACK) == 0
            || (frame.key_info & (KEY_INFO_ERROR | KEY_INFO_REQUEST)) != 0
        {
            return Err(HandshakeError::UnexpectedState);
        }

        let is_pairwise = (frame.key_info & KEY_INFO_PAIRWISE) != 0;
        let has_mic = (frame.key_info & KEY_INFO_MIC) != 0;

        if is_pairwise && !has_mic {
            // Message 1 of 4-way handshake (initial join, benign retry, or pairwise rekey)
            if frame.nonce == [0; 32] {
                return Err(HandshakeError::NonceMismatch);
            }
            let benign_retry = self.last_replay == Some(frame.replay_counter)
                && self
                    .pending
                    .as_ref()
                    .is_some_and(|p| p.anonce == frame.nonce);
            if let Some(prev) = self.last_replay
                && frame.replay_counter <= prev
                && !benign_retry
            {
                return Err(HandshakeError::ReplayCounterRegression);
            }
            let (snonce, ptk) = if benign_retry {
                let p = self
                    .pending
                    .as_ref()
                    .ok_or(HandshakeError::UnexpectedState)?;
                (p.snonce, p.ptk)
            } else {
                // Keep initial caller-provided SNonce for the first join; rotate for rekeys.
                let snonce = if self.installed_ptk.is_some() || self.pending.is_some() {
                    self.derive_next_snonce(frame.replay_counter, &frame.nonce)
                } else {
                    self.next_snonce
                };
                let ptk = derive_ptk(&self.pmk, self.aa, self.spa, &frame.nonce, &snonce);
                self.pending = Some(PendingRekey {
                    anonce: frame.nonce,
                    snonce,
                    ptk,
                });
                self.last_replay = Some(frame.replay_counter);
                (snonce, ptk)
            };

            EapolKeyFrameRef {
                version: frame.version,
                desc_type: EAPOL_DESC_TYPE_RSN,
                key_info: KEY_INFO_VERSION_HMAC_SHA1_AES | KEY_INFO_PAIRWISE | KEY_INFO_MIC,
                key_len: 0,
                replay_counter: frame.replay_counter,
                nonce: snonce,
                key_iv: [0; 16],
                key_rsc: [0; 8],
                key_mic: [0; 16],
                key_data: &self.sta_rsn_ie,
            }
            .serialize_into(Some(&ptk.kck), out_frame);
            return Ok(HandshakeEvent::SendM2);
        }

        if is_pairwise && has_mic {
            // Message 3 of 4-way handshake (new completion or retransmitted M3 after lost M4)
            let req_bits = KEY_INFO_INSTALL | KEY_INFO_SECURE | KEY_INFO_ENC_KEY_DATA;
            if (frame.key_info & req_bits) != req_bits {
                return Err(HandshakeError::UnexpectedState);
            }
            if let Some(prev) = self.last_replay
                && frame.replay_counter <= prev
            {
                return Err(HandshakeError::ReplayCounterRegression);
            }

            // Case 1: Completes an in-flight initial handshake or pairwise rekey.
            if let Some(pending) = &self.pending {
                if frame.nonce == pending.anonce {
                    let pending_ptk = pending.ptk;
                    let pending_anonce = pending.anonce;
                    let gtk = self.validate_m3_body(&frame, raw, &pending_ptk)?;
                    self.pending = None;
                    self.installed_ptk = Some(pending_ptk);
                    self.installed_anonce = Some(pending_anonce);
                    self.installed_gtk = Some(gtk);
                    self.last_replay = Some(frame.replay_counter);
                    Self::write_m4(
                        frame.version,
                        frame.replay_counter,
                        &pending_ptk.kck,
                        out_frame,
                    );
                    return Ok(HandshakeEvent::Complete {
                        ptk_tk: pending_ptk.tk,
                        gtk: Some(gtk),
                    });
                }
                // If already authorized and the nonce matches the installed session, fall through
                // to handle a retransmitted M3 from before the rekey; otherwise fail with NonceMismatch.
                if self.installed_anonce != Some(frame.nonce) {
                    return Err(HandshakeError::NonceMismatch);
                }
            }

            // Case 2: Retransmitted M3 after a lost M4 on an already-authorized session.
            // Validate strictly against the installed PTK and acknowledge WITHOUT reinstalling keys
            // (preserving CCMP transmit PN monotonicity / KRACK safety).
            if let (Some(inst_ptk), Some(inst_anonce)) = (self.installed_ptk, self.installed_anonce)
            {
                if frame.nonce != inst_anonce {
                    return Err(HandshakeError::NonceMismatch);
                }
                let _gtk = self.validate_m3_body(&frame, raw, &inst_ptk)?;
                self.last_replay = Some(frame.replay_counter);
                Self::write_m4(
                    frame.version,
                    frame.replay_counter,
                    &inst_ptk.kck,
                    out_frame,
                );
                return Ok(HandshakeEvent::RetransmitM4);
            }

            return Err(HandshakeError::UnexpectedState);
        }

        // Group Key Handshake Message 1 (authenticated with the installed PTK only)
        if !is_pairwise && has_mic && (frame.key_info & KEY_INFO_SECURE) != 0 {
            let ptk = self.installed_ptk.ok_or(HandshakeError::UnexpectedState)?;
            if let Some(prev) = self.last_replay
                && frame.replay_counter <= prev
            {
                return Err(HandshakeError::ReplayCounterRegression);
            }
            if !frame.verify_mic(raw, &ptk.kck) {
                return Err(HandshakeError::InvalidMic);
            }
            if (frame.key_info & KEY_INFO_ENC_KEY_DATA) == 0 {
                return Err(HandshakeError::KeyUnwrapFailed);
            }
            let unwrapped = aes_key_unwrap(&ptk.kek, frame.key_data)
                .map_err(|_| HandshakeError::KeyUnwrapFailed)?;
            let mut gtk = parse_gtk_kde(&unwrapped).ok_or(HandshakeError::MissingGtk)?;
            gtk.rsc.copy_from_slice(&frame.key_rsc[..6]);
            self.last_replay = Some(frame.replay_counter);

            EapolKeyFrameRef {
                version: frame.version,
                desc_type: EAPOL_DESC_TYPE_RSN,
                key_info: KEY_INFO_VERSION_HMAC_SHA1_AES | KEY_INFO_MIC | KEY_INFO_SECURE,
                key_len: 0,
                replay_counter: frame.replay_counter,
                nonce: [0; 32],
                key_iv: [0; 16],
                key_rsc: [0; 8],
                key_mic: [0; 16],
                key_data: &[],
            }
            .serialize_into(Some(&ptk.kck), out_frame);
            if self
                .installed_gtk
                .is_some_and(|cur| cur.key_id == gtk.key_id && cur.key == gtk.key)
            {
                return Ok(HandshakeEvent::RetransmitGroupM2);
            }
            self.installed_gtk = Some(gtk);
            return Ok(HandshakeEvent::GroupKeyRotated { gtk });
        }

        Err(HandshakeError::UnexpectedState)
    }

    pub fn on_eapol_frame(&mut self, raw: &[u8]) -> Result<HandshakeOutput, HandshakeError> {
        let mut frame = Vec::new();
        let ev = self.on_eapol_frame_into(raw, &mut frame)?;
        Ok(match ev {
            HandshakeEvent::SendM2 => HandshakeOutput::SendM2(frame),
            HandshakeEvent::Complete { ptk_tk, gtk } => HandshakeOutput::Complete {
                m4_frame: frame,
                ptk_tk,
                gtk,
            },
            HandshakeEvent::RetransmitM4 => HandshakeOutput::RetransmitM4(frame),
            HandshakeEvent::GroupKeyRotated { gtk } => HandshakeOutput::GroupKeyRotated {
                m2_frame: frame,
                gtk,
            },
            HandshakeEvent::RetransmitGroupM2 => HandshakeOutput::RetransmitGroupM2(frame),
        })
    }
}
