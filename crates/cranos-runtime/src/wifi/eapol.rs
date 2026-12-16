//! Pure `no_std + alloc` IEEE 802.11i EAPOL-Key (EtherType `0x888E`) 4-Way Handshake
//! and Group Key Handshake state machine for WPA2-PSK CCMP-128.

use alloc::vec;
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

#[derive(Clone, Debug, PartialEq, Eq)]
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

impl EapolKeyFrame {
    pub fn parse(raw: &[u8]) -> Option<Self> {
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
        let key_data = raw[EAPOL_KEY_FIXED_LEN..EAPOL_KEY_FIXED_LEN + key_data_len].to_vec();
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
            key_data,
        })
    }

    /// Serializes the EAPOL-Key frame and, when `kck` is provided, computes and writes the
    /// 16-byte HMAC-SHA1-128 MIC over the full EAPOL PDU.
    pub fn serialize(&self, kck: Option<&[u8; 16]>) -> Vec<u8> {
        let body_len = 95 + self.key_data.len();
        let mut buf = vec![0u8; 4 + body_len];
        buf[0] = self.version;
        buf[1] = EAPOL_TYPE_KEY;
        buf[2..4].copy_from_slice(&(body_len as u16).to_be_bytes());
        buf[4] = self.desc_type;
        buf[5..7].copy_from_slice(&self.key_info.to_be_bytes());
        buf[7..9].copy_from_slice(&self.key_len.to_be_bytes());
        buf[9..17].copy_from_slice(&self.replay_counter.to_be_bytes());
        buf[17..49].copy_from_slice(&self.nonce);
        buf[49..65].copy_from_slice(&self.key_iv);
        buf[65..73].copy_from_slice(&self.key_rsc);
        buf[97..99].copy_from_slice(&(self.key_data.len() as u16).to_be_bytes());
        buf[99..99 + self.key_data.len()].copy_from_slice(&self.key_data);
        if let Some(kck) = kck {
            let mic = hmac_sha1_128(kck, &buf);
            buf[81..97].copy_from_slice(&mic);
        } else {
            buf[81..97].copy_from_slice(&self.key_mic);
        }
        buf
    }

    pub fn verify_mic(&self, raw: &[u8], kck: &[u8; 16]) -> bool {
        let body_len = u16::from_be_bytes([raw[2], raw[3]]) as usize;
        if 4 + body_len > raw.len() {
            return false;
        }
        let mut copy = raw[..4 + body_len].to_vec();
        copy[81..97].fill(0);
        let expected = hmac_sha1_128(kck, &copy);
        ct_eq(&self.key_mic, &expected)
    }
}

/// Extracted Group Temporal Key (GTK) from decrypted RSN Key Data KDEs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct GtkKey {
    pub key_id: u8,
    pub key: [u8; 16],
}

impl core::fmt::Debug for GtkKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GtkKey")
            .field("key_id", &self.key_id)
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
            return Some(GtkKey { key_id, key });
        }
        off += 2 + len;
    }
    None
}

/// Actions emitted by [`FourWayHandshake`] for the caller/driver to execute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HandshakeOutput {
    /// Transmit Message 2 (`EAPOL-Key`) to the AP.
    SendM2(Vec<u8>),
    /// Transmit Message 4, install pairwise + group CCMP keys, and open the 802.1X data port.
    Complete {
        m4_frame: Vec<u8>,
        ptk_tk: [u8; 16],
        gtk: Option<GtkKey>,
    },
    /// Transmit Group Key Message 2 and install the rotated GTK.
    GroupKeyRotated { m2_frame: Vec<u8>, gtk: GtkKey },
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HandshakePhase {
    AwaitM1,
    AwaitM3,
    Authorized,
}

/// Pure IEEE 802.11i WPA2-PSK 4-Way and Group Key Handshake engine.
pub struct FourWayHandshake {
    pmk: [u8; 32],
    aa: [u8; 6],
    spa: [u8; 6],
    snonce: [u8; 32],
    sta_rsn_ie: Vec<u8>,
    ap_rsn_ie: Vec<u8>,
    phase: HandshakePhase,
    anonce: Option<[u8; 32]>,
    ptk: Option<Ptk>,
    last_replay: Option<u64>,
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
            snonce,
            sta_rsn_ie,
            ap_rsn_ie,
            phase: HandshakePhase::AwaitM1,
            anonce: None,
            ptk: None,
            last_replay: None,
        }
    }

    fn rotate_snonce(&mut self, replay: u64, anonce: &[u8; 32]) {
        let mut h1 = Sha1::new();
        h1.update(&self.snonce);
        h1.update(&replay.to_be_bytes());
        h1.update(anonce);
        let d1 = h1.finalize();
        let mut h2 = Sha1::new();
        h2.update(&d1);
        h2.update(&self.snonce);
        let d2 = h2.finalize();
        self.snonce[..20].copy_from_slice(&d1);
        self.snonce[20..32].copy_from_slice(&d2[..12]);
    }

    pub const fn is_authorized(&self) -> bool {
        matches!(self.phase, HandshakePhase::Authorized)
    }

    pub fn ptk(&self) -> Option<Ptk> {
        self.ptk
    }

    pub fn on_eapol_frame(&mut self, raw: &[u8]) -> Result<HandshakeOutput, HandshakeError> {
        let frame = EapolKeyFrame::parse(raw).ok_or(HandshakeError::MalformedFrame)?;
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
            // Message 1 of 4-way handshake (may also arrive as rekey or retry)
            if frame.nonce == [0; 32] {
                return Err(HandshakeError::NonceMismatch);
            }
            if let Some(prev) = self.last_replay {
                let benign_retry = self.phase == HandshakePhase::AwaitM3
                    && frame.replay_counter == prev
                    && self.anonce == Some(frame.nonce);
                if frame.replay_counter <= prev && !benign_retry {
                    return Err(HandshakeError::ReplayCounterRegression);
                }
            }
            if self.phase == HandshakePhase::Authorized {
                self.rotate_snonce(frame.replay_counter, &frame.nonce);
            }
            let ptk = derive_ptk(&self.pmk, self.aa, self.spa, &frame.nonce, &self.snonce);
            self.anonce = Some(frame.nonce);
            self.ptk = Some(ptk);
            self.last_replay = Some(frame.replay_counter);
            self.phase = HandshakePhase::AwaitM3;

            let m2 = EapolKeyFrame {
                version: frame.version,
                desc_type: EAPOL_DESC_TYPE_RSN,
                key_info: KEY_INFO_VERSION_HMAC_SHA1_AES | KEY_INFO_PAIRWISE | KEY_INFO_MIC,
                key_len: 0,
                replay_counter: frame.replay_counter,
                nonce: self.snonce,
                key_iv: [0; 16],
                key_rsc: [0; 8],
                key_mic: [0; 16],
                key_data: self.sta_rsn_ie.clone(),
            };
            return Ok(HandshakeOutput::SendM2(m2.serialize(Some(&ptk.kck))));
        }

        if is_pairwise && has_mic {
            // Message 3 of 4-way handshake (IEEE 802.11i requires Secure + Encrypted Key Data + Install)
            if self.phase != HandshakePhase::AwaitM3 {
                return Err(HandshakeError::UnexpectedState);
            }
            let req_bits = KEY_INFO_INSTALL | KEY_INFO_SECURE | KEY_INFO_ENC_KEY_DATA;
            if (frame.key_info & req_bits) != req_bits {
                return Err(HandshakeError::UnexpectedState);
            }
            if let Some(prev) = self.last_replay
                && frame.replay_counter <= prev
            {
                return Err(HandshakeError::ReplayCounterRegression);
            }
            let ptk = self.ptk.ok_or(HandshakeError::UnexpectedState)?;
            let anonce = self.anonce.ok_or(HandshakeError::UnexpectedState)?;
            if frame.nonce != anonce {
                return Err(HandshakeError::NonceMismatch);
            }
            if !frame.verify_mic(raw, &ptk.kck) {
                return Err(HandshakeError::InvalidMic);
            }

            let unwrapped = aes_key_unwrap(&ptk.kek, &frame.key_data)
                .map_err(|_| HandshakeError::KeyUnwrapFailed)?;
            if !self.ap_rsn_ie.is_empty()
                && find_rsn_ie(&unwrapped) != Some(self.ap_rsn_ie.as_slice())
            {
                return Err(HandshakeError::RsnIeMismatch);
            }
            let gtk = parse_gtk_kde(&unwrapped).ok_or(HandshakeError::MissingGtk)?;

            self.last_replay = Some(frame.replay_counter);
            self.phase = HandshakePhase::Authorized;

            let m4 = EapolKeyFrame {
                version: frame.version,
                desc_type: EAPOL_DESC_TYPE_RSN,
                key_info: KEY_INFO_VERSION_HMAC_SHA1_AES
                    | KEY_INFO_PAIRWISE
                    | KEY_INFO_MIC
                    | KEY_INFO_SECURE,
                key_len: 0,
                replay_counter: frame.replay_counter,
                nonce: [0; 32],
                key_iv: [0; 16],
                key_rsc: [0; 8],
                key_mic: [0; 16],
                key_data: Vec::new(),
            };
            return Ok(HandshakeOutput::Complete {
                m4_frame: m4.serialize(Some(&ptk.kck)),
                ptk_tk: ptk.tk,
                gtk: Some(gtk),
            });
        }

        // Group Key Handshake Message 1 (after 4-way authorization)
        if !is_pairwise && has_mic && (frame.key_info & KEY_INFO_SECURE) != 0 {
            if self.phase != HandshakePhase::Authorized {
                return Err(HandshakeError::UnexpectedState);
            }
            if let Some(prev) = self.last_replay
                && frame.replay_counter <= prev
            {
                return Err(HandshakeError::ReplayCounterRegression);
            }
            let ptk = self.ptk.ok_or(HandshakeError::UnexpectedState)?;
            if !frame.verify_mic(raw, &ptk.kck) {
                return Err(HandshakeError::InvalidMic);
            }
            if (frame.key_info & KEY_INFO_ENC_KEY_DATA) == 0 {
                return Err(HandshakeError::KeyUnwrapFailed);
            }
            let unwrapped = aes_key_unwrap(&ptk.kek, &frame.key_data)
                .map_err(|_| HandshakeError::KeyUnwrapFailed)?;
            let gtk = parse_gtk_kde(&unwrapped).ok_or(HandshakeError::MissingGtk)?;
            self.last_replay = Some(frame.replay_counter);

            let m2 = EapolKeyFrame {
                version: frame.version,
                desc_type: EAPOL_DESC_TYPE_RSN,
                key_info: KEY_INFO_VERSION_HMAC_SHA1_AES | KEY_INFO_MIC | KEY_INFO_SECURE,
                key_len: 0,
                replay_counter: frame.replay_counter,
                nonce: [0; 32],
                key_iv: [0; 16],
                key_rsc: [0; 8],
                key_mic: [0; 16],
                key_data: Vec::new(),
            };
            return Ok(HandshakeOutput::GroupKeyRotated {
                m2_frame: m2.serialize(Some(&ptk.kck)),
                gtk,
            });
        }

        Err(HandshakeError::UnexpectedState)
    }
}
