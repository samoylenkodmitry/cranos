//! Pure `no_std + alloc` IEEE 802.11 management and data frame codecs, RSN IE parsing,
//! channel/frequency mapping (2.4 GHz & 5 GHz including DFS), and LLC/SNAP Ethernet bridging.

use alloc::string::String;
use alloc::vec::Vec;

pub const ETH_TYPE_EAPOL: u16 = 0x888E;
pub const LLC_SNAP_HDR: [u8; 6] = [0xAA, 0xAA, 0x03, 0x00, 0x00, 0x00];

pub const FC_TYPE_MGMT: u16 = 0x0000;
pub const FC_TYPE_DATA: u16 = 0x0008;
pub const FC_SUBTYPE_ASSOC_REQ: u16 = 0x0000;
pub const FC_SUBTYPE_ASSOC_RESP: u16 = 0x0010;
pub const FC_SUBTYPE_PROBE_REQ: u16 = 0x0040;
pub const FC_SUBTYPE_PROBE_RESP: u16 = 0x0050;
pub const FC_SUBTYPE_BEACON: u16 = 0x0080;
pub const FC_SUBTYPE_DISASSOC: u16 = 0x00A0;
pub const FC_SUBTYPE_AUTH: u16 = 0x00B0;
pub const FC_SUBTYPE_DEAUTH: u16 = 0x00C0;
pub const FC_SUBTYPE_QOS_DATA: u16 = 0x0080;

pub const FC_TO_DS: u16 = 0x0100;
pub const FC_FROM_DS: u16 = 0x0200;
pub const FC_PROTECTED: u16 = 0x4000;
pub const FC_ORDER: u16 = 0x8000;

const RSN_OUI: [u8; 3] = [0x00, 0x0F, 0xAC];
pub const CIPHER_TKIP: [u8; 4] = [0x00, 0x0F, 0xAC, 0x02];
pub const CIPHER_CCMP_128: [u8; 4] = [0x00, 0x0F, 0xAC, 0x04];
pub const AKM_PSK: [u8; 4] = [0x00, 0x0F, 0xAC, 0x02];
pub const AKM_PSK_SHA256: [u8; 4] = [0x00, 0x0F, 0xAC, 0x06];
pub const AKM_SAE: [u8; 4] = [0x00, 0x0F, 0xAC, 0x08];

/// Standard 2.4 GHz and 5 GHz channels (including UNII-2e DFS channels such as 100 / 5500 MHz).
pub const STANDARD_CHANNELS: &[u8] = &[
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 36, 40, 44, 48, 52, 56, 60, 64, 100, 104, 108, 112,
    116, 120, 124, 128, 132, 136, 140, 144, 149, 153, 157, 161, 165,
];

pub const fn channel_to_freq_mhz(channel: u8) -> Option<u16> {
    match channel {
        1..=13 => Some(2407 + (channel as u16) * 5),
        14 => Some(2484),
        36..=177 => Some(5000 + (channel as u16) * 5),
        _ => None,
    }
}

pub const fn freq_mhz_to_channel(freq_mhz: u16) -> Option<u8> {
    match freq_mhz {
        2412..=2472 if (freq_mhz - 2407).is_multiple_of(5) => Some(((freq_mhz - 2407) / 5) as u8),
        2484 => Some(14),
        5180..=5885 if (freq_mhz - 5000).is_multiple_of(5) => Some(((freq_mhz - 5000) / 5) as u8),
        _ => None,
    }
}

pub const fn is_dfs_channel(channel: u8) -> bool {
    matches!(channel, 52..=64 | 100..=144)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecurityKind {
    Open,
    Wpa2PskCcmp,
    Wpa2Wpa3Transition,
    Wpa3Sae,
    Unsupported,
}

impl SecurityKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Wpa2PskCcmp => "wpa2-psk",
            Self::Wpa2Wpa3Transition => "wpa2/wpa3",
            Self::Wpa3Sae => "wpa3-sae",
            Self::Unsupported => "unsupported",
        }
    }

    pub const fn supports_wpa2_psk(self) -> bool {
        matches!(self, Self::Wpa2PskCcmp | Self::Wpa2Wpa3Transition)
    }
}

pub const RSN_CAP_MFPR: u16 = 0x0040;
pub const RSN_CAP_MFPC: u16 = 0x0080;

/// Parsed IEEE 802.11i RSN Information Element (Element ID 48).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RsnInfo {
    pub version: u16,
    pub group_cipher: [u8; 4],
    pub pairwise_ccmp: bool,
    pub akm_psk: bool,
    pub akm_psk_sha256: bool,
    pub akm_sae: bool,
    pub capabilities: u16,
}

impl RsnInfo {
    pub fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 8 {
            return None;
        }
        let version = u16::from_le_bytes([data[0], data[1]]);
        if version != 1 {
            return None;
        }
        let mut group_cipher = [0u8; 4];
        group_cipher.copy_from_slice(&data[2..6]);
        let pairwise_count = u16::from_le_bytes([data[6], data[7]]) as usize;
        let mut off = 8usize;
        if off + pairwise_count * 4 + 2 > data.len() {
            return None;
        }
        let mut pairwise_ccmp = false;
        for _ in 0..pairwise_count {
            if data[off..off + 4] == CIPHER_CCMP_128 {
                pairwise_ccmp = true;
            }
            off += 4;
        }
        let akm_count = u16::from_le_bytes([data[off], data[off + 1]]) as usize;
        off += 2;
        if off + akm_count * 4 > data.len() {
            return None;
        }
        let mut akm_psk = false;
        let mut akm_psk_sha256 = false;
        let mut akm_sae = false;
        for _ in 0..akm_count {
            let suite = &data[off..off + 4];
            if suite == AKM_PSK {
                akm_psk = true;
            } else if suite == AKM_PSK_SHA256 {
                akm_psk_sha256 = true;
            } else if suite == AKM_SAE {
                akm_sae = true;
            }
            off += 4;
        }
        let capabilities = if off + 2 <= data.len() {
            u16::from_le_bytes([data[off], data[off + 1]])
        } else {
            0
        };
        Some(Self {
            version,
            group_cipher,
            pairwise_ccmp,
            akm_psk,
            akm_psk_sha256,
            akm_sae,
            capabilities,
        })
    }

    pub const fn requires_pmf(&self) -> bool {
        (self.capabilities & RSN_CAP_MFPR) != 0
    }

    pub fn security_kind(&self) -> SecurityKind {
        // This STA only installs CCMP-128 pairwise/group keys and does not advertise
        // 802.11w Management Frame Protection; exclude TKIP-group and MFPR APs.
        if !self.pairwise_ccmp || self.group_cipher != CIPHER_CCMP_128 || self.requires_pmf() {
            return SecurityKind::Unsupported;
        }
        if self.akm_psk && self.akm_sae {
            SecurityKind::Wpa2Wpa3Transition
        } else if self.akm_psk {
            SecurityKind::Wpa2PskCcmp
        } else if self.akm_sae {
            SecurityKind::Wpa3Sae
        } else {
            SecurityKind::Unsupported
        }
    }

    /// Builds the STA's WPA2-PSK CCMP-128 RSN IE (including tag `48` and length `20`) matching
    /// the AP's advertised group cipher suite.
    pub fn build_sta_wpa2_ie(group_cipher: [u8; 4]) -> Vec<u8> {
        let mut ie = Vec::with_capacity(22);
        ie.push(48); // RSN Element ID
        ie.push(20); // Length
        ie.extend_from_slice(&1u16.to_le_bytes()); // Version 1
        let gc = if group_cipher[..3] == RSN_OUI {
            group_cipher
        } else {
            CIPHER_CCMP_128
        };
        ie.extend_from_slice(&gc);
        ie.extend_from_slice(&1u16.to_le_bytes()); // 1 pairwise cipher
        ie.extend_from_slice(&CIPHER_CCMP_128);
        ie.extend_from_slice(&1u16.to_le_bytes()); // 1 AKM
        ie.extend_from_slice(&AKM_PSK);
        ie.extend_from_slice(&0u16.to_le_bytes()); // RSN capabilities
        ie
    }
}

/// Discovered 802.11 BSS entry from a Beacon or Probe Response frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BssInfo {
    pub bssid: [u8; 6],
    pub ssid: String,
    pub channel: u8,
    pub freq_mhz: u16,
    pub rssi_dbm: i8,
    pub beacon_interval: u16,
    pub capability_info: u16,
    pub security: SecurityKind,
    pub group_cipher: [u8; 4],
    pub rsn_ie: Vec<u8>,
    pub supported_rates: Vec<u8>,
    pub last_seen_ns: u64,
}

/// Bounded scan result cache deduplicated by BSSID and ordered by signal strength.
#[derive(Clone, Debug, Default)]
pub struct ScanTable {
    entries: Vec<BssInfo>,
}

const MAX_SCAN_ENTRIES: usize = 64;

impl ScanTable {
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn entries(&self) -> &[BssInfo] {
        &self.entries
    }

    pub fn upsert(&mut self, info: BssInfo) {
        if let Some(existing) = self.entries.iter_mut().find(|e| e.bssid == info.bssid) {
            if info.ssid.is_empty() && !existing.ssid.is_empty() {
                let kept_ssid = core::mem::take(&mut existing.ssid);
                *existing = info;
                existing.ssid = kept_ssid;
            } else {
                *existing = info;
            }
        } else {
            if self.entries.len() >= MAX_SCAN_ENTRIES
                && let Some((worst_idx, _)) = self
                    .entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.rssi_dbm)
            {
                if info.rssi_dbm <= self.entries[worst_idx].rssi_dbm {
                    return;
                }
                self.entries.swap_remove(worst_idx);
            }
            self.entries.push(info);
        }
        self.entries.sort_by(|a, b| {
            b.rssi_dbm
                .cmp(&a.rssi_dbm)
                .then_with(|| a.bssid.cmp(&b.bssid))
        });
    }

    pub fn best_for_ssid(&self, ssid: &str, require_wpa2: bool) -> Option<&BssInfo> {
        self.entries.iter().find(|e| {
            e.ssid == ssid
                && if require_wpa2 {
                    e.security.supports_wpa2_psk()
                } else {
                    e.security == SecurityKind::Open
                }
        })
    }
}

/// Parses an 802.11 Beacon or Probe Response management frame (without FCS).
pub fn parse_beacon_or_probe(
    frame: &[u8],
    rx_freq_mhz: u16,
    rssi_dbm: i8,
    now_ns: u64,
) -> Option<BssInfo> {
    if frame.len() < 36 {
        return None;
    }
    let fc = u16::from_le_bytes([frame[0], frame[1]]);
    if (fc & 0x000C) != FC_TYPE_MGMT {
        return None;
    }
    let subtype = fc & 0x00F0;
    if subtype != FC_SUBTYPE_BEACON && subtype != FC_SUBTYPE_PROBE_RESP {
        return None;
    }
    let mut bssid = [0u8; 6];
    bssid.copy_from_slice(&frame[16..22]);
    let beacon_interval = u16::from_le_bytes([frame[32], frame[33]]);
    let capability_info = u16::from_le_bytes([frame[34], frame[35]]);
    let privacy = (capability_info & 0x0010) != 0;

    let mut ssid = String::new();
    let mut ds_channel: Option<u8> = None;
    let mut ht_channel: Option<u8> = None;
    let mut rsn_raw: Vec<u8> = Vec::new();
    let mut rsn_parsed: Option<RsnInfo> = None;
    let mut supported_rates: Vec<u8> = Vec::new();

    let mut off = 36usize;
    while off + 2 <= frame.len() {
        let id = frame[off];
        let len = frame[off + 1] as usize;
        if off + 2 + len > frame.len() {
            break;
        }
        let body = &frame[off + 2..off + 2 + len];
        match id {
            0 if len <= 32 => {
                if !body.iter().all(|&b| b == 0)
                    && let Ok(s) = core::str::from_utf8(body)
                {
                    ssid = String::from(s);
                }
            }
            1 | 50 => {
                for &r in body {
                    if supported_rates.len() < 16 {
                        supported_rates.push(r);
                    }
                }
            }
            3 if len == 1 => {
                ds_channel = Some(body[0]);
            }
            48 => {
                if let Some(parsed) = RsnInfo::parse(body) {
                    rsn_raw = frame[off..off + 2 + len].to_vec();
                    rsn_parsed = Some(parsed);
                }
            }
            61 if len >= 1 => {
                ht_channel = Some(body[0]);
            }
            _ => {}
        }
        off += 2 + len;
    }

    let channel = freq_mhz_to_channel(rx_freq_mhz)
        .or(ds_channel)
        .or(ht_channel)
        .unwrap_or(0);
    let freq_mhz = if rx_freq_mhz != 0 {
        rx_freq_mhz
    } else {
        channel_to_freq_mhz(channel).unwrap_or(0)
    };
    let (security, group_cipher) = match rsn_parsed {
        Some(rsn) => (rsn.security_kind(), rsn.group_cipher),
        None if !privacy => (SecurityKind::Open, [0; 4]),
        None => (SecurityKind::Unsupported, [0; 4]),
    };

    Some(BssInfo {
        bssid,
        ssid,
        channel,
        freq_mhz,
        rssi_dbm,
        beacon_interval,
        capability_info,
        security,
        group_cipher,
        rsn_ie: rsn_raw,
        supported_rates,
        last_seen_ns: now_ns,
    })
}

fn push_mgmt_hdr(
    out: &mut Vec<u8>,
    subtype: u16,
    dst: [u8; 6],
    src: [u8; 6],
    bssid: [u8; 6],
    seq: u16,
) {
    out.extend_from_slice(&(FC_TYPE_MGMT | subtype).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // duration
    out.extend_from_slice(&dst);
    out.extend_from_slice(&src);
    out.extend_from_slice(&bssid);
    out.extend_from_slice(&(seq << 4).to_le_bytes());
}

/// Builds an 802.11 Open System Authentication Request (algorithm=0, seq=1, status=0).
pub fn build_auth_req(bssid: [u8; 6], sta_mac: [u8; 6], seq: u16) -> Vec<u8> {
    let mut frame = Vec::with_capacity(30);
    push_mgmt_hdr(&mut frame, FC_SUBTYPE_AUTH, bssid, sta_mac, bssid, seq);
    frame.extend_from_slice(&0u16.to_le_bytes()); // Open System
    frame.extend_from_slice(&1u16.to_le_bytes()); // Transaction seq 1
    frame.extend_from_slice(&0u16.to_le_bytes()); // Status code 0
    frame
}

/// Builds an 802.11 Association Request frame for either Open or WPA2-PSK CCMP networks.
pub fn build_assoc_req(
    bss: &BssInfo,
    sta_mac: [u8; 6],
    seq: u16,
    sta_rsn_ie: Option<&[u8]>,
) -> Vec<u8> {
    let mut frame = Vec::with_capacity(96);
    push_mgmt_hdr(
        &mut frame,
        FC_SUBTYPE_ASSOC_REQ,
        bss.bssid,
        sta_mac,
        bss.bssid,
        seq,
    );
    let cap: u16 = 0x0421 | if sta_rsn_ie.is_some() { 0x0010 } else { 0 }; // ESS | ShortPreamble | ShortSlot [| Privacy]
    frame.extend_from_slice(&cap.to_le_bytes());
    frame.extend_from_slice(&10u16.to_le_bytes()); // Listen interval

    // SSID IE (0)
    let ssid_b = bss.ssid.as_bytes();
    frame.push(0);
    frame.push(ssid_b.len().min(32) as u8);
    frame.extend_from_slice(&ssid_b[..ssid_b.len().min(32)]);

    // Supported Rates IE (1) & Extended Supported Rates IE (50)
    let default_rates: &[u8] = if bss.freq_mhz >= 5000 {
        &[0x8C, 0x12, 0x98, 0x24, 0xB0, 0x48, 0x60, 0x6C]
    } else {
        &[0x82, 0x84, 0x8B, 0x96, 0x0C, 0x12, 0x18, 0x24]
    };
    let rates: &[u8] = if bss.supported_rates.is_empty() {
        default_rates
    } else {
        &bss.supported_rates
    };
    let first_len = rates.len().min(8);
    frame.push(1);
    frame.push(first_len as u8);
    frame.extend_from_slice(&rates[..first_len]);
    if rates.len() > 8 {
        let ext = &rates[8..rates.len().min(16)];
        frame.push(50);
        frame.push(ext.len() as u8);
        frame.extend_from_slice(ext);
    }

    if let Some(rsn) = sta_rsn_ie {
        frame.extend_from_slice(rsn);
    }
    frame
}

/// Builds an 802.11 Deauthentication frame (default reason 3 = STA leaving BSS).
pub fn build_deauth(bssid: [u8; 6], sta_mac: [u8; 6], seq: u16, reason_code: u16) -> Vec<u8> {
    let mut frame = Vec::with_capacity(26);
    push_mgmt_hdr(&mut frame, FC_SUBTYPE_DEAUTH, bssid, sta_mac, bssid, seq);
    frame.extend_from_slice(&reason_code.to_le_bytes());
    frame
}

/// Decoded 802.11 management response relevant to STA association and lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MgmtResponse {
    Auth {
        dst_mac: [u8; 6],
        bssid: [u8; 6],
        algorithm: u16,
        seq_num: u16,
        status_code: u16,
    },
    AssocResp {
        dst_mac: [u8; 6],
        bssid: [u8; 6],
        status_code: u16,
        aid: u16,
    },
    Deauth {
        dst_mac: [u8; 6],
        bssid: [u8; 6],
        reason_code: u16,
    },
    Disassoc {
        dst_mac: [u8; 6],
        bssid: [u8; 6],
        reason_code: u16,
    },
}

pub fn parse_mgmt_response(frame: &[u8]) -> Option<MgmtResponse> {
    if frame.len() < 26 {
        return None;
    }
    let fc = u16::from_le_bytes([frame[0], frame[1]]);
    if (fc & 0x000C) != FC_TYPE_MGMT {
        return None;
    }
    // AP -> STA management frames must carry TA == BSSID.
    if frame[10..16] != frame[16..22] {
        return None;
    }
    let mut dst_mac = [0u8; 6];
    dst_mac.copy_from_slice(&frame[4..10]);
    let mut bssid = [0u8; 6];
    bssid.copy_from_slice(&frame[16..22]);
    match fc & 0x00F0 {
        FC_SUBTYPE_AUTH if frame.len() >= 30 => Some(MgmtResponse::Auth {
            dst_mac,
            bssid,
            algorithm: u16::from_le_bytes([frame[24], frame[25]]),
            seq_num: u16::from_le_bytes([frame[26], frame[27]]),
            status_code: u16::from_le_bytes([frame[28], frame[29]]),
        }),
        FC_SUBTYPE_ASSOC_RESP if frame.len() >= 30 => Some(MgmtResponse::AssocResp {
            dst_mac,
            bssid,
            status_code: u16::from_le_bytes([frame[26], frame[27]]),
            aid: u16::from_le_bytes([frame[28], frame[29]]) & 0x3FFF,
        }),
        FC_SUBTYPE_DEAUTH => Some(MgmtResponse::Deauth {
            dst_mac,
            bssid,
            reason_code: u16::from_le_bytes([frame[24], frame[25]]),
        }),
        FC_SUBTYPE_DISASSOC => Some(MgmtResponse::Disassoc {
            dst_mac,
            bssid,
            reason_code: u16::from_le_bytes([frame[24], frame[25]]),
        }),
        _ => None,
    }
}

/// Encapsulates a standard Ethernet II frame into an IEEE 802.11 STA->AP Data frame with LLC/SNAP.
pub fn encap_eth_to_80211_data(
    bssid: [u8; 6],
    eth_frame: &[u8],
    seq: u16,
    protected: bool,
) -> Option<Vec<u8>> {
    if eth_frame.len() < 14 {
        return None;
    }
    let dst_mac = &eth_frame[0..6];
    let src_mac = &eth_frame[6..12];
    let eth_type = &eth_frame[12..14];
    let payload = &eth_frame[14..];

    let mut out = Vec::with_capacity(24 + 8 + payload.len());
    let fc = FC_TYPE_DATA | FC_TO_DS | if protected { FC_PROTECTED } else { 0 };
    out.extend_from_slice(&fc.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&bssid); // Addr1 = RA / BSSID
    out.extend_from_slice(src_mac); // Addr2 = TA / SA
    out.extend_from_slice(dst_mac); // Addr3 = DA
    out.extend_from_slice(&(seq << 4).to_le_bytes());
    out.extend_from_slice(&LLC_SNAP_HDR);
    out.extend_from_slice(eth_type);
    out.extend_from_slice(payload);
    Some(out)
}

/// Decapsulates a decrypted IEEE 802.11 AP->STA Data or QoS Data frame (including 802.11n/ac/ax
/// A-MSDU aggregates) into one or more standard Ethernet II frames.
pub fn decap_80211_data_to_eth_frames(frame: &[u8]) -> Vec<Vec<u8>> {
    if frame.len() < 24 + 8 {
        return Vec::new();
    }
    let fc = u16::from_le_bytes([frame[0], frame[1]]);
    if (fc & 0x000C) != FC_TYPE_DATA {
        return Vec::new();
    }
    // Expect infrastructure AP -> STA (FromDS=1, ToDS=0)
    if (fc & (FC_TO_DS | FC_FROM_DS)) != FC_FROM_DS {
        return Vec::new();
    }
    let subtype = fc & 0x00F0;
    // Ignore Null Data frames (subtype 4 or 12)
    if (subtype & 0x0040) != 0 {
        return Vec::new();
    }
    let is_qos = (subtype & FC_SUBTYPE_QOS_DATA) != 0;
    let mut hdr_len = 24usize;
    let mut is_amsdu = false;
    if is_qos {
        if frame.len() < 26 {
            return Vec::new();
        }
        let qos_ctrl = u16::from_le_bytes([frame[24], frame[25]]);
        is_amsdu = (qos_ctrl & 0x0080) != 0;
        hdr_len += 2;
        if (fc & FC_ORDER) != 0 {
            hdr_len += 4;
        }
    }
    if frame.len() < hdr_len + 8 {
        return Vec::new();
    }

    if is_amsdu {
        let mut out = Vec::new();
        let mut off = hdr_len;
        while off + 14 + 8 <= frame.len() && out.len() < 64 {
            let da = &frame[off..off + 6];
            let sa = &frame[off + 6..off + 12];
            let msdu_len = u16::from_be_bytes([frame[off + 12], frame[off + 13]]) as usize;
            let body_start = off + 14;
            let body_end = body_start.saturating_add(msdu_len);
            if msdu_len < 8 || body_end > frame.len() {
                break;
            }
            if frame[body_start..body_start + 6] == LLC_SNAP_HDR {
                let mut eth = Vec::with_capacity(14 + msdu_len - 8);
                eth.extend_from_slice(da);
                eth.extend_from_slice(sa);
                eth.extend_from_slice(&frame[body_start + 6..body_end]);
                out.push(eth);
            }
            let sub_total = 14 + msdu_len;
            let padded = (sub_total + 3) & !3;
            match off.checked_add(padded) {
                Some(next) if next > off => off = next,
                _ => break,
            }
        }
        return out;
    }

    let snap = &frame[hdr_len..hdr_len + 8];
    if snap[..6] != LLC_SNAP_HDR {
        return Vec::new();
    }
    let dst_mac = &frame[4..10]; // Addr1 = DA
    let src_mac = &frame[16..22]; // Addr3 = SA
    let payload = &frame[hdr_len + 8..];

    let mut eth = Vec::with_capacity(14 + payload.len());
    eth.extend_from_slice(dst_mac);
    eth.extend_from_slice(src_mac);
    eth.extend_from_slice(&snap[6..8]);
    eth.extend_from_slice(payload);
    alloc::vec![eth]
}

/// Convenience helper decapsulating a single non-A-MSDU 802.11 Data frame to Ethernet II.
pub fn decap_80211_data_to_eth(frame: &[u8]) -> Option<Vec<u8>> {
    let mut frames = decap_80211_data_to_eth_frames(frame);
    if frames.len() == 1 {
        frames.pop()
    } else {
        None
    }
}
