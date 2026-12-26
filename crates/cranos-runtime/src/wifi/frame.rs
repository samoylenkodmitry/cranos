#![forbid(unsafe_code)]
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
pub const FC_RETRY: u16 = 0x0800;
pub const FC_PROTECTED: u16 = 0x4000;
pub const FC_ORDER: u16 = 0x8000;

pub const HT_CAP_LDPC: u16 = 1 << 0;
pub const HT_CAP_SUPP_WIDTH_40: u16 = 1 << 1;
pub const HT_CAP_SMPS_DISABLED: u16 = 3 << 2;
pub const HT_CAP_SGI_20: u16 = 1 << 5;
pub const HT_CAP_SGI_40: u16 = 1 << 6;
pub const HT_CAP_TX_STBC: u16 = 1 << 7;
pub const HT_CAP_RX_STBC_1SS: u16 = 1 << 8;
pub const HT_CAP_RX_STBC_MASK: u16 = 3 << 8;

pub const VHT_CAP_RX_LDPC: u32 = 1 << 4;
pub const VHT_CAP_SGI_80: u32 = 1 << 5;
pub const VHT_CAP_TX_STBC: u32 = 1 << 7;
pub const VHT_CAP_RX_STBC_1SS: u32 = 1 << 8;
pub const VHT_CAP_RX_STBC_MASK: u32 = 7 << 8;
pub const VHT_CAP_MAX_AMPDU_SHIFT: u32 = 23;
pub const VHT_CAP_MAX_AMPDU_MASK: u32 = 7 << VHT_CAP_MAX_AMPDU_SHIFT;

const WMM_OUI_TYPE: [u8; 4] = [0x00, 0x50, 0xF2, 0x02];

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

    /// Writes the STA's WPA2-PSK CCMP-128 RSN IE (`22` bytes) directly into `out` without
    /// allocating when `out` has capacity.
    pub fn write_sta_wpa2_ie_into(group_cipher: [u8; 4], out: &mut Vec<u8>) {
        out.clear();
        let gc = if group_cipher[..3] == RSN_OUI {
            group_cipher
        } else {
            CIPHER_CCMP_128
        };
        let mut ie = [0u8; 22];
        ie[0] = 48; // RSN Element ID
        ie[1] = 20; // Length
        ie[2..4].copy_from_slice(&1u16.to_le_bytes()); // Version 1
        ie[4..8].copy_from_slice(&gc);
        ie[8..10].copy_from_slice(&1u16.to_le_bytes()); // 1 pairwise cipher
        ie[10..14].copy_from_slice(&CIPHER_CCMP_128);
        ie[14..16].copy_from_slice(&1u16.to_le_bytes()); // 1 AKM
        ie[16..20].copy_from_slice(&AKM_PSK);
        ie[20..22].copy_from_slice(&0u16.to_le_bytes()); // RSN capabilities
        out.extend_from_slice(&ie);
    }

    /// Builds the STA's WPA2-PSK CCMP-128 RSN IE (including tag `48` and length `20`) matching
    /// the AP's advertised group cipher suite.
    pub fn build_sta_wpa2_ie(group_cipher: [u8; 4]) -> Vec<u8> {
        let mut ie = Vec::with_capacity(22);
        Self::write_sta_wpa2_ie_into(group_cipher, &mut ie);
        ie
    }
}

/// Secondary 20 MHz channel offset from IEEE 802.11 HT Operation IE (ID 61).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SecondaryChannel {
    #[default]
    None,
    Above,
    Below,
}

/// Active Wi-Fi physical layer mode negotiated with the AP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WifiMode {
    #[default]
    Legacy,
    Ht,
    Vht,
}

impl WifiMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Ht => "ht",
            Self::Vht => "vht",
        }
    }
}

/// Active Wi-Fi channel bandwidth negotiated with the AP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChannelWidth {
    #[default]
    Mhz20,
    Mhz40,
    Mhz80,
}

impl ChannelWidth {
    pub const fn mhz(self) -> u16 {
        match self {
            Self::Mhz20 => 20,
            Self::Mhz40 => 40,
            Self::Mhz80 => 80,
        }
    }
}

/// Parsed IEEE 802.11n HT Capabilities (IE 45) and HT Operation (IE 61) peer parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HtPeerInfo {
    pub cap_info: u16,
    pub ampdu_params: u8,
    pub rx_mcs_mask: [u8; 2],
    pub has_op: bool,
    pub primary_channel: u8,
    pub secondary_channel: SecondaryChannel,
    pub sta_chan_width_40: bool,
}

/// Parsed IEEE 802.11ac VHT Capabilities (IE 191) and VHT Operation (IE 192) peer parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VhtPeerInfo {
    pub cap_info: u32,
    pub rx_mcs_map: u16,
    pub has_op: bool,
    pub op_chan_width: u8,
    pub center_freq_seg0: u8,
}

/// Negotiated per-association radio link configuration passed to the Wi-Fi hardware driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssocLinkConfig {
    pub qos: bool,
    pub mode: WifiMode,
    pub width: ChannelWidth,
    pub secondary_channel: SecondaryChannel,
    pub vht_center_chan: u8,
    pub non_ht_rates: u16,
    pub ht_rx_mcs: [u8; 2],
    pub vht_rx_mcs_map: u16,
    pub sgi_20: bool,
    pub sgi_40: bool,
    pub sgi_80: bool,
    pub rx_stbc: bool,
    pub rx_ldpc: bool,
    pub max_ampdu_exp: u8,
    pub min_mpdu_spacing: u8,
}

impl Default for AssocLinkConfig {
    fn default() -> Self {
        Self {
            qos: false,
            mode: WifiMode::Legacy,
            width: ChannelWidth::Mhz20,
            secondary_channel: SecondaryChannel::None,
            vht_center_chan: 0,
            non_ht_rates: 0x0FF0,
            ht_rx_mcs: [0; 2],
            vht_rx_mcs_map: 0xFFFF,
            sgi_20: false,
            sgi_40: false,
            sgi_80: false,
            rx_stbc: false,
            rx_ldpc: false,
            max_ampdu_exp: 0,
            min_mpdu_spacing: 0,
        }
    }
}

impl AssocLinkConfig {
    /// Converts 802.11 Supported Rates / Extended Supported Rates bytes into the Intel MVM
    /// `non_ht_rates` bitmask (bits 0..3 = CCK 1..11 Mbps, bits 4..11 = OFDM 6..54 Mbps).
    pub fn legacy_rate_mask(supported_rates: &[u8], freq_mhz: u16) -> u16 {
        let mut mask = 0u16;
        for &raw in supported_rates {
            let bit = match raw & 0x7F {
                2 => Some(0),    // 1 Mbps
                4 => Some(1),    // 2 Mbps
                11 => Some(2),   // 5.5 Mbps
                22 => Some(3),   // 11 Mbps
                12 => Some(4),   // 6 Mbps
                18 => Some(5),   // 9 Mbps
                24 => Some(6),   // 12 Mbps
                36 => Some(7),   // 18 Mbps
                48 => Some(8),   // 24 Mbps
                72 => Some(9),   // 36 Mbps
                96 => Some(10),  // 48 Mbps
                108 => Some(11), // 54 Mbps
                _ => None,
            };
            if let Some(b) = bit {
                mask |= 1u16 << b;
            }
        }
        if freq_mhz >= 5000 {
            mask &= 0x0FF0;
        }
        if mask != 0 {
            mask
        } else if freq_mhz >= 5000 {
            0x0FF0
        } else {
            0x0FFF
        }
    }

    /// Computes the negotiated link mode, bandwidth, MCS masks, and SGI/STBC/LDPC flags by
    /// intersecting the scanned BSS advertisements with the AP's Association Response IEs.
    pub fn negotiate(
        bss: &BssInfo,
        resp_wmm: bool,
        resp_ht: Option<HtPeerInfo>,
        resp_vht: Option<VhtPeerInfo>,
    ) -> Self {
        let non_ht_rates = Self::legacy_rate_mask(&bss.supported_rates, bss.freq_mhz);
        let merged_ht = match (bss.ht, resp_ht) {
            (Some(b_ht), Some(r_ht)) if r_ht.rx_mcs_mask[0] != 0 => Some(HtPeerInfo {
                cap_info: r_ht.cap_info,
                ampdu_params: r_ht.ampdu_params,
                rx_mcs_mask: r_ht.rx_mcs_mask,
                has_op: r_ht.has_op || b_ht.has_op,
                primary_channel: if r_ht.has_op {
                    r_ht.primary_channel
                } else {
                    b_ht.primary_channel
                },
                secondary_channel: if r_ht.has_op {
                    r_ht.secondary_channel
                } else {
                    b_ht.secondary_channel
                },
                sta_chan_width_40: if r_ht.has_op {
                    r_ht.sta_chan_width_40
                } else {
                    b_ht.sta_chan_width_40
                },
            }),
            _ => None,
        };
        let merged_vht = match (merged_ht, bss.vht, resp_vht) {
            (Some(_), Some(b_vht), Some(r_vht))
                if bss.freq_mhz >= 5000 && (r_vht.rx_mcs_map & 0x3) != 3 =>
            {
                Some(VhtPeerInfo {
                    cap_info: r_vht.cap_info,
                    rx_mcs_map: r_vht.rx_mcs_map,
                    has_op: r_vht.has_op || b_vht.has_op,
                    op_chan_width: if r_vht.has_op {
                        r_vht.op_chan_width
                    } else {
                        b_vht.op_chan_width
                    },
                    center_freq_seg0: if r_vht.has_op {
                        r_vht.center_freq_seg0
                    } else {
                        b_vht.center_freq_seg0
                    },
                })
            }
            _ => None,
        };

        let Some(ht) = merged_ht else {
            return Self {
                qos: resp_wmm || bss.wmm,
                non_ht_rates,
                ..Self::default()
            };
        };

        let can_40 = (ht.cap_info & HT_CAP_SUPP_WIDTH_40) != 0
            && ht.sta_chan_width_40
            && ht.secondary_channel != SecondaryChannel::None;

        if let Some(vht) = merged_vht {
            let valid_80_center = vht.has_op
                && vht.op_chan_width >= 1
                && matches!(
                    (bss.channel as i16) - (vht.center_freq_seg0 as i16),
                    -6 | -2 | 2 | 6
                );
            let width = if valid_80_center {
                ChannelWidth::Mhz80
            } else if can_40 {
                ChannelWidth::Mhz40
            } else {
                ChannelWidth::Mhz20
            };
            let max_ampdu_exp =
                ((vht.cap_info & VHT_CAP_MAX_AMPDU_MASK) >> VHT_CAP_MAX_AMPDU_SHIFT) as u8;
            Self {
                qos: true,
                mode: WifiMode::Vht,
                width,
                secondary_channel: if width != ChannelWidth::Mhz20 {
                    ht.secondary_channel
                } else {
                    SecondaryChannel::None
                },
                vht_center_chan: if width == ChannelWidth::Mhz80 {
                    vht.center_freq_seg0
                } else {
                    0
                },
                non_ht_rates,
                ht_rx_mcs: ht.rx_mcs_mask,
                vht_rx_mcs_map: vht.rx_mcs_map,
                sgi_20: (ht.cap_info & HT_CAP_SGI_20) != 0,
                sgi_40: can_40 && (ht.cap_info & HT_CAP_SGI_40) != 0,
                sgi_80: width == ChannelWidth::Mhz80 && (vht.cap_info & VHT_CAP_SGI_80) != 0,
                rx_stbc: (vht.cap_info & VHT_CAP_RX_STBC_MASK) != 0,
                rx_ldpc: (vht.cap_info & VHT_CAP_RX_LDPC) != 0,
                max_ampdu_exp,
                min_mpdu_spacing: (ht.ampdu_params >> 2) & 0x07,
            }
        } else {
            let width = if can_40 {
                ChannelWidth::Mhz40
            } else {
                ChannelWidth::Mhz20
            };
            Self {
                qos: true,
                mode: WifiMode::Ht,
                width,
                secondary_channel: if width == ChannelWidth::Mhz40 {
                    ht.secondary_channel
                } else {
                    SecondaryChannel::None
                },
                vht_center_chan: 0,
                non_ht_rates,
                ht_rx_mcs: ht.rx_mcs_mask,
                vht_rx_mcs_map: 0xFFFF,
                sgi_20: (ht.cap_info & HT_CAP_SGI_20) != 0,
                sgi_40: width == ChannelWidth::Mhz40 && (ht.cap_info & HT_CAP_SGI_40) != 0,
                sgi_80: false,
                rx_stbc: (ht.cap_info & HT_CAP_RX_STBC_MASK) != 0,
                rx_ldpc: (ht.cap_info & HT_CAP_LDPC) != 0,
                max_ampdu_exp: ht.ampdu_params & 0x03,
                min_mpdu_spacing: (ht.ampdu_params >> 2) & 0x07,
            }
        }
    }

    /// Returns whether the AP accepts 2 spatial streams in the negotiated mode.
    pub const fn peer_supports_mimo2(&self) -> bool {
        match self.mode {
            WifiMode::Vht => ((self.vht_rx_mcs_map >> 2) & 0x3) != 3,
            WifiMode::Ht => self.ht_rx_mcs[1] != 0,
            WifiMode::Legacy => false,
        }
    }

    /// Computes the negotiated peak PHY rate in Mbps for initial link-speed reporting before
    /// the first firmware `TLC_MNG_UPDATE_NOTIF` arrives.
    pub const fn max_phy_mbps(&self, local_tx_streams: u8) -> u32 {
        let streams = if local_tx_streams >= 2 && self.peer_supports_mimo2() {
            2u32
        } else {
            1u32
        };
        match self.mode {
            WifiMode::Legacy => {
                if (self.non_ht_rates & (1 << 11)) != 0 {
                    54
                } else if (self.non_ht_rates & (1 << 10)) != 0 {
                    48
                } else if (self.non_ht_rates & (1 << 9)) != 0 {
                    36
                } else if (self.non_ht_rates & (1 << 8)) != 0 {
                    24
                } else {
                    11
                }
            }
            WifiMode::Ht => match (self.width, self.sgi_40, self.sgi_20) {
                (ChannelWidth::Mhz40, true, _) => 150 * streams,
                (ChannelWidth::Mhz40, false, _) => 135 * streams,
                (_, _, true) => 72 * streams,
                (_, _, false) => 65 * streams,
            },
            WifiMode::Vht => {
                let code = if streams == 2 {
                    (self.vht_rx_mcs_map >> 2) & 0x3
                } else {
                    self.vht_rx_mcs_map & 0x3
                };
                match (self.width, code, self.sgi_80, self.sgi_40, self.sgi_20) {
                    (ChannelWidth::Mhz80, 2, true, _, _) => 433 * streams,
                    (ChannelWidth::Mhz80, 2, false, _, _) => 390 * streams,
                    (ChannelWidth::Mhz80, 1, true, _, _) => 390 * streams,
                    (ChannelWidth::Mhz80, 1, false, _, _) => 351 * streams,
                    (ChannelWidth::Mhz80, _, true, _, _) => 325 * streams,
                    (ChannelWidth::Mhz80, _, false, _, _) => 293 * streams,
                    (ChannelWidth::Mhz40, 2, _, true, _) => 200 * streams,
                    (ChannelWidth::Mhz40, 2, _, false, _) => 180 * streams,
                    (ChannelWidth::Mhz40, _, _, true, _) => 150 * streams,
                    (ChannelWidth::Mhz40, _, _, false, _) => 135 * streams,
                    (ChannelWidth::Mhz20, 1 | 2, _, _, true) => 87 * streams,
                    (ChannelWidth::Mhz20, 1 | 2, _, _, false) => 78 * streams,
                    (ChannelWidth::Mhz20, _, _, _, true) => 72 * streams,
                    (ChannelWidth::Mhz20, _, _, _, false) => 65 * streams,
                }
            }
        }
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
    pub wmm: bool,
    pub ht: Option<HtPeerInfo>,
    pub vht: Option<VhtPeerInfo>,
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
        if let Some(pos) = self.entries.iter().position(|e| e.bssid == info.bssid) {
            let mut updated = info;
            if updated.ssid.is_empty() && !self.entries[pos].ssid.is_empty() {
                updated.ssid = core::mem::take(&mut self.entries[pos].ssid);
            }
            self.entries[pos] = updated;
            self.reposition_after_update(pos);
            return;
        }
        if self.entries.len() >= MAX_SCAN_ENTRIES {
            let min_rssi = self.entries[self.entries.len() - 1].rssi_dbm;
            if info.rssi_dbm <= min_rssi {
                return;
            }
            let worst_idx = self.entries.partition_point(|e| e.rssi_dbm > min_rssi);
            self.entries.remove(worst_idx);
        }
        let insert_idx = self.entries.partition_point(|e| {
            e.rssi_dbm > info.rssi_dbm || (e.rssi_dbm == info.rssi_dbm && e.bssid < info.bssid)
        });
        self.entries.insert(insert_idx, info);
    }

    /// Parses and inserts/updates a Beacon or Probe Response directly in-place, recycling existing
    /// BSSID entry buffers (`ssid`, `rsn_ie`, `supported_rates`) with zero heap allocations on refresh.
    pub fn upsert_beacon(
        &mut self,
        frame: &[u8],
        rx_freq_mhz: u16,
        rssi_dbm: i8,
        now_ns: u64,
    ) -> Option<()> {
        let hdr = parse_beacon_header(frame)?;
        if let Some(pos) = self.entries.iter().position(|e| e.bssid == hdr.bssid) {
            let existing = &mut self.entries[pos];
            existing.rssi_dbm = rssi_dbm;
            existing.beacon_interval = hdr.beacon_interval;
            existing.capability_info = hdr.capability_info;
            existing.last_seen_ns = now_ns;
            let ies = parse_beacon_ies_into(&frame[36..], &mut existing.supported_rates);
            if let Some(s) = ies.ssid {
                existing.ssid.clear();
                existing.ssid.push_str(s);
            }
            existing.rsn_ie.clear();
            if let Some(r) = ies.rsn_slice {
                existing.rsn_ie.extend_from_slice(r);
            }
            let (channel, freq_mhz, security, group_cipher) = finalize_beacon_meta(
                rx_freq_mhz,
                ies.ds_channel,
                ies.link_ies.ht_channel,
                hdr.privacy,
                ies.rsn_parsed,
            );
            existing.channel = channel;
            existing.freq_mhz = freq_mhz;
            existing.security = security;
            existing.group_cipher = group_cipher;
            existing.wmm = ies.link_ies.wmm;
            existing.ht = ies.link_ies.ht;
            existing.vht = ies.link_ies.vht;
            self.reposition_after_update(pos);
            return Some(());
        }
        let info = parse_beacon_or_probe(frame, rx_freq_mhz, rssi_dbm, now_ns)?;
        self.upsert(info);
        Some(())
    }

    fn reposition_after_update(&mut self, pos: usize) {
        let mut cur = pos;
        while cur > 0 && bss_cmp_desc(&self.entries[cur], &self.entries[cur - 1]).is_lt() {
            self.entries.swap(cur, cur - 1);
            cur -= 1;
        }
        while cur + 1 < self.entries.len()
            && bss_cmp_desc(&self.entries[cur + 1], &self.entries[cur]).is_lt()
        {
            self.entries.swap(cur, cur + 1);
            cur += 1;
        }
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

struct ParsedLinkIes {
    wmm: bool,
    ht: Option<HtPeerInfo>,
    vht: Option<VhtPeerInfo>,
    ht_channel: Option<u8>,
}

struct BeaconHeader {
    bssid: [u8; 6],
    beacon_interval: u16,
    capability_info: u16,
    privacy: bool,
}

fn bss_cmp_desc(a: &BssInfo, b: &BssInfo) -> core::cmp::Ordering {
    b.rssi_dbm
        .cmp(&a.rssi_dbm)
        .then_with(|| a.bssid.cmp(&b.bssid))
}

fn parse_beacon_header(frame: &[u8]) -> Option<BeaconHeader> {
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
    Some(BeaconHeader {
        bssid,
        beacon_interval,
        capability_info,
        privacy: (capability_info & 0x0010) != 0,
    })
}

struct ParsedBeaconIes<'a> {
    ssid: Option<&'a str>,
    ds_channel: Option<u8>,
    rsn_slice: Option<&'a [u8]>,
    rsn_parsed: Option<RsnInfo>,
    link_ies: ParsedLinkIes,
}

#[derive(Default)]
struct LinkIeAccum {
    wmm: bool,
    ht_cap: Option<(u16, u8, [u8; 2])>,
    ht_op: Option<(u8, SecondaryChannel, bool)>,
    vht_cap: Option<(u32, u16)>,
    vht_op: Option<(u8, u8)>,
    ht_channel: Option<u8>,
}

impl LinkIeAccum {
    #[inline]
    fn feed(&mut self, id: u8, body: &[u8]) {
        let len = body.len();
        match id {
            45 if len >= 26 => {
                let cap_info = u16::from_le_bytes([body[0], body[1]]);
                let ampdu_params = body[2];
                let rx_mcs_mask = [body[3], body[4]];
                self.ht_cap = Some((cap_info, ampdu_params, rx_mcs_mask));
            }
            61 if len >= 1 => {
                self.ht_channel = Some(body[0]);
                if len >= 22 {
                    let secondary = match body[1] & 0x03 {
                        1 => SecondaryChannel::Above,
                        3 => SecondaryChannel::Below,
                        _ => SecondaryChannel::None,
                    };
                    let sta_width_40 = (body[1] & 0x04) != 0;
                    self.ht_op = Some((body[0], secondary, sta_width_40));
                }
            }
            191 if len >= 12 => {
                let cap_info = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
                let rx_mcs_map = u16::from_le_bytes([body[4], body[5]]);
                self.vht_cap = Some((cap_info, rx_mcs_map));
            }
            192 if len >= 5 => {
                self.vht_op = Some((body[0], body[1]));
            }
            221 if len >= 7
                && body[0..4] == WMM_OUI_TYPE
                && (body[4] == 0x00 || body[4] == 0x01)
                && body[5] == 0x01 =>
            {
                self.wmm = true;
            }
            _ => {}
        }
    }

    fn finish(self) -> ParsedLinkIes {
        build_parsed_link_ies(
            self.wmm,
            self.ht_cap,
            self.ht_op,
            self.vht_cap,
            self.vht_op,
            self.ht_channel,
        )
    }
}

fn parse_beacon_ies_into<'a>(ies: &'a [u8], supported_rates: &mut Vec<u8>) -> ParsedBeaconIes<'a> {
    supported_rates.clear();
    let mut ssid: Option<&'a str> = None;
    let mut ds_channel: Option<u8> = None;
    let mut rsn_slice: Option<&'a [u8]> = None;
    let mut rsn_parsed: Option<RsnInfo> = None;
    let mut link = LinkIeAccum::default();

    let mut off = 0usize;
    while off + 2 <= ies.len() {
        let id = ies[off];
        let len = ies[off + 1] as usize;
        if off + 2 + len > ies.len() {
            break;
        }
        let body = &ies[off + 2..off + 2 + len];
        match id {
            0 if len <= 32 => {
                if !body.iter().all(|&b| b == 0)
                    && let Ok(s) = core::str::from_utf8(body)
                {
                    ssid = Some(s);
                }
            }
            1 | 50 => {
                let rem = 16usize.saturating_sub(supported_rates.len());
                let take = body.len().min(rem);
                if take > 0 {
                    if supported_rates.capacity() == 0 {
                        supported_rates.reserve(take.max(8));
                    }
                    supported_rates.extend_from_slice(&body[..take]);
                }
            }
            3 if len == 1 => {
                ds_channel = Some(body[0]);
            }
            48 => {
                if let Some(parsed) = RsnInfo::parse(body) {
                    rsn_slice = Some(&ies[off..off + 2 + len]);
                    rsn_parsed = Some(parsed);
                }
            }
            _ => link.feed(id, body),
        }
        off += 2 + len;
    }

    ParsedBeaconIes {
        ssid,
        ds_channel,
        rsn_slice,
        rsn_parsed,
        link_ies: link.finish(),
    }
}

fn finalize_beacon_meta(
    rx_freq_mhz: u16,
    ds_channel: Option<u8>,
    ht_channel: Option<u8>,
    privacy: bool,
    rsn_parsed: Option<RsnInfo>,
) -> (u8, u16, SecurityKind, [u8; 4]) {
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
    (channel, freq_mhz, security, group_cipher)
}

fn build_parsed_link_ies(
    wmm: bool,
    ht_cap: Option<(u16, u8, [u8; 2])>,
    ht_op: Option<(u8, SecondaryChannel, bool)>,
    vht_cap: Option<(u32, u16)>,
    vht_op: Option<(u8, u8)>,
    ht_channel: Option<u8>,
) -> ParsedLinkIes {
    let ht = ht_cap.map(|(cap_info, ampdu_params, rx_mcs_mask)| {
        let (has_op, primary_channel, secondary_channel, sta_chan_width_40) = match ht_op {
            Some((pri, sec, w40)) => (true, pri, sec, w40),
            None => (false, 0, SecondaryChannel::None, false),
        };
        HtPeerInfo {
            cap_info,
            ampdu_params,
            rx_mcs_mask,
            has_op,
            primary_channel,
            secondary_channel,
            sta_chan_width_40,
        }
    });
    let vht = vht_cap.map(|(cap_info, rx_mcs_map)| {
        let (has_op, op_chan_width, center_freq_seg0) = match vht_op {
            Some((w, seg0)) => (true, w, seg0),
            None => (false, 0, 0),
        };
        VhtPeerInfo {
            cap_info,
            rx_mcs_map,
            has_op,
            op_chan_width,
            center_freq_seg0,
        }
    });

    ParsedLinkIes {
        wmm,
        ht,
        vht,
        ht_channel,
    }
}

fn parse_link_ies(ies: &[u8]) -> ParsedLinkIes {
    let mut link = LinkIeAccum::default();
    let mut off = 0usize;
    while off + 2 <= ies.len() {
        let id = ies[off];
        let len = ies[off + 1] as usize;
        if off + 2 + len > ies.len() {
            break;
        }
        link.feed(id, &ies[off + 2..off + 2 + len]);
        off += 2 + len;
    }
    link.finish()
}

/// Parses an 802.11 Beacon or Probe Response management frame (without FCS).
pub fn parse_beacon_or_probe(
    frame: &[u8],
    rx_freq_mhz: u16,
    rssi_dbm: i8,
    now_ns: u64,
) -> Option<BssInfo> {
    let hdr = parse_beacon_header(frame)?;
    let mut supported_rates = Vec::new();
    let ies = parse_beacon_ies_into(&frame[36..], &mut supported_rates);
    let ssid = match ies.ssid {
        Some(s) => String::from(s),
        None => String::new(),
    };
    let rsn_ie = match ies.rsn_slice {
        Some(r) => r.to_vec(),
        None => Vec::new(),
    };
    let (channel, freq_mhz, security, group_cipher) = finalize_beacon_meta(
        rx_freq_mhz,
        ies.ds_channel,
        ies.link_ies.ht_channel,
        hdr.privacy,
        ies.rsn_parsed,
    );

    Some(BssInfo {
        bssid: hdr.bssid,
        ssid,
        channel,
        freq_mhz,
        rssi_dbm,
        beacon_interval: hdr.beacon_interval,
        capability_info: hdr.capability_info,
        security,
        group_cipher,
        rsn_ie,
        supported_rates,
        wmm: ies.link_ies.wmm,
        ht: ies.link_ies.ht,
        vht: ies.link_ies.vht,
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
    let mut hdr = [0u8; 24];
    hdr[0..2].copy_from_slice(&(FC_TYPE_MGMT | subtype).to_le_bytes());
    hdr[4..10].copy_from_slice(&dst);
    hdr[10..16].copy_from_slice(&src);
    hdr[16..22].copy_from_slice(&bssid);
    hdr[22..24].copy_from_slice(&(seq << 4).to_le_bytes());
    out.extend_from_slice(&hdr);
}

/// Writes an 802.11 Open System Authentication Request (`30` bytes) directly into `out`.
pub fn build_auth_req_into(bssid: [u8; 6], sta_mac: [u8; 6], seq: u16, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(30);
    push_mgmt_hdr(out, FC_SUBTYPE_AUTH, bssid, sta_mac, bssid, seq);
    out.extend_from_slice(&[0, 0, 1, 0, 0, 0]);
}

/// Builds an 802.11 Open System Authentication Request (algorithm=0, seq=1, status=0).
pub fn build_auth_req(bssid: [u8; 6], sta_mac: [u8; 6], seq: u16) -> Vec<u8> {
    let mut frame = Vec::with_capacity(30);
    build_auth_req_into(bssid, sta_mac, seq, &mut frame);
    frame
}

/// Builds an 802.11 Association Request frame directly into `out` without allocating when `out`
/// holds capacity.
pub fn build_assoc_req_into(
    bss: &BssInfo,
    sta_mac: [u8; 6],
    seq: u16,
    sta_rsn_ie: Option<&[u8]>,
    out: &mut Vec<u8>,
) {
    out.clear();
    out.reserve(128);
    push_mgmt_hdr(
        out,
        FC_SUBTYPE_ASSOC_REQ,
        bss.bssid,
        sta_mac,
        bss.bssid,
        seq,
    );
    let cap: u16 = 0x0421 | if sta_rsn_ie.is_some() { 0x0010 } else { 0 };
    let mut fixed = [0u8; 4];
    fixed[0..2].copy_from_slice(&cap.to_le_bytes());
    fixed[2..4].copy_from_slice(&10u16.to_le_bytes());
    out.extend_from_slice(&fixed);

    let ssid_b = bss.ssid.as_bytes();
    let ssid_len = ssid_b.len().min(32);
    out.push(0);
    out.push(ssid_len as u8);
    out.extend_from_slice(&ssid_b[..ssid_len]);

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
    out.push(1);
    out.push(first_len as u8);
    out.extend_from_slice(&rates[..first_len]);
    if rates.len() > 8 {
        let ext = &rates[8..rates.len().min(16)];
        out.push(50);
        out.push(ext.len() as u8);
        out.extend_from_slice(ext);
    }

    if let Some(rsn) = sta_rsn_ie {
        out.extend_from_slice(rsn);
    }

    if bss.ht.is_some() {
        let mut ht_ie = [0u8; 28];
        ht_ie[0] = 45;
        ht_ie[1] = 26;
        let ht_cap: u16 = HT_CAP_LDPC
            | HT_CAP_SUPP_WIDTH_40
            | HT_CAP_SMPS_DISABLED
            | HT_CAP_SGI_20
            | HT_CAP_SGI_40
            | HT_CAP_TX_STBC
            | HT_CAP_RX_STBC_1SS;
        ht_ie[2..4].copy_from_slice(&ht_cap.to_le_bytes());
        ht_ie[4] = (5 << 2) | 3;
        ht_ie[5] = 0xFF;
        ht_ie[6] = 0xFF;
        out.extend_from_slice(&ht_ie);
    }

    if bss.freq_mhz >= 5000 && bss.ht.is_some() && bss.vht.is_some() {
        let mut vht_ie = [0u8; 14];
        vht_ie[0] = 191;
        vht_ie[1] = 12;
        let vht_cap: u32 = VHT_CAP_RX_LDPC
            | VHT_CAP_SGI_80
            | VHT_CAP_TX_STBC
            | VHT_CAP_RX_STBC_1SS
            | (7 << VHT_CAP_MAX_AMPDU_SHIFT);
        vht_ie[2..6].copy_from_slice(&vht_cap.to_le_bytes());
        vht_ie[6..8].copy_from_slice(&0xFFFAu16.to_le_bytes());
        vht_ie[10..12].copy_from_slice(&0xFFFAu16.to_le_bytes());
        out.extend_from_slice(&vht_ie);
    }

    if bss.wmm || bss.ht.is_some() {
        out.extend_from_slice(&[221, 7, 0x00, 0x50, 0xF2, 0x02, 0x00, 0x01, 0x00]);
    }
}

/// Builds an 802.11 Association Request frame for either Open or WPA2-PSK CCMP networks.
pub fn build_assoc_req(
    bss: &BssInfo,
    sta_mac: [u8; 6],
    seq: u16,
    sta_rsn_ie: Option<&[u8]>,
) -> Vec<u8> {
    let mut frame = Vec::with_capacity(128);
    build_assoc_req_into(bss, sta_mac, seq, sta_rsn_ie, &mut frame);
    frame
}

/// Builds an 802.11 Deauthentication frame directly into `out`.
pub fn build_deauth_into(
    bssid: [u8; 6],
    sta_mac: [u8; 6],
    seq: u16,
    reason_code: u16,
    out: &mut Vec<u8>,
) {
    out.clear();
    out.reserve(26);
    push_mgmt_hdr(out, FC_SUBTYPE_DEAUTH, bssid, sta_mac, bssid, seq);
    out.extend_from_slice(&reason_code.to_le_bytes());
}

/// Builds an 802.11 Deauthentication frame (default reason 3 = STA leaving BSS).
pub fn build_deauth(bssid: [u8; 6], sta_mac: [u8; 6], seq: u16, reason_code: u16) -> Vec<u8> {
    let mut frame = Vec::with_capacity(26);
    build_deauth_into(bssid, sta_mac, seq, reason_code, &mut frame);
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
        wmm: bool,
        ht: Option<HtPeerInfo>,
        vht: Option<VhtPeerInfo>,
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
        FC_SUBTYPE_ASSOC_RESP if frame.len() >= 30 => {
            let link_ies = parse_link_ies(&frame[30..]);
            Some(MgmtResponse::AssocResp {
                dst_mac,
                bssid,
                status_code: u16::from_le_bytes([frame[26], frame[27]]),
                aid: u16::from_le_bytes([frame[28], frame[29]]) & 0x3FFF,
                wmm: link_ies.wmm,
                ht: link_ies.ht,
                vht: link_ies.vht,
            })
        }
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

/// Zero-allocation Ethernet II slice view yielded from a decapsulated 802.11 Data / A-MSDU frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecappedEthFrameRef<'a> {
    pub dst_mac: &'a [u8],
    pub src_mac: &'a [u8],
    pub eth_type_and_payload: &'a [u8],
}

impl<'a> DecappedEthFrameRef<'a> {
    /// Writes this Ethernet II frame directly into `out` without allocating when `out` has capacity.
    #[inline]
    pub fn write_into(&self, out: &mut Vec<u8>) {
        out.clear();
        let mut hdr = [0u8; 12];
        hdr[0..6].copy_from_slice(self.dst_mac);
        hdr[6..12].copy_from_slice(self.src_mac);
        out.reserve(12 + self.eth_type_and_payload.len());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(self.eth_type_and_payload);
    }
}

/// Encapsulates a standard Ethernet II frame into an IEEE 802.11 STA->AP QoS Data frame inside
/// caller buffer `out` with zero heap allocations once `out` has capacity.
#[inline]
pub fn encap_eth_to_80211_qos_data_into(
    bssid: [u8; 6],
    eth_frame: &[u8],
    seq: u16,
    tid: u8,
    protected: bool,
    out: &mut Vec<u8>,
) -> Option<()> {
    if eth_frame.len() < 14 {
        return None;
    }
    let payload = &eth_frame[14..];
    let fc =
        FC_TYPE_DATA | FC_SUBTYPE_QOS_DATA | FC_TO_DS | if protected { FC_PROTECTED } else { 0 };
    let mut hdr = [0u8; 34];
    hdr[0..2].copy_from_slice(&fc.to_le_bytes());
    hdr[4..10].copy_from_slice(&bssid);
    hdr[10..16].copy_from_slice(&eth_frame[6..12]);
    hdr[16..22].copy_from_slice(&eth_frame[0..6]);
    hdr[22..24].copy_from_slice(&(seq << 4).to_le_bytes());
    hdr[24..26].copy_from_slice(&((tid & 0x0F) as u16).to_le_bytes());
    hdr[26..32].copy_from_slice(&LLC_SNAP_HDR);
    hdr[32..34].copy_from_slice(&eth_frame[12..14]);

    out.clear();
    out.reserve(34 + payload.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
    Some(())
}

/// Encapsulates a standard Ethernet II frame into an IEEE 802.11 STA->AP QoS Data frame (26-byte
/// MAC header + LLC/SNAP) required for 802.11n HT and 802.11ac VHT transmission.
pub fn encap_eth_to_80211_qos_data(
    bssid: [u8; 6],
    eth_frame: &[u8],
    seq: u16,
    tid: u8,
    protected: bool,
) -> Option<Vec<u8>> {
    if eth_frame.len() < 14 {
        return None;
    }
    let mut out = Vec::with_capacity(26 + 8 + (eth_frame.len() - 14));
    encap_eth_to_80211_qos_data_into(bssid, eth_frame, seq, tid, protected, &mut out)?;
    Some(out)
}

/// Encapsulates a standard Ethernet II frame into an IEEE 802.11 STA->AP Data frame directly into
/// caller buffer `out` with zero heap allocations once `out` has capacity.
pub fn encap_eth_to_80211_data_into(
    bssid: [u8; 6],
    eth_frame: &[u8],
    seq: u16,
    protected: bool,
    out: &mut Vec<u8>,
) -> Option<()> {
    if eth_frame.len() < 14 {
        return None;
    }
    let payload = &eth_frame[14..];
    let fc = FC_TYPE_DATA | FC_TO_DS | if protected { FC_PROTECTED } else { 0 };
    let mut hdr = [0u8; 32];
    hdr[0..2].copy_from_slice(&fc.to_le_bytes());
    hdr[4..10].copy_from_slice(&bssid);
    hdr[10..16].copy_from_slice(&eth_frame[6..12]);
    hdr[16..22].copy_from_slice(&eth_frame[0..6]);
    hdr[22..24].copy_from_slice(&(seq << 4).to_le_bytes());
    hdr[24..30].copy_from_slice(&LLC_SNAP_HDR);
    hdr[30..32].copy_from_slice(&eth_frame[12..14]);

    out.clear();
    out.reserve(32 + payload.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
    Some(())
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
    let mut out = Vec::with_capacity(24 + 8 + (eth_frame.len() - 14));
    encap_eth_to_80211_data_into(bssid, eth_frame, seq, protected, &mut out)?;
    Some(out)
}

/// Decapsulates an IEEE 802.11 AP->STA Data or QoS Data frame (including A-MSDU aggregates)
/// without any heap allocations by streaming zero-copy [`DecappedEthFrameRef`] slices to `on_frame`.
#[inline]
pub fn visit_decap_80211_data_to_eth_refs<'a>(
    frame: &'a [u8],
    mut on_frame: impl FnMut(DecappedEthFrameRef<'a>),
) -> usize {
    if frame.len() < 24 + 8 {
        return 0;
    }
    let fc = u16::from_le_bytes([frame[0], frame[1]]);
    if (fc & 0x000C) != FC_TYPE_DATA || (fc & (FC_TO_DS | FC_FROM_DS)) != FC_FROM_DS {
        return 0;
    }
    let subtype = fc & 0x00F0;
    if (subtype & 0x0040) != 0 {
        return 0;
    }
    let is_qos = (subtype & FC_SUBTYPE_QOS_DATA) != 0;
    let mut hdr_len = 24usize;
    let mut is_amsdu = false;
    if is_qos {
        if frame.len() < 26 {
            return 0;
        }
        let qos_ctrl = u16::from_le_bytes([frame[24], frame[25]]);
        is_amsdu = (qos_ctrl & 0x0080) != 0;
        hdr_len += 2;
        if (fc & FC_ORDER) != 0 {
            hdr_len += 4;
        }
    }
    if frame.len() < hdr_len + 8 {
        return 0;
    }

    if is_amsdu {
        let mut count = 0usize;
        let mut off = hdr_len;
        while off + 14 + 8 <= frame.len() && count < 64 {
            let msdu_len = u16::from_be_bytes([frame[off + 12], frame[off + 13]]) as usize;
            let body_start = off + 14;
            let body_end = body_start.saturating_add(msdu_len);
            if msdu_len < 8 || body_end > frame.len() {
                break;
            }
            if frame[body_start..body_start + 6] == LLC_SNAP_HDR {
                on_frame(DecappedEthFrameRef {
                    dst_mac: &frame[off..off + 6],
                    src_mac: &frame[off + 6..off + 12],
                    eth_type_and_payload: &frame[body_start + 6..body_end],
                });
                count += 1;
            }
            let sub_total = 14 + msdu_len;
            let padded = (sub_total + 3) & !3;
            match off.checked_add(padded) {
                Some(next) if next > off => off = next,
                _ => break,
            }
        }
        return count;
    }

    let snap = &frame[hdr_len..hdr_len + 8];
    if snap[..6] != LLC_SNAP_HDR {
        return 0;
    }
    on_frame(DecappedEthFrameRef {
        dst_mac: &frame[4..10],
        src_mac: &frame[16..22],
        eth_type_and_payload: &frame[hdr_len + 6..],
    });
    1
}

/// Decapsulates a decrypted IEEE 802.11 AP->STA Data or QoS Data frame (including A-MSDU) into
/// `out` while recycling pre-allocated Ethernet buffers via `spare` (`0` steady-state allocations).
pub fn decap_80211_data_to_eth_frames_into(
    frame: &[u8],
    out: &mut Vec<Vec<u8>>,
    spare: &mut Vec<Vec<u8>>,
) {
    spare.append(out);
    visit_decap_80211_data_to_eth_refs(frame, |eth_ref| {
        let mut buf = spare.pop().unwrap_or_default();
        eth_ref.write_into(&mut buf);
        out.push(buf);
    });
}

/// Decapsulates a decrypted IEEE 802.11 AP->STA Data or QoS Data frame (including 802.11n/ac/ax
/// A-MSDU aggregates) into one or more standard Ethernet II frames.
pub fn decap_80211_data_to_eth_frames(frame: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    visit_decap_80211_data_to_eth_refs(frame, |eth_ref| {
        let mut eth = Vec::with_capacity(12 + eth_ref.eth_type_and_payload.len());
        eth_ref.write_into(&mut eth);
        out.push(eth);
    });
    out
}

/// Decapsulates a single non-A-MSDU (or 1-subframe A-MSDU) 802.11 Data frame directly into `out`
/// with zero heap allocations once `out` has capacity.
#[inline]
pub fn decap_80211_data_to_eth_into(frame: &[u8], out: &mut Vec<u8>) -> Option<()> {
    let mut matched: Option<DecappedEthFrameRef<'_>> = None;
    let mut count = 0usize;
    visit_decap_80211_data_to_eth_refs(frame, |eth_ref| {
        count += 1;
        if count == 1 {
            matched = Some(eth_ref);
        }
    });
    if count == 1
        && let Some(eth_ref) = matched
    {
        eth_ref.write_into(out);
        Some(())
    } else {
        None
    }
}

/// Convenience helper decapsulating a single non-A-MSDU 802.11 Data frame to Ethernet II.
pub fn decap_80211_data_to_eth(frame: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    decap_80211_data_to_eth_into(frame, &mut out)?;
    Some(out)
}
