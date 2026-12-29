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
