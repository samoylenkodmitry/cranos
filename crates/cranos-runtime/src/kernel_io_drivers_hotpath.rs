#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path helpers for CranOS bare-metal I/O drivers:
//! Intel AX200 Wi-Fi (`ax200.rs`, `service.rs`, `firmware.rs`), USB xHCI & mediated USB serial
//! (`xhci.rs`, `usb_serial.rs`), Intel HDA audio (`hda.rs`), and SATA AHCI (`ahci.rs`).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::hda_xhci_hotpath::format_usb_port_into;
use crate::http_wire::write_mac;
use crate::net_irq::{IrqMode, NicIrqStats};
use crate::openai_sse::push_json_escape_loose;
use crate::usb_serial::{LineCoding, SerialSelftestReport};
use crate::wifi::frame::{
    ETH_TYPE_EAPOL, FC_FROM_DS, FC_ORDER, FC_PROTECTED, FC_RETRY, FC_SUBTYPE_QOS_DATA, FC_TO_DS,
    FC_TYPE_DATA, FC_TYPE_MGMT, LLC_SNAP_HDR,
};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn write_hex_u8_lower<W: fmt::Write>(out: &mut W, val: u8) -> fmt::Result {
    let bytes = [
        HEX_LOWER[(val >> 4) as usize],
        HEX_LOWER[(val & 0x0F) as usize],
    ];
    let s = core::str::from_utf8(&bytes).map_err(|_| fmt::Error)?;
    out.write_str(s)
}

#[inline]
fn write_hex_u16_lower<W: fmt::Write>(out: &mut W, val: u16) -> fmt::Result {
    let bytes = [
        HEX_LOWER[((val >> 12) & 0x0F) as usize],
        HEX_LOWER[((val >> 8) & 0x0F) as usize],
        HEX_LOWER[((val >> 4) & 0x0F) as usize],
        HEX_LOWER[(val & 0x0F) as usize],
    ];
    let s = core::str::from_utf8(&bytes).map_err(|_| fmt::Error)?;
    out.write_str(s)
}

#[inline]
fn write_hex_u32_lower<W: fmt::Write>(out: &mut W, val: u32) -> fmt::Result {
    let bytes = [
        HEX_LOWER[((val >> 28) & 0x0F) as usize],
        HEX_LOWER[((val >> 24) & 0x0F) as usize],
        HEX_LOWER[((val >> 20) & 0x0F) as usize],
        HEX_LOWER[((val >> 16) & 0x0F) as usize],
        HEX_LOWER[((val >> 12) & 0x0F) as usize],
        HEX_LOWER[((val >> 8) & 0x0F) as usize],
        HEX_LOWER[((val >> 4) & 0x0F) as usize],
        HEX_LOWER[(val & 0x0F) as usize],
    ];
    let s = core::str::from_utf8(&bytes).map_err(|_| fmt::Error)?;
    out.write_str(s)
}

#[inline]
fn write_u8_slice_debug<W: fmt::Write>(out: &mut W, slice: &[u8]) -> fmt::Result {
    out.write_str("[")?;
    for (i, &v) in slice.iter().enumerate() {
        if i > 0 {
            out.write_str(", ")?;
        }
        write!(out, "{v}")?;
    }
    out.write_str("]")
}

// ---------------------------------------------------------------------------
// Intel AX200 Wi-Fi zero-allocation TX/RX frame helpers
// ---------------------------------------------------------------------------

/// Encapsulates a standard Ethernet II frame into an IEEE 802.11 STA->AP Data or QoS Data frame
/// directly inside `dst`, returning the exact frame length in bytes without heap allocation.
pub fn encap_eth_to_80211_into(
    bssid: [u8; 6],
    eth_frame: &[u8],
    seq: u16,
    qos_tid: Option<u8>,
    protected: bool,
    dst: &mut [u8],
) -> Option<usize> {
    if eth_frame.len() < 14 {
        return None;
    }
    let payload = &eth_frame[14..];
    let hdr_len = if qos_tid.is_some() { 26usize } else { 24usize };
    let total = hdr_len.checked_add(8)?.checked_add(payload.len())?;
    if dst.len() < total {
        return None;
    }

    let mut fc = FC_TYPE_DATA | FC_TO_DS;
    if qos_tid.is_some() {
        fc |= FC_SUBTYPE_QOS_DATA;
    }
    if protected {
        fc |= FC_PROTECTED;
    }
    dst[0..2].copy_from_slice(&fc.to_le_bytes());
    dst[2..4].copy_from_slice(&0u16.to_le_bytes());
    dst[4..10].copy_from_slice(&bssid);
    dst[10..16].copy_from_slice(&eth_frame[6..12]);
    dst[16..22].copy_from_slice(&eth_frame[0..6]);
    dst[22..24].copy_from_slice(&(seq << 4).to_le_bytes());
    if let Some(tid) = qos_tid {
        dst[24..26].copy_from_slice(&u16::from(tid & 0x0F).to_le_bytes());
    }
    dst[hdr_len..hdr_len + 6].copy_from_slice(&LLC_SNAP_HDR);
    dst[hdr_len + 6..hdr_len + 8].copy_from_slice(&eth_frame[12..14]);
    dst[hdr_len + 8..total].copy_from_slice(payload);
    Some(total)
}

/// Encapsulates an EAPOL payload (`0x888E`) directly into an IEEE 802.11 STA->AP Data frame inside
/// `dst`, eliminating both the temporary Ethernet buffer and the temporary 802.11 `Vec<u8>`.
pub fn encap_eapol_to_80211_into(
    bssid: [u8; 6],
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    payload: &[u8],
    seq: u16,
    protected: bool,
    dst: &mut [u8],
) -> Option<usize> {
    let total = 32usize.checked_add(payload.len())?;
    if dst.len() < total {
        return None;
    }
    let fc = FC_TYPE_DATA | FC_TO_DS | if protected { FC_PROTECTED } else { 0 };
    dst[0..2].copy_from_slice(&fc.to_le_bytes());
    dst[2..4].copy_from_slice(&0u16.to_le_bytes());
    dst[4..10].copy_from_slice(&bssid);
    dst[10..16].copy_from_slice(&src_mac);
    dst[16..22].copy_from_slice(&dst_mac);
    dst[22..24].copy_from_slice(&(seq << 4).to_le_bytes());
    dst[24..30].copy_from_slice(&LLC_SNAP_HDR);
    dst[30..32].copy_from_slice(&ETH_TYPE_EAPOL.to_be_bytes());
    dst[32..total].copy_from_slice(payload);
    Some(total)
}

/// Decoded CCMP replay-check fields extracted directly from a raw AX200 RX MPDU without copying.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ax200CcmpMeta {
    pub is_mcast: bool,
    pub kid: u8,
    pub tid: u8,
    pub pn: u64,
    pub seq_num: u16,
    pub is_retry: bool,
}

/// Classification of hardware CCMP status for a protected AX200 RX Data MPDU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ax200CcmpCheck {
    Unprotected,
    Error,
    Valid(Ax200CcmpMeta),
}

/// Zero-copy inspection result for an Intel AX200 RX MPDU payload slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ax200RxMpduPlan {
    pub ftype: u16,
    pub subtype: u16,
    pub hdr_len: usize,
    pub pad_pos: Option<usize>,
    pub qos_off: usize,
    pub clear_amsdu_qos_bit: bool,
    pub is_null_data: bool,
    pub was_protected: bool,
    pub ccmp: Ax200CcmpCheck,
}

/// Hardware descriptor flags passed from `RxMpduDescV1` into [`inspect_ax200_rx_mpdu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ax200RxMpduFlags {
    pub has_hw_pad: bool,
    pub sec_ccm_enc: bool,
    pub dec_and_mic_ok: bool,
    pub is_amsdu: bool,
    pub non_qos_tid: u8,
}

/// Inspects a raw Intel AX200 RX MPDU slice (`&payload[desc_len..desc_len + mpdu_len]`) before any
/// copy or allocation, validating header lengths, hardware alignment padding, and CCMP IV fields.
pub fn inspect_ax200_rx_mpdu(raw_mpdu: &[u8], flags: Ax200RxMpduFlags) -> Option<Ax200RxMpduPlan> {
    if raw_mpdu.len() < 24 {
        return None;
    }
    let fc = u16::from_le_bytes([raw_mpdu[0], raw_mpdu[1]]);
    let ftype = fc & 0x000C;
    let subtype = fc & 0x00F0;

    let hdr_len = match ftype {
        FC_TYPE_MGMT => 24usize,
        FC_TYPE_DATA => {
            let mut h = 24usize;
            if (fc & (FC_TO_DS | FC_FROM_DS)) == (FC_TO_DS | FC_FROM_DS) {
                h += 6;
            }
            if (subtype & FC_SUBTYPE_QOS_DATA) != 0 {
                h += 2;
                if (fc & FC_ORDER) != 0 {
                    h += 4;
                }
            }
            h
        }
        _ => return None,
    };
    if raw_mpdu.len() < hdr_len {
        return None;
    }

    let pad_pos = if flags.has_hw_pad {
        let p = hdr_len + if flags.sec_ccm_enc { 8 } else { 0 };
        if p + 2 > raw_mpdu.len() {
            return None;
        }
        Some(p)
    } else {
        None
    };
    let unpadded_len = raw_mpdu.len() - if pad_pos.is_some() { 2 } else { 0 };

    let is_qos = ftype == FC_TYPE_DATA && (subtype & FC_SUBTYPE_QOS_DATA) != 0;
    let qos_off = if (fc & (FC_TO_DS | FC_FROM_DS)) == (FC_TO_DS | FC_FROM_DS) {
        30usize
    } else {
        24usize
    };
    let clear_amsdu_qos_bit = flags.is_amsdu && is_qos && qos_off + 2 <= unpadded_len;
    let is_null_data = ftype == FC_TYPE_DATA && (subtype & 0x0040) != 0;
    let was_protected = (fc & FC_PROTECTED) != 0;

    let ccmp = if ftype != FC_TYPE_DATA || is_null_data || !was_protected {
        Ax200CcmpCheck::Unprotected
    } else if !flags.sec_ccm_enc || !flags.dec_and_mic_ok || unpadded_len < hdr_len + 8 {
        Ax200CcmpCheck::Error
    } else {
        // When `sec_ccm_enc` is true, any hardware alignment pad sits at `hdr_len + 8`, so the
        // 8-byte CCMP IV always resides contiguously at `raw_mpdu[hdr_len..hdr_len + 8]`.
        let iv = &raw_mpdu[hdr_len..hdr_len + 8];
        if (iv[3] & 0x20) == 0 {
            Ax200CcmpCheck::Error
        } else {
            let is_mcast = (raw_mpdu[4] & 1) != 0;
            let kid = (iv[3] >> 6) & 3;
            let tid = if is_qos && qos_off < unpadded_len {
                raw_mpdu[qos_off] & 0x0F
            } else {
                flags.non_qos_tid
            };
            let seq_num = u16::from_le_bytes([raw_mpdu[22], raw_mpdu[23]]) >> 4;
            let pn: u64 = u64::from(iv[0])
                | (u64::from(iv[1]) << 8)
                | (u64::from(iv[4]) << 16)
                | (u64::from(iv[5]) << 24)
                | (u64::from(iv[6]) << 32)
                | (u64::from(iv[7]) << 40);
            Ax200CcmpCheck::Valid(Ax200CcmpMeta {
                is_mcast,
                kid,
                tid,
                pn,
                seq_num,
                is_retry: (fc & FC_RETRY) != 0,
            })
        }
    };

    Some(Ax200RxMpduPlan {
        ftype,
        subtype,
        hdr_len,
        pad_pos,
        qos_off,
        clear_amsdu_qos_bit,
        is_null_data,
        was_protected,
        ccmp,
    })
}

/// Copies a raw AX200 RX MPDU into `dst` in one contiguous pass, stripping hardware alignment
/// padding and (when `strip_ccmp_iv` is true) the 8-byte CCMP IV without `Vec::drain` memmoves.
pub fn copy_normalized_ax200_mpdu_into(
    raw_mpdu: &[u8],
    plan: Ax200RxMpduPlan,
    strip_ccmp_iv: bool,
    dst: &mut Vec<u8>,
) {
    dst.clear();
    let (skip_start, skip_end) = match (strip_ccmp_iv, plan.pad_pos) {
        (true, Some(p)) if p == plan.hdr_len + 8 => (plan.hdr_len, plan.hdr_len + 10),
        (true, None) => (plan.hdr_len, plan.hdr_len + 8),
        (true, Some(_)) => (plan.hdr_len, plan.hdr_len + 8),
        (false, Some(p)) => (p, p + 2),
        (false, None) => (raw_mpdu.len(), raw_mpdu.len()),
    };
    let final_len = raw_mpdu.len().saturating_sub(skip_end - skip_start);
    if dst.capacity() < final_len {
        dst.reserve(final_len - dst.len());
    }
    dst.extend_from_slice(&raw_mpdu[..skip_start]);
    if skip_end < raw_mpdu.len() {
        dst.extend_from_slice(&raw_mpdu[skip_end..]);
    }
    if plan.clear_amsdu_qos_bit && plan.qos_off < dst.len() {
        dst[plan.qos_off] &= !0x80;
    }
    if strip_ccmp_iv && dst.len() > 1 {
        dst[1] &= !0x40;
    }
}

/// Zero-allocation IEEE 802.11 AP->STA Data/QoS/A-MSDU decapsulator matching
/// `wifi::frame::decap_80211_data_to_eth_frames` byte-for-byte.
///
/// Invokes `on_eth(dst_mac, src_mac, eth_type_and_payload)` where `eth_type_and_payload` starts
/// with the 2-byte big-endian EtherType followed by the Ethernet payload (`len >= 2`).
pub fn for_each_decap_80211_eth<F>(frame: &[u8], mut on_eth: F)
where
    F: FnMut([u8; 6], [u8; 6], &[u8]),
{
    if frame.len() < 24 + 8 {
        return;
    }
    let fc = u16::from_le_bytes([frame[0], frame[1]]);
    if (fc & 0x000C) != FC_TYPE_DATA {
        return;
    }
    if (fc & (FC_TO_DS | FC_FROM_DS)) != FC_FROM_DS {
        return;
    }
    let subtype = fc & 0x00F0;
    if (subtype & 0x0040) != 0 {
        return;
    }
    let is_qos = (subtype & FC_SUBTYPE_QOS_DATA) != 0;
    let mut hdr_len = 24usize;
    let mut is_amsdu = false;
    if is_qos {
        if frame.len() < 26 {
            return;
        }
        let qos_ctrl = u16::from_le_bytes([frame[24], frame[25]]);
        is_amsdu = (qos_ctrl & 0x0080) != 0;
        hdr_len += 2;
        if (fc & FC_ORDER) != 0 {
            hdr_len += 4;
        }
    }
    if frame.len() < hdr_len + 8 {
        return;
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
                let mut da = [0u8; 6];
                let mut sa = [0u8; 6];
                da.copy_from_slice(&frame[off..off + 6]);
                sa.copy_from_slice(&frame[off + 6..off + 12]);
                on_eth(da, sa, &frame[body_start + 6..body_end]);
                count += 1;
            }
            let sub_total = 14 + msdu_len;
            let padded = (sub_total + 3) & !3;
            match off.checked_add(padded) {
                Some(next) if next > off => off = next,
                _ => break,
            }
        }
        return;
    }

    if frame[hdr_len..hdr_len + 6] != LLC_SNAP_HDR {
        return;
    }
    let mut dst_mac = [0u8; 6];
    let mut src_mac = [0u8; 6];
    dst_mac.copy_from_slice(&frame[4..10]);
    src_mac.copy_from_slice(&frame[16..22]);
    on_eth(dst_mac, src_mac, &frame[hdr_len + 6..]);
}

// ---------------------------------------------------------------------------
// Wi-Fi service JSON streaming & firmware candidate/TLV helpers
// ---------------------------------------------------------------------------

/// Streams a JSON-escaped string matching `wifi/service.rs::json_escape` byte-for-byte
/// (`"`, `\`, `\n`, `\r`, `\t` escaped; other control characters `< 0x20` stripped) with zero
/// heap allocations and bulk-copied clean spans.
pub fn write_wifi_json_escaped<W: fmt::Write>(out: &mut W, s: &str) -> fmt::Result {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b >= 0x20 && b != b'"' && b != b'\\' {
            i += 1;
            continue;
        }
        if i > start {
            out.write_str(&s[start..i])?;
        }
        match b {
            b'"' => out.write_str("\\\"")?,
            b'\\' => out.write_str("\\\\")?,
            b'\n' => out.write_str("\\n")?,
            b'\r' => out.write_str("\\r")?,
            b'\t' => out.write_str("\\t")?,
            _ => {}
        }
        i += 1;
        start = i;
    }
    if start < bytes.len() {
        out.write_str(&s[start..])?;
    }
    Ok(())
}

/// Borrowed Wi-Fi interface status snapshot for zero-allocation `/api/wifi` JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WifiStatusView<'a> {
    pub available: bool,
    pub airgap_blocked: bool,
    pub state: &'a str,
    pub data_port_open: bool,
    pub mac: [u8; 6],
    pub fw_version: &'a str,
    pub ssid: Option<&'a str>,
    pub bssid: Option<[u8; 6]>,
    pub channel: u8,
    pub freq_mhz: u16,
    pub rssi_dbm: i8,
    pub security: Option<&'a str>,
    pub link_mode: &'a str,
    pub channel_width_mhz: u16,
    pub link_speed_mbps: u32,
    pub retry_attempts: u32,
    pub last_error: Option<&'a str>,
    pub tx_packets: u64,
    pub rx_packets: u64,
    pub tx_errors: u64,
    pub rx_ccmp_errors: u64,
    pub rx_replays: u64,
    pub rx_duplicates: u64,
    pub rx_replays_ooo: u64,
    pub irq: NicIrqStats,
}

/// Borrowed Wi-Fi scan result row for zero-allocation JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WifiScanView<'a> {
    pub ssid: &'a str,
    pub bssid: [u8; 6],
    pub channel: u8,
    pub freq_mhz: u16,
    pub rssi_dbm: i8,
    pub security: &'a str,
    pub joinable: bool,
}

/// Borrowed saved Wi-Fi profile summary row for zero-allocation JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WifiProfileView<'a> {
    pub ssid: &'a str,
    pub security: &'a str,
    pub auto_connect: bool,
}

/// Streams the full `/api/wifi` status JSON payload directly into `out` without intermediate
/// allocations, matching `wifi/service.rs::status_json()` byte-for-byte.
pub fn write_wifi_status_json_into<'a, W, SI, PI>(
    out: &mut W,
    info: &WifiStatusView<'a>,
    scans: SI,
    profiles: PI,
) -> fmt::Result
where
    W: fmt::Write,
    SI: IntoIterator<Item = WifiScanView<'a>>,
    PI: IntoIterator<Item = WifiProfileView<'a>>,
{
    let rx_irqs = if info.irq.mode == IrqMode::Msi {
        info.irq.wakes
    } else {
        0
    };
    write!(
        out,
        "{{\"available\":{},\"airgap_blocked\":{},\"state\":\"{}\",\"data_port_open\":{},\"mac\":\"",
        info.available, info.airgap_blocked, info.state, info.data_port_open,
    )?;
    write_mac(out, info.mac)?;
    out.write_str("\",\"fw_version\":\"")?;
    write_wifi_json_escaped(out, info.fw_version)?;
    out.write_str("\",\"ssid\":")?;
    match info.ssid {
        Some(s) => {
            out.write_str("\"")?;
            write_wifi_json_escaped(out, s)?;
            out.write_str("\"")?;
        }
        None => out.write_str("null")?,
    }
    out.write_str(",\"bssid\":")?;
    match info.bssid {
        Some(b) => {
            out.write_str("\"")?;
            write_mac(out, b)?;
            out.write_str("\"")?;
        }
        None => out.write_str("null")?,
    }
    write!(
        out,
        ",\"channel\":{},\"freq_mhz\":{},\"rssi_dbm\":{},\"security\":",
        info.channel, info.freq_mhz, info.rssi_dbm,
    )?;
    match info.security {
        Some(sec) => write!(out, "\"{sec}\"")?,
        None => out.write_str("null")?,
    }
    write!(
        out,
        ",\"link_mode\":\"{}\",\"channel_width_mhz\":{},\"link_speed_mbps\":{},\"retry_attempts\":{},\"last_error\":",
        info.link_mode, info.channel_width_mhz, info.link_speed_mbps, info.retry_attempts,
    )?;
    match info.last_error {
        Some(e) => {
            out.write_str("\"")?;
            write_wifi_json_escaped(out, e)?;
            out.write_str("\"")?;
        }
        None => out.write_str("null")?,
    }
    write!(
        out,
        ",\"tx_packets\":{},\"rx_packets\":{},\"tx_errors\":{},\"rx_ccmp_errors\":{},\"rx_replays\":{},\"rx_duplicates\":{},\"rx_replays_ooo\":{},\"irq_mode\":\"{}\",\"irq_vector\":{},\"rx_irqs\":{},\"irq_arms\":{},\"irq_wakes\":{},\"irq_races_caught\":{},\"scan_results\":[",
        info.tx_packets,
        info.rx_packets,
        info.tx_errors,
        info.rx_ccmp_errors,
        info.rx_replays,
        info.rx_duplicates,
        info.rx_replays_ooo,
        info.irq.mode.as_str(),
        info.irq.vector,
        rx_irqs,
        info.irq.arms,
        info.irq.wakes,
        info.irq.races_caught,
    )?;
    for (i, e) in scans.into_iter().enumerate() {
        if i > 0 {
            out.write_str(",")?;
        }
        out.write_str("{\"ssid\":\"")?;
        write_wifi_json_escaped(out, e.ssid)?;
        out.write_str("\",\"bssid\":\"")?;
        write_mac(out, e.bssid)?;
        write!(
            out,
            "\",\"channel\":{},\"freq_mhz\":{},\"rssi_dbm\":{},\"security\":\"{}\",\"joinable\":{}}}",
            e.channel, e.freq_mhz, e.rssi_dbm, e.security, e.joinable,
        )?;
    }
    out.write_str("],\"saved_profiles\":[")?;
    for (i, p) in profiles.into_iter().enumerate() {
        if i > 0 {
            out.write_str(",")?;
        }
        out.write_str("{\"ssid\":\"")?;
        write_wifi_json_escaped(out, p.ssid)?;
        write!(
            out,
            "\",\"security\":\"{}\",\"auto_connect\":{}}}",
            p.security, p.auto_connect,
        )?;
    }
    out.write_str("]}")
}

/// Primary CranOS-owned ext4 directories searched first for Intel AX200 Wi-Fi firmware.
pub const CRANOS_WIFI_EXT4_DIRS: &[&str] = &["/cranos/firmware/intel/iwlwifi", "/cranos/firmware"];

/// Primary CranOS-owned ESP FAT32 directories searched before any host-Linux fallback.
pub const CRANOS_WIFI_ESP_DIRS: &[&str] = &[
    "/esp/EFI/cranos/firmware/intel/iwlwifi",
    "/esp/EFI/cranos/firmware",
    "/esp/EFI/cranos",
];

/// Formats an Intel AX200 firmware search path (`"{dir}/{base}"` or `"{dir}/{base}.zst"`) into
/// `buf` with zero heap allocations, returning `None` if the formatted path exceeds `buf.len()`.
pub fn format_fw_candidate_path_into<'a>(
    dir: &str,
    base: &str,
    zst: bool,
    buf: &'a mut [u8; 128],
) -> Option<&'a str> {
    let suffix = if zst { ".zst" } else { "" };
    let total = dir
        .len()
        .checked_add(1)?
        .checked_add(base.len())?
        .checked_add(suffix.len())?;
    if total > buf.len() {
        return None;
    }
    let mut pos = 0usize;
    buf[pos..pos + dir.len()].copy_from_slice(dir.as_bytes());
    pos += dir.len();
    buf[pos] = b'/';
    pos += 1;
    buf[pos..pos + base.len()].copy_from_slice(base.as_bytes());
    pos += base.len();
    if !suffix.is_empty() {
        buf[pos..pos + suffix.len()].copy_from_slice(suffix.as_bytes());
        pos += suffix.len();
    }
    core::str::from_utf8(&buf[..pos]).ok()
}

/// Formats an Intel TLV firmware version triplet (`"{maj}.{min:08x}.{api}"`) directly into `out`.
pub fn write_fw_version_into<W: fmt::Write>(
    out: &mut W,
    maj: u32,
    min: u32,
    api: u32,
) -> fmt::Result {
    write!(out, "{maj}.")?;
    write_hex_u32_lower(out, min)?;
    write!(out, ".{api}")
}

/// Intel TLV firmware header magic (`b"IWL\n"`).
pub const IWL_TLV_MAGIC: [u8; 4] = *b"IWL\n";
/// Byte length of the fixed Intel TLV firmware header.
pub const IWL_TLV_HEADER_LEN: usize = 88;

/// Validates the 88-byte Intel `IWL\n` firmware TLV header and returns the NUL-terminated human
/// version byte slice (`raw[8..72]`).
pub fn validate_iwl_tlv_header(raw: &[u8]) -> Result<&[u8], &'static str> {
    if raw.len() < IWL_TLV_HEADER_LEN {
        return Err("firmware image truncated before TLV header");
    }
    let zero = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if zero != 0 || raw[4..8] != IWL_TLV_MAGIC {
        return Err("invalid Intel TLV firmware magic");
    }
    let human_bytes = &raw[8..72];
    let human_len = human_bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(human_bytes.len());
    Ok(&human_bytes[..human_len])
}

/// Iterates every 4-byte-padded Intel TLV record after the 88-byte header with zero allocations,
/// returning `Err((tlv_type, tlv_len))` fail-closed on any truncated record.
pub fn for_each_iwl_tlv<'a, F>(raw: &'a [u8], mut on_tlv: F) -> Result<(), (u32, usize)>
where
    F: FnMut(u32, &'a [u8]),
{
    let mut off = IWL_TLV_HEADER_LEN;
    while off + 8 <= raw.len() {
        let tlv_type = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        let tlv_len =
            u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]]) as usize;
        off += 8;
        if off.saturating_add(tlv_len) > raw.len() {
            return Err((tlv_type, tlv_len));
        }
        let body = &raw[off..off + tlv_len];
        let padded = (tlv_len.saturating_add(3)) & !3;
        off = off.saturating_add(padded);
        on_tlv(tlv_type, body);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// USB serial zero-allocation JSON streaming (`serde_json` alphabetical parity)
// ---------------------------------------------------------------------------

/// Borrowed lease-pool telemetry for `GET /drivers/serial/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbSerialLeasePoolView {
    pub slots: usize,
    pub max_slots: usize,
    pub ring_capacity_bytes: usize,
    pub active_leases: usize,
    pub active_buffer_bytes: usize,
    pub total_opened: u64,
    pub total_released: u64,
    pub total_revoked: u64,
}

/// Borrowed active lease snapshot for a bound USB serial port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbSerialLeaseView {
    pub id: u64,
    pub capacity: usize,
    pub rx_len: usize,
    pub tx_len: usize,
    pub tx_bytes: u64,
    pub rx_bytes: u64,
    pub tx_backpressure: u64,
    pub rx_backpressure: u64,
}

/// Borrowed bound USB serial device entry for zero-allocation JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbSerialDeviceView<'a> {
    pub instance_id: u64,
    pub vendor_id: u16,
    pub product_id: u16,
    pub speed: u8,
    pub port_index: u8,
    pub chipset: &'a str,
    pub control_interface: u8,
    pub data_interface: u8,
    pub device_interface_count: u8,
    pub bulk_in_ep: u8,
    pub bulk_in_mps: u16,
    pub bulk_out_ep: u8,
    pub bulk_out_mps: u16,
    pub union_verified: bool,
    pub line_coding: LineCoding,
    pub lease: Option<UsbSerialLeaseView>,
}

fn write_serial_selftest_obj<W: fmt::Write>(
    out: &mut W,
    report: &SerialSelftestReport,
) -> fmt::Result {
    // Alphabetical key order matching `serde_json::Value` serialization byte-for-byte.
    write!(
        out,
        "{{\"cdc_acm_passed\":{},\"cp210x_passed\":{},\"ftdi_passed\":{},\"isolation_checks\":{},\"leaked_buffer_bytes\":{},\"leaked_grants\":{},\"leaked_leases\":{},\"passed\":{},\"recovery_cycles\":{},\"unauthorized_blocked\":{}}}",
        report.cdc_acm_passed,
        report.cp210x_passed,
        report.ftdi_passed,
        report.isolation_checks,
        report.leaked_buffer_bytes,
        report.leaked_grants,
        report.leaked_leases,
        report.passed,
        report.recovery_cycles,
        report.unauthorized_blocked,
    )
}

/// Streams `GET /drivers/serial/status` (including trailing `\n`) directly into `out` in strict
/// `serde_json` alphabetical key order with zero `serde_json::Value` allocations.
pub fn write_usb_serial_status_json_into<'a, W, DI>(
    out: &mut W,
    pool: &UsbSerialLeasePoolView,
    devices: DI,
    last_selftest: Option<&SerialSelftestReport>,
) -> fmt::Result
where
    W: fmt::Write,
    DI: IntoIterator<Item = UsbSerialDeviceView<'a>>,
{
    out.write_str("{\"devices\":[")?;
    for (i, d) in devices.into_iter().enumerate() {
        if i > 0 {
            out.write_str(",")?;
        }
        write!(
            out,
            "{{\"bulk_in_ep\":{},\"bulk_in_mps\":{},\"bulk_out_ep\":{},\"bulk_out_mps\":{},\"chipset\":\"{}\",\"control_interface\":{},\"data_interface\":{},\"device_interface_count\":{},\"instance_id\":{},\"lease\":",
            d.bulk_in_ep,
            d.bulk_in_mps,
            d.bulk_out_ep,
            d.bulk_out_mps,
            d.chipset,
            d.control_interface,
            d.data_interface,
            d.device_interface_count,
            d.instance_id,
        )?;
        match d.lease {
            Some(l) => write!(
                out,
                "{{\"capacity\":{},\"id\":{},\"rx_backpressure\":{},\"rx_bytes\":{},\"rx_len\":{},\"tx_backpressure\":{},\"tx_bytes\":{},\"tx_len\":{}}}",
                l.capacity,
                l.id,
                l.rx_backpressure,
                l.rx_bytes,
                l.rx_len,
                l.tx_backpressure,
                l.tx_bytes,
                l.tx_len,
            )?,
            None => out.write_str("null")?,
        }
        write!(
            out,
            ",\"line_coding\":{{\"baud_rate\":{},\"data_bits\":{},\"dtr\":{},\"parity\":{},\"rts\":{},\"stop_bits\":{}}},\"pid_hex\":\"",
            d.line_coding.baud_rate,
            d.line_coding.data_bits,
            d.line_coding.modem.dtr,
            d.line_coding.parity.code(),
            d.line_coding.modem.rts,
            d.line_coding.stop_bits.code(),
        )?;
        write_hex_u16_lower(out, d.product_id)?;
        write!(
            out,
            "\",\"port_index\":{},\"product_id\":{},\"speed\":{},\"union_verified\":{},\"vendor_id\":{},\"vid_hex\":\"",
            d.port_index, d.product_id, d.speed, d.union_verified, d.vendor_id,
        )?;
        write_hex_u16_lower(out, d.vendor_id)?;
        out.write_str("\"}")?;
    }
    out.write_str("],\"last_selftest\":")?;
    match last_selftest {
        Some(r) => write_serial_selftest_obj(out, r)?,
        None => out.write_str("null")?,
    }
    writeln!(
        out,
        ",\"lease_pool\":{{\"active_buffer_bytes\":{},\"active_leases\":{},\"max_slots\":{},\"ring_capacity_bytes\":{},\"slots\":{},\"total_opened\":{},\"total_released\":{},\"total_revoked\":{}}},\"mediated_ring3_only\":true,\"ok\":true,\"supported_chipsets\":[\"cdc_acm\",\"ftdi\",\"cp210x\"]}}",
        pool.active_buffer_bytes,
        pool.active_leases,
        pool.max_slots,
        pool.ring_capacity_bytes,
        pool.slots,
        pool.total_opened,
        pool.total_released,
        pool.total_revoked,
    )
}

/// Streams `POST /drivers/serial/selftest` success response (including trailing `\n`) directly into
/// `out` in strict `serde_json` alphabetical key order with zero intermediate allocations.
pub fn write_usb_serial_selftest_json_into<W: fmt::Write>(
    out: &mut W,
    report: &SerialSelftestReport,
) -> fmt::Result {
    write!(out, "{{\"ok\":{},\"report\":", report.passed)?;
    write_serial_selftest_obj(out, report)?;
    writeln!(out, "}}")
}

/// Streams `POST /drivers/serial/selftest` error JSON (including trailing `\n`) directly into
/// `out`, matching `tools::json_escape` (`push_json_escape_loose`) byte-for-byte.
pub fn write_usb_serial_error_json_into(out: &mut String, err_msg: &str) {
    out.push_str("{\"ok\":false,\"error\":\"");
    push_json_escape_loose(out, err_msg);
    out.push_str("\"}\n");
}

// ---------------------------------------------------------------------------
// USB xHCI zero-allocation port display & HID status line formatting
// ---------------------------------------------------------------------------

/// Stack-backed `core::fmt::Display` adapter formatting a USB root port and 20-bit downstream hub
/// route (e.g. `"1.2.3"`) with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbPortDisplay {
    pub port: u8,
    pub route: u32,
}

impl UsbPortDisplay {
    /// Creates a new zero-allocation USB port display adapter.
    #[inline]
    pub const fn new(port: u8, route: u32) -> Self {
        Self { port, route }
    }
}

impl fmt::Display for UsbPortDisplay {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut buf = [0u8; 24];
        f.write_str(format_usb_port_into(self.port, self.route, &mut buf))
    }
}

/// Borrowed xHCI HID endpoint diagnostics for zero-allocation status line formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XhciHidStatusView<'a> {
    pub pci_loc: (u8, u8, u8),
    pub port: u8,
    pub route: u32,
    pub slot_id: u8,
    pub dci: u8,
    pub kind: &'a str,
    pub mps: u16,
    pub report_len: usize,
    pub events: u64,
    pub errors: u64,
    pub halted: bool,
}

/// Formats one xHCI HID endpoint status line directly into `out`, matching
/// `xhci::hid_status_lines()` byte-for-byte without intermediate port string allocations.
pub fn write_xhci_hid_status_line_into<W: fmt::Write>(
    out: &mut W,
    view: &XhciHidStatusView<'_>,
) -> fmt::Result {
    out.write_str("  xhci ")?;
    write_hex_u8_lower(out, view.pci_loc.0)?;
    out.write_str(":")?;
    write_hex_u8_lower(out, view.pci_loc.1)?;
    write!(
        out,
        ".{} port={} slot={} dci={} {} mps={} report_len={} events={} errors={} halted={}",
        view.pci_loc.2,
        UsbPortDisplay::new(view.port, view.route),
        view.slot_id,
        view.dci,
        view.kind,
        view.mps,
        view.report_len,
        view.events,
        view.errors,
        view.halted,
    )
}

// ---------------------------------------------------------------------------
// Intel HDA zero-allocation widget-graph bitset, connection list & summary
// ---------------------------------------------------------------------------

/// Fixed 256-bit stack bitset tracking visited HDA codec widget NIDs (`0..=255`) in O(1) with
/// zero heap allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HdaVisitedSet {
    words: [u64; 4],
}

impl HdaVisitedSet {
    /// Creates an empty 256-bit widget visited set.
    #[inline]
    pub const fn new() -> Self {
        Self { words: [0; 4] }
    }

    /// Returns `true` if widget `nid` is already marked visited.
    #[inline]
    pub const fn contains(&self, nid: u8) -> bool {
        (self.words[(nid >> 6) as usize] & (1u64 << (nid & 63))) != 0
    }

    /// Marks widget `nid` as visited.
    #[inline]
    pub fn insert(&mut self, nid: u8) {
        self.words[(nid >> 6) as usize] |= 1u64 << (nid & 63);
    }

    /// Unmarks widget `nid` (used during DFS backtracking).
    #[inline]
    pub fn remove(&mut self, nid: u8) {
        self.words[(nid >> 6) as usize] &= !(1u64 << (nid & 63));
    }
}

/// Expands raw Intel HDA connection-list entries (short 7-bit or long 15-bit form, including MSB
/// range runs) directly into `out`, matching `hda::HdaController::get_conn_list` byte-for-byte.
pub fn expand_hda_conn_list_into(raw_nodes: &[u16], long_form: bool, out: &mut Vec<u8>) {
    out.clear();
    let range_bit: u16 = if long_form { 0x8000 } else { 0x80 };
    let mask: u16 = if long_form { 0x7FFF } else { 0x7F };
    for &entry in raw_nodes {
        let node = (entry & mask) as u8;
        if (entry & range_bit) != 0
            && let Some(&prev) = out.last()
            && node > prev
        {
            for n in (prev + 1)..=node {
                out.push(n);
            }
        } else if node != 0 {
            out.push(node);
        }
    }
}

/// Borrowed Intel HDA controller status snapshot for zero-allocation summary line formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HdaSummaryView<'a> {
    pub pci_loc: (u8, u8, u8),
    pub vendor: u16,
    pub device: u16,
    pub codec_vendor: u32,
    pub pin_nids: &'a [u8],
    pub dac_nids: &'a [u8],
    pub dma_verified: bool,
    pub output_state: &'a str,
    pub restarts: u64,
    pub underruns: u64,
    pub dropped_frames: u64,
}

/// Formats `hda::summary_line()` directly into `out` byte-for-byte with zero intermediate
/// allocations.
pub fn write_hda_summary_line_into<W: fmt::Write>(
    out: &mut W,
    view: &HdaSummaryView<'_>,
) -> fmt::Result {
    write_hex_u8_lower(out, view.pci_loc.0)?;
    out.write_str(":")?;
    write_hex_u8_lower(out, view.pci_loc.1)?;
    write!(out, ".{} ", view.pci_loc.2)?;
    write_hex_u16_lower(out, view.vendor)?;
    out.write_str(":")?;
    write_hex_u16_lower(out, view.device)?;
    out.write_str(" codec=0x")?;
    write_hex_u32_lower(out, view.codec_vendor)?;
    out.write_str(" pins=")?;
    write_u8_slice_debug(out, view.pin_nids)?;
    out.write_str(" dacs=")?;
    write_u8_slice_debug(out, view.dac_nids)?;
    write!(
        out,
        " dma={} output={} restarts={} underruns={} dropped={}",
        if view.dma_verified { "ok" } else { "init" },
        view.output_state,
        view.restarts,
        view.underruns,
        view.dropped_frames,
    )
}

// ---------------------------------------------------------------------------
// SATA AHCI zero-allocation IDENTIFY decoder, SMART parser & report streaming
// ---------------------------------------------------------------------------

#[inline]
const fn ata_printable_byte(b: u8) -> u8 {
    if b >= 0x20 && b < 0x7F { b } else { b' ' }
}

/// Decodes big-endian word-swapped ATA IDENTIFY ASCII words into `out` (replacing non-printable
/// bytes with spaces and trimming leading/trailing spaces) in a single pass with zero `drain`
/// shifts and zero over-allocation.
pub fn decode_ata_identify_string_into(words: &[u16], out: &mut String) {
    out.clear();
    let total_chars = words.len() * 2;
    let mut first = total_chars;
    let mut last = 0usize;
    for (idx, &w) in words.iter().enumerate() {
        let hi = ata_printable_byte((w >> 8) as u8);
        let lo = ata_printable_byte((w & 0xFF) as u8);
        let p0 = idx * 2;
        if hi != b' ' {
            if first == total_chars {
                first = p0;
            }
            last = p0 + 1;
        }
        if lo != b' ' {
            if first == total_chars {
                first = p0 + 1;
            }
            last = p0 + 2;
        }
    }
    if first >= last {
        return;
    }
    let trimmed_len = last - first;
    if out.capacity() < trimmed_len {
        out.reserve(trimmed_len - out.len());
    }
    let start_word = first / 2;
    let end_word = last.div_ceil(2);
    for (w_idx, &w) in words[start_word..end_word].iter().enumerate() {
        let p0 = (start_word + w_idx) * 2;
        if p0 >= first && p0 < last {
            out.push(ata_printable_byte((w >> 8) as u8) as char);
        }
        if p0 + 1 >= first && p0 + 1 < last {
            out.push(ata_printable_byte((w & 0xFF) as u8) as char);
        }
    }
}

/// Decoded ATA SMART attribute summary matching `ahci::AhciPort::read_smart_attrs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AhciSmartSummary {
    pub temp_c: Option<u8>,
    pub reallocated: u64,
    pub pending: u64,
    pub uncorrectable: u64,
    pub power_on_hours: Option<u64>,
    pub wear_val: Option<u8>,
}

/// Parses a 512-byte ATA `SMART READ DATA` sector into [`AhciSmartSummary`], returning `None`
/// fail-closed if `buf` is shorter than the 362-byte attribute table.
pub fn parse_ata_smart_sector(buf: &[u8]) -> Option<AhciSmartSummary> {
    if buf.len() < 2 + 30 * 12 {
        return None;
    }
    let mut out = AhciSmartSummary::default();
    let (entries, _) = buf[2..2 + 30 * 12].as_chunks::<12>();
    for entry in entries {
        let id = entry[0];
        if id == 0 {
            continue;
        }
        let raw48 = u64::from_le_bytes([
            entry[5], entry[6], entry[7], entry[8], entry[9], entry[10], 0, 0,
        ]);
        match id {
            0xC2 => out.temp_c = Some(entry[5]),
            0xBE if out.temp_c.is_none() => out.temp_c = Some(entry[5]),
            0x05 => out.reallocated = raw48,
            0xC5 => out.pending = raw48,
            0xC6 => out.uncorrectable = raw48,
            0x09 => out.power_on_hours = Some(raw48 & 0xFFFF_FFFF),
            0xB1 => out.wear_val = Some(entry[3]),
            _ => {}
        }
    }
    Some(out)
}

/// Borrowed SATA AHCI drive row for zero-allocation SMART report and summary line formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AhciPortReportView<'a> {
    pub index: usize,
    pub model: &'a str,
    pub firmware: &'a str,
    pub gib: u64,
    pub is_ssd: bool,
    pub pci_loc: (u8, u8, u8),
    pub port_num: u8,
    pub smart: Option<AhciSmartSummary>,
}

/// Streams `ahci::smart_report()` directly into `out` byte-for-byte with zero intermediate
/// allocations.
pub fn write_ahci_smart_report_into<'a, W, I>(out: &mut W, ports: I) -> fmt::Result
where
    W: fmt::Write,
    I: IntoIterator<Item = AhciPortReportView<'a>>,
{
    let mut any = false;
    for p in ports {
        any = true;
        write!(
            out,
            "sata{}: '{}' fw={} ({} GiB, {}, ",
            p.index,
            p.model,
            p.firmware,
            p.gib,
            if p.is_ssd { "SSD" } else { "HDD" },
        )?;
        write_hex_u8_lower(out, p.pci_loc.0)?;
        out.write_str(":")?;
        write_hex_u8_lower(out, p.pci_loc.1)?;
        write!(out, ".{} p{})", p.pci_loc.2, p.port_num)?;
        if let Some(s) = p.smart {
            if let Some(tc) = s.temp_c {
                write!(out, " temp={tc}C")?;
            }
            if let Some(poh) = s.power_on_hours {
                write!(out, " poh={poh}h")?;
            }
            if let Some(w) = s.wear_val {
                write!(out, " wear={w}")?;
            }
            if s.reallocated > 0 || s.pending > 0 || s.uncorrectable > 0 {
                write!(
                    out,
                    " [WARN realloc={} pend={} uncorr={}]",
                    s.reallocated, s.pending, s.uncorrectable,
                )?;
            } else {
                out.write_str(" SMART=OK")?;
            }
        }
        writeln!(out)?;
    }
    if !any {
        writeln!(out, "SATA AHCI: none")?;
    }
    Ok(())
}

/// Streams `ahci::summary_line()` directly into `out` byte-for-byte with zero intermediate
/// `Vec<String>` or `format!` allocations.
pub fn write_ahci_summary_line_into<'a, W, I>(
    out: &mut W,
    port_count: usize,
    ports: I,
) -> fmt::Result
where
    W: fmt::Write,
    I: IntoIterator<Item = AhciPortReportView<'a>>,
{
    if port_count == 0 {
        return out.write_str("none");
    }
    write!(out, "{port_count} SATA drive(s): ")?;
    for (idx, p) in ports.into_iter().enumerate() {
        if idx > 0 {
            out.write_str(", ")?;
        }
        write!(out, "sata{}('{}',{}GiB", p.index, p.model, p.gib)?;
        if let Some(tc) = p.smart.and_then(|s| s.temp_c) {
            write!(out, " {tc}C")?;
        }
        out.write_str(")")?;
    }
    Ok(())
}
