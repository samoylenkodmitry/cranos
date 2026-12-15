//! Pure USB Android Debug Bridge (ADB) descriptor parser, wire framing,
//! Android RSA public-key encoder, and `sync:` file-transfer framing.
//!
//! Works standalone (e.g. Meta Quest 3 `2833:5013` or any Android device) and
//! alongside USB CDC-NCM on composite devices (e.g. Quest 3 `2833:5018`).

use alloc::string::String;
use alloc::vec::Vec;

/// ADB USB interface triple (`Vendor Specific`, `ADB SubClass`, `ADB Protocol`).
pub const ADB_USB_CLASS: u8 = 0xFF;
pub const ADB_USB_SUBCLASS: u8 = 0x42;
pub const ADB_USB_PROTOCOL: u8 = 0x01;

/// ADB wire protocol commands (little-endian ASCII fourccs).
pub const A_SYNC: u32 = 0x434E_5953; // "SYNC"
pub const A_CNXN: u32 = 0x4E58_4E43; // "CNXN"
pub const A_AUTH: u32 = 0x4854_5541; // "AUTH"
pub const A_OPEN: u32 = 0x4E45_504F; // "OPEN"
pub const A_OKAY: u32 = 0x5941_4B4F; // "OKAY"
pub const A_CLSE: u32 = 0x4553_4C43; // "CLSE"
pub const A_WRTE: u32 = 0x4554_5257; // "WRTE"

/// Classic ADB protocol version 1.0 (universal across Android / Horizon OS).
pub const ADB_VERSION: u32 = 0x0100_0001;
/// Maximum payload bytes requested by CranOS during `CNXN`.
pub const ADB_MAX_DATA: u32 = 256 * 1024;
/// Fixed ADB packet header size in bytes.
pub const ADB_HEADER_BYTES: usize = 24;

/// `A_AUTH` `arg0` sub-types.
pub const ADB_AUTH_TOKEN: u32 = 1;
pub const ADB_AUTH_SIGNATURE: u32 = 2;
pub const ADB_AUTH_RSAPUBLICKEY: u32 = 3;

/// ADB `sync:` sub-commands (4-byte ASCII tags).
pub const SYNC_SEND: [u8; 4] = *b"SEND";
pub const SYNC_DATA: [u8; 4] = *b"DATA";
pub const SYNC_DONE: [u8; 4] = *b"DONE";
pub const SYNC_OKAY: [u8; 4] = *b"OKAY";
pub const SYNC_FAIL: [u8; 4] = *b"FAIL";
pub const SYNC_QUIT: [u8; 4] = *b"QUIT";
/// Maximum bytes per `sync:` `DATA` chunk (`64 KiB` per Android ADB spec).
pub const SYNC_DATA_MAX: usize = 64 * 1024;

/// DER ASN.1 `DigestInfo` prefix for SHA-1 (15 bytes) prepended to the 20-byte ADB `AUTH` token.
pub const SHA1_DIGEST_INFO_PREFIX: [u8; 15] = [
    0x30, 0x21, 0x30, 0x09, 0x06, 0x05, 0x2b, 0x0e, 0x03, 0x02, 0x1a, 0x05, 0x00, 0x04, 0x14,
];

/// Parsed USB Bulk IN/OUT endpoint configuration for one ADB interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdbConfig {
    pub iface: u8,
    pub alt: u8,
    pub bulk_in_ep: u8,
    pub bulk_in_mps: u16,
    pub bulk_in_burst: u8,
    pub bulk_out_ep: u8,
    pub bulk_out_mps: u16,
    pub bulk_out_burst: u8,
}

/// Scans a raw USB configuration descriptor for an ADB interface (`FF:42:01`)
/// with one Bulk IN and one Bulk OUT endpoint.
pub fn parse_adb_config(cfg: &[u8]) -> Option<AdbConfig> {
    let mut pos = 0usize;
    let mut in_adb = false;
    let mut cur_iface = 0u8;
    let mut cur_alt = 0u8;
    let mut in_ep = 0u8;
    let mut in_mps = 0u16;
    let mut in_burst = 0u8;
    let mut out_ep = 0u8;
    let mut out_mps = 0u16;
    let mut out_burst = 0u8;
    let mut last_ep_dir: Option<bool> = None;

    while pos + 2 <= cfg.len() {
        let len = cfg[pos] as usize;
        if len < 2 || pos + len > cfg.len() {
            break;
        }
        let dtype = cfg[pos + 1];
        if dtype == 4 && len >= 9 {
            if in_adb && in_ep != 0 && out_ep != 0 {
                return Some(AdbConfig {
                    iface: cur_iface,
                    alt: cur_alt,
                    bulk_in_ep: in_ep,
                    bulk_in_mps: in_mps,
                    bulk_in_burst: in_burst,
                    bulk_out_ep: out_ep,
                    bulk_out_mps: out_mps,
                    bulk_out_burst: out_burst,
                });
            }
            let iface = cfg[pos + 2];
            let alt = cfg[pos + 3];
            let cls = cfg[pos + 5];
            let sub = cfg[pos + 6];
            let proto = cfg[pos + 7];
            in_adb = cls == ADB_USB_CLASS
                && sub == ADB_USB_SUBCLASS
                && proto == ADB_USB_PROTOCOL;
            cur_iface = iface;
            cur_alt = alt;
            in_ep = 0;
            in_mps = 0;
            in_burst = 0;
            out_ep = 0;
            out_mps = 0;
            out_burst = 0;
            last_ep_dir = None;
        } else if in_adb && dtype == 5 && len >= 7 {
            let ep_addr = cfg[pos + 2];
            let attrs = cfg[pos + 3] & 0x03;
            let mps = (u16::from_le_bytes([cfg[pos + 4], cfg[pos + 5]]) & 0x07FF).max(8);
            if attrs == 2 {
                if (ep_addr & 0x80) != 0 && in_ep == 0 {
                    in_ep = ep_addr;
                    in_mps = mps;
                    last_ep_dir = Some(true);
                } else if (ep_addr & 0x80) == 0 && out_ep == 0 {
                    out_ep = ep_addr;
                    out_mps = mps;
                    last_ep_dir = Some(false);
                } else {
                    last_ep_dir = None;
                }
            } else {
                last_ep_dir = None;
            }
        } else if in_adb && dtype == 0x30 && len >= 6 {
            let burst = cfg[pos + 2].min(15);
            match last_ep_dir {
                Some(true) => in_burst = burst,
                Some(false) => out_burst = burst,
                None => {}
            }
        }
        pos += len;
    }

    if in_adb && in_ep != 0 && out_ep != 0 {
        Some(AdbConfig {
            iface: cur_iface,
            alt: cur_alt,
            bulk_in_ep: in_ep,
            bulk_in_mps: in_mps,
            bulk_in_burst: in_burst,
            bulk_out_ep: out_ep,
            bulk_out_mps: out_mps,
            bulk_out_burst: out_burst,
        })
    } else {
        None
    }
}

/// Decoded 24-byte ADB wire packet header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdbHeader {
    pub command: u32,
    pub arg0: u32,
    pub arg1: u32,
    pub data_length: u32,
    pub data_check: u32,
}

/// Computes the ADB v1 payload checksum (wrapping sum of all payload bytes).
pub fn adb_checksum(data: &[u8]) -> u32 {
    data.iter().fold(0u32, |acc, &b| acc.wrapping_add(u32::from(b)))
}

impl AdbHeader {
    /// Builds a valid header for `command` and `payload`.
    pub fn for_payload(command: u32, arg0: u32, arg1: u32, payload: &[u8]) -> Self {
        Self {
            command,
            arg0,
            arg1,
            data_length: payload.len() as u32,
            data_check: adb_checksum(payload),
        }
    }

    /// Encodes the 24-byte little-endian ADB header (including `magic = !command`).
    pub fn encode(&self) -> [u8; ADB_HEADER_BYTES] {
        let mut out = [0u8; ADB_HEADER_BYTES];
        out[0..4].copy_from_slice(&self.command.to_le_bytes());
        out[4..8].copy_from_slice(&self.arg0.to_le_bytes());
        out[8..12].copy_from_slice(&self.arg1.to_le_bytes());
        out[12..16].copy_from_slice(&self.data_length.to_le_bytes());
        out[16..20].copy_from_slice(&self.data_check.to_le_bytes());
        out[20..24].copy_from_slice(&(self.command ^ 0xFFFF_FFFF).to_le_bytes());
        out
    }

    /// Decodes and validates a 24-byte ADB wire header against `max_data`.
    pub fn decode(raw: &[u8], max_data: u32) -> Result<Self, &'static str> {
        if raw.len() != ADB_HEADER_BYTES {
            return Err("short ADB header");
        }
        let command = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let arg0 = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let arg1 = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let data_length = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let data_check = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let magic = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
        if magic != (command ^ 0xFFFF_FFFF) {
            return Err("bad ADB header magic");
        }
        if data_length > max_data {
            return Err("ADB payload exceeds negotiated max_data");
        }
        Ok(Self {
            command,
            arg0,
            arg1,
            data_length,
            data_check,
        })
    }
}

/// Returns `true` when sending `len` payload bytes over a USB Bulk OUT endpoint of `mps`
/// requires a trailing zero-length packet (ZLP) per the Android ADB USB transport spec.
pub const fn needs_usb_zlp(len: usize, mps: u16) -> bool {
    len > 0 && mps > 0 && (len % (mps as usize)) == 0
}

/// Builds the 35-byte SHA-1 ASN.1 `DigestInfo` signed with PKCS#1 v1.5 for a 20-byte ADB `AUTH` token.
pub fn build_auth_digest_info(token: &[u8]) -> Result<[u8; 35], &'static str> {
    if token.len() != 20 {
        return Err("ADB AUTH token must be 20 bytes");
    }
    let mut out = [0u8; 35];
    out[..15].copy_from_slice(&SHA1_DIGEST_INFO_PREFIX);
    out[15..].copy_from_slice(token);
    Ok(out)
}

/// Decodes a single PEM block (e.g. `PRIVATE KEY` or `RSA PRIVATE KEY`) into raw DER bytes.
pub fn decode_pem_der(pem: &[u8]) -> Result<(String, Vec<u8>), &'static str> {
    let text = core::str::from_utf8(pem).map_err(|_| "PEM is not valid UTF-8")?;
    let mut label: Option<String> = None;
    let mut b64 = Vec::new();
    let mut ended = false;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("-----BEGIN ")
            && let Some(lbl) = rest.strip_suffix("-----")
        {
            if label.is_none() {
                label = Some(String::from(lbl));
                continue;
            }
        }
        if let Some(rest) = line.strip_prefix("-----END ")
            && let Some(lbl) = rest.strip_suffix("-----")
        {
            if label.as_deref() == Some(lbl) {
                ended = true;
                break;
            }
        }
        if label.is_some() {
            b64.extend_from_slice(line.as_bytes());
        }
    }
    let Some(lbl) = label else {
        return Err("missing PEM BEGIN header");
    };
    if !ended {
        return Err("missing PEM END footer");
    }
    let der = base64_decode(&b64)?;
    Ok((lbl, der))
}

/// Standard RFC 4648 base64 decoder ignoring ASCII whitespace.
pub fn base64_decode(input: &[u8]) -> Result<Vec<u8>, &'static str> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = [0u8; 4];
    let mut pad = 0usize;
    let mut count = 0usize;
    for &b in input {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            buf[count] = 0;
            count += 1;
            pad += 1;
        } else {
            if pad > 0 {
                return Err("non-padding byte after '=' in base64");
            }
            buf[count] = val(b).ok_or("invalid base64 character")?;
            count += 1;
        }
        if count == 4 {
            let v = (u32::from(buf[0]) << 18)
                | (u32::from(buf[1]) << 12)
                | (u32::from(buf[2]) << 6)
                | u32::from(buf[3]);
            out.push(((v >> 16) & 0xFF) as u8);
            if pad < 2 {
                out.push(((v >> 8) & 0xFF) as u8);
            }
            if pad < 1 {
                out.push((v & 0xFF) as u8);
            }
            count = 0;
            pad = 0;
        }
    }
    if count != 0 {
        return Err("truncated base64 quantum");
    }
    Ok(out)
}

/// Standard RFC 4648 base64 encoder.
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i < input.len() {
        let b0 = input[i];
        let b1 = if i + 1 < input.len() { input[i + 1] } else { 0 };
        let b2 = if i + 2 < input.len() { input[i + 2] } else { 0 };
        let v = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(TABLE[((v >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((v >> 12) & 0x3F) as usize] as char);
        out.push(if i + 1 < input.len() {
            TABLE[((v >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if i + 2 < input.len() {
            TABLE[(v & 0x3F) as usize] as char
        } else {
            '='
        });
        i += 3;
    }
    out
}

/// Encodes an RSA-2048 public key `(modulus_be, exponent)` into the Android `adbkey.pub`
/// wire payload (`<base64(RSAPublicKey)> <comment>\0`) accepted by `A_AUTH(ADB_AUTH_RSAPUBLICKEY)`.
pub fn encode_android_rsa_pubkey(
    modulus_be: &[u8],
    exponent: u32,
    comment: &str,
) -> Result<Vec<u8>, &'static str> {
    const WORDS: usize = 64; // 2048 bits / 32
    let trimmed = match modulus_be.iter().position(|&b| b != 0) {
        Some(idx) => &modulus_be[idx..],
        None => return Err("zero RSA modulus"),
    };
    if trimmed.len() != WORDS * 4 {
        return Err("ADB pubkey requires a 2048-bit RSA modulus");
    }

    // Little-endian 32-bit limbs (n[0] is least significant).
    let mut n = [0u32; WORDS];
    for i in 0..WORDS {
        let off = (WORDS - 1 - i) * 4;
        n[i] = u32::from_be_bytes([
            trimmed[off],
            trimmed[off + 1],
            trimmed[off + 2],
            trimmed[off + 3],
        ]);
    }
    if (n[0] & 1) == 0 {
        return Err("RSA modulus must be odd");
    }

    // Compute n0inv = -n[0]^{-1} mod 2^32 via Newton-Raphson lifting.
    let mut inv = 1u32;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(n[0].wrapping_mul(inv)));
    }
    let n0inv = 0u32.wrapping_sub(inv);

    // Compute rr = (2^2048)^2 mod n = 2^4096 mod n using exact 2048-bit doubling mod n.
    let mut rr = [0u32; WORDS];
    rr[0] = 1;
    for _ in 0..(WORDS * 32 * 2) {
        // Shift left by 1 bit.
        let mut carry = 0u32;
        for word in &mut rr {
            let next_carry = *word >> 31;
            *word = (*word << 1) | carry;
            carry = next_carry;
        }
        // Subtract n if carry != 0 or rr >= n.
        let ge = carry != 0 || cmp_limbs(&rr, &n) >= 0;
        if ge {
            let mut borrow = 0u64;
            for i in 0..WORDS {
                let diff = u64::from(rr[i])
                    .wrapping_sub(u64::from(n[i]))
                    .wrapping_sub(borrow);
                rr[i] = diff as u32;
                borrow = (diff >> 63) & 1;
            }
        }
    }

    let mut raw = Vec::with_capacity(4 + 4 + WORDS * 4 + WORDS * 4 + 4);
    raw.extend_from_slice(&(WORDS as u32).to_le_bytes());
    raw.extend_from_slice(&n0inv.to_le_bytes());
    for w in n {
        raw.extend_from_slice(&w.to_le_bytes());
    }
    for w in rr {
        raw.extend_from_slice(&w.to_le_bytes());
    }
    raw.extend_from_slice(&exponent.to_le_bytes());

    let mut out = base64_encode(&raw).into_bytes();
    out.push(b' ');
    out.extend_from_slice(comment.as_bytes());
    out.push(0);
    Ok(out)
}

fn cmp_limbs(a: &[u32; 64], b: &[u32; 64]) -> i8 {
    let mut i = 64;
    while i > 0 {
        i -= 1;
        if a[i] != b[i] {
            return if a[i] > b[i] { 1 } else { -1 };
        }
    }
    0
}

/// Encodes an ADB `sync:` `SEND` request (`"SEND"`, le32 len, `"<path>,<mode>"`).
pub fn encode_sync_send(remote_path: &str, mode: u32) -> Vec<u8> {
    let spec = alloc::format!("{remote_path},{mode}");
    let mut out = Vec::with_capacity(8 + spec.len());
    out.extend_from_slice(&SYNC_SEND);
    out.extend_from_slice(&(spec.len() as u32).to_le_bytes());
    out.extend_from_slice(spec.as_bytes());
    out
}

/// Encodes one ADB `sync:` `DATA` chunk (`"DATA"`, le32 len, bytes).
pub fn encode_sync_data(chunk: &[u8]) -> Result<Vec<u8>, &'static str> {
    if chunk.len() > SYNC_DATA_MAX {
        return Err("sync DATA chunk exceeds 64 KiB");
    }
    let mut out = Vec::with_capacity(8 + chunk.len());
    out.extend_from_slice(&SYNC_DATA);
    out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
    out.extend_from_slice(chunk);
    Ok(out)
}

/// Encodes an ADB `sync:` `DONE` request (`"DONE"`, le32 mtime).
pub fn encode_sync_done(mtime: u32) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&SYNC_DONE);
    out[4..8].copy_from_slice(&mtime.to_le_bytes());
    out
}

/// Encodes an ADB `sync:` `QUIT` request (`"QUIT"`, 0).
pub fn encode_sync_quit() -> [u8; 8] {
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&SYNC_QUIT);
    out
}

/// Parses an ADB `sync:` status reply (`OKAY` or `FAIL` + reason string).
pub fn parse_sync_status(raw: &[u8]) -> Result<(), String> {
    if raw.len() < 8 {
        return Err(String::from("short ADB sync status"));
    }
    let tag = &raw[0..4];
    let len = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    if tag == SYNC_OKAY {
        return Ok(());
    }
    if tag == SYNC_FAIL {
        let msg = core::str::from_utf8(&raw[8..raw.len().min(8 + len)])
            .unwrap_or("sync failure");
        return Err(alloc::format!("ADB sync FAIL: {msg}"));
    }
    Err(String::from("unexpected ADB sync reply"))
}

/// Decodes a UTF-16LE USB String Descriptor into an ASCII/UTF-8 string.
pub fn parse_usb_string_utf16le(desc: &[u8]) -> Option<String> {
    if desc.len() < 2 || desc[1] != 3 {
        return None;
    }
    let total = (desc[0] as usize).min(desc.len());
    if total < 2 {
        return None;
    }
    let mut units = Vec::with_capacity((total - 2) / 2);
    let mut pos = 2usize;
    while pos + 1 < total {
        units.push(u16::from_le_bytes([desc[pos], desc[pos + 1]]));
        pos += 2;
    }
    let s = String::from_utf16_lossy(&units);
    let trimmed = s.trim_matches('\0').trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(String::from(trimmed))
    }
}
