//! Pure USB Android Debug Bridge (ADB) descriptor parser, wire framing,
//! Android RSA public-key encoder, and `sync:` file-transfer framing.
//!
//! Works standalone (e.g. Meta Quest 3 `2833:5013` or any Android device) and
//! alongside USB CDC-NCM on composite devices (e.g. Quest 3 `2833:5018`).

#![forbid(unsafe_code)]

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
            in_adb = cls == ADB_USB_CLASS && sub == ADB_USB_SUBCLASS && proto == ADB_USB_PROTOCOL;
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
    let (chunks, tail) = data.as_chunks::<8>();
    let mut sum = 0u32;
    let mut i = 0usize;
    // Process up to 255 8-byte words per block so each 16-bit lane sums <= 65_025 (zero carry).
    while i < chunks.len() {
        let end = (i + 255).min(chunks.len());
        let mut even = 0u64;
        let mut odd = 0u64;
        for c in &chunks[i..end] {
            let w = u64::from_le_bytes(*c);
            even += w & 0x00FF_00FF_00FF_00FF;
            odd += (w >> 8) & 0x00FF_00FF_00FF_00FF;
        }
        let block_sum = (even & 0xFFFF)
            + ((even >> 16) & 0xFFFF)
            + ((even >> 32) & 0xFFFF)
            + (even >> 48)
            + (odd & 0xFFFF)
            + ((odd >> 16) & 0xFFFF)
            + ((odd >> 32) & 0xFFFF)
            + (odd >> 48);
        sum = sum.wrapping_add(block_sum as u32);
        i = end;
    }
    for &b in tail {
        sum = sum.wrapping_add(u32::from(b));
    }
    sum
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

    /// Writes the 24-byte little-endian ADB header (including `magic = !command`) directly into `out`.
    pub fn encode_into(&self, out: &mut [u8; ADB_HEADER_BYTES]) {
        out[0..4].copy_from_slice(&self.command.to_le_bytes());
        out[4..8].copy_from_slice(&self.arg0.to_le_bytes());
        out[8..12].copy_from_slice(&self.arg1.to_le_bytes());
        out[12..16].copy_from_slice(&self.data_length.to_le_bytes());
        out[16..20].copy_from_slice(&self.data_check.to_le_bytes());
        out[20..24].copy_from_slice(&(self.command ^ 0xFFFF_FFFF).to_le_bytes());
    }

    /// Encodes the 24-byte little-endian ADB header (including `magic = !command`).
    pub fn encode(&self) -> [u8; ADB_HEADER_BYTES] {
        let mut out = [0u8; ADB_HEADER_BYTES];
        self.encode_into(&mut out);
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
    len > 0 && mps > 0 && len.is_multiple_of(mps as usize)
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
            && label.is_none()
        {
            label = Some(String::from(lbl));
            continue;
        }
        if let Some(rest) = line.strip_prefix("-----END ")
            && let Some(lbl) = rest.strip_suffix("-----")
            && label.as_deref() == Some(lbl)
        {
            ended = true;
            break;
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

const B64_LUT: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = b'A';
    while i <= b'Z' {
        t[i as usize] = i - b'A';
        i += 1;
    }
    let mut i = b'a';
    while i <= b'z' {
        t[i as usize] = i - b'a' + 26;
        i += 1;
    }
    let mut i = b'0';
    while i <= b'9' {
        t[i as usize] = i - b'0' + 52;
        i += 1;
    }
    t[b'+' as usize] = 62;
    t[b'/' as usize] = 63;
    t[b'=' as usize] = 0xFE;
    t[b' ' as usize] = 0xFD;
    t[b'\t' as usize] = 0xFD;
    t[b'\n' as usize] = 0xFD;
    t[b'\r' as usize] = 0xFD;
    t[0x0B] = 0xFD;
    t[0x0C] = 0xFD;
    t
};

/// Decodes RFC 4648 base64 ignoring ASCII whitespace directly into caller-owned `out`
/// (`out.clear()` first), performing zero allocations when `out` has capacity.
pub fn base64_decode_into(input: &[u8], out: &mut Vec<u8>) -> Result<(), &'static str> {
    out.clear();
    out.reserve((input.len() * 3) / 4);
    let mut pos = 0usize;
    let mut buf = [0u8; 4];
    let mut pad = 0usize;
    let mut count = 0usize;

    // Fast path for contiguous unpadded 4-byte base64 quanta (typical ADB pubkey/DER payloads).
    while pos + 4 <= input.len() && count == 0 {
        let a = B64_LUT[input[pos] as usize];
        let b = B64_LUT[input[pos + 1] as usize];
        let c = B64_LUT[input[pos + 2] as usize];
        let d = B64_LUT[input[pos + 3] as usize];
        if (a | b | c | d) < 64 {
            let v =
                (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(c) << 6) | u32::from(d);
            out.extend_from_slice(&[
                ((v >> 16) & 0xFF) as u8,
                ((v >> 8) & 0xFF) as u8,
                (v & 0xFF) as u8,
            ]);
            pos += 4;
        } else {
            break;
        }
    }

    for &b in &input[pos..] {
        let tag = B64_LUT[b as usize];
        if tag == 0xFD {
            continue;
        }
        if tag == 0xFE {
            buf[count] = 0;
            count += 1;
            pad += 1;
        } else if tag < 64 {
            if pad > 0 {
                return Err("non-padding byte after '=' in base64");
            }
            buf[count] = tag;
            count += 1;
        } else {
            return Err("invalid base64 character");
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
    Ok(())
}

/// Standard RFC 4648 base64 decoder ignoring ASCII whitespace.
pub fn base64_decode(input: &[u8]) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    base64_decode_into(input, &mut out)?;
    Ok(out)
}

fn push_base64_bytes(input: &[u8], out: &mut Vec<u8>) {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    out.reserve(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for &[b0, b1, b2] in chunks {
        let v = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        let quad = [
            TABLE[((v >> 18) & 0x3F) as usize],
            TABLE[((v >> 12) & 0x3F) as usize],
            TABLE[((v >> 6) & 0x3F) as usize],
            TABLE[(v & 0x3F) as usize],
        ];
        out.extend_from_slice(&quad);
    }
    if !rem.is_empty() {
        let b0 = rem[0];
        let b1 = if rem.len() > 1 { rem[1] } else { 0 };
        let v = (u32::from(b0) << 16) | (u32::from(b1) << 8);
        let quad = [
            TABLE[((v >> 18) & 0x3F) as usize],
            TABLE[((v >> 12) & 0x3F) as usize],
            if rem.len() > 1 {
                TABLE[((v >> 6) & 0x3F) as usize]
            } else {
                b'='
            },
            b'=',
        ];
        out.extend_from_slice(&quad);
    }
}

/// Encodes `input` as RFC 4648 base64 directly into caller-owned `out` (`out.clear()` first) with
/// zero heap allocations when `out` has capacity.
pub fn base64_encode_into(input: &[u8], out: &mut String) {
    out.clear();
    let cap = input.len().div_ceil(3) * 4;
    out.reserve(cap);
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let (chunks, rem) = input.as_chunks::<3>();
    for &[b0, b1, b2] in chunks {
        let v = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        let quad = [
            TABLE[((v >> 18) & 0x3F) as usize],
            TABLE[((v >> 12) & 0x3F) as usize],
            TABLE[((v >> 6) & 0x3F) as usize],
            TABLE[(v & 0x3F) as usize],
        ];
        out.push_str(core::str::from_utf8(&quad).unwrap_or(""));
    }
    if !rem.is_empty() {
        let b0 = rem[0];
        let b1 = if rem.len() > 1 { rem[1] } else { 0 };
        let v = (u32::from(b0) << 16) | (u32::from(b1) << 8);
        let quad = [
            TABLE[((v >> 18) & 0x3F) as usize],
            TABLE[((v >> 12) & 0x3F) as usize],
            if rem.len() > 1 {
                TABLE[((v >> 6) & 0x3F) as usize]
            } else {
                b'='
            },
            b'=',
        ];
        out.push_str(core::str::from_utf8(&quad).unwrap_or(""));
    }
}

/// Standard RFC 4648 base64 encoder.
pub fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    base64_encode_into(input, &mut out);
    out
}

/// Encodes an RSA-2048 public key directly into caller-owned `out` (`out.clear()` first) with zero
/// intermediate allocations when `out` has capacity.
pub fn encode_android_rsa_pubkey_into(
    modulus_be: &[u8],
    exponent: u32,
    comment: &str,
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    const WORDS: usize = 64; // 2048 bits / 32
    const RAW_BYTES: usize = 4 + 4 + WORDS * 4 + WORDS * 4 + 4;
    let trimmed = match modulus_be.iter().position(|&b| b != 0) {
        Some(idx) => &modulus_be[idx..],
        None => return Err("zero RSA modulus"),
    };
    if trimmed.len() != WORDS * 4 {
        return Err("ADB pubkey requires a 2048-bit RSA modulus");
    }

    // Little-endian 32-bit limbs (n[0] is least significant).
    let mut n = [0u32; WORDS];
    for (i, limb) in n.iter_mut().enumerate() {
        let off = (WORDS - 1 - i) * 4;
        *limb = u32::from_be_bytes([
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
        let mut carry = 0u32;
        for word in &mut rr {
            let next_carry = *word >> 31;
            *word = (*word << 1) | carry;
            carry = next_carry;
        }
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

    let mut raw = [0u8; RAW_BYTES];
    raw[0..4].copy_from_slice(&(WORDS as u32).to_le_bytes());
    raw[4..8].copy_from_slice(&n0inv.to_le_bytes());
    for (i, w) in n.into_iter().enumerate() {
        let off = 8 + i * 4;
        raw[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    for (i, w) in rr.into_iter().enumerate() {
        let off = 8 + WORDS * 4 + i * 4;
        raw[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    raw[RAW_BYTES - 4..RAW_BYTES].copy_from_slice(&exponent.to_le_bytes());

    let b64_len = RAW_BYTES.div_ceil(3) * 4;
    out.clear();
    out.reserve(b64_len + 1 + comment.len() + 1);
    push_base64_bytes(&raw, out);
    out.push(b' ');
    out.extend_from_slice(comment.as_bytes());
    out.push(0);
    Ok(())
}

/// Encodes an RSA-2048 public key `(modulus_be, exponent)` into the Android `adbkey.pub`
/// wire payload (`<base64(RSAPublicKey)> <comment>\0`) accepted by `A_AUTH(ADB_AUTH_RSAPUBLICKEY)`.
pub fn encode_android_rsa_pubkey(
    modulus_be: &[u8],
    exponent: u32,
    comment: &str,
) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::new();
    encode_android_rsa_pubkey_into(modulus_be, exponent, comment, &mut out)?;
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

/// Encodes an ADB `sync:` `SEND` request directly into caller-owned `out` (`out.clear()` first)
/// without temporary heap allocations.
pub fn encode_sync_send_into(remote_path: &str, mode: u32, out: &mut Vec<u8>) {
    let mut dec_buf = [0u8; 10];
    let mut dec_pos = dec_buf.len();
    let mut v = mode;
    if v == 0 {
        dec_pos -= 1;
        dec_buf[dec_pos] = b'0';
    } else {
        while v > 0 {
            dec_pos -= 1;
            dec_buf[dec_pos] = b'0' + (v % 10) as u8;
            v /= 10;
        }
    }
    let mode_bytes = &dec_buf[dec_pos..];
    let spec_len = remote_path.len() + 1 + mode_bytes.len();
    out.clear();
    out.reserve(8 + spec_len);
    out.extend_from_slice(&SYNC_SEND);
    out.extend_from_slice(&(spec_len as u32).to_le_bytes());
    out.extend_from_slice(remote_path.as_bytes());
    out.push(b',');
    out.extend_from_slice(mode_bytes);
}

/// Encodes an ADB `sync:` `SEND` request (`"SEND"`, le32 len, `"<path>,<mode>"`).
pub fn encode_sync_send(remote_path: &str, mode: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + remote_path.len() + 11);
    encode_sync_send_into(remote_path, mode, &mut out);
    out
}

/// Encodes one ADB `sync:` `DATA` chunk directly into caller-owned `out` (`out.clear()` first).
pub fn encode_sync_data_into(chunk: &[u8], out: &mut Vec<u8>) -> Result<(), &'static str> {
    if chunk.len() > SYNC_DATA_MAX {
        return Err("sync DATA chunk exceeds 64 KiB");
    }
    out.clear();
    out.reserve(8 + chunk.len());
    out.extend_from_slice(&SYNC_DATA);
    out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
    out.extend_from_slice(chunk);
    Ok(())
}

/// Encodes one ADB `sync:` `DATA` chunk (`"DATA"`, le32 len, bytes).
pub fn encode_sync_data(chunk: &[u8]) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::new();
    encode_sync_data_into(chunk, &mut out)?;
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
        let msg = core::str::from_utf8(&raw[8..raw.len().min(8 + len)]).unwrap_or("sync failure");
        let mut err = String::with_capacity(14 + msg.len());
        err.push_str("ADB sync FAIL: ");
        err.push_str(msg);
        return Err(err);
    }
    Err(String::from("unexpected ADB sync reply"))
}

/// Decodes a UTF-16LE USB String Descriptor directly into caller-owned `out` (`out.clear()` first),
/// returning `false` when empty or malformed. Performs zero heap allocations when `out` has capacity.
pub fn parse_usb_string_utf16le_into(desc: &[u8], out: &mut String) -> bool {
    out.clear();
    if desc.len() < 2 || desc[1] != 3 {
        return false;
    }
    let total = (desc[0] as usize).min(desc.len());
    if total < 2 {
        return false;
    }
    let payload = &desc[2..total];
    out.reserve(payload.len() / 2);
    for r in core::char::decode_utf16(
        payload
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[lo, hi]| u16::from_le_bytes([lo, hi])),
    ) {
        out.push(r.unwrap_or('\u{FFFD}'));
    }
    let trimmed = out.trim_matches('\0').trim();
    if trimmed.is_empty() {
        out.clear();
        return false;
    }
    let trim_len = trimmed.len();
    let lead = trimmed.as_ptr() as usize - out.as_ptr() as usize;
    if lead > 0 {
        out.drain(..lead);
    }
    out.truncate(trim_len);
    true
}

/// Decodes a UTF-16LE USB String Descriptor into an ASCII/UTF-8 string.
pub fn parse_usb_string_utf16le(desc: &[u8]) -> Option<String> {
    let mut out = String::new();
    parse_usb_string_utf16le_into(desc, &mut out).then_some(out)
}
