//! CRC32-checked binary serialization for persistent Wi-Fi network profiles.
//!
//! Stores only pre-derived 32-byte WPA2 PSK/PMK values (never plaintext passphrases) and
//! strictly redacts key material from `Debug`, `Display`, status summaries, and diagnostics.
//! CRC32 detects corruption and truncation of the encoded bytes; atomic write replacement and
//! private non-public storage isolation are enforced by the host storage layer.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::block_volume::crc32_ieee;
use crate::wifi::crypto::pbkdf2_hmac_sha1_psk;

pub const WIFI_STORE_MAGIC: &[u8; 8] = b"CRNWIF01";
pub const MAX_WIFI_PROFILES: usize = 16;
pub const MAX_WIFI_STORE_BYTES: usize = 4096;
pub const MAX_SSID_LEN: usize = 32;

/// Security credentials for a saved Wi-Fi network profile (redacted in all logs and Debug output).
#[derive(Clone, PartialEq, Eq)]
pub enum WifiCredentials {
    Open,
    Wpa2Psk([u8; 32]),
}

impl fmt::Debug for WifiCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Open => f.write_str("Open"),
            Self::Wpa2Psk(_) => f.write_str("Wpa2Psk([REDACTED])"),
        }
    }
}

impl WifiCredentials {
    pub const fn kind_str(&self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Wpa2Psk(_) => "wpa2-psk",
        }
    }

    pub const fn psk(&self) -> Option<&[u8; 32]> {
        match self {
            Self::Open => None,
            Self::Wpa2Psk(psk) => Some(psk),
        }
    }
}

/// One saved Wi-Fi profile. Raw passphrases are derived into a 32-byte PSK immediately and
/// never stored or printed.
#[derive(Clone, PartialEq, Eq)]
pub struct WifiProfile {
    pub ssid: String,
    pub credentials: WifiCredentials,
    pub auto_connect: bool,
    pub priority: u8,
}

impl fmt::Debug for WifiProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WifiProfile")
            .field("ssid", &self.ssid)
            .field("credentials", &self.credentials)
            .field("auto_connect", &self.auto_connect)
            .field("priority", &self.priority)
            .finish()
    }
}

impl WifiProfile {
    pub fn open(ssid: &str, auto_connect: bool) -> Result<Self, &'static str> {
        validate_ssid(ssid)?;
        Ok(Self {
            ssid: String::from(ssid),
            credentials: WifiCredentials::Open,
            auto_connect,
            priority: 10,
        })
    }

    /// Creates a WPA2-PSK profile by deriving the 32-byte PMK via 4096-round PBKDF2-HMAC-SHA1.
    /// Passphrase length must satisfy IEEE 802.11i (`8..=63` ASCII bytes).
    pub fn from_passphrase(
        ssid: &str,
        passphrase: &str,
        auto_connect: bool,
    ) -> Result<Self, &'static str> {
        validate_ssid(ssid)?;
        let raw = passphrase.as_bytes();
        if !(8..=63).contains(&raw.len()) || !raw.iter().all(|&b| (0x20..=0x7E).contains(&b)) {
            return Err("WPA2 passphrase must be 8..=63 printable ASCII bytes");
        }
        let psk = pbkdf2_hmac_sha1_psk(raw, ssid.as_bytes());
        Ok(Self {
            ssid: String::from(ssid),
            credentials: WifiCredentials::Wpa2Psk(psk),
            auto_connect,
            priority: 10,
        })
    }

    pub fn from_psk(ssid: &str, psk: [u8; 32], auto_connect: bool) -> Result<Self, &'static str> {
        validate_ssid(ssid)?;
        Ok(Self {
            ssid: String::from(ssid),
            credentials: WifiCredentials::Wpa2Psk(psk),
            auto_connect,
            priority: 10,
        })
    }

    /// Writes a strictly redacted summary line directly into `out` with zero heap allocations
    /// once `out` has capacity.
    pub fn write_redacted_summary(&self, out: &mut String) {
        out.clear();
        let _ = write!(
            out,
            "ssid={} security={} auto={} prio={}",
            self.ssid,
            self.credentials.kind_str(),
            self.auto_connect,
            self.priority
        );
    }

    /// Returns a strictly redacted summary line safe for logs, diagnostics, and UI display.
    pub fn redacted_summary(&self) -> String {
        let mut out = String::with_capacity(self.ssid.len() + 40);
        self.write_redacted_summary(&mut out);
        out
    }
}

pub fn validate_ssid(ssid: &str) -> Result<(), &'static str> {
    let bytes = ssid.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_SSID_LEN {
        return Err("SSID must be 1..=32 bytes");
    }
    if bytes.iter().any(|&b| b < 0x20 || b == 0x7F) {
        return Err("SSID contains control characters");
    }
    Ok(())
}

/// Collection of persisted Wi-Fi profiles encoded as `CRNWIF01 || count || entries... || crc32`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WifiProfileStore {
    profiles: Vec<WifiProfile>,
}

impl WifiProfileStore {
    pub const fn new() -> Self {
        Self {
            profiles: Vec::new(),
        }
    }

    pub fn profiles(&self) -> &[WifiProfile] {
        &self.profiles
    }

    pub fn find(&self, ssid: &str) -> Option<&WifiProfile> {
        self.profiles.iter().find(|p| p.ssid == ssid)
    }

    pub fn upsert(&mut self, profile: WifiProfile) -> Result<(), &'static str> {
        validate_ssid(&profile.ssid)?;
        if let Some(existing) = self.profiles.iter_mut().find(|p| p.ssid == profile.ssid) {
            *existing = profile;
            return Ok(());
        }
        if self.profiles.len() >= MAX_WIFI_PROFILES {
            return Err("Wi-Fi profile store full");
        }
        self.profiles.push(profile);
        Ok(())
    }

    pub fn remove(&mut self, ssid: &str) -> bool {
        let before = self.profiles.len();
        self.profiles.retain(|p| p.ssid != ssid);
        self.profiles.len() != before
    }

    /// Selects the highest-priority (lowest numeric value) `auto_connect` profile matching any
    /// scanned SSID with zero heap allocations.
    pub fn best_match_for_ssids<'a>(
        &'a self,
        ssids: impl IntoIterator<Item = &'a str>,
    ) -> Option<&'a WifiProfile> {
        let mut matched = [false; MAX_WIFI_PROFILES];
        for scanned in ssids {
            for (idx, p) in self.profiles.iter().enumerate().take(MAX_WIFI_PROFILES) {
                if p.auto_connect && p.ssid == scanned {
                    matched[idx] = true;
                }
            }
        }
        self.profiles
            .iter()
            .enumerate()
            .take(MAX_WIFI_PROFILES)
            .filter(|&(idx, _)| matched[idx])
            .map(|(_, p)| p)
            .min_by_key(|p| p.priority)
    }

    /// Encodes profiles directly into `out` as a CRC32-protected binary payload, reusing `out`
    /// capacity (`0` steady-state heap allocations).
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        if self.profiles.len() > MAX_WIFI_PROFILES {
            return Err("too many Wi-Fi profiles");
        }
        out.clear();
        out.reserve(128);
        out.extend_from_slice(WIFI_STORE_MAGIC);
        out.push(self.profiles.len() as u8);
        for (idx, p) in self.profiles.iter().enumerate() {
            validate_ssid(&p.ssid)?;
            if self.profiles[..idx].iter().any(|prev| prev.ssid == p.ssid) {
                out.clear();
                return Err("duplicate Wi-Fi profile SSID");
            }
            let ssid_b = p.ssid.as_bytes();
            let flags = (u8::from(p.auto_connect))
                | match p.credentials {
                    WifiCredentials::Open => 0,
                    WifiCredentials::Wpa2Psk(_) => 0x02,
                };
            out.push(ssid_b.len() as u8);
            out.push(flags);
            out.push(p.priority);
            out.extend_from_slice(ssid_b);
            if let WifiCredentials::Wpa2Psk(psk) = &p.credentials {
                out.extend_from_slice(psk);
            }
        }
        if out.len() + 4 > MAX_WIFI_STORE_BYTES {
            out.clear();
            return Err("Wi-Fi profile store exceeds size limit");
        }
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Encodes profiles into a CRC32-protected binary payload safe for atomic ESP writes.
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = Vec::with_capacity(128);
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Validates magic, CRC32, uniqueness, and bounds before restoring any profiles.
    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < 13 || bytes.len() > MAX_WIFI_STORE_BYTES {
            return Err("invalid Wi-Fi store size");
        }
        if &bytes[..8] != WIFI_STORE_MAGIC {
            return Err("invalid Wi-Fi store magic");
        }
        let body = &bytes[..bytes.len() - 4];
        let want_crc = u32::from_le_bytes([
            bytes[bytes.len() - 4],
            bytes[bytes.len() - 3],
            bytes[bytes.len() - 2],
            bytes[bytes.len() - 1],
        ]);
        if crc32_ieee(body) != want_crc {
            return Err("Wi-Fi store CRC32 mismatch");
        }
        let count = body[8] as usize;
        if count > MAX_WIFI_PROFILES {
            return Err("Wi-Fi store exceeds max profile count");
        }
        let mut cursor = 9usize;
        let mut store = Self::new();
        for _ in 0..count {
            if cursor + 3 > body.len() {
                return Err("truncated Wi-Fi profile header");
            }
            let ssid_len = body[cursor] as usize;
            let flags = body[cursor + 1];
            let priority = body[cursor + 2];
            cursor += 3;
            if ssid_len == 0 || ssid_len > MAX_SSID_LEN || cursor + ssid_len > body.len() {
                return Err("invalid Wi-Fi profile SSID length");
            }
            let ssid = core::str::from_utf8(&body[cursor..cursor + ssid_len])
                .map_err(|_| "invalid UTF-8 in Wi-Fi SSID")?;
            validate_ssid(ssid)?;
            cursor += ssid_len;
            if store.find(ssid).is_some() {
                return Err("duplicate SSID in Wi-Fi store");
            }
            let auto_connect = (flags & 0x01) != 0;
            let has_psk = (flags & 0x02) != 0;
            if (flags & !0x03) != 0 {
                return Err("unknown Wi-Fi profile flags");
            }
            let credentials = if has_psk {
                if cursor + 32 > body.len() {
                    return Err("truncated Wi-Fi PSK");
                }
                let mut psk = [0u8; 32];
                psk.copy_from_slice(&body[cursor..cursor + 32]);
                cursor += 32;
                WifiCredentials::Wpa2Psk(psk)
            } else {
                WifiCredentials::Open
            };
            store.profiles.push(WifiProfile {
                ssid: String::from(ssid),
                credentials,
                auto_connect,
                priority,
            });
        }
        if cursor != body.len() {
            return Err("trailing bytes in Wi-Fi store");
        }
        Ok(store)
    }

    /// Writes a strictly redacted JSON array into `out` with zero heap allocations once `out`
    /// has capacity.
    pub fn write_redacted_json(&self, out: &mut String) {
        out.clear();
        out.push('[');
        for (i, p) in self.profiles.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"ssid\":\"");
            push_escaped_json(out, &p.ssid);
            let _ = write!(
                out,
                "\",\"security\":\"{}\",\"auto_connect\":{},\"priority\":{}}}",
                p.credentials.kind_str(),
                p.auto_connect,
                p.priority
            );
        }
        out.push(']');
    }

    /// Emits a strictly redacted JSON array safe for HTTP APIs, logs, and diagnostic bundles.
    pub fn redacted_json(&self) -> String {
        let mut out = String::with_capacity(2 + self.profiles.len() * 80);
        self.write_redacted_json(&mut out);
        out
    }
}

fn push_escaped_json(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c => out.push(c),
        }
    }
}
