//! Crash-safe persistent user state store backed by `/esp/CRANOS.DAT`.
//!
//! Stores `/ram/` files and validated custom CranScript tools using a compact
//! length-prefixed binary format protected by a magic header and IEEE CRC32.
//! Writes go exclusively through `fat32::save`, which performs
//! copy-on-write cluster allocation, writes `CRANOS.BAK` before overwriting,
//! and verifies byte-for-byte readback. Host `ext4` and `NTFS` volumes remain
//! strictly read-only.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::cranscript::{self, CustomTool};
use crate::fat32;
use crate::kprintln;

pub const STORE_PATH: &str = "/esp/CRANOS.DAT";
const MAGIC: &[u8; 8] = b"CRNS0001";
const MAX_STORE_BYTES: usize = 512 * 1024;
const HEADER_BYTES: usize = 8 + 4 + 4 + 4; // magic + crc32 + n_files + n_tools

#[derive(Clone, Debug)]
pub struct PersistSummary {
    pub files: usize,
    pub tools: usize,
    pub bytes: usize,
    pub note: String,
}

pub(crate) fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn push_str(out: &mut Vec<u8>, s: &str) -> Result<(), String> {
    let len = u32::try_from(s.len()).map_err(|_| String::from("string length overflow"))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    if out.len() > MAX_STORE_BYTES {
        return Err(String::from("persistent state exceeds 512 KiB ESP limit"));
    }
    Ok(())
}

fn read_str(data: &[u8], pos: &mut usize) -> Result<String, String> {
    if pos.saturating_add(4) > data.len() {
        return Err(String::from("truncated length field in CRANOS.DAT"));
    }
    let len = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]])
        as usize;
    *pos += 4;
    if pos.saturating_add(len) > data.len() {
        return Err(String::from("truncated string payload in CRANOS.DAT"));
    }
    let s = core::str::from_utf8(&data[*pos..*pos + len])
        .map_err(|_| String::from("invalid UTF-8 in CRANOS.DAT"))?;
    *pos += len;
    Ok(String::from(s))
}

fn encode(files: &[(String, String)], tools: &[CustomTool]) -> Result<Vec<u8>, String> {
    let mut payload = Vec::with_capacity(1024);
    payload.extend_from_slice(&(files.len() as u32).to_le_bytes());
    payload.extend_from_slice(&(tools.len() as u32).to_le_bytes());
    for (path, body) in files {
        push_str(&mut payload, path)?;
        push_str(&mut payload, body)?;
    }
    for tool in tools {
        push_str(&mut payload, &tool.name)?;
        push_str(&mut payload, &tool.description)?;
        push_str(&mut payload, &tool.script)?;
    }
    if 12 + payload.len() > MAX_STORE_BYTES {
        return Err(String::from("persistent state exceeds 512 KiB ESP limit"));
    }
    let crc = crc32_ieee(&payload);
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

fn decode(raw: &[u8]) -> Result<(Vec<(String, String)>, Vec<CustomTool>), String> {
    if raw.len() < HEADER_BYTES {
        return Err(String::from("CRANOS.DAT shorter than header"));
    }
    if &raw[0..8] != MAGIC {
        return Err(String::from("CRANOS.DAT magic mismatch"));
    }
    let expected_crc = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let payload = &raw[12..];
    let actual_crc = crc32_ieee(payload);
    if expected_crc != actual_crc {
        return Err(format!(
            "CRANOS.DAT CRC32 mismatch (expected {:#010x}, got {:#010x})",
            expected_crc, actual_crc
        ));
    }
    let n_files = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    let n_tools = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
    if n_files > 64 || n_tools > 16 {
        return Err(String::from("CRANOS.DAT entry count exceeds limits"));
    }
    let mut pos = 8usize;
    let mut files = Vec::with_capacity(n_files);
    for _ in 0..n_files {
        let p = read_str(payload, &mut pos)?;
        let b = read_str(payload, &mut pos)?;
        files.push((p, b));
    }
    let mut tools = Vec::with_capacity(n_tools);
    for _ in 0..n_tools {
        let name = read_str(payload, &mut pos)?;
        let description = read_str(payload, &mut pos)?;
        let script = read_str(payload, &mut pos)?;
        tools.push(CustomTool {
            name,
            description,
            script,
        });
    }
    Ok((files, tools))
}

/// Saves all `/ram/` files and custom CranScript tools atomically to `/esp/CRANOS.DAT`.
pub fn save_ram_state() -> Result<PersistSummary, String> {
    let files = cranscript::ram_snapshot();
    let tools = cranscript::custom_tools();
    let blob = encode(&files, &tools)?;
    fat32::save(STORE_PATH, &blob).map_err(String::from)?;
    Ok(PersistSummary {
        files: files.len(),
        tools: tools.len(),
        bytes: blob.len(),
        note: String::from("the older file goes to CRANOS.BAK"),
    })
}

/// Loads `/ram/` files and validated custom CranScript tools from `/esp/CRANOS.DAT`.
pub fn load_ram_state() -> Result<PersistSummary, String> {
    let raw = fat32::read_file(STORE_PATH, MAX_STORE_BYTES).map_err(String::from)?;
    let (files, tools) = decode(&raw)?;
    let (rf, rt) = cranscript::restore_state(&files, &tools);
    Ok(PersistSummary {
        files: rf,
        tools: rt,
        bytes: raw.len(),
        note: String::from("restored"),
    })
}

/// Restores `/esp/CRANOS.DAT` on boot only when the file already exists and passes CRC32.
pub fn auto_load_if_present() {
    let Ok(raw) = fat32::read_file(STORE_PATH, MAX_STORE_BYTES) else {
        return;
    };
    match decode(&raw) {
        Ok((files, tools)) => {
            let (rf, rt) = cranscript::restore_state(&files, &tools);
            kprintln!(
                "[persist] Loaded {} ({} B): {} /ram file(s), {} custom tool(s)",
                STORE_PATH,
                raw.len(),
                rf,
                rt
            );
        }
        Err(e) => {
            kprintln!("[persist] Skipped {}: {}", STORE_PATH, e);
        }
    }
}

pub fn status_json() -> String {
    match fat32::read_file(STORE_PATH, MAX_STORE_BYTES) {
        Ok(raw) => match decode(&raw) {
            Ok((files, tools)) => format!(
                "{{\"exists\":true,\"valid\":true,\"path\":\"{}\",\"bytes\":{},\"files\":{},\"tools\":{},\"ram_files\":{},\"custom_tools\":{}}}\n",
                STORE_PATH,
                raw.len(),
                files.len(),
                tools.len(),
                cranscript::ram_list().len(),
                cranscript::custom_tools().len()
            ),
            Err(_) => format!(
                "{{\"exists\":true,\"valid\":false,\"path\":\"{}\",\"bytes\":{},\"ram_files\":{},\"custom_tools\":{}}}\n",
                STORE_PATH,
                raw.len(),
                cranscript::ram_list().len(),
                cranscript::custom_tools().len()
            ),
        },
        Err(_) => format!(
            "{{\"exists\":false,\"valid\":false,\"path\":\"{}\",\"bytes\":0,\"ram_files\":{},\"custom_tools\":{}}}\n",
            STORE_PATH,
            cranscript::ram_list().len(),
            cranscript::custom_tools().len()
        ),
    }
}
