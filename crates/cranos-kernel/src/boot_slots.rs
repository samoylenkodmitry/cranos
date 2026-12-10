//! A/B UEFI kernel slot management for safe offline self-bootstrapping (Track C).
//!
//! Slot A is the immutable kernel ELF embedded inside `cranos.efi`. Slot B lives at
//! `/esp/EFI/cranos/CRANOS_B.ELF` with metadata `/esp/EFI/cranos/SLOTB.MET` written
//! exclusively through `fat32::write_file_safe` (CoW + `.BAK` + readback verify).

use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use sha2::{Digest, Sha256};

use crate::fat32;

const META_PATH: &str = "/esp/EFI/cranos/SLOTB.MET";
const BIN_PATH: &str = "/esp/EFI/cranos/CRANOS_B.ELF";
const MAX_READ_BYTES: usize = 64 * 1024 * 1024;

static ACTIVE_SLOT: AtomicU8 = AtomicU8::new(0);
static BOOT_WATCHDOG_SECS: AtomicU32 = AtomicU32::new(0);

pub fn init(active_slot: u8, watchdog_secs: u32) {
    ACTIVE_SLOT.store(active_slot, Ordering::Release);
    BOOT_WATCHDOG_SECS.store(watchdog_secs, Ordering::Release);
}

pub fn active_slot_label() -> &'static str {
    if ACTIVE_SLOT.load(Ordering::Acquire) == 1 {
        "B"
    } else {
        "A"
    }
}

#[derive(Clone, Debug)]
struct SlotMeta {
    tries: u32,
    promoted: bool,
    size: u64,
    sha256: String,
}

fn parse_meta(raw: &[u8]) -> Option<SlotMeta> {
    let text = core::str::from_utf8(raw).ok()?;
    let mut tries = 0u32;
    let mut promoted = false;
    let mut size = 0u64;
    let mut sha = String::new();
    for line in text.lines() {
        let Some((k, v)) = line.trim().split_once('=') else {
            continue;
        };
        let v = v.trim();
        match k.trim() {
            "tries" => tries = v.parse().ok()?,
            "promoted" => promoted = v.parse::<u32>().ok()? != 0,
            "size" => size = v.parse().ok()?,
            "sha256" => {
                if v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()) {
                    sha = v.to_ascii_lowercase();
                } else {
                    return None;
                }
            }
            _ => {}
        }
    }
    if sha.len() != 64 {
        return None;
    }
    Some(SlotMeta {
        tries,
        promoted,
        size,
        sha256: sha,
    })
}

fn format_meta(tries: u32, promoted: bool, size: u64, sha256: &str) -> String {
    format!(
        "tries={}\npromoted={}\nsize={}\nsha256={}\n",
        tries,
        u32::from(promoted),
        size,
        sha256
    )
}

fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for &b in digest.as_slice() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xF) as usize] as char);
    }
    out
}

fn inspect_slot_b_elf() -> Result<(u64, String), String> {
    let bytes = fat32::read_file(BIN_PATH, MAX_READ_BYTES)
        .map_err(|e| format!("cannot read {BIN_PATH}: {e}"))?;
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 || bytes[5] != 1 {
        return Err(String::from("CRANOS_B.ELF is not a valid 64-bit little-endian ELF"));
    }
    Ok((bytes.len() as u64, sha256_hex(&bytes)))
}

/// Writes a validated 64-bit little-endian kernel ELF to Slot B and arms trial boot (`tries`).
pub fn stage_and_arm_slot_b(elf: &[u8], tries: u32) -> Result<String, String> {
    if elf.len() < 64 || &elf[0..4] != b"\x7fELF" || elf[4] != 2 || elf[5] != 1 {
        return Err(String::from("artifact is not a valid 64-bit little-endian ELF"));
    }
    if elf.len() > MAX_READ_BYTES {
        return Err(format!("artifact exceeds {} MiB Slot B limit", MAX_READ_BYTES >> 20));
    }
    let _ = fat32::write_file_safe(BIN_PATH, elf).map_err(String::from)?;
    arm_slot_b(tries)
}

/// Validates `/esp/EFI/cranos/CRANOS_B.ELF` and arms one-shot trial boot (`tries`).
pub fn arm_slot_b(tries: u32) -> Result<String, String> {
    let tries = tries.clamp(1, 3);
    let (size, sha) = inspect_slot_b_elf()?;
    let text = format_meta(tries, false, size, &sha);
    let note = fat32::write_file_safe(META_PATH, text.as_bytes()).map_err(String::from)?;
    Ok(format!(
        "{{\"ok\":true,\"slot\":\"B\",\"tries\":{},\"promoted\":false,\"size\":{},\"sha256\":\"{}\",\"note\":\"{}\"}}\n",
        tries,
        size,
        sha,
        note.replace('"', "'")
    ))
}

/// Marks an already-verified Slot B kernel as promoted (permanent until cleared).
pub fn promote_slot_b() -> Result<String, String> {
    let (size, sha) = inspect_slot_b_elf()?;
    let text = format_meta(0, true, size, &sha);
    let note = fat32::write_file_safe(META_PATH, text.as_bytes()).map_err(String::from)?;
    Ok(format!(
        "{{\"ok\":true,\"slot\":\"B\",\"promoted\":true,\"size\":{},\"sha256\":\"{}\",\"note\":\"{}\"}}\n",
        size,
        sha,
        note.replace('"', "'")
    ))
}

/// Clears Slot B trial/promoted flags so the next reboot returns to immutable Slot A.
pub fn clear_slot_b() -> Result<String, String> {
    let zero_sha = "0000000000000000000000000000000000000000000000000000000000000000";
    let text = format_meta(0, false, 0, zero_sha);
    let note = fat32::write_file_safe(META_PATH, text.as_bytes()).map_err(String::from)?;
    Ok(format!(
        "{{\"ok\":true,\"active_next\":\"A\",\"note\":\"{}\"}}\n",
        note.replace('"', "'")
    ))
}

/// Returns A/B slot state JSON without reading the full Slot B ELF unless requested.
pub fn status_json() -> String {
    let slot = active_slot_label();
    let wd = BOOT_WATCHDOG_SECS.load(Ordering::Acquire);
    let has_bin = fat32::list_dir("/esp/EFI/cranos")
        .map(|items| items.iter().any(|(n, is_dir, _)| !*is_dir && n.eq_ignore_ascii_case("CRANOS_B.ELF")))
        .unwrap_or(false);
    let meta = fat32::read_file(META_PATH, 512)
        .ok()
        .and_then(|raw| parse_meta(&raw));
    match meta {
        Some(m) => format!(
            "{{\"active_slot\":\"{}\",\"immutable_slot\":\"A\",\"watchdog_secs\":{},\"slot_b_present\":{},\"meta_present\":true,\"tries\":{},\"promoted\":{},\"size\":{},\"sha256\":\"{}\",\"rollback_armed\":{}}}\n",
            slot,
            wd,
            has_bin,
            m.tries,
            m.promoted,
            m.size,
            m.sha256,
            slot == "B" && !m.promoted
        ),
        None => format!(
            "{{\"active_slot\":\"{}\",\"immutable_slot\":\"A\",\"watchdog_secs\":{},\"slot_b_present\":{},\"meta_present\":false,\"tries\":0,\"promoted\":false,\"size\":0,\"sha256\":\"\",\"rollback_armed\":false}}\n",
            slot, wd, has_bin
        ),
    }
}
