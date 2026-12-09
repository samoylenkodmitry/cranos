//! Atomic verify-before-persist registry for static Ring-3 `W^X` ELF64 modules on `/esp/CRANOS.MOD`.
//!
//! Every candidate ELF64 image must parse cleanly (rejecting `PF_W|PF_X`) and run to completion
//! inside hardware Ring-3 isolation (`PML4[1]`) matching any expected return register before the
//! registry commits it via copy-on-write `fat32::write_file_safe` with an IEEE CRC32 digest.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

use crate::elf_loader;
use crate::fat32;
use crate::persist;

const STORE_PATH: &str = "/esp/CRANOS.MOD";
const MAGIC: &[u8; 8] = b"CRNM0001";
const MAX_MODULES: usize = 16;
const MAX_ELF_BYTES: usize = 64 * 1024;
const MAX_STORE_BYTES: usize = 512 * 1024;

#[derive(Clone)]
struct VerifiedModule {
    name: String,
    elf: Vec<u8>,
}

static REGISTRY: Mutex<Option<Vec<VerifiedModule>>> = Mutex::new(None);

fn valid_name(name: &str) -> Result<&str, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > 48 {
        return Err(String::from("module name must be 1..=48 bytes"));
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(String::from("module name contains unsupported characters"));
    }
    Ok(trimmed)
}

fn encode(mods: &[VerifiedModule]) -> Result<Vec<u8>, String> {
    let mut payload = Vec::new();
    for m in mods {
        let nb = m.name.as_bytes();
        payload.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        payload.extend_from_slice(nb);
        payload.extend_from_slice(&(m.elf.len() as u32).to_le_bytes());
        payload.extend_from_slice(&m.elf);
    }
    let total = 16 + payload.len();
    if total > MAX_STORE_BYTES {
        return Err(String::from("CRANOS.MOD exceeds 512 KiB ESP limit"));
    }
    let crc = persist::crc32_ieee(&payload);
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(mods.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

fn decode(raw: &[u8]) -> Result<Vec<VerifiedModule>, String> {
    if raw.len() < 16 || &raw[0..8] != MAGIC {
        return Err(String::from("invalid CRANOS.MOD header"));
    }
    let want_crc = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let count = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    let payload = &raw[16..];
    if persist::crc32_ieee(payload) != want_crc {
        return Err(String::from("CRANOS.MOD CRC32 mismatch"));
    }
    if count > MAX_MODULES {
        return Err(String::from("CRANOS.MOD exceeds module count cap"));
    }
    let mut pos = 0usize;
    let mut mods = Vec::with_capacity(count);
    let rd32 = |p: &mut usize| -> Result<usize, String> {
        let s = payload.get(*p..*p + 4).ok_or("truncated CRANOS.MOD length")?;
        *p += 4;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
    };
    for _ in 0..count {
        let nlen = rd32(&mut pos)?;
        let nb = payload.get(pos..pos + nlen).ok_or("truncated module name")?;
        pos += nlen;
        let name = core::str::from_utf8(nb)
            .map_err(|_| String::from("invalid UTF-8 module name"))?;
        let name = String::from(valid_name(name)?);
        let elen = rd32(&mut pos)?;
        if elen > MAX_ELF_BYTES {
            return Err(String::from("stored ELF exceeds size cap"));
        }
        let elf = payload.get(pos..pos + elen).ok_or("truncated ELF bytes")?.to_vec();
        pos += elen;
        elf_loader::parse_and_validate(&elf)?;
        mods.push(VerifiedModule { name, elf });
    }
    Ok(mods)
}

fn ensure_loaded(slot: &mut Option<Vec<VerifiedModule>>) -> &mut Vec<VerifiedModule> {
    slot.get_or_insert_with(|| {
        fat32::read_file(STORE_PATH, MAX_STORE_BYTES)
            .ok()
            .and_then(|raw| decode(&raw).ok())
            .unwrap_or_default()
    })
}

/// Executes `elf` in hardware Ring-3 `W^X` isolation before atomically saving it under `name`.
pub fn install_verified(
    name: &str,
    elf: &[u8],
    a0: u64,
    a1: u64,
    expect_rax: Option<u64>,
) -> Result<String, String> {
    let name = valid_name(name)?;
    if elf.len() > MAX_ELF_BYTES {
        return Err(format!("ELF exceeds {} KiB cap", MAX_ELF_BYTES >> 10));
    }
    let run = elf_loader::exec_elf64(elf, a0, a1, 0, 0, 250)
        .map_err(|e| format!("ring-3 verification rejected module: {e:?}"))?;
    if let Some(want) = expect_rax
        && run.rax != want
    {
        return Err(format!("verification gate mismatch: got rax={}, want {}", run.rax, want));
    }
    let mut guard = REGISTRY.lock().map_err(|_| String::from("registry lock poisoned"))?;
    let mods = ensure_loaded(&mut guard);
    let mut next = mods.clone();
    if let Some(existing) = next.iter_mut().find(|m| m.name == name) {
        existing.elf = elf.to_vec();
    } else {
        if next.len() >= MAX_MODULES {
            return Err(format!("module registry full (max {MAX_MODULES})"));
        }
        next.push(VerifiedModule {
            name: String::from(name),
            elf: elf.to_vec(),
        });
    }
    let blob = encode(&next)?;
    fat32::write_file_safe(STORE_PATH, &blob).map_err(|e| format!("ESP persist failed: {e}"))?;
    let count = next.len();
    *mods = next;
    Ok(format!(
        "{{\"ok\":true,\"name\":\"{}\",\"bytes\":{},\"verified_rax\":{},\"modules\":{},\"store_bytes\":{}}}\n",
        name,
        elf.len(),
        run.rax,
        count,
        blob.len(),
    ))
}

/// Runs a previously verified persisted Ring-3 `W^X` ELF64 module by name.
pub fn run_module(name: &str, a0: u64, a1: u64) -> Result<String, String> {
    let name = valid_name(name)?;
    let elf = {
        let mut guard = REGISTRY.lock().map_err(|_| String::from("registry lock poisoned"))?;
        let mods = ensure_loaded(&mut guard);
        mods.iter()
            .find(|m| m.name == name)
            .map(|m| m.elf.clone())
            .ok_or_else(|| format!("module '{name}' not found"))?
    };
    let run = elf_loader::exec_elf64(&elf, a0, a1, 0, 0, 250)
        .map_err(|e| format!("ring-3 execution failed: {e:?}"))?;
    Ok(format!(
        "{{\"ok\":true,\"name\":\"{}\",\"rax\":{},\"code_bytes\":{},\"elapsed_ns\":{}}}\n",
        name, run.rax, run.code_bytes, run.elapsed_ns,
    ))
}

/// Removes a persisted Ring-3 ELF64 module and commits the updated `/esp/CRANOS.MOD`.
pub fn remove_module(name: &str) -> Result<String, String> {
    let name = valid_name(name)?;
    let mut guard = REGISTRY.lock().map_err(|_| String::from("registry lock poisoned"))?;
    let mods = ensure_loaded(&mut guard);
    let mut next = mods.clone();
    let before = next.len();
    next.retain(|m| m.name != name);
    if next.len() == before {
        return Err(format!("module '{name}' not found"));
    }
    let blob = encode(&next)?;
    fat32::write_file_safe(STORE_PATH, &blob).map_err(|e| format!("ESP persist failed: {e}"))?;
    let count = next.len();
    *mods = next;
    Ok(format!("{{\"ok\":true,\"removed\":\"{}\",\"modules\":{}}}\n", name, count))
}

/// Returns JSON listing persisted verified Ring-3 ELF64 modules loaded from `/esp/CRANOS.MOD`.
pub fn list_json() -> String {
    let Ok(mut guard) = REGISTRY.lock() else {
        return String::from("{\"modules\":[]}\n");
    };
    let mods = ensure_loaded(&mut guard);
    let items: Vec<String> = mods
        .iter()
        .map(|m| format!("{{\"name\":\"{}\",\"bytes\":{}}}", m.name, m.elf.len()))
        .collect();
    format!("{{\"count\":{},\"modules\":[{}]}}\n", mods.len(), items.join(","))
}
