//! Atomic verify-before-persist registry for static Ring-3 `W^X` ELF64 modules on `/esp/CRANOS.MOD`.
//!
//! Every candidate ELF64 image must parse cleanly (rejecting `PF_W|PF_X`) and run to completion
//! inside hardware Ring-3 isolation (`PML4[1]`) matching any expected return register before the
//! registry commits it via copy-on-write `fat32::write_file_safe` with an IEEE CRC32 digest.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    elf_store_encoded_len, visit_elf_store_entries, write_elf_exceeds_kib_err_into,
    write_elf_gate_mismatch_err_into, write_elf_registry_full_err_into,
    write_prefixed_debug_err_into, write_prefixed_str_err_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    join3, write_elf_store_install_ok_json, write_elf_store_remove_ok_json,
    write_elf_store_run_ok_json,
};
use cranos_runtime::xapian_hwid_hotpath::{
    ELF_STORE_MAX_BYTES, ELF_STORE_MAX_ELF_BYTES, ELF_STORE_MAX_MODULES, encode_elf_store_into,
    valid_elf_module_name, verify_elf_store_header, write_elf_store_list_json,
};

use crate::elf_loader;
use crate::fat32;

const STORE_PATH: &str = "/esp/CRANOS.MOD";

struct VerifiedModule {
    name: String,
    elf: Arc<[u8]>,
}

static REGISTRY: Mutex<Option<Vec<VerifiedModule>>> = Mutex::new(None);

fn decode(raw: &[u8]) -> Result<Vec<VerifiedModule>, String> {
    let (count, payload) = verify_elf_store_header(raw).map_err(String::from)?;
    let mut mods = Vec::with_capacity(count);
    let mut validate_err: Option<String> = None;
    let res = visit_elf_store_entries(payload, count, |name, raw_elf| {
        if let Err(err) = elf_loader::parse_and_validate(raw_elf) {
            validate_err = Some(err);
            return Err("invalid ELF");
        }
        mods.push(VerifiedModule {
            name: String::from(name),
            elf: Arc::from(raw_elf),
        });
        Ok(())
    });
    if let Some(err) = validate_err {
        return Err(err);
    }
    res.map_err(String::from)?;
    Ok(mods)
}

fn ensure_loaded(slot: &mut Option<Vec<VerifiedModule>>) -> &mut Vec<VerifiedModule> {
    slot.get_or_insert_with(|| {
        fat32::read_file(STORE_PATH, ELF_STORE_MAX_BYTES)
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
    let name = valid_elf_module_name(name).map_err(String::from)?;
    if elf.len() > ELF_STORE_MAX_ELF_BYTES {
        let mut msg = String::with_capacity(32);
        write_elf_exceeds_kib_err_into(ELF_STORE_MAX_ELF_BYTES, &mut msg);
        return Err(msg);
    }
    let run = elf_loader::exec_elf64(elf, a0, a1, 0, 0, 250).map_err(|e| {
        let mut msg = String::with_capacity(64);
        write_prefixed_debug_err_into("ring-3 verification rejected module: ", &e, &mut msg);
        msg
    })?;
    if let Some(want) = expect_rax
        && run.rax != want
    {
        let mut msg = String::with_capacity(64);
        write_elf_gate_mismatch_err_into(run.rax, want, &mut msg);
        return Err(msg);
    }
    let mut guard = REGISTRY
        .lock()
        .map_err(|_| String::from("registry lock poisoned"))?;
    let mods = ensure_loaded(&mut guard);
    let existing_idx = mods.iter().position(|m| m.name == name);
    if existing_idx.is_none() && mods.len() >= ELF_STORE_MAX_MODULES {
        let mut msg = String::with_capacity(36);
        write_elf_registry_full_err_into(ELF_STORE_MAX_MODULES, &mut msg);
        return Err(msg);
    }
    let mut views: [(&str, &[u8]); ELF_STORE_MAX_MODULES] = [("", &[]); ELF_STORE_MAX_MODULES];
    let mut count = 0usize;
    for (idx, m) in mods.iter().enumerate() {
        let bytes = if existing_idx == Some(idx) {
            elf
        } else {
            &*m.elf
        };
        views[count] = (m.name.as_str(), bytes);
        count += 1;
    }
    if existing_idx.is_none() {
        views[count] = (name, elf);
        count += 1;
    }
    let cap = elf_store_encoded_len(views[..count].iter().map(|&(n, b)| (n, b.len()))).unwrap_or(0);
    let mut blob = Vec::with_capacity(cap);
    encode_elf_store_into(views[..count].iter().copied(), &mut blob).map_err(String::from)?;
    fat32::write_file_safe(STORE_PATH, &blob).map_err(|e| {
        let mut msg = String::with_capacity(24 + e.len());
        write_prefixed_str_err_into("ESP persist failed: ", e, &mut msg);
        msg
    })?;
    let shared_elf: Arc<[u8]> = Arc::from(elf);
    if let Some(idx) = existing_idx {
        mods[idx].elf = shared_elf;
    } else {
        mods.push(VerifiedModule {
            name: String::from(name),
            elf: shared_elf,
        });
    }
    let mut out = String::with_capacity(128 + name.len());
    write_elf_store_install_ok_json(name, elf.len(), run.rax, mods.len(), blob.len(), &mut out);
    Ok(out)
}

/// Runs a previously verified persisted Ring-3 `W^X` ELF64 module by name.
pub fn run_module(name: &str, a0: u64, a1: u64) -> Result<String, String> {
    let name = valid_elf_module_name(name).map_err(String::from)?;
    let elf = {
        let mut guard = REGISTRY
            .lock()
            .map_err(|_| String::from("registry lock poisoned"))?;
        let mods = ensure_loaded(&mut guard);
        mods.iter()
            .find(|m| m.name == name)
            .map(|m| Arc::clone(&m.elf))
            .ok_or_else(|| join3("module '", name, "' not found"))?
    };
    let run = elf_loader::exec_elf64(&elf, a0, a1, 0, 0, 250).map_err(|e| {
        let mut msg = String::with_capacity(48);
        write_prefixed_debug_err_into("ring-3 execution failed: ", &e, &mut msg);
        msg
    })?;
    let mut out = String::with_capacity(112 + name.len());
    write_elf_store_run_ok_json(name, run.rax, run.code_bytes, run.elapsed_ns, &mut out);
    Ok(out)
}

/// Removes a persisted Ring-3 ELF64 module and commits the updated `/esp/CRANOS.MOD`.
pub fn remove_module(name: &str) -> Result<String, String> {
    let name = valid_elf_module_name(name).map_err(String::from)?;
    let mut guard = REGISTRY
        .lock()
        .map_err(|_| String::from("registry lock poisoned"))?;
    let mods = ensure_loaded(&mut guard);
    if !mods.iter().any(|m| m.name == name) {
        return Err(join3("module '", name, "' not found"));
    }
    let mut views: [(&str, &[u8]); ELF_STORE_MAX_MODULES] = [("", &[]); ELF_STORE_MAX_MODULES];
    let mut count = 0usize;
    for m in mods.iter() {
        if m.name != name {
            views[count] = (m.name.as_str(), &*m.elf);
            count += 1;
        }
    }
    let cap = elf_store_encoded_len(views[..count].iter().map(|&(n, b)| (n, b.len()))).unwrap_or(0);
    let mut blob = Vec::with_capacity(cap);
    encode_elf_store_into(views[..count].iter().copied(), &mut blob).map_err(String::from)?;
    fat32::write_file_safe(STORE_PATH, &blob).map_err(|e| {
        let mut msg = String::with_capacity(24 + e.len());
        write_prefixed_str_err_into("ESP persist failed: ", e, &mut msg);
        msg
    })?;
    mods.retain(|m| m.name != name);
    let mut out = String::with_capacity(96 + name.len());
    write_elf_store_remove_ok_json(name, mods.len(), &mut out);
    Ok(out)
}

/// Returns JSON listing persisted verified Ring-3 ELF64 modules loaded from `/esp/CRANOS.MOD`.
pub fn list_json() -> String {
    let Ok(mut guard) = REGISTRY.lock() else {
        return String::from("{\"modules\":[]}\n");
    };
    let mods = ensure_loaded(&mut guard);
    let mut out = String::with_capacity(32 + mods.len() * 48);
    write_elf_store_list_json(
        &mut out,
        mods.iter().map(|m| (m.name.as_str(), m.elf.len())),
    );
    out
}
