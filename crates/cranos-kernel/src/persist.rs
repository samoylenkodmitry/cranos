//! Crash-safe persistent user state store backed by `/esp/CRANOS.DAT`.
//!
//! Stores `/ram/` files and validated custom CranScript tools using a compact
//! length-prefixed binary format protected by a magic header and IEEE CRC32.
//! Writes go exclusively through `fat32::save`, which performs
//! copy-on-write cluster allocation, writes `CRANOS.BAK` before overwriting,
//! and verifies byte-for-byte readback. Host `ext4` and `NTFS` volumes remain
//! strictly read-only.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::{
    PERSIST_MAX_STORE_BYTES, PersistDecodeError, PersistStatusKind, encode_persist_blob_into,
    validate_persist_blob, validate_persist_header, visit_persist_payload,
    write_persist_error_into, write_persist_status_json_into,
};

use cranos_runtime::personal_volume::{PERSONAL_DIR_NAME, PERSONAL_STATE_REL};

use crate::cranscript::{self, CustomTool};
use crate::fat32;
use crate::kprintln;

pub const STORE_PATH: &str = "/esp/CRANOS.DAT";
const MAX_STORE_BYTES: usize = PERSIST_MAX_STORE_BYTES;

#[derive(Clone, Debug)]
pub struct PersistSummary {
    pub path: String,
    pub files: usize,
    pub tools: usize,
    pub bytes: usize,
    pub note: String,
}

/// Returns the active persistent state path: `<personal_data_root>/Personal/CRANOS.DAT` when a
/// separate writable personal volume is mounted, falling back to `/esp/CRANOS.DAT` only when no
/// dedicated data volume is attached.
pub fn active_store_path() -> String {
    if let Some(root) = fat32::preferred_data_mount() {
        let mut path = String::with_capacity(root.len() + PERSONAL_STATE_REL.len() + 2);
        path.push_str(&root);
        path.push('/');
        path.push_str(PERSONAL_STATE_REL);
        path
    } else {
        String::from(STORE_PATH)
    }
}

pub(crate) fn crc32_ieee(data: &[u8]) -> u32 {
    cranos_runtime::block_volume::crc32_ieee(data)
}

type DecodedState = (Vec<(String, String)>, Vec<CustomTool>);

fn format_decode_error(err: PersistDecodeError) -> String {
    let mut out = String::with_capacity(64);
    write_persist_error_into(err, &mut out);
    out
}

fn encode(files: &[(String, String)], tools: &[CustomTool]) -> Result<Vec<u8>, String> {
    let mut est = 64usize;
    for (p, b) in files {
        est = est.saturating_add(8 + p.len() + b.len());
    }
    for t in tools {
        est = est.saturating_add(12 + t.name.len() + t.description.len() + t.script.len());
    }
    let mut out = Vec::with_capacity(est.min(MAX_STORE_BYTES));
    encode_persist_blob_into(
        files.iter().map(|(p, b)| (p.as_str(), b.as_str())),
        tools
            .iter()
            .map(|t| (t.name.as_str(), t.description.as_str(), t.script.as_str())),
        &mut out,
    )
    .map_err(String::from)?;
    Ok(out)
}

fn decode(raw: &[u8]) -> Result<DecodedState, String> {
    let (payload, n_files, n_tools) = validate_persist_header(raw).map_err(format_decode_error)?;
    let mut files = Vec::with_capacity(n_files);
    let mut tools = Vec::with_capacity(n_tools);
    visit_persist_payload(
        payload,
        n_files,
        n_tools,
        |p, b| files.push((String::from(p), String::from(b))),
        |name, desc, script| {
            tools.push(CustomTool {
                name: String::from(name),
                description: String::from(desc),
                script: String::from(script),
            });
        },
    )
    .map_err(format_decode_error)?;
    Ok((files, tools))
}

/// Saves all `/ram/` files and custom CranScript tools atomically to the dedicated personal data
/// volume (`<data>/Personal/CRANOS.DAT`), falling back to `/esp/CRANOS.DAT` when no separate data
/// volume is attached.
pub fn save_ram_state() -> Result<PersistSummary, String> {
    let files = cranscript::ram_snapshot();
    let tools = cranscript::custom_tools();
    let blob = encode(&files, &tools)?;
    let path = active_store_path();
    if let Some(root) = fat32::preferred_data_mount() {
        let mut dir = String::with_capacity(root.len() + PERSONAL_DIR_NAME.len() + 2);
        dir.push_str(&root);
        dir.push('/');
        dir.push_str(PERSONAL_DIR_NAME);
        fat32::ensure_dir(&dir).map_err(String::from)?;
    }
    fat32::save(&path, &blob).map_err(String::from)?;
    Ok(PersistSummary {
        path,
        files: files.len(),
        tools: tools.len(),
        bytes: blob.len(),
        note: String::from("the older file goes to CRANOS.BAK"),
    })
}

/// Loads `/ram/` files and validated custom CranScript tools from the active persistent store.
pub fn load_ram_state() -> Result<PersistSummary, String> {
    let path = active_store_path();
    let (loaded_path, raw) = match fat32::read_file(&path, MAX_STORE_BYTES) {
        Ok(raw) => (path, raw),
        Err(err) if path != STORE_PATH => match fat32::read_file(STORE_PATH, MAX_STORE_BYTES) {
            Ok(raw) => (String::from(STORE_PATH), raw),
            Err(_) => return Err(String::from(err)),
        },
        Err(err) => return Err(String::from(err)),
    };
    let (files, tools) = decode(&raw)?;
    let (rf, rt) = cranscript::restore_state(&files, &tools);
    Ok(PersistSummary {
        path: loaded_path,
        files: rf,
        tools: rt,
        bytes: raw.len(),
        note: String::from("restored"),
    })
}

/// Restores persistent user state on boot only when the store exists and passes CRC32.
pub fn auto_load_if_present() {
    let path = active_store_path();
    let (loaded_path, raw) = match fat32::read_file(&path, MAX_STORE_BYTES) {
        Ok(raw) => (path, raw),
        Err(_) if path != STORE_PATH => match fat32::read_file(STORE_PATH, MAX_STORE_BYTES) {
            Ok(raw) => (String::from(STORE_PATH), raw),
            Err(_) => return,
        },
        Err(_) => return,
    };
    match decode(&raw) {
        Ok((files, tools)) => {
            let (rf, rt) = cranscript::restore_state(&files, &tools);
            kprintln!(
                "[persist] Loaded {} ({} B): {} /ram file(s), {} custom tool(s)",
                loaded_path,
                raw.len(),
                rf,
                rt
            );
        }
        Err(e) => {
            kprintln!("[persist] Skipped {}: {}", loaded_path, e);
        }
    }
}

pub fn status_json() -> String {
    let path = active_store_path();
    let kind = match fat32::read_file(&path, MAX_STORE_BYTES) {
        Ok(raw) => match validate_persist_blob(&raw) {
            Ok((files, tools)) => PersistStatusKind::Valid {
                bytes: raw.len(),
                files,
                tools,
            },
            Err(_) => PersistStatusKind::Invalid { bytes: raw.len() },
        },
        Err(_) => PersistStatusKind::Missing,
    };
    let mut out = String::with_capacity(256);
    write_persist_status_json_into(
        &path,
        kind,
        cranscript::ram_list().len(),
        cranscript::custom_tools().len(),
        &mut out,
    );
    out
}
