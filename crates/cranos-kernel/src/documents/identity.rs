use alloc::string::String;

use cranos_runtime::document::{SECRET_FILE_NAME, grant_number};
use cranos_runtime::kernel_client_tasks_tray_hotpath::format_esp_secret_path_stack;
use cranos_runtime::kernel_session_docs_hotpath::{
    format_prefixed_text_into, format_service_rel_path_into, host_vfs_service_parts,
    split_service_document_place,
};
use cranos_runtime::vfs_bridge::{HostVfsTarget, parse_host_path};

use crate::storage_bridge;
use crate::sync::SpinMutex;

/// The number in the address of this file in a guest. See `grant_number`.
pub fn number_of(host_path: &str) -> u64 {
    let parsed = parse_host_path(host_path).ok();
    let secret = secret();
    match parsed.as_ref().and_then(host_vfs_service_parts) {
        Some((vol, tail)) => {
            let vol_id = storage_bridge::volume_id(vol);
            if tail.len() < 256 {
                let mut stack = [0u8; 256];
                stack[0] = b'/';
                stack[1..1 + tail.len()].copy_from_slice(tail.as_bytes());
                if let Ok(rel) = core::str::from_utf8(&stack[..1 + tail.len()]) {
                    return grant_number(&secret, &vol_id, rel);
                }
            }
            let mut rel = String::new();
            format_service_rel_path_into(tail, &mut rel);
            grant_number(&secret, &vol_id, &rel)
        }
        None => grant_number(&secret, &[], host_path),
    }
}

fn secret() -> [u8; 32] {
    static SECRET: SpinMutex<Option<[u8; 32]>> = SpinMutex::new(None);
    *SECRET.lock().get_or_insert_with(|| {
        let mut stack = [0u8; 64];
        let mut heap_path = String::new();
        let path: &str = match format_esp_secret_path_stack(SECRET_FILE_NAME, &mut stack) {
            Some(p) => p,
            None => {
                heap_path.reserve(16 + SECRET_FILE_NAME.len());
                format_prefixed_text_into("/esp/EFI/cranos/", SECRET_FILE_NAME, &mut heap_path);
                &heap_path
            }
        };
        if let Some(stored) = crate::fat32::read_file(path, 33)
            .ok()
            .and_then(|file| file.try_into().ok())
        {
            return stored;
        }
        let mut secret = [0; 32];
        if getrandom::fill(&mut secret).is_ok()
            && let Err(reason) = crate::fat32::save(path, &secret)
        {
            crate::kprintln!(
                "[documents] the secret for addresses is new after each start: {reason}"
            );
        }
        secret
    })
}

/// Splits a file on a volume into the volume, the folder in the service and the name.
pub fn place(target: &HostVfsTarget) -> Option<(String, String, String)> {
    let mut folder = String::with_capacity(64);
    let (vol, name) = split_service_document_place(target, &mut folder)?;
    Some((String::from(vol), folder, String::from(name)))
}
