use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::SHADER_PACK_AUTO_PATHS;

use super::registry::{reclaim_uploaded_stages, registry_err_msg, with_shader_registry};

pub(in super::super) const MAX_SHADER_PACK_BYTES: usize = 32 * 1024 * 1024;

/// Replaces the `Base` scope `CRNP` shader archive, populating `EXPECTED_COMPILER_ID` from
/// pinned v2 metadata and rejecting mismatched packs fail-closed once pinned.
pub fn load_shader_pack(bytes: &[u8]) -> Result<usize, &'static str> {
    let (entries, reclaimed) =
        with_shader_registry(|reg| reg.load_base_pack(bytes))?.map_err(registry_err_msg)?;
    reclaim_uploaded_stages(reclaimed);
    Ok(entries)
}

pub(in super::super) fn read_volume_or_esp(
    path: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    if path.contains(':') {
        crate::ext4::read_file_all(path, max_bytes)
    } else {
        crate::fat32::read_file(path, max_bytes).map_err(|e| {
            let mut msg = String::with_capacity(14 + path.len() + 16);
            msg.push_str("fat32 read ");
            msg.push_str(path);
            msg.push_str(": ");
            let _ = core::fmt::write(&mut msg, format_args!("{e}"));
            msg
        })
    }
}

/// Loads a `CRNP` v1 shader archive from an ext4 volume (`vol0:...`) or ESP FAT32 path.
pub fn load_shader_pack_from_path(path: &str) -> Result<usize, String> {
    let bytes = read_volume_or_esp(path, MAX_SHADER_PACK_BYTES)?;
    load_shader_pack(&bytes).map_err(String::from)
}

/// Ensures a `CRNP` v1/v2 shader pack is loaded, probing CranOS ESP then `/cranos/` ext4 paths when empty.
#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub fn load_shader_pack_auto() -> Result<(usize, &'static str), String> {
    if let Ok((_, entries)) = with_shader_registry(|reg| reg.pack_stats())
        && entries > 2
    {
        return Ok((entries, "cached"));
    }
    for &(src, path) in SHADER_PACK_AUTO_PATHS {
        if let Ok(count) = load_shader_pack_from_path(path) {
            return Ok((count, src));
        }
    }
    Err(String::from("no CRNP v1 shader pack found on ESP or ext4"))
}
