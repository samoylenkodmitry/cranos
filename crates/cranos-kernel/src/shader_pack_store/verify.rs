use alloc::string::String;

use cranos_runtime::gpu_audio_session_hotpath::{EspCrnpPackView, write_shader_verify_json_into};
use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::{
    format_path_colon_display_err, format_prefixed_display_err,
};
use cranos_runtime::shader_handles::crnp_header;
use cranos_runtime::shader_pack_store::{SHADER_STORE_BANKS, ShaderPackStore, ShaderStoreIo};

use crate::fat32;

use super::self_check::run_in_memory_matrix_self_check;
use super::store::{
    Fat32ShaderStoreIo, PINNED_COMPILER_ID, STORE_IO_LOCK, STORE_STATE, status_json,
};

/// Verifies ESP bank consistency (when formatted/present), inspects optional `/EFI/cranos/SHADERS.CRNP`
/// pack headers, and runs an isolated in-memory 3-build reproducibility & rollback self-check.
pub fn verify_self_check_json() -> Result<String, String> {
    {
        let st = STORE_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &st.store_unavailable {
            return Err(format_prefixed_display_err(
                "shader pack store unavailable: ",
                err,
            ));
        }
    }

    let mut esp_banks_present = 0usize;
    let mut esp_banks_valid = 0usize;
    let esp_pack = {
        let _io_guard = STORE_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for path in SHADER_STORE_BANKS {
            match Fat32ShaderStoreIo.read_bank(path) {
                Ok(Some(bytes)) => {
                    esp_banks_present += 1;
                    ShaderPackStore::decode_ref(&bytes)
                        .map_err(|e| format_path_colon_display_err(path, e))?;
                    esp_banks_valid += 1;
                }
                Ok(None) => {}
                Err(err) => {
                    if !err.contains("no ESP") && !err.contains("not mounted") {
                        return Err(format_path_colon_display_err(path, err));
                    }
                }
            }
        }
        match fat32::read_complete("/EFI/cranos/SHADERS.CRNP", 32 * 1024 * 1024) {
            Ok(bytes) => match crnp_header(&bytes) {
                Some(hdr) => {
                    let pin_ok = PINNED_COMPILER_ID == 0
                        || (hdr.version == 2 && hdr.compiler_id == PINNED_COMPILER_ID);
                    Some(EspCrnpPackView {
                        version: hdr.version,
                        sm: hdr.sm,
                        entries: hdr.entry_count as u32,
                        compiler_id: hdr.compiler_id,
                        pin_aligned: pin_ok,
                    })
                }
                None => {
                    return Err(String::from(
                        "/EFI/cranos/SHADERS.CRNP has invalid CRNP header",
                    ));
                }
            },
            Err(_) => None,
        }
    };

    run_in_memory_matrix_self_check()?;

    let store_json = status_json();
    let mut out = String::with_capacity(256 + store_json.len());
    write_shader_verify_json_into(
        &mut out,
        esp_banks_present,
        esp_banks_valid,
        esp_pack,
        &store_json,
    );
    Ok(out)
}
