use alloc::string::String;

use cranos_boot_info::digest::sha256;
use cranos_runtime::driver_sdk::driver_elf_filename_buf;
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    encode_hex32_lower_stack, format_path_status_err, format_prefixed_debug,
    format_trial_rev_mismatch_err, format_u32_range_err,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    parse_driver_install_request, parse_named_driver_request,
};
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_driver_elf_path_from_sha_into, write_driver_esp_path_into,
    write_driver_install_json_into, write_driver_rollback_json_into,
    write_driver_uninstall_json_into,
};

use crate::{fat32, kprintln};

use super::super::state::*;

/// Promotes a trial-verified driver to persistent two-bank ESP storage atomically.
pub fn install_json(body: &str) -> Result<String, String> {
    let mut scratch = String::with_capacity(64);
    let req = parse_driver_install_request(body, &mut scratch)?;
    let expected_sha = req.expected_elf_sha256.map(hex_decode_32).transpose()?;
    let expected_source_sha = req.expected_source_sha256.map(hex_decode_32).transpose()?;
    install_checked(
        req.name,
        req.expected_rev,
        expected_sha,
        expected_source_sha,
    )
}

pub(crate) fn install_from_dev_op(
    name: &str,
    expected_rev: Option<u64>,
    expected_sha: Option<[u8; 32]>,
    expected_source_sha: Option<[u8; 32]>,
) -> Result<String, String> {
    let rev = match expected_rev {
        None => None,
        Some(n) => Some(u32::try_from(n).map_err(|_| format_u32_range_err("revision", n))?),
    };
    install_checked(name, rev, expected_sha, expected_source_sha)
}

fn install_checked(
    name: &str,
    expected_rev: Option<u32>,
    expected_sha: Option<[u8; 32]>,
    expected_source_sha: Option<[u8; 32]>,
) -> Result<String, String> {
    let iommu_ok = iommu_pci_isolatable();
    let (pending, mut staged_registry) = {
        let host = HOST.lock();
        let Some(pending) = host.pending_trials.get(name) else {
            return Err(join3("driver '", name, "' has no passing trial receipt"));
        };
        if let Some(rev) = expected_rev
            && pending.manifest.revision != rev
        {
            return Err(format_trial_rev_mismatch_err(
                name,
                pending.manifest.revision,
                rev,
            ));
        }
        if let Some(sha) = expected_sha
            && pending.manifest.elf_sha256 != sha
        {
            return Err(join3("trial receipt elf_sha256 mismatch for '", name, "'"));
        }
        if let Some(src_sha) = expected_source_sha
            && pending.manifest.source_sha256 != Some(src_sha)
        {
            return Err(join3(
                "trial receipt source_sha256 mismatch for '",
                name,
                "'",
            ));
        }
        (pending.clone(), host.registry.clone())
    };

    staged_registry.install(pending.manifest.clone(), iommu_ok)?;

    // Persist verified driver ELF first so the registry never points at a missing binary.
    // Create ONLY when absent (`fat32::NOT_FOUND`); any other read error aborts fail-closed.
    let elf_name_buf = driver_elf_filename_buf(&pending.manifest.elf_sha256);
    let elf_name = core::str::from_utf8(&elf_name_buf).unwrap_or("00000000.DRV");
    let mut elf_path = String::with_capacity(28);
    write_driver_esp_path_into(&mut elf_path, elf_name);
    match fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES) {
        Ok(existing) => {
            if sha256(&existing) != pending.manifest.elf_sha256 {
                return Err(join3(
                    "driver ELF filename collision at ",
                    &elf_path,
                    " (refusing to overwrite)",
                ));
            }
        }
        Err(fat32::NOT_FOUND) => {
            fat32::replace_verified(&elf_path, &pending.elf, MAX_DRIVER_ELF_BYTES).map_err(
                |e| format_path_status_err("persist driver ELF ", &elf_path, " failed: ", e),
            )?;
        }
        Err(err) => {
            return Err(format_path_status_err(
                "read existing driver ELF ",
                &elf_path,
                " failed: ",
                err,
            ));
        }
    }
    persist_staged_registry(staged_registry, Some(name))?;
    // Stop any running persistent service for the old revision ONLY after ESP persistence commits.
    crate::driver_service::stop_for_lifecycle_change(name, "driver upgraded");
    let mut sha_hex_stack = [0u8; 64];
    let elf_hex = encode_hex32_lower_stack(&pending.manifest.elf_sha256, &mut sha_hex_stack);
    kprintln!(
        "[driver] installed name={} rev={} elf_file={} elf_sha256={}",
        pending.manifest.name,
        pending.manifest.revision,
        elf_name,
        &elf_hex[..12],
    );

    let mut out = String::with_capacity(160 + pending.manifest.name.len());
    write_driver_install_json_into(
        &mut out,
        &pending.manifest.name,
        pending.manifest.revision,
        elf_name,
        elf_hex,
    );
    Ok(out)
}

/// Rolls back an installed driver to its previous revision and persists the inactive bank.
pub fn rollback_json(body: &str) -> Result<String, String> {
    let mut scratch = String::with_capacity(64);
    let name = parse_named_driver_request(
        body,
        &mut scratch,
        "invalid rollback JSON",
        "rollback payload must be a JSON object",
    )?;
    rollback_by_name(name)
}

pub(crate) fn rollback_by_name(name: &str) -> Result<String, String> {
    let mut staged_registry = HOST.lock().registry.clone();
    let rev = staged_registry.rollback(name)?;
    let restored = staged_registry
        .installed(name)
        .ok_or_else(|| String::from("missing restored driver manifest"))?
        .clone();
    restored
        .validate(iommu_pci_isolatable())
        .map_err(|e| format_prefixed_debug("rollback manifest policy rejected: ", &e))?;
    let mut elf_path = String::with_capacity(28);
    write_driver_elf_path_from_sha_into(&mut elf_path, &restored.elf_sha256);
    let elf = fat32::read_complete(&elf_path, MAX_DRIVER_ELF_BYTES)
        .map_err(|e| format_path_status_err("rollback ELF ", &elf_path, " unreadable: ", e))?;
    if sha256(&elf) != restored.elf_sha256 {
        return Err(join3(
            "rollback ELF ",
            &elf_path,
            " failed SHA-256 verification",
        ));
    }

    persist_staged_registry(staged_registry, Some(name))?;
    crate::driver_service::stop_for_lifecycle_change(name, "driver rolled back");

    let mut out = String::with_capacity(128 + name.len());
    write_driver_rollback_json_into(&mut out, name, rev, &restored.elf_sha256);
    Ok(out)
}

/// Removes an installed driver from the persistent two-bank registry.
pub fn uninstall_json(body: &str) -> Result<String, String> {
    let mut scratch = String::with_capacity(64);
    let name = parse_named_driver_request(
        body,
        &mut scratch,
        "invalid uninstall JSON",
        "uninstall payload must be a JSON object",
    )?;

    let mut staged_registry = HOST.lock().registry.clone();
    let removed = staged_registry.uninstall(name)?;
    persist_staged_registry(staged_registry, Some(name))?;
    crate::driver_service::stop_for_lifecycle_change(name, "driver uninstalled");

    let mut out = String::with_capacity(64 + name.len());
    write_driver_uninstall_json_into(&mut out, name, removed.revision);
    Ok(out)
}
