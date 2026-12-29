use alloc::string::String;

use crate::tools::schema::{ToolContext, ToolOutcome, outcome_bracket_err};

use super::{bus, network, storage_diag, system};

pub(in crate::tools) fn dispatch(
    resolved: String,
    json_payload: &str,
    ctx: &ToolContext<'_>,
) -> ToolOutcome {
    match resolved.as_str() {
        "triage" => storage_diag::triage(resolved),
        "esp_rescue" => storage_diag::esp_rescue(resolved, json_payload),
        "wifi" => network::wifi(resolved, json_payload),
        "nvme_smart" => storage_diag::nvme_smart(resolved, json_payload),
        "hw_diag" => storage_diag::hw_diag(resolved, json_payload),
        "net_diag" => network::net_diag(resolved, json_payload),
        "web_search" => network::web_search(resolved, json_payload),
        "web_fetch" => network::web_fetch(resolved, json_payload),
        "audio_play" => system::audio_play(resolved, json_payload),
        "sys_info" => system::sys_info(resolved, ctx),
        "gpu_info" => bus::gpu_info(resolved),
        "pci_list" => bus::pci_list(resolved, json_payload),
        "usb_list" => bus::usb_list(resolved),
        "adb_status" => bus::adb_status(resolved),
        "adb_shell" => bus::adb_shell(resolved, json_payload),
        "acpi_tables" => bus::acpi_tables(resolved, json_payload),
        "hw_lookup" => bus::hw_lookup(resolved, json_payload),
        "boot_slots" => storage_diag::boot_slots(resolved, json_payload, ctx),
        "get_time" => system::clock_time(resolved),
        "os_tune" => system::os_tune(resolved, json_payload, ctx),
        _ => outcome_bracket_err(resolved, "hardware", "unknown hardware tool"),
    }
}
