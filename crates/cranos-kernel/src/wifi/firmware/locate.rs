use alloc::string::String;

use cranos_runtime::kernel_desktop_reg_wififw_hotpath::write_iwl_source_name_into;
use cranos_runtime::kernel_io_drivers_hotpath::{
    CRANOS_WIFI_ESP_DIRS, CRANOS_WIFI_EXT4_DIRS, format_fw_candidate_path_into,
};

use crate::{ext4, fat32};

use super::types::{CandidateFirmware, MAX_FIRMWARE_FILE_BYTES};

const AX200_CANDIDATE_NAMES: &[&str] = &[
    "iwlwifi-cc-a0-77.ucode",
    "iwlwifi-cc-a0-74.ucode",
    "iwlwifi-cc-a0-73.ucode",
    "iwlwifi-cc-a0-72.ucode",
    "iwlwifi-cc-a0-66.ucode",
    "iwlwifi-cc-a0-59.ucode",
    "iwlwifi-cc-a0-50.ucode",
];

// Fallback host-Linux firmware directories checked ONLY after CranOS-owned `/cranos/firmware`
// and `/esp/EFI/cranos/firmware` paths so AX200 Wi-Fi stays working on existing dual-boot
// machines before firmware files have been mirrored into CranOS storage.
const LEGACY_LINUX_FIRMWARE_DIRS: &[&str] = &[
    "/usr/lib/firmware/intel/iwlwifi",
    "/usr/lib/firmware",
    "/lib/firmware/intel/iwlwifi",
    "/lib/firmware",
];

fn try_read_ext4_dirs(dirs: &[&str], path_buf: &mut [u8; 128]) -> Option<CandidateFirmware> {
    for base in AX200_CANDIDATE_NAMES {
        for dir in dirs {
            if let Some(ext4_zst) = format_fw_candidate_path_into(dir, base, true, path_buf)
                && let Ok(compressed) = ext4::read_file_all(ext4_zst, MAX_FIRMWARE_FILE_BYTES)
            {
                let mut source_name = String::with_capacity(base.len() + 4);
                write_iwl_source_name_into(&mut source_name, base, true);
                return Some(CandidateFirmware::Compressed {
                    source_name,
                    data: compressed,
                });
            }
            if let Some(ext4_raw) = format_fw_candidate_path_into(dir, base, false, path_buf)
                && let Ok(plain) = ext4::read_file_all(ext4_raw, MAX_FIRMWARE_FILE_BYTES)
            {
                return Some(CandidateFirmware::Plain {
                    source_name: String::from(*base),
                    data: plain,
                });
            }
        }
    }
    None
}

fn try_read_esp_dirs(dirs: &[&str], path_buf: &mut [u8; 128]) -> Option<CandidateFirmware> {
    for base in AX200_CANDIDATE_NAMES {
        for dir in dirs {
            if let Some(esp_raw) = format_fw_candidate_path_into(dir, base, false, path_buf)
                && let Ok(plain) = fat32::read_file(esp_raw, MAX_FIRMWARE_FILE_BYTES)
            {
                return Some(CandidateFirmware::Plain {
                    source_name: String::from(*base),
                    data: plain,
                });
            }
            if let Some(esp_zst) = format_fw_candidate_path_into(dir, base, true, path_buf)
                && let Ok(compressed) = fat32::read_file(esp_zst, MAX_FIRMWARE_FILE_BYTES)
            {
                let mut source_name = String::with_capacity(base.len() + 4);
                write_iwl_source_name_into(&mut source_name, base, true);
                return Some(CandidateFirmware::Compressed {
                    source_name,
                    data: compressed,
                });
            }
        }
    }
    None
}

pub(super) fn read_candidate_source() -> Option<CandidateFirmware> {
    let mut path_buf = [0u8; 128];
    try_read_ext4_dirs(CRANOS_WIFI_EXT4_DIRS, &mut path_buf)
        .or_else(|| try_read_esp_dirs(CRANOS_WIFI_ESP_DIRS, &mut path_buf))
        .or_else(|| try_read_ext4_dirs(LEGACY_LINUX_FIRMWARE_DIRS, &mut path_buf))
}
