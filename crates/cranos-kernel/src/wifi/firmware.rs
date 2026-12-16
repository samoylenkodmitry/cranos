use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::{ext4, fat32};

const IWL_TLV_UCODE_MAGIC: [u8; 4] = *b"IWL\n";
const TLV_HEADER_LEN: usize = 88;
const MAX_FIRMWARE_FILE_BYTES: usize = 4 * 1024 * 1024;
const MAX_DECOMPRESSED_BYTES: usize = 4 * 1024 * 1024;

pub const CPU1_CPU2_SEPARATOR_SECTION: u32 = 0xFFFF_CCCC;
pub const PAGING_SEPARATOR_SECTION: u32 = 0xAAAA_BBBB;

const TLV_SEC_RT: u32 = 19;
const TLV_PHY_SKU: u32 = 23;
const TLV_API_CHANGES_SET: u32 = 29;
const TLV_ENABLED_CAPABILITIES: u32 = 30;
const TLV_N_SCAN_CHANNELS: u32 = 31;
const TLV_FW_VERSION: u32 = 36;
const TLV_CMD_VERSIONS: u32 = 48;

pub const API_WIFI_MCC_UPDATE: usize = 9;
pub const API_SCAN_EXT_CHAN_VER: usize = 58;
pub const API_SMART_FIFO_OFFLOAD: usize = 68;

pub const CAPA_LAR_SUPPORT: usize = 1;
pub const CAPA_DS_PARAM_SET_IE_SUPPORT: usize = 9;
pub const CAPA_DQA_SUPPORT: usize = 12;
pub const CAPA_LAR_MULTI_MCC: usize = 29;
// Bit 39 is CAPA_BINDING_CDB_SUPPORT; bit 40 is CAPA_CDB_SUPPORT (dual-LMAC CDB).
pub const CAPA_CDB_SUPPORT: usize = 40;
pub const CAPA_ULTRA_HB_CHANNELS: usize = 48;
pub const CAPA_CT_KILL_BY_FW: usize = 74;

pub const FW_CMD_VER_UNKNOWN: u8 = 99;

#[derive(Clone)]
pub struct FwSection {
    pub offset: u32,
    pub data: Vec<u8>,
}

#[derive(Clone, Copy)]
pub struct FwCmdVersion {
    pub cmd: u8,
    pub group: u8,
    pub cmd_ver: u8,
    pub notif_ver: u8,
}

pub struct ParsedFirmware {
    pub source_name: String,
    pub version_str: String,
    pub phy_sku: u32,
    pub n_scan_channels: u32,
    pub lmac_sections: Vec<FwSection>,
    pub umac_sections: Vec<FwSection>,
    pub paging_sections: Vec<FwSection>,
    pub ucode_api: [u32; 4],
    pub enabled_capa: [u32; 4],
    pub cmd_versions: Vec<FwCmdVersion>,
}

const AX200_CANDIDATE_NAMES: &[&str] = &[
    "iwlwifi-cc-a0-77.ucode",
    "iwlwifi-cc-a0-74.ucode",
    "iwlwifi-cc-a0-73.ucode",
    "iwlwifi-cc-a0-72.ucode",
    "iwlwifi-cc-a0-66.ucode",
    "iwlwifi-cc-a0-59.ucode",
    "iwlwifi-cc-a0-50.ucode",
];

fn decompress_zstd(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut dec = ruzstd::decoding::FrameDecoder::new();
    let mut src = raw;
    dec.init(&mut src)
        .map_err(|e| format!("zstd init failed: {e:?}"))?;
    let mut out = Vec::with_capacity((raw.len() * 3).min(MAX_DECOMPRESSED_BYTES));
    let mut scratch = vec![0u8; 65536];
    loop {
        if !dec.is_finished() {
            dec.decode_blocks(
                &mut src,
                ruzstd::decoding::BlockDecodingStrategy::UptoBytes(65536),
            )
            .map_err(|e| format!("zstd decode failed: {e:?}"))?;
        }
        while dec.can_collect() > 0 {
            let want = dec.can_collect().min(scratch.len());
            let got = ruzstd::io_nostd::Read::read(&mut dec, &mut scratch[..want])
                .map_err(|e| format!("zstd read failed: {e:?}"))?;
            if got == 0 {
                break;
            }
            if out.len().saturating_add(got) > MAX_DECOMPRESSED_BYTES {
                return Err(String::from("decompressed firmware exceeds size limit"));
            }
            out.extend_from_slice(&scratch[..got]);
        }
        if dec.is_finished() && dec.can_collect() == 0 {
            break;
        }
    }
    Ok(out)
}

const EXT4_FIRMWARE_DIRS: &[&str] = &[
    "/usr/lib/firmware/intel/iwlwifi",
    "/usr/lib/firmware",
    "/lib/firmware/intel/iwlwifi",
    "/lib/firmware",
];

fn read_candidate_bytes() -> Result<(String, Vec<u8>), String> {
    for base in AX200_CANDIDATE_NAMES {
        for dir in EXT4_FIRMWARE_DIRS {
            let ext4_zst = format!("{dir}/{base}.zst");
            if let Ok(compressed) = ext4::read_file_all(&ext4_zst, MAX_FIRMWARE_FILE_BYTES) {
                let plain = decompress_zstd(&compressed)?;
                return Ok((format!("{base}.zst"), plain));
            }
            let ext4_raw = format!("{dir}/{base}");
            if let Ok(plain) = ext4::read_file_all(&ext4_raw, MAX_FIRMWARE_FILE_BYTES) {
                return Ok((String::from(*base), plain));
            }
        }
    }
    for base in AX200_CANDIDATE_NAMES {
        let esp_raw = format!("/esp/EFI/cranos/{base}");
        if let Ok(plain) = fat32::read_file(&esp_raw, MAX_FIRMWARE_FILE_BYTES) {
            return Ok((String::from(*base), plain));
        }
        let esp_zst = format!("/esp/EFI/cranos/{base}.zst");
        if let Ok(compressed) = fat32::read_file(&esp_zst, MAX_FIRMWARE_FILE_BYTES) {
            let plain = decompress_zstd(&compressed)?;
            return Ok((format!("{base}.zst"), plain));
        }
    }
    Err(String::from(
        "no iwlwifi-cc-a0-*.ucode[.zst] firmware found on ext4 or ESP",
    ))
}

pub fn load_ax200_firmware() -> Result<ParsedFirmware, String> {
    let (source_name, raw) = read_candidate_bytes()?;
    parse_tlv_firmware(source_name, &raw)
}

pub fn parse_tlv_firmware(source_name: String, raw: &[u8]) -> Result<ParsedFirmware, String> {
    if raw.len() < TLV_HEADER_LEN {
        return Err(String::from("firmware image truncated before TLV header"));
    }
    let zero = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if zero != 0 || raw[4..8] != IWL_TLV_UCODE_MAGIC {
        return Err(String::from("invalid Intel TLV firmware magic"));
    }
    let human_bytes = &raw[8..72];
    let human_len = human_bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(human_bytes.len());
    let human = String::from_utf8_lossy(&human_bytes[..human_len]);

    let mut phy_sku = 0u32;
    let mut n_scan_channels = 67u32;
    let mut ucode_api = [0u32; 4];
    let mut enabled_capa = [0u32; 4];
    let mut cmd_versions = Vec::new();
    let mut fw_version_str = String::from(human.as_ref());
    let mut all_rt = Vec::new();

    let mut off = TLV_HEADER_LEN;
    while off + 8 <= raw.len() {
        let tlv_type = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        let tlv_len =
            u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]]) as usize;
        off += 8;
        if off.saturating_add(tlv_len) > raw.len() {
            return Err(format!("truncated TLV type={tlv_type} len={tlv_len}"));
        }
        let body = &raw[off..off + tlv_len];
        let padded = (tlv_len + 3) & !3;
        off = off.saturating_add(padded);

        match tlv_type {
            TLV_SEC_RT if body.len() >= 4 => {
                let sec_off = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
                all_rt.push(FwSection {
                    offset: sec_off,
                    data: body[4..].to_vec(),
                });
            }
            TLV_PHY_SKU if body.len() >= 4 => {
                phy_sku = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
            }
            TLV_FW_VERSION if body.len() >= 12 => {
                let maj = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
                let min = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                let api = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
                if maj != 0 {
                    fw_version_str = format!("{maj}.{min:08x}.{api}");
                }
            }
            TLV_N_SCAN_CHANNELS if body.len() >= 4 => {
                let n = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
                if (1..=67).contains(&n) {
                    n_scan_channels = n;
                }
            }
            TLV_API_CHANGES_SET if body.len() >= 8 => {
                let idx = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
                let bits = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                if idx < ucode_api.len() {
                    ucode_api[idx] |= bits;
                }
            }
            TLV_ENABLED_CAPABILITIES if body.len() >= 8 => {
                let idx = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
                let bits = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                if idx < enabled_capa.len() {
                    enabled_capa[idx] |= bits;
                }
            }
            TLV_CMD_VERSIONS => {
                for chunk in body.chunks_exact(4) {
                    cmd_versions.push(FwCmdVersion {
                        cmd: chunk[0],
                        group: chunk[1],
                        cmd_ver: chunk[2],
                        notif_ver: chunk[3],
                    });
                }
            }
            _ => {}
        }
    }

    // Split RT sections into LMAC, UMAC, and Paging using Intel separator sentinels.
    let mut lmac_sections = Vec::new();
    let mut umac_sections = Vec::new();
    let mut paging_sections = Vec::new();
    let mut phase = 0u8;
    for sec in all_rt {
        if sec.offset == CPU1_CPU2_SEPARATOR_SECTION {
            phase = 1;
            continue;
        }
        if sec.offset == PAGING_SEPARATOR_SECTION {
            phase = 2;
            continue;
        }
        match phase {
            0 => lmac_sections.push(sec),
            1 => umac_sections.push(sec),
            _ => paging_sections.push(sec),
        }
    }

    if lmac_sections.is_empty() || umac_sections.is_empty() {
        return Err(String::from("firmware missing LMAC or UMAC image sections"));
    }

    Ok(ParsedFirmware {
        source_name,
        version_str: fw_version_str,
        phy_sku,
        n_scan_channels,
        lmac_sections,
        umac_sections,
        paging_sections,
        ucode_api,
        enabled_capa,
        cmd_versions,
    })
}
