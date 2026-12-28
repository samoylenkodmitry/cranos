use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    IWL_CPU1_CPU2_SEPARATOR_SECTION, IWL_PAGING_SEPARATOR_SECTION, IWL_TLV_CMD_VERSIONS,
    IWL_TLV_SEC_RT, scan_iwl_tlv_summary, write_iwl_source_name_into,
    write_iwl_tlv_scan_error_into, write_lossy_utf8_into,
};
use cranos_runtime::kernel_io_drivers_hotpath::{
    CRANOS_WIFI_ESP_DIRS, CRANOS_WIFI_EXT4_DIRS, for_each_iwl_tlv, format_fw_candidate_path_into,
    write_fw_version_into,
};

use crate::{ext4, fat32};

const MAX_FIRMWARE_FILE_BYTES: usize = 4 * 1024 * 1024;
const MAX_DECOMPRESSED_BYTES: usize = 4 * 1024 * 1024;

pub const CPU1_CPU2_SEPARATOR_SECTION: u32 = IWL_CPU1_CPU2_SEPARATOR_SECTION;
pub const PAGING_SEPARATOR_SECTION: u32 = IWL_PAGING_SEPARATOR_SECTION;

const TLV_SEC_RT: u32 = IWL_TLV_SEC_RT;
const TLV_CMD_VERSIONS: u32 = IWL_TLV_CMD_VERSIONS;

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
    #[expect(dead_code)]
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

// Fallback host-Linux firmware directories checked ONLY after CranOS-owned `/cranos/firmware`
// and `/esp/EFI/cranos/firmware` paths so AX200 Wi-Fi stays working on existing dual-boot
// machines before firmware files have been mirrored into CranOS storage.
const LEGACY_LINUX_FIRMWARE_DIRS: &[&str] = &[
    "/usr/lib/firmware/intel/iwlwifi",
    "/usr/lib/firmware",
    "/lib/firmware/intel/iwlwifi",
    "/lib/firmware",
];

fn write_zstd_err(stage: &str, err: impl core::fmt::Debug) -> String {
    let mut out = String::with_capacity(48);
    let _ = write!(out, "zstd {stage} failed: {err:?}");
    out
}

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

fn read_candidate_source() -> Option<CandidateFirmware> {
    let mut path_buf = [0u8; 128];
    try_read_ext4_dirs(CRANOS_WIFI_EXT4_DIRS, &mut path_buf)
        .or_else(|| try_read_esp_dirs(CRANOS_WIFI_ESP_DIRS, &mut path_buf))
        .or_else(|| try_read_ext4_dirs(LEGACY_LINUX_FIRMWARE_DIRS, &mut path_buf))
}

enum CandidateFirmware {
    Plain { source_name: String, data: Vec<u8> },
    Compressed { source_name: String, data: Vec<u8> },
}

pub enum FirmwareLoadProgress {
    Deferred,
    More,
    Ready(ParsedFirmware),
}

struct DecompressState {
    source_name: String,
    compressed: Vec<u8>,
    cursor: usize,
    dec: ruzstd::decoding::FrameDecoder,
    out: Vec<u8>,
    scratch: Vec<u8>,
}

enum LoaderStage {
    Locate,
    Deferred,
    Decompressing(Box<DecompressState>),
    Done,
}

/// Incremental AX200 firmware loader that decodes zstd blocks in bounded slices
/// so the desktop loop never stalls during boot.
pub struct IncrementalFirmwareLoader {
    stage: LoaderStage,
}

impl IncrementalFirmwareLoader {
    pub fn new() -> Self {
        Self {
            stage: LoaderStage::Locate,
        }
    }

    pub fn step(
        &mut self,
        now_ns: impl Fn() -> u64,
        budget_ns: u64,
        volumes_ready: bool,
    ) -> Result<FirmwareLoadProgress, String> {
        let stage = core::mem::replace(&mut self.stage, LoaderStage::Done);
        match stage {
            LoaderStage::Locate => match read_candidate_source() {
                None if !volumes_ready => {
                    self.stage = LoaderStage::Deferred;
                    Ok(FirmwareLoadProgress::Deferred)
                }
                None => Err(String::from(
                    "no iwlwifi-cc-a0-*.ucode[.zst] firmware found on ext4 or ESP",
                )),
                Some(CandidateFirmware::Plain { source_name, data }) => {
                    let parsed = parse_tlv_firmware(source_name, &data)?;
                    Ok(FirmwareLoadProgress::Ready(parsed))
                }
                Some(CandidateFirmware::Compressed { source_name, data }) => {
                    let mut dec = ruzstd::decoding::FrameDecoder::new();
                    let mut src = data.as_slice();
                    dec.init(&mut src).map_err(|e| write_zstd_err("init", e))?;
                    let cursor = data.len() - src.len();
                    let out = Vec::with_capacity((data.len() * 3).min(MAX_DECOMPRESSED_BYTES));
                    let scratch = vec![0u8; 65536];
                    self.stage = LoaderStage::Decompressing(Box::new(DecompressState {
                        source_name,
                        compressed: data,
                        cursor,
                        dec,
                        out,
                        scratch,
                    }));
                    Ok(FirmwareLoadProgress::More)
                }
            },
            LoaderStage::Deferred => {
                if !volumes_ready {
                    self.stage = LoaderStage::Deferred;
                    return Ok(FirmwareLoadProgress::Deferred);
                }
                self.stage = LoaderStage::Locate;
                self.step(now_ns, budget_ns, true)
            }
            LoaderStage::Decompressing(mut state) => {
                let start = now_ns();
                loop {
                    if !state.dec.is_finished() {
                        if state.cursor >= state.compressed.len() {
                            return Err(String::from("truncated zstd firmware stream"));
                        }
                        let mut src = &state.compressed[state.cursor..];
                        state
                            .dec
                            .decode_blocks(
                                &mut src,
                                ruzstd::decoding::BlockDecodingStrategy::UptoBytes(65536),
                            )
                            .map_err(|e| write_zstd_err("decode", e))?;
                        state.cursor = state.compressed.len() - src.len();
                    }
                    while state.dec.can_collect() > 0 {
                        let want = state.dec.can_collect().min(state.scratch.len());
                        let got = ruzstd::io_nostd::Read::read(
                            &mut state.dec,
                            &mut state.scratch[..want],
                        )
                        .map_err(|e| write_zstd_err("read", e))?;
                        if got == 0 {
                            break;
                        }
                        if state.out.len().saturating_add(got) > MAX_DECOMPRESSED_BYTES {
                            return Err(String::from("decompressed firmware exceeds size limit"));
                        }
                        state.out.extend_from_slice(&state.scratch[..got]);
                    }
                    if state.dec.is_finished() && state.dec.can_collect() == 0 {
                        let parsed = parse_tlv_firmware(state.source_name, &state.out)?;
                        return Ok(FirmwareLoadProgress::Ready(parsed));
                    }
                    if now_ns().saturating_sub(start) >= budget_ns {
                        self.stage = LoaderStage::Decompressing(state);
                        return Ok(FirmwareLoadProgress::More);
                    }
                }
            }
            LoaderStage::Done => Err(String::from("firmware loader already finished")),
        }
    }
}

pub fn parse_tlv_firmware(source_name: String, raw: &[u8]) -> Result<ParsedFirmware, String> {
    let summary = scan_iwl_tlv_summary(raw).map_err(|err| {
        let mut msg = String::with_capacity(64);
        write_iwl_tlv_scan_error_into(&mut msg, err);
        msg
    })?;

    let mut cmd_versions = Vec::with_capacity(summary.cmd_ver_count);
    let mut lmac_sections = Vec::with_capacity(summary.lmac_count);
    let mut umac_sections = Vec::with_capacity(summary.umac_count);
    let mut paging_sections = Vec::with_capacity(summary.paging_count);
    let mut phase = 0u8;

    for_each_iwl_tlv(raw, |tlv_type, body| match tlv_type {
        TLV_SEC_RT if body.len() >= 4 => {
            let sec_off = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
            if sec_off == CPU1_CPU2_SEPARATOR_SECTION {
                phase = 1;
            } else if sec_off == PAGING_SEPARATOR_SECTION {
                phase = 2;
            } else {
                let sec = FwSection {
                    offset: sec_off,
                    data: body[4..].to_vec(),
                };
                match phase {
                    0 => lmac_sections.push(sec),
                    1 => umac_sections.push(sec),
                    _ => paging_sections.push(sec),
                }
            }
        }
        TLV_CMD_VERSIONS => {
            let (chunks, _) = body.as_chunks::<4>();
            for chunk in chunks {
                cmd_versions.push(FwCmdVersion {
                    cmd: chunk[0],
                    group: chunk[1],
                    cmd_ver: chunk[2],
                    notif_ver: chunk[3],
                });
            }
        }
        _ => {}
    })
    .map_err(|(tlv_type, tlv_len)| {
        let mut msg = String::with_capacity(64);
        write_iwl_tlv_scan_error_into(
            &mut msg,
            cranos_runtime::kernel_desktop_reg_wififw_hotpath::IwlTlvScanError::TruncatedTlv {
                tlv_type,
                tlv_len,
            },
        );
        msg
    })?;

    let fw_version_str = if let Some((maj, min, api)) = summary.fw_version_triplet {
        let mut s = String::with_capacity(32);
        let _ = write_fw_version_into(&mut s, maj, min, api);
        s
    } else {
        let human_bytes = &raw[8..summary.human_version_end];
        let mut s = String::with_capacity(human_bytes.len());
        write_lossy_utf8_into(&mut s, human_bytes);
        s
    };

    Ok(ParsedFirmware {
        source_name,
        version_str: fw_version_str,
        phy_sku: summary.phy_sku,
        n_scan_channels: summary.n_scan_channels,
        lmac_sections,
        umac_sections,
        paging_sections,
        ucode_api: summary.ucode_api,
        enabled_capa: summary.enabled_capa,
        cmd_versions,
    })
}
