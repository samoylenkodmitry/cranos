use alloc::string::String;
use alloc::vec::Vec;

pub(super) const MAX_FIRMWARE_FILE_BYTES: usize = 4 * 1024 * 1024;
pub(super) const MAX_DECOMPRESSED_BYTES: usize = 4 * 1024 * 1024;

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

pub(super) enum CandidateFirmware {
    Plain { source_name: String, data: Vec<u8> },
    Compressed { source_name: String, data: Vec<u8> },
}
