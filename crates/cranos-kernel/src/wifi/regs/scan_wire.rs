#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScanConfigV5 {
    pub enable_cam_mode: u8,
    pub enable_promiscuous_mode: u8,
    pub bcast_sta_id: u8,
    pub reserved: u8,
    pub tx_chains: u32,
    pub rx_chains: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScanGeneralParamsV10 {
    pub flags: u16,
    pub reserved: u8,
    pub scan_start_mac_id: u8,
    pub active_dwell: [u8; 2],
    pub adwell_default_2g: u8,
    pub adwell_default_5g: u8,
    pub adwell_default_social_chn: u8,
    pub reserved1: u8,
    pub adwell_max_budget: u16,
    pub max_out_of_time: [u32; 2],
    pub suspend_time: [u32; 2],
    pub scan_priority: u32,
    pub passive_dwell: [u8; 2],
    pub num_of_fragments: [u8; 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScanChannelCfgUmac {
    pub flags: u32,
    pub channel_num: u8,
    pub band: u8,
    pub iter_count: u8,
    pub iter_interval: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScanChannelParamsV6 {
    pub flags: u8,
    pub count: u8,
    pub n_aps_override: [u8; 2],
    pub channel_config: [ScanChannelCfgUmac; 67],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScanSchedule {
    pub interval: u16,
    pub iter_count: u8,
    pub reserved: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScanPeriodicParamsV1 {
    pub schedule: [ScanSchedule; 2],
    pub delay: u16,
    pub reserved: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScanProbeSegment {
    pub offset: u16,
    pub len: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScanProbeReq {
    pub mac_header: ScanProbeSegment,
    pub band_data: [ScanProbeSegment; 3],
    pub common_data: ScanProbeSegment,
    pub buf: [u8; 512],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScanSsidIe {
    pub id: u8,
    pub len: u8,
    pub ssid: [u8; 32],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScanProbeParamsV4 {
    pub preq: ScanProbeReq,
    pub short_ssid_num: u8,
    pub bssid_num: u8,
    pub reserved: u16,
    pub direct_scan: [ScanSsidIe; 20],
    pub short_ssid: [u32; 8],
    pub bssid_array: [[u8; 6]; 16],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScanReqUmacV14 {
    pub uid: u32,
    pub ooc_priority: u32,
    pub general_params: ScanGeneralParamsV10,
    pub channel_params: ScanChannelParamsV6,
    pub periodic_params: ScanPeriodicParamsV1,
    pub probe_params: ScanProbeParamsV4,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct PhyContextCmdUhb {
    pub id_and_color: u32,
    pub action: u32,
    pub channel: u32,
    pub band: u8,
    pub width: u8,
    pub ctrl_pos: u8,
    pub ci_reserved: u8,
    pub lmac_id: u32,
    pub rxchain_info: u32,
    pub dsp_cfg_flags: u32,
    pub reserved: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct PhyContextCmdV1Chan {
    pub id_and_color: u32,
    pub action: u32,
    pub band: u8,
    pub channel: u8,
    pub width: u8,
    pub ctrl_pos: u8,
    pub lmac_id: u32,
    pub rxchain_info: u32,
    pub dsp_cfg_flags: u32,
    pub reserved: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct RlcConfigCmd {
    pub phy_id: u32,
    pub rx_chain_info: u32,
    pub rlc_reserved: u32,
    pub chain_a_sad_mode: u32,
    pub chain_b_sad_mode: u32,
    pub mac_id: u32,
    pub sad_reserved: u32,
    pub flags: u8,
    pub reserved: [u8; 3],
}
