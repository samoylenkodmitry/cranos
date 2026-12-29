#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct AcQos {
    pub cw_min: u16,
    pub cw_max: u16,
    pub aifsn: u8,
    pub fifos_mask: u8,
    pub edca_txop: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct MacDataSta {
    pub is_assoc: u32,
    pub dtim_time: u32,
    pub dtim_tsf: u64,
    pub bi: u32,
    pub reserved1: u32,
    pub dtim_interval: u32,
    pub data_policy: u32,
    pub listen_interval: u32,
    pub assoc_id: u32,
    pub assoc_beacon_arrive_time: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct MacCtxCmdSta {
    pub id_and_color: u32,
    pub action: u32,
    pub mac_type: u32,
    pub tsf_id: u32,
    pub node_addr: [u8; 6],
    pub reserved_node: u16,
    pub bssid_addr: [u8; 6],
    pub reserved_bssid: u16,
    pub cck_rates: u32,
    pub ofdm_rates: u32,
    pub protection_flags: u32,
    pub cck_short_preamble: u32,
    pub short_slot: u32,
    pub filter_flags: u32,
    pub qos_flags: u32,
    pub ac: [AcQos; 5],
    pub sta: MacDataSta,
    // Match sizeof(iwx_mac_data_p2p_sta) = 48 (4 bytes larger than MacDataSta = 44)
    pub union_pad: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BindingCmd {
    pub id_and_color: u32,
    pub action: u32,
    pub macs: [u32; 3],
    pub phy: u32,
    pub lmac_id: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct AddStaCmd {
    pub add_modify: u8,
    pub awake_acs: u8,
    pub tid_disable_tx: u16,
    pub mac_id_n_color: u32,
    pub addr: [u8; 6],
    pub reserved2: u16,
    pub sta_id: u8,
    pub modify_mask: u8,
    pub reserved3: u16,
    pub station_flags: u32,
    pub station_flags_msk: u32,
    pub add_immediate_ba_tid: u8,
    pub remove_immediate_ba_tid: u8,
    pub add_immediate_ba_ssn: u16,
    pub sleep_tx_count: u16,
    pub sleep_state_flags: u8,
    pub station_type: u8,
    pub assoc_id: u16,
    pub beamform_flags: u16,
    pub tfd_queue_msk: u32,
    pub rx_ba_window: u16,
    pub sp_length: u8,
    pub uapsd_acs: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct AddStaKeyCmd {
    pub sta_id: u8,
    pub key_offset: u8,
    pub key_flags: u16,
    pub key: [u8; 32],
    pub rx_secur_seq_cnt: [u8; 16],
    pub rx_mic_key: u64,
    pub tx_mic_key: u64,
    pub transmit_seq_cnt: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScdQueueCfgV3Add {
    pub operation: u32,
    pub sta_mask: u32,
    pub tid: u8,
    pub reserved: [u8; 3],
    pub flags: u32,
    pub cb_size: u32,
    pub bc_dram_addr: u64,
    pub tfdq_dram_addr: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TxQueueCfgV0 {
    pub sta_id: u8,
    pub tid: u8,
    pub flags: u16,
    pub cb_size: u32,
    pub byte_cnt_addr: u64,
    pub tfdq_addr: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct SessionProtCmd {
    pub id_and_color: u32,
    pub action: u32,
    pub conf_id: u32,
    pub duration_tu: u32,
    pub repetition_count: u32,
    pub interval: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct McastFilterCmd {
    pub filter_own: u8,
    pub port_id: u8,
    pub count: u8,
    pub pass_all: u8,
    pub bssid: [u8; 6],
    pub reserved: [u8; 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct SfCfgCmd {
    pub state: u32,
    pub watermark: [u32; 2],
    pub long_delay_timeouts: [[u32; 2]; 5],
    pub full_on_timeouts: [[u32; 2]; 5],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TlcConfigCmdV3 {
    pub sta_id: u8,
    pub reserved1: [u8; 3],
    pub max_ch_width: u8,
    pub mode: u8,
    pub chains: u8,
    pub amsdu: u8,
    pub flags: u16,
    pub non_ht_rates: u16,
    pub ht_rates: [[u16; 2]; 2],
    pub max_mpdu_len: u16,
    pub sgi_ch_width_supp: u8,
    pub reserved2: u8,
    pub max_tx_op: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TlcConfigCmdV4 {
    pub sta_id: u8,
    pub reserved1: [u8; 3],
    pub max_ch_width: u8,
    pub mode: u8,
    pub chains: u8,
    pub sgi_ch_width_supp: u8,
    pub flags: u16,
    pub non_ht_rates: u16,
    pub ht_rates: [[u16; 3]; 2],
    pub max_mpdu_len: u16,
    pub max_tx_op: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TlcUpdateNotif {
    pub sta_id: u8,
    pub reserved: [u8; 3],
    pub flags: u32,
    pub rate: u32,
    pub amsdu_size: u32,
    pub amsdu_enabled: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct LtrConfigCmd {
    pub flags: u32,
    pub static_long: u32,
    pub static_short: u32,
    pub ltr_cfg_values: [u32; 4],
    pub ltr_short_idle_timeout: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct MccUpdateCmd {
    pub mcc: u16,
    pub source_id: u8,
    pub reserved: u8,
    pub key: u32,
    pub reserved2: [u32; 5],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BeaconFilterCmd {
    pub words: [u32; 15],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TempReportThsCmd {
    pub num_temps: u32,
    pub thresholds: [u16; 8],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct RemoveStaCmd {
    pub sta_id: u8,
    pub reserved: [u8; 3],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TxPathFlushCmd {
    pub sta_id: u32,
    pub tid_mask: u16,
    pub reserved: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ScdQueueCfgV3Remove {
    pub operation: u32,
    pub sta_mask: u32,
    pub tid: u8,
    pub reserved: [u8; 27],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TxQueueCfgRsp {
    pub queue_number: u16,
    pub flags: u16,
    pub write_pointer: u16,
    pub reserved: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DevicePowerCmd {
    pub flags: u16,
    pub reserved: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct SocConfigCmd {
    pub flags: u32,
    pub latency: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BtCoexCmd {
    pub mode: u32,
    pub enabled_modules: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct SecKeyCmd {
    pub action: u32,
    pub sta_mask: u32,
    pub key_id: u32,
    pub key_flags: u32,
    pub key: [u8; 32],
    pub tkip_mic_rx_key: [u8; 8],
    pub tkip_mic_tx_key: [u8; 8],
    pub rx_seq: u64,
    pub tx_seq: u64,
}
