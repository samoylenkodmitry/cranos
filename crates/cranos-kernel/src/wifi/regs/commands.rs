use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::ax200_tx_cmd_offld_mh_size;

pub const FW_PHY_CFG_RADIO_TYPE_POS: u32 = 0;
pub const FW_PHY_CFG_RADIO_STEP_POS: u32 = 2;
pub const FW_PHY_CFG_RADIO_DASH_POS: u32 = 4;
pub const FW_PHY_CFG_TX_CHAIN_POS: u32 = 16;
pub const FW_PHY_CFG_RX_CHAIN_POS: u32 = 20;

pub const PHY_RX_CHAIN_VALID_POS: u32 = 1;
pub const PHY_RX_CHAIN_CNT_POS: u32 = 10;
pub const PHY_RX_CHAIN_MIMO_CNT_POS: u32 = 12;

pub const SOC_CONFIG_CMD_FLAGS_DISCRETE: u32 = 1 << 0;
pub const INIT_NVM_FLAG: u32 = 1 << 1;
pub const BT_COEX_WIFI: u32 = 3;
pub const LTR_CFG_FLAG_FEATURE_ENABLE: u32 = 1;
pub const MCC_SOURCE_OLD_FW: u8 = 0;
pub const MCC_SOURCE_GET_CURRENT: u8 = 0x10;
pub const SCAN_PRIORITY_EXT_6: u32 = 6;
pub const SESSION_PROTECT_CONF_ASSOC: u32 = 0;
pub const FW_CTXT_INVALID: u32 = 0xFFFF_FFFF;
pub const STA_TYPE_LINK: u8 = 0;
pub const STA_FLG_MAX_AGG_SIZE_SHIFT: u32 = 19;
pub const STA_FLG_MAX_AGG_SIZE_MSK: u32 = 0x0F << STA_FLG_MAX_AGG_SIZE_SHIFT;
pub const STA_FLG_AGG_MPDU_DENS_SHIFT: u32 = 23;
pub const STA_FLG_AGG_MPDU_DENS_MSK: u32 = 0x07 << STA_FLG_AGG_MPDU_DENS_SHIFT;
pub const STA_FLG_FAT_EN_20MHZ: u32 = 0 << 26;
pub const STA_FLG_FAT_EN_40MHZ: u32 = 1 << 26;
pub const STA_FLG_FAT_EN_80MHZ: u32 = 2 << 26;
pub const STA_FLG_FAT_EN_MSK: u32 = 3 << 26;
pub const STA_FLG_MIMO_EN_SISO: u32 = 0 << 28;
pub const STA_FLG_MIMO_EN_MIMO2: u32 = 1 << 28;
pub const STA_FLG_MIMO_EN_MSK: u32 = 3 << 28;
pub const MAC_FLG_SHORT_SLOT: u32 = 1 << 4;
pub const MAC_QOS_FLG_UPDATE_EDCA: u32 = 1 << 0;
pub const MAC_QOS_FLG_TGN: u32 = 1 << 1;
pub const MAC_FILTER_ACCEPT_GRP: u32 = 1 << 2;
pub const MAC_FILTER_IN_BEACON: u32 = 1 << 6;
pub const SCD_QUEUE_ADD: u32 = 0;
pub const SCD_QUEUE_REMOVE: u32 = 1;
pub const TX_QUEUE_CFG_ENABLE_QUEUE: u16 = 1 << 0;
pub const TFD_QUEUE_CB_SIZE_256: u8 = 5;

pub const PHY_CHANNEL_MODE20: u8 = 0;
pub const PHY_CHANNEL_MODE40: u8 = 1;
pub const PHY_CHANNEL_MODE80: u8 = 2;
pub const PHY_VHT_CTRL_POS_1_BELOW: u8 = 0x0;
pub const PHY_VHT_CTRL_POS_1_ABOVE: u8 = 0x4;

pub const SF_FULL_ON: u32 = 1;
pub const SF_INIT_OFF: u32 = 3;
pub const SF_W_MARK_LEGACY: u32 = 4096;
pub const SF_W_MARK_SCAN: u32 = 4096;
pub const SF_LONG_DELAY_AGING_TIMER: u32 = 1_000_000;

pub const TLC_MNG_CH_WIDTH_20MHZ: u8 = 0;
pub const TLC_MNG_CH_WIDTH_40MHZ: u8 = 1;
pub const TLC_MNG_CH_WIDTH_80MHZ: u8 = 2;
pub const TLC_MNG_MODE_NON_HT: u8 = 0;
pub const TLC_MNG_MODE_HT: u8 = 1;
pub const TLC_MNG_MODE_VHT: u8 = 2;
pub const TLC_MNG_CHAIN_A_MSK: u8 = 1 << 0;
pub const TLC_MNG_CHAIN_B_MSK: u8 = 1 << 1;
pub const TLC_MNG_CFG_FLAGS_STBC_MSK: u16 = 1 << 0;
pub const TLC_MNG_CFG_FLAGS_LDPC_MSK: u16 = 1 << 1;
pub const TLC_NOTIF_FLAG_RATE: u32 = 1 << 0;

pub const TX_STATUS_MSK: u16 = 0x00FF;
pub const TX_STATUS_SUCCESS: u16 = 0x01;
pub const TX_STATUS_DIRECT_DONE: u16 = 0x02;

// ============================================================================
// Command Groups & Opcodes
// ============================================================================

pub const LEGACY_GROUP: u8 = 0x00;
pub const LONG_GROUP: u8 = 0x01;
pub const SYSTEM_GROUP: u8 = 0x02;
pub const MAC_CONF_GROUP: u8 = 0x03;
pub const PHY_OPS_GROUP: u8 = 0x04;
pub const DATA_PATH_GROUP: u8 = 0x05;
pub const REGULATORY_AND_NVM_GROUP: u8 = 0x0C;

// Legacy / Long group opcodes
pub const CMD_ALIVE: u8 = 0x01;
pub const CMD_REPLY_ERROR: u8 = 0x02;
pub const CMD_INIT_COMPLETE_NOTIF: u8 = 0x04;
pub const CMD_PHY_CONTEXT: u8 = 0x08;
pub const CMD_SCAN_CFG: u8 = 0x0C;
pub const CMD_SCAN_REQ_UMAC: u8 = 0x0D;
pub const CMD_SCAN_ABORT_UMAC: u8 = 0x0E;
pub const CMD_SCAN_COMPLETE_UMAC: u8 = 0x0F;
pub const CMD_ADD_STA_KEY: u8 = 0x17;
pub const CMD_ADD_STA: u8 = 0x18;
pub const CMD_REMOVE_STA: u8 = 0x19;
pub const CMD_TX: u8 = 0x1C;
pub const CMD_SCD_QUEUE_CFG_LEGACY: u8 = 0x1D;
pub const CMD_TXPATH_FLUSH: u8 = 0x1E;
pub const CMD_MAC_CONTEXT: u8 = 0x28;
pub const CMD_BINDING_CONTEXT: u8 = 0x2B;
pub const CMD_POWER_TABLE: u8 = 0x77;
pub const CMD_TX_ANT_CONFIGURATION: u8 = 0x98;
pub const CMD_BT_CONFIG: u8 = 0x9B;
pub const CMD_MISSED_BEACONS_NOTIF: u8 = 0xA2;
pub const CMD_SCAN_ITER_COMPLETE_UMAC: u8 = 0xB5;
pub const CMD_REPLY_RX_MPDU: u8 = 0xC1;
pub const CMD_MCC_UPDATE: u8 = 0xC8;
pub const CMD_MCAST_FILTER: u8 = 0xD0;
pub const CMD_SF_CFG: u8 = 0xD1;
pub const CMD_BEACON_FILTER: u8 = 0xD2;
pub const CMD_LTR_CONFIG: u8 = 0xEE;

// SYSTEM_GROUP opcodes
pub const SYS_SOC_CONFIGURATION: u8 = 0x01;
pub const SYS_INIT_EXTENDED_CFG: u8 = 0x03;

// MAC_CONF_GROUP opcodes
pub const MAC_SESSION_PROTECTION: u8 = 0x05;
pub const MAC_MISSED_BEACONS_NOTIF: u8 = 0xF6;

// PHY_OPS_GROUP opcodes
pub const PHY_TEMP_REPORTING_THRESHOLDS: u8 = 0x04;

// DATA_PATH_GROUP opcodes
pub const DP_DQA_ENABLE: u8 = 0x00;
pub const DP_RLC_CONFIG: u8 = 0x08;
pub const DP_TLC_MNG_CONFIG: u8 = 0x0F;
pub const DP_SCD_QUEUE_CONFIG: u8 = 0x17;
pub const DP_SEC_KEY: u8 = 0x18;
pub const DP_TLC_MNG_UPDATE_NOTIF: u8 = 0xF7;

// SEC_KEY_CMD flags (DATA_PATH_GROUP / DP_SEC_KEY)
pub const SEC_KEY_FLAG_CIPHER_CCMP: u32 = 0x02;
pub const SEC_KEY_FLAG_MCAST_KEY: u32 = 0x40;

// REGULATORY_AND_NVM_GROUP opcodes
pub const REG_NVM_ACCESS_COMPLETE: u8 = 0x00;

pub const ALIVE_STATUS_OK: u16 = 0xCAFE;
pub const CMD_FAILED_MSK: u8 = 0x40;
pub const FH_RSCSR_FRAME_SIZE_MSK: u32 = 0x0000_3FFF;
pub const FH_RSCSR_FRAME_INVALID: u32 = 0x5555_0000;
pub const FH_RSCSR_FRAME_ALIGN: usize = 0x40;

pub const FW_CTXT_ACTION_ADD: u32 = 1;
pub const FW_CTXT_ACTION_MODIFY: u32 = 2;
pub const FW_CTXT_ACTION_REMOVE: u32 = 3;
pub const FW_MAC_TYPE_BSS_STA: u32 = 5;
pub const ADD_STA_SUCCESS: u32 = 1;
pub const ADD_STA_STATUS_MASK: u32 = 0xFF;

// RX MPDU descriptor status/flags
pub const RX_MPDU_STATUS_CRC_OK: u32 = 1 << 0;
pub const RX_MPDU_STATUS_OVERRUN_OK: u32 = 1 << 1;
pub const RX_MPDU_STATUS_MIC_OK: u32 = 1 << 6;
pub const RX_MPDU_STATUS_SEC_CCM_ENC: u32 = 2 << 8;
pub const RX_MPDU_STATUS_SEC_ENC_MSK: u32 = 7 << 8;
pub const RX_MPDU_STATUS_DEC_DONE: u32 = 1 << 11;
pub const RX_MPDU_MFLG2_PAD: u8 = 0x20;
pub const RX_MPDU_MFLG2_AMSDU: u8 = 0x40;
pub const RX_MPDU_AMSDU_SUBFRAME_IDX_MASK: u8 = 0x7F;

// TX CMD Gen2 flags / offload / rates
pub const TX_FLAGS_CMD_RATE: u32 = 1 << 0;
pub const TX_FLAGS_ENCRYPT_DIS: u32 = 1 << 1;
pub const TX_FLAGS_HIGH_PRI: u32 = 1 << 2;
pub const TX_CMD_OFFLD_MH_MASK: u16 = 0x1F;
pub const TX_CMD_OFFLD_PAD: u16 = 1 << 13;

pub const fn tx_cmd_offld_mh_size(hdr_words: u16) -> u16 {
    ax200_tx_cmd_offld_mh_size(hdr_words)
}

pub const RATE_MCS_ANT_A_MSK: u32 = 1 << 14;
pub const RATE_MCS_CCK_MSK_V2: u32 = 0 << 8;
pub const RATE_MCS_LEGACY_OFDM_MSK_V2: u32 = 1 << 8;
pub const RATE_MCS_CCK_MSK_V1: u32 = 1 << 10;

// ADD_STA_KEY flags
pub const STA_KEY_FLG_NO_ENC: u16 = 0;
pub const STA_KEY_FLG_CCM: u16 = 2;
pub const STA_KEY_FLG_WEP_KEY_MAP: u16 = 1 << 3;
pub const STA_KEY_FLG_KEYID_POS: u16 = 8;
pub const STA_KEY_FLG_KEYID_MSK: u16 = 3 << STA_KEY_FLG_KEYID_POS;
pub const STA_KEY_NOT_VALID: u16 = 1 << 11;
pub const STA_KEY_MULTICAST: u16 = 1 << 14;

// UMAC scan general flags v2
pub const UMAC_SCAN_GEN_V2_PASS_ALL: u16 = 1 << 1;
pub const UMAC_SCAN_GEN_V2_NTFY_ITER_COMPLETE: u16 = 1 << 2;
pub const UMAC_SCAN_GEN_V2_ADAPTIVE_DWELL: u16 = 1 << 7;
pub const UMAC_SCAN_GEN_V2_FORCE_PASSIVE: u16 = 1 << 11;

pub const SCAN_CHANNEL_FLAG_ENABLE_CHAN_ORDER: u8 = 1 << 5;
pub const PHY_BAND_5: u8 = 0;
pub const PHY_BAND_24: u8 = 1;
