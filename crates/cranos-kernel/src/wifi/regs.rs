//! Intel Wi-Fi 6 AX200 (`[8086:2723]`, Gen2 `22000` family / `cc-a0` MVM) hardware
//! registers, DMA descriptors, and firmware host command wire structures.

use core::mem::size_of;

use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    AX200_CSR_INT_ALIVE, AX200_CSR_INT_FH_RX, AX200_CSR_INT_FH_TX, AX200_CSR_INT_HW_ERR,
    AX200_CSR_INT_RF_KILL, AX200_CSR_INT_RX_PERIODIC, AX200_CSR_INT_SW_ERR, AX200_CSR_INT_SW_RX,
    AX200_CSR_INT_WAKEUP, AX200_FH_RSCSR_FRAME_INVALID, AX200_FH_RSCSR_FRAME_SIZE_MSK,
    AX200_RX_MPDU_AMSDU_SUBFRAME_MSK, AX200_RX_MPDU_CRC_OK, AX200_RX_MPDU_DEC_DONE,
    AX200_RX_MPDU_MFLG2_AMSDU, AX200_RX_MPDU_MFLG2_PAD, AX200_RX_MPDU_MIC_OK,
    AX200_RX_MPDU_OVERRUN_OK, AX200_RX_MPDU_SEC_CCM_ENC, AX200_RX_MPDU_SEC_ENC_MSK,
    AX200_TX_CMD_OFFLD_MH_MASK, ax200_tx_cmd_offld_mh_size,
};

pub const INTEL_VENDOR_ID: u16 = 0x8086;
pub const AX200_DEVICE_ID: u16 = 0x2723;

pub const MAX_DRAM_ENTRY: usize = 64;
pub const RX_RING_COUNT: usize = 256;
pub const TX_RING_COUNT: usize = 256;
pub const RX_BUF_SIZE: usize = 4096;
pub const CMD_QUEUE_ID: u8 = 0;
pub const MGMT_DATA_QUEUE_ID: u8 = 1;
pub const MGMT_TID: u8 = 15;
pub const AP_STA_ID: u8 = 0;
pub const FIRST_TB_SIZE: usize = 20;

// ============================================================================
// CSR (MMIO BAR0) & HBUS / PRPH Register Offsets
// ============================================================================

pub const CSR_HW_IF_CONFIG_REG: usize = 0x000;
pub const CSR_INT_COALESCING: usize = 0x004;
pub const CSR_INT: usize = 0x008;
pub const CSR_INT_MASK: usize = 0x00C;
pub const CSR_FH_INT_STATUS: usize = 0x010;
pub const CSR_RESET: usize = 0x020;
pub const CSR_GP_CNTRL: usize = 0x024;
pub const CSR_HW_REV: usize = 0x028;
pub const CSR_GIO_REG: usize = 0x03C;
pub const CSR_CTXT_INFO_BA: usize = 0x040;
pub const CSR_UCODE_DRV_GP1_CLR: usize = 0x05C;
pub const CSR_MBOX_SET_REG: usize = 0x088;
pub const CSR_MAC_SHADOW_REG_CTRL: usize = 0x0A8;
pub const CSR_LTR_LONG_VAL_AD: usize = 0x0D4;
pub const CSR_GIO_CHICKEN_BITS: usize = 0x100;
pub const CSR_DBG_HPET_MEM_REG: usize = 0x240;
pub const CSR_DBG_LINK_PWR_MGMT_REG: usize = 0x250;

pub const CSR_MAC_ADDR0_OTP: usize = 0x380;
pub const CSR_MAC_ADDR1_OTP: usize = 0x384;
pub const CSR_MAC_ADDR0_STRAP: usize = 0x388;
pub const CSR_MAC_ADDR1_STRAP: usize = 0x38C;

pub const HBUS_TARG_PRPH_WADDR: usize = 0x444;
pub const HBUS_TARG_PRPH_RADDR: usize = 0x448;
pub const HBUS_TARG_PRPH_WDAT: usize = 0x44C;
pub const HBUS_TARG_PRPH_RDAT: usize = 0x450;
pub const HBUS_TARG_WRPTR: usize = 0x460;
pub const RFH_Q0_FRBDCB_WIDX_TRG: usize = 0x1C80;

// PRPH registers (accessed via HBUS_TARG_PRPH_*)
pub const HPM_DEBUG: u32 = 0x00A0_3440;
pub const PREG_PRPH_WPROT_22000: u32 = 0x00A0_4D00;
pub const UREG_CHICK: u32 = 0x00A0_5C00;
pub const UREG_CPU_INIT_RUN: u32 = 0x00A0_5C44;
pub const RFH_GEN_STATUS: u32 = 0x00A0_9808;
pub const RFH_RXF_DMA_CFG: u32 = 0x00A0_9820;

pub const PERSISTENCE_BIT: u32 = 1 << 12;
pub const PREG_WFPM_ACCESS: u32 = 1 << 12;
pub const UREG_CHICK_MSI_ENABLE: u32 = 1 << 24;
pub const RFH_RXF_DMA_IDLE: u32 = 1 << 31;

// CSR bits
pub const CSR_HW_IF_CONFIG_REG_POS_MAC_DASH: u32 = 0;
pub const CSR_HW_IF_CONFIG_REG_POS_MAC_STEP: u32 = 2;
pub const CSR_HW_IF_CONFIG_REG_POS_PHY_TYPE: u32 = 10;
pub const CSR_HW_IF_CONFIG_REG_POS_PHY_DASH: u32 = 12;
pub const CSR_HW_IF_CONFIG_REG_POS_PHY_STEP: u32 = 14;
pub const CSR_HW_IF_CONFIG_REG_MSK_MAC_DASH: u32 = 0x0000_0003;
pub const CSR_HW_IF_CONFIG_REG_MSK_MAC_STEP: u32 = 0x0000_000C;
pub const CSR_HW_IF_CONFIG_REG_BIT_MAC_SI: u32 = 0x0000_0100;
pub const CSR_HW_IF_CONFIG_REG_BIT_RADIO_SI: u32 = 0x0000_0200;
pub const CSR_HW_IF_CONFIG_REG_MSK_PHY_TYPE: u32 = 0x0000_0C00;
pub const CSR_HW_IF_CONFIG_REG_MSK_PHY_DASH: u32 = 0x0000_3000;
pub const CSR_HW_IF_CONFIG_REG_MSK_PHY_STEP: u32 = 0x0000_C000;
pub const CSR_HW_IF_CONFIG_REG_BIT_HAP_WAKE_L1A: u32 = 0x0008_0000;
pub const CSR_HW_IF_CONFIG_REG_BIT_NIC_READY: u32 = 0x0040_0000;
pub const CSR_HW_IF_CONFIG_REG_PREPARE: u32 = 0x0800_0000;
pub const CSR_HW_IF_CONFIG_REG_ENABLE_PME: u32 = 0x1000_0000;
pub const HOST_INT_TIMEOUT_DEF: u8 = 0x40;
pub const PRPH_ADDR_MASK_GEN2: u32 = 0x000F_FFFF;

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

pub const CSR_MBOX_SET_REG_OS_ALIVE: u32 = 0x20;
pub const CSR_RESET_REG_FLAG_SW_RESET: u32 = 0x0000_0080;
pub const CSR_RESET_REG_FLAG_MASTER_DISABLED: u32 = 0x0000_0100;
pub const CSR_RESET_REG_FLAG_STOP_MASTER: u32 = 0x0000_0200;
pub const CSR_RESET_LINK_PWR_MGMT_DISABLED: u32 = 0x8000_0000;

pub const CSR_GP_CNTRL_REG_FLAG_MAC_CLOCK_READY: u32 = 0x0000_0001;
pub const CSR_GP_CNTRL_REG_FLAG_INIT_DONE: u32 = 0x0000_0004;
pub const CSR_GP_CNTRL_REG_FLAG_MAC_ACCESS_REQ: u32 = 0x0000_0008;
pub const CSR_GP_CNTRL_REG_FLAG_GOING_TO_SLEEP: u32 = 0x0000_0010;
pub const CSR_GP_CNTRL_REG_VAL_MAC_ACCESS_EN: u32 = 0x0000_0001;
pub const CSR_GP_CNTRL_REG_FLAG_HW_RF_KILL_SW: u32 = 0x0800_0000;

pub const CSR_GIO_REG_VAL_L0S_DISABLED: u32 = 0x0000_0002;
pub const CSR_GIO_CHICKEN_BITS_L1A_NO_L0S_RX: u32 = 0x0080_0000;
pub const CSR_DBG_HPET_MEM_REG_VAL: u32 = 0xFFFF_0000;

pub const CSR_UCODE_SW_BIT_RFKILL: u32 = 0x0000_0002;
pub const CSR_UCODE_DRV_GP1_BIT_CMD_BLOCKED: u32 = 0x0000_0004;

pub const CSR_INT_BIT_FH_RX: u32 = 1 << 31;
pub const CSR_INT_BIT_HW_ERR: u32 = 1 << 29;
pub const CSR_INT_BIT_RX_PERIODIC: u32 = 1 << 28;
pub const CSR_INT_BIT_FH_TX: u32 = 1 << 27;
pub const CSR_INT_BIT_SW_ERR: u32 = 1 << 25;
pub const CSR_INT_BIT_RF_KILL: u32 = 1 << 7;
pub const CSR_INT_BIT_SW_RX: u32 = 1 << 3;
pub const CSR_INT_BIT_WAKEUP: u32 = 1 << 1;
pub const CSR_INT_BIT_ALIVE: u32 = 1 << 0;

pub const CSR_INI_SET_MASK: u32 = CSR_INT_BIT_FH_RX
    | CSR_INT_BIT_HW_ERR
    | CSR_INT_BIT_FH_TX
    | CSR_INT_BIT_SW_ERR
    | CSR_INT_BIT_RF_KILL
    | CSR_INT_BIT_SW_RX
    | CSR_INT_BIT_WAKEUP
    | CSR_INT_BIT_ALIVE
    | CSR_INT_BIT_RX_PERIODIC;

// LTR value: 250 usec for both snoop and no-snoop during boot
pub const CSR_LTR_LONG_VAL_250US: u32 =
    0x8000_0000 | (2 << 24) | (250 << 16) | 0x0000_8000 | (2 << 8) | 250;

// Context info flags (256-entry RB CB -> exponent 8; 4K RB size -> 4; long TFD)
pub const CTXT_INFO_CONTROL_FLAGS_256_4K: u32 = (1 << 8) | (8 << 4) | (4 << 9);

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

// ============================================================================
// Hardware DMA & MVM Command Wire Structures (Exact Packed Layouts)
// ============================================================================

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ContextInfoVersion {
    pub mac_id: u16,
    pub version: u16,
    pub size_dws: u16,
    pub reserved: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ContextInfoControl {
    pub control_flags: u32,
    pub reserved: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ContextInfoRbdCfg {
    pub free_rbd_addr: u64,
    pub used_rbd_addr: u64,
    pub status_wr_ptr: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ContextInfoHcmdCfg {
    pub cmd_queue_addr: u64,
    pub cmd_queue_size: u8,
    pub reserved: [u8; 7],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ContextInfoDram {
    pub umac_img: [u64; MAX_DRAM_ENTRY],
    pub lmac_img: [u64; MAX_DRAM_ENTRY],
    pub virtual_img: [u64; MAX_DRAM_ENTRY],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ContextInfo {
    pub version: ContextInfoVersion,
    pub control: ContextInfoControl,
    pub reserved0: u64,
    pub rbd_cfg: ContextInfoRbdCfg,
    pub hcmd_cfg: ContextInfoHcmdCfg,
    pub reserved1: [u32; 4],
    pub dump_cfg: [u8; 16],
    pub edbg_cfg: [u8; 16],
    pub pnvm_cfg: [u8; 16],
    pub reserved2: [u32; 16],
    pub dram: ContextInfoDram,
    pub reserved3: [u32; 16],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TfhTb {
    pub tb_len: u16,
    pub addr: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TfhTfd {
    pub num_tbs: u16,
    pub tbs: [TfhTb; 25],
    pub pad: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CmdHeader {
    pub code: u8,
    pub flags: u8,
    pub idx: u8,
    pub qid: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CmdHeaderWide {
    pub opcode: u8,
    pub group_id: u8,
    pub idx: u8,
    pub qid: u8,
    pub length: u16,
    pub reserved: u8,
    pub version: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct RxMpduDescV1 {
    pub mpdu_len: u16,
    pub mac_flags1: u8,
    pub mac_flags2: u8,
    pub amsdu_info: u8,
    pub phy_info: u16,
    pub mac_phy_idx: u8,
    pub raw_csum: u16,
    pub l3l4_flags: u16,
    pub status: u32,
    pub reorder_data: u32,
    pub rss_hash: u32,
    pub filter_match: u32,
    pub rate_n_flags: u32,
    pub energy_a: u8,
    pub energy_b: u8,
    pub channel: u8,
    pub mac_context: u8,
    pub gp2_on_air_rise: u32,
    pub tsf_on_air_rise0: u32,
    pub tsf_on_air_rise1: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TxCmdGen2 {
    pub len: u16,
    pub offload_assist: u16,
    pub flags: u32,
    pub pn_low: u32,
    pub pn_high: u16,
    pub aux_info: u16,
    pub rate_n_flags: u32,
}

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

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct RbStatus {
    pub closed_rb_num: u16,
    pub closed_fr_num: u16,
    pub finished_rb_num: u16,
    pub finished_fr_num: u16,
}

// Compile-time wire-format size assertions against Intel Gen2/MVM firmware ABI
const _: () = assert!(size_of::<ContextInfo>() == 1792);
const _: () = assert!(size_of::<TfhTfd>() == 256);
const _: () = assert!(size_of::<CmdHeader>() == 4);
const _: () = assert!(size_of::<CmdHeaderWide>() == 8);
const _: () = assert!(size_of::<RxMpduDescV1>() == 48);
const _: () = assert!(size_of::<TxCmdGen2>() == 20);
const _: () = assert!(size_of::<ScanConfigV5>() == 12);
const _: () = assert!(size_of::<ScanReqUmacV14>() == 1940);
const _: () = assert!(size_of::<PhyContextCmdUhb>() == 32);
const _: () = assert!(size_of::<PhyContextCmdV1Chan>() == 28);
const _: () = assert!(size_of::<RlcConfigCmd>() == 32);
const _: () = assert!(size_of::<MacCtxCmdSta>() == 148);
const _: () = assert!(size_of::<BindingCmd>() == 28);
const _: () = assert!(size_of::<AddStaCmd>() == 48);
const _: () = assert!(size_of::<AddStaKeyCmd>() == 76);
const _: () = assert!(size_of::<SecKeyCmd>() == 80);
const _: () = assert!(size_of::<ScdQueueCfgV3Add>() == 36);
const _: () = assert!(size_of::<ScdQueueCfgV3Remove>() == 36);
const _: () = assert!(size_of::<TxQueueCfgV0>() == 24);
const _: () = assert!(size_of::<TxQueueCfgRsp>() == 8);
const _: () = assert!(size_of::<SessionProtCmd>() == 24);
const _: () = assert!(size_of::<McastFilterCmd>() == 12);
const _: () = assert!(size_of::<SfCfgCmd>() == 92);
const _: () = assert!(size_of::<TlcConfigCmdV3>() == 28);
const _: () = assert!(size_of::<TlcConfigCmdV4>() == 28);
const _: () = assert!(size_of::<TlcUpdateNotif>() == 20);
const _: () = assert!(size_of::<LtrConfigCmd>() == 32);
const _: () = assert!(size_of::<MccUpdateCmd>() == 28);
const _: () = assert!(size_of::<BeaconFilterCmd>() == 60);
const _: () = assert!(size_of::<TempReportThsCmd>() == 20);
const _: () = assert!(size_of::<RemoveStaCmd>() == 4);
const _: () = assert!(size_of::<TxPathFlushCmd>() == 8);
const _: () = assert!(size_of::<DevicePowerCmd>() == 4);
const _: () = assert!(size_of::<SocConfigCmd>() == 8);
const _: () = assert!(size_of::<BtCoexCmd>() == 8);
const _: () = assert!(size_of::<RbStatus>() == 8);
const _: () = assert!(CSR_INT_BIT_FH_RX == AX200_CSR_INT_FH_RX);
const _: () = assert!(CSR_INT_BIT_HW_ERR == AX200_CSR_INT_HW_ERR);
const _: () = assert!(CSR_INT_BIT_RX_PERIODIC == AX200_CSR_INT_RX_PERIODIC);
const _: () = assert!(CSR_INT_BIT_FH_TX == AX200_CSR_INT_FH_TX);
const _: () = assert!(CSR_INT_BIT_SW_ERR == AX200_CSR_INT_SW_ERR);
const _: () = assert!(CSR_INT_BIT_RF_KILL == AX200_CSR_INT_RF_KILL);
const _: () = assert!(CSR_INT_BIT_SW_RX == AX200_CSR_INT_SW_RX);
const _: () = assert!(CSR_INT_BIT_WAKEUP == AX200_CSR_INT_WAKEUP);
const _: () = assert!(CSR_INT_BIT_ALIVE == AX200_CSR_INT_ALIVE);
const _: () = assert!(RX_MPDU_STATUS_CRC_OK == AX200_RX_MPDU_CRC_OK);
const _: () = assert!(RX_MPDU_STATUS_OVERRUN_OK == AX200_RX_MPDU_OVERRUN_OK);
const _: () = assert!(RX_MPDU_STATUS_MIC_OK == AX200_RX_MPDU_MIC_OK);
const _: () = assert!(RX_MPDU_STATUS_SEC_CCM_ENC == AX200_RX_MPDU_SEC_CCM_ENC);
const _: () = assert!(RX_MPDU_STATUS_SEC_ENC_MSK == AX200_RX_MPDU_SEC_ENC_MSK);
const _: () = assert!(RX_MPDU_STATUS_DEC_DONE == AX200_RX_MPDU_DEC_DONE);
const _: () = assert!(RX_MPDU_MFLG2_PAD == AX200_RX_MPDU_MFLG2_PAD);
const _: () = assert!(RX_MPDU_MFLG2_AMSDU == AX200_RX_MPDU_MFLG2_AMSDU);
const _: () = assert!(RX_MPDU_AMSDU_SUBFRAME_IDX_MASK == AX200_RX_MPDU_AMSDU_SUBFRAME_MSK);
const _: () = assert!(TX_CMD_OFFLD_MH_MASK == AX200_TX_CMD_OFFLD_MH_MASK);
const _: () = assert!(FH_RSCSR_FRAME_SIZE_MSK == AX200_FH_RSCSR_FRAME_SIZE_MSK);
const _: () = assert!(FH_RSCSR_FRAME_INVALID == AX200_FH_RSCSR_FRAME_INVALID);

#[inline]
pub const fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((val as *const T) as *const u8, size_of::<T>()) }
}
