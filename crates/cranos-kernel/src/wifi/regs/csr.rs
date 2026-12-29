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
