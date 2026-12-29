use core::mem::size_of;

use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    AX200_CSR_INT_ALIVE, AX200_CSR_INT_FH_RX, AX200_CSR_INT_FH_TX, AX200_CSR_INT_HW_ERR,
    AX200_CSR_INT_RF_KILL, AX200_CSR_INT_RX_PERIODIC, AX200_CSR_INT_SW_ERR, AX200_CSR_INT_SW_RX,
    AX200_CSR_INT_WAKEUP, AX200_FH_RSCSR_FRAME_INVALID, AX200_FH_RSCSR_FRAME_SIZE_MSK,
    AX200_RX_MPDU_AMSDU_SUBFRAME_MSK, AX200_RX_MPDU_CRC_OK, AX200_RX_MPDU_DEC_DONE,
    AX200_RX_MPDU_MFLG2_AMSDU, AX200_RX_MPDU_MFLG2_PAD, AX200_RX_MPDU_MIC_OK,
    AX200_RX_MPDU_OVERRUN_OK, AX200_RX_MPDU_SEC_CCM_ENC, AX200_RX_MPDU_SEC_ENC_MSK,
    AX200_TX_CMD_OFFLD_MH_MASK,
};

use super::commands::{
    FH_RSCSR_FRAME_INVALID, FH_RSCSR_FRAME_SIZE_MSK, RX_MPDU_AMSDU_SUBFRAME_IDX_MASK,
    RX_MPDU_MFLG2_AMSDU, RX_MPDU_MFLG2_PAD, RX_MPDU_STATUS_CRC_OK, RX_MPDU_STATUS_DEC_DONE,
    RX_MPDU_STATUS_MIC_OK, RX_MPDU_STATUS_OVERRUN_OK, RX_MPDU_STATUS_SEC_CCM_ENC,
    RX_MPDU_STATUS_SEC_ENC_MSK, TX_CMD_OFFLD_MH_MASK,
};
use super::csr::{
    CSR_INT_BIT_ALIVE, CSR_INT_BIT_FH_RX, CSR_INT_BIT_FH_TX, CSR_INT_BIT_HW_ERR,
    CSR_INT_BIT_RF_KILL, CSR_INT_BIT_RX_PERIODIC, CSR_INT_BIT_SW_ERR, CSR_INT_BIT_SW_RX,
    CSR_INT_BIT_WAKEUP,
};
use super::dma_wire::{
    CmdHeader, CmdHeaderWide, ContextInfo, RbStatus, RxMpduDescV1, TfhTfd, TxCmdGen2,
};
use super::mac_sta_wire::{
    AddStaCmd, AddStaKeyCmd, BeaconFilterCmd, BindingCmd, BtCoexCmd, DevicePowerCmd, LtrConfigCmd,
    MacCtxCmdSta, McastFilterCmd, MccUpdateCmd, RemoveStaCmd, ScdQueueCfgV3Add,
    ScdQueueCfgV3Remove, SecKeyCmd, SessionProtCmd, SfCfgCmd, SocConfigCmd, TempReportThsCmd,
    TlcConfigCmdV3, TlcConfigCmdV4, TlcUpdateNotif, TxPathFlushCmd, TxQueueCfgRsp, TxQueueCfgV0,
};
use super::scan_wire::{
    PhyContextCmdUhb, PhyContextCmdV1Chan, RlcConfigCmd, ScanConfigV5, ScanReqUmacV14,
};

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
