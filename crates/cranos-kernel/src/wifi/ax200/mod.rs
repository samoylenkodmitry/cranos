use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::{
    ax200_build_scan_probe_req_into, ax200_lookup_cmd_ver_sorted, ax200_lookup_notif_ver_sorted,
    ax200_mpdu_needs_normalization, ax200_pack_cmd_ver, ax200_sort_dedup_cmd_versions,
};
use cranos_runtime::kernel_io_drivers_hotpath::{
    Ax200CcmpCheck, Ax200RxMpduFlags, copy_normalized_ax200_mpdu_into, encap_eapol_to_80211_into,
    encap_eth_to_80211_into, for_each_decap_80211_eth, inspect_ax200_rx_mpdu,
};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    Ax200CmdErrKind, ax200_normalized_mpdu_len, write_ax200_alive_timeout_into,
    write_ax200_cmd_err_into, write_ax200_dec_status_err_into, write_ax200_fw_sections_err_into,
    write_ax200_hex_status_err_into, write_ax200_truncated_key_rsp_err_into,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    ax200_build_eth_frame_into, ax200_csr_int_valid, ax200_next_tx_seq, ax200_rx_eth_type,
    ax200_rx_rssi_dbm,
};
use cranos_runtime::net_irq::{
    AX200_INT_COALESCING_64US, ArmOutcome, Ax200IrqGate, NicIrqOps, NicIrqStats,
    ax200_status_has_rx_irq,
};
use cranos_runtime::wifi::controller::WifiRxEvent;
use cranos_runtime::wifi::frame::{
    AssocLinkConfig, ChannelWidth, ETH_TYPE_EAPOL, FC_SUBTYPE_BEACON, FC_SUBTYPE_PROBE_RESP,
    FC_SUBTYPE_QOS_DATA, FC_TYPE_DATA, FC_TYPE_MGMT, SecondaryChannel, WifiMode,
    channel_to_freq_mhz,
};

use crate::wifi::firmware::{
    API_SCAN_EXT_CHAN_VER, API_SMART_FIFO_OFFLOAD, API_WIFI_MCC_UPDATE, CAPA_CDB_SUPPORT,
    CAPA_CT_KILL_BY_FW, CAPA_DQA_SUPPORT, CAPA_DS_PARAM_SET_IE_SUPPORT, CAPA_LAR_MULTI_MCC,
    CAPA_LAR_SUPPORT, CAPA_ULTRA_HB_CHANNELS, FW_CMD_VER_UNKNOWN, FwSection, ParsedFirmware,
};
use crate::wifi::regs::*;
use crate::wifi::rings::{
    CcmpReplayError, CcmpReplayState, CmdComplete, CmdRingState, NON_QOS_TID, RxRingState,
    TxRingState, decode_iwl_rate_mbps, vht_ctrl_pos_for_center, vht_mcs_mask_for_nss,
};
use crate::{cpu, kprintln, pci};

mod bss;
mod datapath;
mod dma_pool;
mod firmware;
mod hw;
mod hw_init;
mod irq;
mod pci_mmio;
mod tx_ring;

use dma_pool::{FwSectionBank, acquire_fw_section_dma, acquire_ring_dma_pool};
use hw::{CMD_TIMEOUT_MS, MAX_DEFERRED_EVENTS, SCAN_ABORT_TIMEOUT_MS};
use irq::Ax200IrqRegView;
use pci_mmio::{clr_bits, disable_pci_interrupts, r32, set_bits, w8, w32};
use tx_ring::TX_SLOT_SIZE;

pub use hw::Ax200Hw;
pub use pci_mmio::Ax200PciProbe;
