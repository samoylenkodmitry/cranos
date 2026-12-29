use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::net_irq::Ax200IrqGate;
use cranos_runtime::wifi::controller::{WifiHardware, WifiRxEvent};
use cranos_runtime::wifi::frame::AssocLinkConfig;

use crate::wifi::regs::{RX_RING_COUNT, TX_RING_COUNT};
use crate::wifi::rings::{CcmpReplayState, CmdRingState, RxRingState, TxRingState};

use super::tx_ring::TxRing;

pub(super) const CMD_TIMEOUT_MS: u64 = 1500;
pub(super) const SCAN_ABORT_TIMEOUT_MS: u64 = 500;
pub(super) const MAX_DEFERRED_EVENTS: usize = 256;

pub struct Ax200Hw {
    pub(super) pci_bus: u8,
    pub(super) pci_dev: u8,
    pub(super) pci_func: u8,
    pub(super) vendor_id: u16,
    pub(super) device_id: u16,
    pub(super) mmio: u64,
    pub(super) hw_rev: u32,
    pub(super) mac: [u8; 6],

    pub(super) fw_version: String,
    pub(super) phy_sku: u32,
    pub(super) ucode_api: [u32; 4],
    pub(super) enabled_capa: [u32; 4],
    pub(super) cmd_versions_packed: Vec<u32>,
    pub(super) n_scan_channels: u32,
    pub(super) rate_n_flags_v2: bool,
    pub(super) tx_ant: u8,
    pub(super) rx_ant: u8,

    pub(super) ctxt_info_phys: u64,
    pub(super) rx_free_desc_phys: u64,
    pub(super) rx_used_desc_phys: u64,
    pub(super) rx_stat_phys: u64,
    pub(super) rx_bufs_phys: u64,
    pub(super) rx_ring: RxRingState<RX_RING_COUNT>,
    pub(super) cmd_ring: CmdRingState<TX_RING_COUNT>,
    pub(super) tx_ring: TxRingState<TX_RING_COUNT>,
    pub(super) txq: [TxRing; 2],

    pub(super) nic_locks: u32,
    pub(super) alive_ok: bool,
    pub(super) init_complete: bool,
    pub(super) rfh_primed: bool,
    pub(super) fw_scan_active: bool,

    pub(super) phy_active: bool,
    pub(super) mac_active: bool,
    pub(super) binding_active: bool,
    pub(super) sta_active: bool,
    pub(super) mgmt_txq_active: bool,
    pub(super) session_prot_active: bool,
    pub(super) associated: bool,

    pub(super) active_channel: u8,
    pub(super) active_freq_mhz: u16,
    pub(super) active_bssid: [u8; 6],
    pub(super) active_beacon_interval: u16,
    pub(super) link_config: AssocLinkConfig,
    pub(super) link_speed_mbps: u32,

    pub(super) ccmp_replay: CcmpReplayState,
    pub(super) tx_seq: u16,

    pub(super) pending_cmd: Option<(u8, u8, u8)>,
    pub(super) pending_cmd_failed: Option<bool>,
    pub(super) cmd_reply_scratch: Vec<u8>,
    pub(super) deferred_events: VecDeque<WifiRxEvent>,
    pub(super) rx_pkt_scratch: Vec<u8>,
    pub(super) rx_mpdu_scratch: Vec<u8>,
    pub(super) tx_frame_scratch: Vec<u8>,

    pub(super) tx_packets: u64,
    pub(super) rx_packets: u64,
    pub(super) tx_errors: u64,
    pub(super) rx_ccmp_errors: u64,
    pub(super) rx_replays: u64,
    pub(super) rx_duplicates: u64,
    pub(super) rx_replays_ooo: u64,
    pub(super) irq: Ax200IrqGate,
}

impl WifiHardware for Ax200Hw {
    fn mac(&self) -> [u8; 6] {
        self.mac()
    }

    fn start_scan(&mut self, channels: &[u8]) -> Result<(), String> {
        Ax200Hw::start_scan(self, channels)
    }

    fn tune_and_prepare_bss(
        &mut self,
        bssid: [u8; 6],
        channel: u8,
        freq_mhz: u16,
        beacon_interval: u16,
    ) -> Result<(), String> {
        Ax200Hw::tune_and_prepare_bss(self, bssid, channel, freq_mhz, beacon_interval)
    }

    fn configure_associated(
        &mut self,
        bssid: [u8; 6],
        aid: u16,
        beacon_interval: u16,
        link: AssocLinkConfig,
    ) -> Result<(), String> {
        Ax200Hw::configure_associated(self, bssid, aid, beacon_interval, link)
    }

    fn send_mgmt(&mut self, frame: &[u8]) -> Result<(), String> {
        Ax200Hw::send_mgmt(self, frame)
    }

    fn send_eapol(
        &mut self,
        dst_mac: [u8; 6],
        payload: &[u8],
        protected: bool,
    ) -> Result<(), String> {
        Ax200Hw::send_eapol(self, dst_mac, payload, protected)
    }

    fn send_eth_frame(&mut self, eth_frame: &[u8], protected: bool) -> bool {
        Ax200Hw::send_eth_frame(self, eth_frame, protected)
    }

    fn install_pairwise_key(&mut self, tk: [u8; 16]) -> Result<(), String> {
        Ax200Hw::install_pairwise_key(self, tk)
    }

    fn install_group_key(&mut self, key_id: u8, gtk: [u8; 16], rsc: [u8; 6]) -> Result<(), String> {
        Ax200Hw::install_group_key(self, key_id, gtk, rsc)
    }

    fn clear_keys(&mut self) {
        Ax200Hw::clear_keys(self);
    }

    fn teardown_bss(&mut self) {
        Ax200Hw::teardown_bss(self);
    }

    fn has_active_bss(&self) -> bool {
        Ax200Hw::has_active_bss(self)
    }

    fn is_ptk_installed(&self) -> bool {
        Ax200Hw::is_ptk_installed(self)
    }

    fn is_gtk_installed(&self) -> bool {
        Ax200Hw::is_gtk_installed(self)
    }

    fn poll_events(&mut self, out: &mut Vec<WifiRxEvent>) {
        Ax200Hw::poll_events(self, out);
    }
}
