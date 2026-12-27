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
    write_ax200_hex_status_err_into, write_ax200_pci_err_into,
    write_ax200_truncated_key_rsp_err_into, write_ax200_txq_dma_err_into,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    ax200_build_eth_frame_into, ax200_csr_int_valid, ax200_next_tx_seq, ax200_rx_eth_type,
    ax200_rx_rssi_dbm,
};
use cranos_runtime::net_irq::{
    AX200_CSR_INT_ACK_RX, AX200_CSR_INT_MASK_RX, AX200_INT_COALESCING_64US, ArmOutcome,
    Ax200IrqGate, NicIrqOps, NicIrqStats, ax200_status_has_rx_irq,
};
use cranos_runtime::process::is_device_range;
use cranos_runtime::wifi::controller::{WifiHardware, WifiRxEvent};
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
use crate::{cpu, kprintln, mem, pci};

const BAR0_MAP_SIZE: u64 = 64 * 1024;
const CMD_TIMEOUT_MS: u64 = 1500;
const SCAN_ABORT_TIMEOUT_MS: u64 = 500;
const TX_SLOT_SIZE: usize = 4096;
const MAX_DEFERRED_EVENTS: usize = 256;

#[inline]
fn w8(base: u64, off: usize, v: u8) {
    unsafe { ((base as usize + off) as *mut u8).write_volatile(v) }
}

#[inline]
fn r32(base: u64, off: usize) -> u32 {
    unsafe { ((base as usize + off) as *const u32).read_volatile() }
}

#[inline]
fn w32(base: u64, off: usize, v: u32) {
    unsafe { ((base as usize + off) as *mut u32).write_volatile(v) }
}

#[inline]
fn set_bits(base: u64, off: usize, bits: u32) {
    let cur = r32(base, off);
    w32(base, off, cur | bits);
}

#[inline]
fn clr_bits(base: u64, off: usize, bits: u32) {
    let cur = r32(base, off);
    w32(base, off, cur & !bits);
}

fn read_mmio_bar0(bus: u8, dev: u8, func: u8) -> u64 {
    let lo = pci::pci_read32(bus, dev, func, 0x10);
    if lo == 0 || lo == 0xFFFF_FFFF || (lo & 1) != 0 {
        return 0;
    }
    let is_64 = ((lo >> 1) & 0x3) == 2;
    let hi = if is_64 {
        pci::pci_read32(bus, dev, func, 0x14) as u64
    } else {
        0
    };
    (hi << 32) | ((lo & !0xF) as u64)
}

// Disables PCI INTx, MSI, and MSI-X delivery in PCI config space so the kernel
// can safely drive the AX200 in pure polling mode without spurious CPU IRQs.
fn disable_pci_interrupts(bus: u8, dev: u8, func: u8) {
    let cmd = pci::pci_read32(bus, dev, func, 0x04) & 0x0000_FFFF;
    pci::pci_write32(bus, dev, func, 0x04, cmd | 0x0006 | 0x0400);

    let status = pci::pci_read32(bus, dev, func, 0x04) >> 16;
    if (status & 0x0010) == 0 {
        return;
    }
    let mut cap = (pci::pci_read32(bus, dev, func, 0x34) & 0xFC) as u8;
    for _ in 0..48 {
        if cap < 0x40 {
            break;
        }
        let hdr = pci::pci_read32(bus, dev, func, cap);
        let id = (hdr & 0xFF) as u8;
        let next = ((hdr >> 8) & 0xFC) as u8;
        if id == 0x05 {
            // MSI capability: clear Message Control Enable (bit 16)
            pci::pci_write32(bus, dev, func, cap, hdr & !(1u32 << 16));
        } else if id == 0x11 {
            // MSI-X capability: clear MSI-X Enable (bit 31) and set Function Mask (bit 30)
            pci::pci_write32(bus, dev, func, cap, (hdr & !(1u32 << 31)) | (1u32 << 30));
        }
        if next == 0 || next == cap {
            break;
        }
        cap = next;
    }
}

struct TxRing {
    desc_phys: u64,
    bc_tbl_phys: u64,
    slot_bufs_phys: u64,
}

impl TxRing {
    fn alloc(qid: u8) -> Result<Self, String> {
        let dma_err = |what: &str| {
            let mut msg = String::with_capacity(44 + what.len());
            write_ax200_txq_dma_err_into(u16::from(qid), what, &mut msg);
            msg
        };
        let desc_phys = mem::alloc_dma_zeroed(TX_RING_COUNT * size_of::<TfhTfd>(), 4096)
            .ok_or_else(|| dma_err("descriptors"))?;
        let bc_tbl_phys =
            mem::alloc_dma_zeroed(4096, 4096).ok_or_else(|| dma_err("byte-count table"))?;
        let slot_bufs_phys = mem::alloc_dma_zeroed(TX_RING_COUNT * TX_SLOT_SIZE, 4096)
            .ok_or_else(|| dma_err("buffers"))?;
        Ok(Self {
            desc_phys,
            bc_tbl_phys,
            slot_bufs_phys,
        })
    }

    fn reset(&mut self) {
        unsafe {
            core::ptr::write_bytes(
                self.desc_phys as *mut u8,
                0,
                TX_RING_COUNT * size_of::<TfhTfd>(),
            );
            core::ptr::write_bytes(self.bc_tbl_phys as *mut u8, 0, 4096);
        }
    }

    fn desc_mut(&mut self, idx: usize) -> &mut TfhTfd {
        unsafe { &mut *(self.desc_phys as *mut TfhTfd).add(idx) }
    }

    fn slot_phys(&self, idx: usize) -> u64 {
        self.slot_bufs_phys + (idx * TX_SLOT_SIZE) as u64
    }

    fn slot_bytes_mut(&mut self, idx: usize) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.slot_phys(idx) as *mut u8, TX_SLOT_SIZE) }
    }

    fn update_byte_cnt(&self, idx: usize, byte_cnt: u16, num_tbs: u16) {
        let filled_tfd_size =
            core::mem::offset_of!(TfhTfd, tbs) + (num_tbs as usize) * size_of::<TfhTb>();
        let num_fetch_chunks = filled_tfd_size.div_ceil(64).saturating_sub(1) as u16;
        let dws = byte_cnt.div_ceil(4);
        let entry = dws | (num_fetch_chunks << 12);
        unsafe {
            let tbl = self.bc_tbl_phys as *mut u16;
            tbl.add(idx).write_volatile(entry.to_le());
        }
    }

    fn clear_desc(&mut self, idx: usize) {
        let desc = self.desc_mut(idx);
        let num_tbs = (u16::from_le(desc.num_tbs) & 0x1F) as usize;
        for tb in &mut desc.tbs[1..num_tbs.min(25)] {
            *tb = TfhTb { tb_len: 0, addr: 0 };
        }
        desc.num_tbs = 1u16.to_le();
    }
}

pub struct Ax200Hw {
    pci_bus: u8,
    pci_dev: u8,
    pci_func: u8,
    vendor_id: u16,
    device_id: u16,
    mmio: u64,
    hw_rev: u32,
    mac: [u8; 6],

    fw_version: String,
    phy_sku: u32,
    ucode_api: [u32; 4],
    enabled_capa: [u32; 4],
    cmd_versions_packed: Vec<u32>,
    n_scan_channels: u32,
    rate_n_flags_v2: bool,
    tx_ant: u8,
    rx_ant: u8,

    ctxt_info_phys: u64,
    rx_free_desc_phys: u64,
    rx_used_desc_phys: u64,
    rx_stat_phys: u64,
    rx_bufs_phys: u64,
    rx_ring: RxRingState<RX_RING_COUNT>,
    cmd_ring: CmdRingState<TX_RING_COUNT>,
    tx_ring: TxRingState<TX_RING_COUNT>,
    txq: [TxRing; 2],

    nic_locks: u32,
    alive_ok: bool,
    init_complete: bool,
    rfh_primed: bool,
    fw_scan_active: bool,

    phy_active: bool,
    mac_active: bool,
    binding_active: bool,
    sta_active: bool,
    mgmt_txq_active: bool,
    session_prot_active: bool,
    associated: bool,

    active_channel: u8,
    active_freq_mhz: u16,
    active_bssid: [u8; 6],
    active_beacon_interval: u16,
    link_config: AssocLinkConfig,
    link_speed_mbps: u32,

    ccmp_replay: CcmpReplayState,
    tx_seq: u16,

    pending_cmd: Option<(u8, u8, u8)>,
    pending_cmd_failed: Option<bool>,
    cmd_reply_scratch: Vec<u8>,
    deferred_events: VecDeque<WifiRxEvent>,
    rx_pkt_scratch: Vec<u8>,
    rx_mpdu_scratch: Vec<u8>,
    tx_frame_scratch: Vec<u8>,

    tx_packets: u64,
    rx_packets: u64,
    tx_errors: u64,
    rx_ccmp_errors: u64,
    rx_replays: u64,
    rx_duplicates: u64,
    rx_replays_ooo: u64,
    irq: Ax200IrqGate,
}

#[derive(Clone, Copy)]
struct Ax200IrqRegView {
    mmio: u64,
    rx_stat_phys: u64,
    rx_used_cur: usize,
    rfh_primed: bool,
    sw_rx_pending: bool,
}

impl NicIrqOps for Ax200IrqRegView {
    fn clear_hw_irq_status(&self) {
        let fh_int = r32(self.mmio, CSR_FH_INT_STATUS);
        if fh_int != 0 && fh_int != u32::MAX && (fh_int & 0xFFFF_FFF0) != 0xA5A5_A5A0 {
            w32(self.mmio, CSR_FH_INT_STATUS, fh_int);
        }
        w32(self.mmio, CSR_INT, AX200_CSR_INT_ACK_RX);
    }

    fn mask_hw_rx_irq(&self) {
        w32(self.mmio, CSR_INT_MASK, 0);
        let _ = r32(self.mmio, CSR_INT_MASK);
    }

    fn unmask_hw_rx_irq_and_flush(&self) {
        w32(self.mmio, CSR_INT_MASK, AX200_CSR_INT_MASK_RX);
        let _ = r32(self.mmio, CSR_INT_MASK);
        fence(Ordering::SeqCst);
    }

    fn has_pending_rx_descriptor(&self) -> bool {
        if self.sw_rx_pending {
            return true;
        }
        if !self.rfh_primed {
            return false;
        }
        let closed_rb = unsafe {
            let stat = &*(self.rx_stat_phys as *const RbStatus);
            u16::from_le(core::ptr::read_volatile(core::ptr::addr_of!(
                stat.closed_rb_num
            )))
        };
        fence(Ordering::Acquire);
        let hw_idx = ((closed_rb & 0x0FFF) as usize) & (RX_RING_COUNT - 1);
        hw_idx != self.rx_used_cur
    }
}

pub struct Ax200PciProbe {
    pci_bus: u8,
    pci_dev: u8,
    pci_func: u8,
    vendor_id: u16,
    device_id: u16,
    mmio: u64,
    hw_rev: u32,
}

impl Ax200PciProbe {
    pub fn probe(pml4_phys: u64) -> Result<Option<Self>, String> {
        let Some(dev) = pci::devices()
            .iter()
            .find(|d| d.vendor == INTEL_VENDOR_ID && d.device == AX200_DEVICE_ID)
            .copied()
        else {
            return Ok(None);
        };

        let mmio = read_mmio_bar0(dev.bus, dev.dev, dev.func);
        if !is_device_range(mmio, BAR0_MAP_SIZE) {
            let mut msg = String::with_capacity(80);
            write_ax200_pci_err_into(
                dev.bus,
                dev.dev,
                dev.func,
                "has unusable BAR0",
                mmio,
                &mut msg,
            );
            return Err(msg);
        }

        cpu::set_identity_range_cache_attr(pml4_phys, mmio, BAR0_MAP_SIZE, cpu::PAT_UC_BITS);
        disable_pci_interrupts(dev.bus, dev.dev, dev.func);

        let hw_rev = r32(mmio, CSR_HW_REV);
        if hw_rev == 0 || hw_rev == 0xFFFF_FFFF {
            let mut msg = String::with_capacity(80);
            write_ax200_pci_err_into(
                dev.bus,
                dev.dev,
                dev.func,
                "returned invalid CSR_HW_REV",
                u64::from(hw_rev),
                &mut msg,
            );
            return Err(msg);
        }

        Ok(Some(Self {
            pci_bus: dev.bus,
            pci_dev: dev.dev,
            pci_func: dev.func,
            vendor_id: dev.vendor,
            device_id: dev.device,
            mmio,
            hw_rev,
        }))
    }
}

impl Ax200Hw {
    pub fn from_probe_and_firmware(
        probe: Ax200PciProbe,
        fw: &ParsedFirmware,
    ) -> Result<Self, String> {
        kprintln!(
            "[wifi] Found Intel AX200 [{:04x}:{:04x}] @ {:02x}:{:02x}.{} BAR0={:#x} hw_rev={:#x} fw={} ({})",
            probe.vendor_id,
            probe.device_id,
            probe.pci_bus,
            probe.pci_dev,
            probe.pci_func,
            probe.mmio,
            probe.hw_rev,
            fw.source_name,
            fw.version_str
        );

        let ctxt_info_phys = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 context info"))?;
        let rx_free_desc_phys = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX free ring"))?;
        let rx_used_desc_phys = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX used ring"))?;
        let rx_stat_phys = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX status"))?;
        let rx_bufs_phys = mem::alloc_dma_zeroed(RX_RING_COUNT * RX_BUF_SIZE, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX buffers"))?;

        let txq0 = TxRing::alloc(CMD_QUEUE_ID)?;
        let txq1 = TxRing::alloc(MGMT_DATA_QUEUE_ID)?;

        let tx_ant = (((fw.phy_sku >> FW_PHY_CFG_TX_CHAIN_POS) & 0x0F) as u8).max(1);
        let rx_ant = (((fw.phy_sku >> FW_PHY_CFG_RX_CHAIN_POS) & 0x0F) as u8).max(1);
        let mut cmd_versions_packed = Vec::with_capacity(fw.cmd_versions.len());
        for entry in &fw.cmd_versions {
            cmd_versions_packed.push(ax200_pack_cmd_ver(
                entry.group,
                entry.cmd,
                entry.cmd_ver,
                entry.notif_ver,
            ));
        }
        ax200_sort_dedup_cmd_versions(&mut cmd_versions_packed);

        Ok(Self {
            pci_bus: probe.pci_bus,
            pci_dev: probe.pci_dev,
            pci_func: probe.pci_func,
            vendor_id: probe.vendor_id,
            device_id: probe.device_id,
            mmio: probe.mmio,
            hw_rev: probe.hw_rev,
            mac: [0; 6],

            fw_version: fw.version_str.clone(),
            phy_sku: fw.phy_sku,
            ucode_api: fw.ucode_api,
            enabled_capa: fw.enabled_capa,
            cmd_versions_packed,
            n_scan_channels: fw.n_scan_channels,
            rate_n_flags_v2: false,
            tx_ant,
            rx_ant,

            ctxt_info_phys,
            rx_free_desc_phys,
            rx_used_desc_phys,
            rx_stat_phys,
            rx_bufs_phys,
            rx_ring: RxRingState::new(),
            cmd_ring: CmdRingState::new(),
            tx_ring: TxRingState::new(),
            txq: [txq0, txq1],

            nic_locks: 0,
            alive_ok: false,
            init_complete: false,
            rfh_primed: false,
            fw_scan_active: false,

            phy_active: false,
            mac_active: false,
            binding_active: false,
            sta_active: false,
            mgmt_txq_active: false,
            session_prot_active: false,
            associated: false,

            active_channel: 0,
            active_freq_mhz: 0,
            active_bssid: [0; 6],
            active_beacon_interval: 100,
            link_config: AssocLinkConfig::default(),
            link_speed_mbps: 0,

            ccmp_replay: CcmpReplayState::new(),
            tx_seq: 1,

            pending_cmd: None,
            pending_cmd_failed: None,
            cmd_reply_scratch: Vec::with_capacity(256),
            deferred_events: VecDeque::with_capacity(MAX_DEFERRED_EVENTS),
            rx_pkt_scratch: vec![0u8; RX_BUF_SIZE],
            rx_mpdu_scratch: Vec::with_capacity(RX_BUF_SIZE),
            tx_frame_scratch: vec![0u8; TX_SLOT_SIZE],

            tx_packets: 0,
            rx_packets: 0,
            tx_errors: 0,
            rx_ccmp_errors: 0,
            rx_replays: 0,
            rx_duplicates: 0,
            rx_replays_ooo: 0,
            irq: Ax200IrqGate::new(),
        })
    }

    pub fn pci_loc(&self) -> (u8, u8, u8) {
        (self.pci_bus, self.pci_dev, self.pci_func)
    }

    pub fn pci_ids(&self) -> (u16, u16) {
        (self.vendor_id, self.device_id)
    }

    pub fn mmio_base(&self) -> u64 {
        self.mmio
    }

    pub fn mac(&self) -> [u8; 6] {
        self.mac
    }

    pub fn firmware_version(&self) -> &str {
        &self.fw_version
    }

    pub fn counters(&self) -> (u64, u64) {
        (self.tx_packets, self.rx_packets)
    }

    fn irq_reg_view(&self, sw_rx_pending: bool) -> Ax200IrqRegView {
        Ax200IrqRegView {
            mmio: self.mmio,
            rx_stat_phys: self.rx_stat_phys,
            rx_used_cur: self.rx_ring.used_cur(),
            rfh_primed: self.rfh_primed,
            sw_rx_pending: sw_rx_pending || !self.deferred_events.is_empty(),
        }
    }

    pub fn irq_stats(&self) -> NicIrqStats {
        self.irq.stats()
    }

    pub fn arm_rx_irq_for_idle(&mut self, sw_rx_pending: bool) -> ArmOutcome {
        let view = self.irq_reg_view(sw_rx_pending);
        self.irq.arm_for_idle(&view)
    }

    pub fn disarm_rx_irq_on_wake(&mut self, irq_fired: bool) -> bool {
        let view = self.irq_reg_view(false);
        // On systems sharing NET_RX_IRQ_VECTOR across wired Ethernet and AX200, attribute an IRQ
        // wake to AX200 only when AX200 hardware actually latched an RX interrupt or RX completion.
        let ax200_woke = if irq_fired && self.irq.is_armed() {
            let csr_int = r32(self.mmio, CSR_INT);
            let fh_int = r32(self.mmio, CSR_FH_INT_STATUS);
            ax200_status_has_rx_irq(csr_int, fh_int) || view.has_pending_rx_descriptor()
        } else {
            false
        };
        self.irq.disarm_on_wake(&view, ax200_woke)
    }

    pub fn suspend_rx_irq(&mut self) {
        let view = self.irq_reg_view(false);
        self.irq.on_suspend(&view);
    }

    /// Enables PCI MSI on AX200 after firmware ALIVE & MVM initialization completes, keeping
    /// `CSR_INT_MASK = 0` during active polling and arming only for BSP idle sleeps.
    pub fn enable_rx_msi(&mut self) {
        if !self.alive_ok || !self.init_complete || !self.rfh_primed {
            return;
        }
        w32(self.mmio, CSR_INT_MASK, 0);
        let _ = r32(self.mmio, CSR_INT_MASK);
        w32(self.mmio, CSR_FH_INT_STATUS, !0);
        w32(self.mmio, CSR_INT, !0);
        w8(self.mmio, CSR_INT_COALESCING, AX200_INT_COALESCING_64US);

        let msi = pci::enable_msi(
            self.pci_bus,
            self.pci_dev,
            self.pci_func,
            crate::idt::NET_RX_IRQ_VECTOR,
            crate::smp::bsp_apic_id(),
        );
        let view = self.irq_reg_view(false);
        self.irq.on_firmware_ready(msi, &view);
        if (r32(self.mmio, CSR_GP_CNTRL) & CSR_GP_CNTRL_REG_FLAG_HW_RF_KILL_SW) == 0 {
            self.irq.on_rfkill_changed(true, &view);
        }
        if let Some(info) = msi {
            kprintln!(
                "[wifi] Intel AX200 MSI enabled (cap={:#x} 64bit={} pvm={} vec={:#x} apic={} coalescing_us=64)",
                info.cap_offset,
                info.is_64bit,
                info.per_vector_masking,
                info.vector,
                info.dest_apic_id,
            );
        } else {
            kprintln!("[wifi] Intel AX200: no PCI MSI capability (polling fallback)");
        }
    }

    pub fn error_counters(&self) -> (u64, u64, u64) {
        (self.tx_errors, self.rx_ccmp_errors, self.rx_replays)
    }

    pub fn replay_diagnostics(&self) -> (u64, u64) {
        (self.rx_duplicates, self.rx_replays_ooo)
    }

    pub fn link_mode(&self) -> WifiMode {
        self.link_config.mode
    }

    pub fn channel_width_mhz(&self) -> u16 {
        self.link_config.width.mhz()
    }

    pub fn link_speed_mbps(&self) -> u32 {
        if self.associated {
            self.link_speed_mbps.max(54)
        } else {
            0
        }
    }

    pub fn has_active_bss(&self) -> bool {
        self.phy_active || self.mac_active || self.binding_active || self.sta_active
    }

    pub fn is_ptk_installed(&self) -> bool {
        self.ccmp_replay.is_ptk_installed()
    }

    pub fn is_gtk_installed(&self) -> bool {
        self.ccmp_replay.is_gtk_installed()
    }

    fn has_api(&self, bit: usize) -> bool {
        let word = bit / 32;
        word < self.ucode_api.len() && (self.ucode_api[word] & (1u32 << (bit % 32))) != 0
    }

    fn has_capa(&self, bit: usize) -> bool {
        let word = bit / 32;
        word < self.enabled_capa.len() && (self.enabled_capa[word] & (1u32 << (bit % 32))) != 0
    }

    fn lookup_cmd_ver(&self, group: u8, cmd: u8) -> u8 {
        ax200_lookup_cmd_ver_sorted(&self.cmd_versions_packed, group, cmd, FW_CMD_VER_UNKNOWN)
    }

    fn lookup_notif_ver(&self, group: u8, cmd: u8) -> u8 {
        ax200_lookup_notif_ver_sorted(&self.cmd_versions_packed, group, cmd, FW_CMD_VER_UNKNOWN)
    }

    fn poll_bit(&self, reg: usize, bits: u32, mask: u32, timeout_us: u64) -> bool {
        let start = cpu::now_nanos();
        let limit = timeout_us.saturating_mul(1000);
        loop {
            if (r32(self.mmio, reg) & mask) == (bits & mask) {
                return true;
            }
            if cpu::now_nanos().saturating_sub(start) >= limit {
                return false;
            }
            cpu::busy_wait_us(10);
        }
    }

    fn read_prph_unlocked(&self, addr: u32) -> u32 {
        w32(
            self.mmio,
            HBUS_TARG_PRPH_RADDR,
            (addr & PRPH_ADDR_MASK_GEN2) | (3 << 24),
        );
        fence(Ordering::SeqCst);
        r32(self.mmio, HBUS_TARG_PRPH_RDAT)
    }

    fn write_prph_unlocked(&self, addr: u32, val: u32) {
        w32(
            self.mmio,
            HBUS_TARG_PRPH_WADDR,
            (addr & PRPH_ADDR_MASK_GEN2) | (3 << 24),
        );
        fence(Ordering::SeqCst);
        w32(self.mmio, HBUS_TARG_PRPH_WDAT, val);
    }

    fn nic_lock(&mut self) -> bool {
        if self.nic_locks > 0 {
            self.nic_locks += 1;
            return true;
        }
        set_bits(
            self.mmio,
            CSR_GP_CNTRL,
            CSR_GP_CNTRL_REG_FLAG_MAC_ACCESS_REQ,
        );
        cpu::busy_wait_us(2);
        let ready = CSR_GP_CNTRL_REG_VAL_MAC_ACCESS_EN;
        let mask = CSR_GP_CNTRL_REG_FLAG_MAC_CLOCK_READY | CSR_GP_CNTRL_REG_FLAG_GOING_TO_SLEEP;
        if self.poll_bit(CSR_GP_CNTRL, ready, mask, 150_000) {
            self.nic_locks = 1;
            true
        } else {
            false
        }
    }

    fn nic_unlock(&mut self) {
        if self.nic_locks > 0 {
            self.nic_locks -= 1;
            if self.nic_locks == 0 {
                clr_bits(
                    self.mmio,
                    CSR_GP_CNTRL,
                    CSR_GP_CNTRL_REG_FLAG_MAC_ACCESS_REQ,
                );
            }
        }
    }

    pub fn request_hw_ready(&self) {
        set_bits(
            self.mmio,
            CSR_HW_IF_CONFIG_REG,
            CSR_HW_IF_CONFIG_REG_BIT_NIC_READY,
        );
    }

    pub fn poll_hw_ready(&self) -> bool {
        let ready = (r32(self.mmio, CSR_HW_IF_CONFIG_REG) & CSR_HW_IF_CONFIG_REG_BIT_NIC_READY)
            == CSR_HW_IF_CONFIG_REG_BIT_NIC_READY;
        if ready {
            set_bits(self.mmio, CSR_MBOX_SET_REG, CSR_MBOX_SET_REG_OS_ALIVE);
        }
        ready
    }

    pub fn disable_link_pwr_mgmt(&self) {
        set_bits(
            self.mmio,
            CSR_DBG_LINK_PWR_MGMT_REG,
            CSR_RESET_LINK_PWR_MGMT_DISABLED,
        );
    }

    pub fn request_prepare(&self) {
        set_bits(
            self.mmio,
            CSR_HW_IF_CONFIG_REG,
            CSR_HW_IF_CONFIG_REG_PREPARE,
        );
    }

    pub fn start_sw_reset(&self) -> Result<(), String> {
        self.clear_persistence_bit()?;
        set_bits(self.mmio, CSR_RESET, CSR_RESET_REG_FLAG_SW_RESET);
        Ok(())
    }

    fn clear_persistence_bit(&self) -> Result<(), String> {
        let hpm = self.read_prph_unlocked(HPM_DEBUG);
        if hpm != 0xA5A5_A5A0 && (hpm & PERSISTENCE_BIT) != 0 {
            let wprot = self.read_prph_unlocked(PREG_PRPH_WPROT_22000);
            if (wprot & PREG_WFPM_ACCESS) != 0 {
                return Err(String::from("AX200 persistence bit write-protected"));
            }
            self.write_prph_unlocked(HPM_DEBUG, hpm & !PERSISTENCE_BIT);
        }
        Ok(())
    }

    fn sw_reset(&self) {
        set_bits(self.mmio, CSR_RESET, CSR_RESET_REG_FLAG_SW_RESET);
        cpu::busy_wait_us(5000);
    }

    fn apm_init(&self) -> Result<(), String> {
        set_bits(
            self.mmio,
            CSR_GIO_CHICKEN_BITS,
            CSR_GIO_CHICKEN_BITS_L1A_NO_L0S_RX,
        );
        set_bits(self.mmio, CSR_DBG_HPET_MEM_REG, CSR_DBG_HPET_MEM_REG_VAL);
        set_bits(
            self.mmio,
            CSR_HW_IF_CONFIG_REG,
            CSR_HW_IF_CONFIG_REG_BIT_HAP_WAKE_L1A,
        );
        set_bits(self.mmio, CSR_GIO_REG, CSR_GIO_REG_VAL_L0S_DISABLED);
        set_bits(self.mmio, CSR_GP_CNTRL, CSR_GP_CNTRL_REG_FLAG_INIT_DONE);
        if !self.poll_bit(
            CSR_GP_CNTRL,
            CSR_GP_CNTRL_REG_FLAG_MAC_CLOCK_READY,
            CSR_GP_CNTRL_REG_FLAG_MAC_CLOCK_READY,
            25_000,
        ) {
            return Err(String::from("AX200 APM clock stabilization timed out"));
        }
        Ok(())
    }

    fn nic_config(&self) {
        let radio_type = (self.phy_sku >> FW_PHY_CFG_RADIO_TYPE_POS) & 0x3;
        let radio_step = (self.phy_sku >> FW_PHY_CFG_RADIO_STEP_POS) & 0x3;
        let radio_dash = (self.phy_sku >> FW_PHY_CFG_RADIO_DASH_POS) & 0x3;
        let mac_dash = self.hw_rev & 0x3;
        let mac_step = (self.hw_rev >> 2) & 0x3;

        let reg_val = (mac_step << CSR_HW_IF_CONFIG_REG_POS_MAC_STEP)
            | (mac_dash << CSR_HW_IF_CONFIG_REG_POS_MAC_DASH)
            | (radio_type << CSR_HW_IF_CONFIG_REG_POS_PHY_TYPE)
            | (radio_step << CSR_HW_IF_CONFIG_REG_POS_PHY_STEP)
            | (radio_dash << CSR_HW_IF_CONFIG_REG_POS_PHY_DASH);

        let mask = CSR_HW_IF_CONFIG_REG_MSK_MAC_DASH
            | CSR_HW_IF_CONFIG_REG_MSK_MAC_STEP
            | CSR_HW_IF_CONFIG_REG_MSK_PHY_STEP
            | CSR_HW_IF_CONFIG_REG_MSK_PHY_DASH
            | CSR_HW_IF_CONFIG_REG_MSK_PHY_TYPE
            | CSR_HW_IF_CONFIG_REG_BIT_RADIO_SI
            | CSR_HW_IF_CONFIG_REG_BIT_MAC_SI;

        let cur = r32(self.mmio, CSR_HW_IF_CONFIG_REG);
        w32(self.mmio, CSR_HW_IF_CONFIG_REG, (cur & !mask) | reg_val);
    }

    fn read_csr_mac(&self) -> Option<[u8; 6]> {
        for (reg0, reg1) in [
            (CSR_MAC_ADDR0_STRAP, CSR_MAC_ADDR1_STRAP),
            (CSR_MAC_ADDR0_OTP, CSR_MAC_ADDR1_OTP),
        ] {
            let w0 = r32(self.mmio, reg0);
            let w1 = r32(self.mmio, reg1);
            if (w0 == 0 && w1 == 0) || (w0 == 0xFFFF_FFFF && w1 == 0xFFFF_FFFF) {
                continue;
            }
            let b0 = w0.to_le_bytes();
            let b1 = w1.to_le_bytes();
            let mac = [b0[3], b0[2], b0[1], b0[0], b1[1], b1[0]];
            if mac != [0; 6] && mac != [0xFF; 6] && (mac[0] & 1) == 0 {
                return Some(mac);
            }
        }
        None
    }

    fn rx_buf_phys(&self, idx: usize) -> u64 {
        self.rx_bufs_phys + (idx * RX_BUF_SIZE) as u64
    }

    fn write_rx_free_desc(free_base: *mut u64, rx_bufs_phys: u64, free_slot: usize, rbid: usize) {
        let buf_phys = rx_bufs_phys + (rbid as u64) * (RX_BUF_SIZE as u64);
        unsafe {
            // Mark first packet header invalid before handing buffer back to RFH DMA.
            (buf_phys as *mut u32).write_volatile(FH_RSCSR_FRAME_INVALID.to_le());
            free_base
                .add(free_slot)
                .write_volatile((buf_phys | (rbid as u64 & 0x0FFF)).to_le());
        }
    }

    fn prime_rx_ring_after_alive(&mut self) {
        if self.rfh_primed {
            return;
        }
        let free_base = self.rx_free_desc_phys as *mut u64;
        let rx_bufs_phys = self.rx_bufs_phys;
        let trg = self.rx_ring.prime(|free_slot, rbid| {
            Self::write_rx_free_desc(free_base, rx_bufs_phys, free_slot, rbid);
        });
        fence(Ordering::SeqCst);
        w32(self.mmio, RFH_Q0_FRBDCB_WIDX_TRG, trg);
        self.rfh_primed = true;
    }

    fn load_fw_sections(
        sections: &[FwSection],
        target: &mut [u64; MAX_DRAM_ENTRY],
    ) -> Result<(), String> {
        if sections.len() > MAX_DRAM_ENTRY {
            let mut msg = String::with_capacity(64);
            write_ax200_fw_sections_err_into(sections.len(), MAX_DRAM_ENTRY, &mut msg);
            return Err(msg);
        }
        for (i, sec) in sections.iter().enumerate() {
            let alloc_sz = sec.data.len().max(4096);
            let phys = mem::alloc_dma_zeroed(alloc_sz, 4096)
                .ok_or_else(|| String::from("DMA alloc failed for AX200 firmware section"))?;
            if !sec.data.is_empty() {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        sec.data.as_ptr(),
                        phys as *mut u8,
                        sec.data.len(),
                    );
                }
            }
            target[i] = phys.to_le();
        }
        Ok(())
    }

    pub fn start_firmware_load(&mut self, fw: &ParsedFirmware) -> Result<(), String> {
        // Keep PCI MSI disabled while firmware boots and uses CSR_INT polling bits.
        let view = self.irq_reg_view(false);
        self.irq.begin_firmware_load(&view);
        disable_pci_interrupts(self.pci_bus, self.pci_dev, self.pci_func);

        self.apm_init()?;

        // Select legacy MSI CSR status mode (PCI MSI itself remains masked for pure polling).
        if self.nic_lock() {
            self.write_prph_unlocked(UREG_CHICK, UREG_CHICK_MSI_ENABLE);
            self.nic_unlock();
        }

        if (r32(self.mmio, CSR_GP_CNTRL) & CSR_GP_CNTRL_REG_FLAG_HW_RF_KILL_SW) == 0 {
            return Err(String::from(
                "AX200 radio disabled by hardware RF-kill switch",
            ));
        }

        // Prepare rings & start firmware load.
        w32(self.mmio, CSR_INT, !0);
        w32(self.mmio, CSR_INT_MASK, 0);
        w32(
            self.mmio,
            CSR_UCODE_DRV_GP1_CLR,
            CSR_UCODE_SW_BIT_RFKILL | CSR_UCODE_DRV_GP1_BIT_CMD_BLOCKED,
        );
        w32(self.mmio, CSR_INT, !0);

        self.apm_init()?;
        self.nic_config();
        w8(self.mmio, CSR_INT_COALESCING, HOST_INT_TIMEOUT_DEF);
        set_bits(self.mmio, CSR_MAC_SHADOW_REG_CTRL, 0x800F_FFFF);

        self.rx_ring.reset_empty();
        self.cmd_ring.reset();
        self.tx_ring.reset();
        self.rfh_primed = false;
        self.alive_ok = false;
        self.init_complete = false;
        unsafe {
            core::ptr::write_bytes(self.rx_stat_phys as *mut u8, 0, 4096);
            core::ptr::write_bytes(self.rx_used_desc_phys as *mut u8, 0, 4096);
        }
        self.txq[0].reset();
        self.txq[1].reset();

        // Populate Gen2 ContextInfo with RX rings, TXQ0 command ring, and firmware sections.
        let mut ctxt = unsafe { core::mem::zeroed::<ContextInfo>() };
        ctxt.version = ContextInfoVersion {
            mac_id: (self.hw_rev as u16).to_le(),
            version: 0,
            size_dws: ((size_of::<ContextInfo>() / 4) as u16).to_le(),
            reserved: 0,
        };
        ctxt.control = ContextInfoControl {
            control_flags: CTXT_INFO_CONTROL_FLAGS_256_4K.to_le(),
            reserved: 0,
        };
        ctxt.rbd_cfg = ContextInfoRbdCfg {
            free_rbd_addr: self.rx_free_desc_phys.to_le(),
            used_rbd_addr: self.rx_used_desc_phys.to_le(),
            status_wr_ptr: self.rx_stat_phys.to_le(),
        };
        ctxt.hcmd_cfg = ContextInfoHcmdCfg {
            cmd_queue_addr: self.txq[0].desc_phys.to_le(),
            cmd_queue_size: TFD_QUEUE_CB_SIZE_256,
            reserved: [0; 7],
        };
        let mut lmac_img = [0u64; MAX_DRAM_ENTRY];
        let mut umac_img = [0u64; MAX_DRAM_ENTRY];
        let mut virtual_img = [0u64; MAX_DRAM_ENTRY];
        Self::load_fw_sections(&fw.lmac_sections, &mut lmac_img)?;
        Self::load_fw_sections(&fw.umac_sections, &mut umac_img)?;
        Self::load_fw_sections(&fw.paging_sections, &mut virtual_img)?;
        ctxt.dram = ContextInfoDram {
            umac_img,
            lmac_img,
            virtual_img,
        };

        unsafe {
            (self.ctxt_info_phys as *mut ContextInfo).write_volatile(ctxt);
        }
        fence(Ordering::SeqCst);

        // Enable CSR interrupt status bits (CPU IRQs stay masked in PCI config).
        w32(self.mmio, CSR_INT_MASK, CSR_INI_SET_MASK);
        w32(self.mmio, CSR_CTXT_INFO_BA, self.ctxt_info_phys as u32);
        w32(
            self.mmio,
            CSR_CTXT_INFO_BA + 4,
            (self.ctxt_info_phys >> 32) as u32,
        );

        if !self.nic_lock() {
            return Err(String::from("AX200 nic_lock failed before CPU_INIT_RUN"));
        }
        w32(self.mmio, CSR_LTR_LONG_VAL_AD, CSR_LTR_LONG_VAL_250US);
        self.write_prph_unlocked(UREG_CPU_INIT_RUN, 1);
        self.nic_unlock();
        Ok(())
    }

    pub fn poll_alive_once(&mut self) -> bool {
        if !self.alive_ok {
            self.poll_hw_internal();
        }
        self.alive_ok
    }

    pub fn alive_timeout_error(&self) -> String {
        let csr_int = r32(self.mmio, CSR_INT);
        let mut msg = String::with_capacity(96);
        write_ax200_alive_timeout_into(self.rfh_primed, csr_int, &mut msg);
        msg
    }

    pub fn send_init_cmds(&mut self) -> Result<(), String> {
        let tx_nv = self.lookup_notif_ver(LONG_GROUP, CMD_TX);
        self.rate_n_flags_v2 = tx_nv != FW_CMD_VER_UNKNOWN && tx_nv > 6;

        // Complete MVM NVM/init handshake.
        let init_cfg = INIT_NVM_FLAG.to_le_bytes();
        self.send_cmd_sync(SYSTEM_GROUP, SYS_INIT_EXTENDED_CFG, 0, &init_cfg)?;
        let nvm_done = [0u8; 4];
        self.send_cmd_sync(
            REGULATORY_AND_NVM_GROUP,
            REG_NVM_ACCESS_COMPLETE,
            0,
            &nvm_done,
        )?;
        Ok(())
    }

    pub fn poll_init_complete_once(&mut self) -> bool {
        if !self.init_complete {
            self.poll_hw_internal();
        }
        self.init_complete
    }

    pub fn finish_mvm_init(&mut self) -> Result<(), String> {
        self.mac = self.read_csr_mac().ok_or_else(|| {
            String::from("AX200 hardware MAC address unavailable in CSR STRAP/OTP")
        })?;

        // Run MVM post-init configuration under nic_lock.
        if !self.nic_lock() {
            return Err(String::from("AX200 nic_lock failed during MVM init"));
        }
        let mvm_res = self.configure_mvm_base();
        self.nic_unlock();
        mvm_res?;

        kprintln!(
            "[wifi] Intel AX200 ALIVE & MVM ready: mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} phy_sku={:#x} tx_ant={:#x} rx_ant={:#x} cdb={} rate_v2={} sec_key_v={} scd_v={}",
            self.mac[0],
            self.mac[1],
            self.mac[2],
            self.mac[3],
            self.mac[4],
            self.mac[5],
            self.phy_sku,
            self.tx_ant,
            self.rx_ant,
            self.has_capa(CAPA_CDB_SUPPORT),
            self.rate_n_flags_v2,
            self.lookup_cmd_ver(DATA_PATH_GROUP, DP_SEC_KEY),
            self.lookup_cmd_ver(DATA_PATH_GROUP, DP_SCD_QUEUE_CONFIG)
        );
        self.enable_rx_msi();
        Ok(())
    }

    fn configure_mvm_base(&mut self) -> Result<(), String> {
        let tx_ant_cmd = (self.tx_ant as u32).to_le_bytes();
        self.send_cmd_sync(LEGACY_GROUP, CMD_TX_ANT_CONFIGURATION, 0, &tx_ant_cmd)?;

        let bt = BtCoexCmd {
            mode: BT_COEX_WIFI.to_le(),
            enabled_modules: 0,
        };
        self.send_cmd_sync(LEGACY_GROUP, CMD_BT_CONFIG, 0, as_bytes(&bt))?;

        let soc = SocConfigCmd {
            flags: SOC_CONFIG_CMD_FLAGS_DISCRETE.to_le(),
            latency: 0,
        };
        self.send_cmd_sync(SYSTEM_GROUP, SYS_SOC_CONFIGURATION, 0, as_bytes(&soc))?;

        if self.has_capa(CAPA_DQA_SUPPORT) {
            let dqa = (CMD_QUEUE_ID as u32).to_le_bytes();
            self.send_cmd_sync(DATA_PATH_GROUP, DP_DQA_ENABLE, 0, &dqa)?;
        }

        let ltr = LtrConfigCmd {
            flags: LTR_CFG_FLAG_FEATURE_ENABLE.to_le(),
            static_long: 0,
            static_short: 0,
            ltr_cfg_values: [0; 4],
            ltr_short_idle_timeout: 0,
        };
        let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_LTR_CONFIG, 0, as_bytes(&ltr));

        if self.has_capa(CAPA_CT_KILL_BY_FW) {
            let temp = TempReportThsCmd {
                num_temps: 0,
                thresholds: [0; 8],
            };
            self.send_cmd_sync(
                PHY_OPS_GROUP,
                PHY_TEMP_REPORTING_THRESHOLDS,
                0,
                as_bytes(&temp),
            )?;
        }

        // CAM (Constantly Awake Mode) for minimal latency and jitter.
        let pwr = DevicePowerCmd {
            flags: 0,
            reserved: 0,
        };
        self.send_cmd_sync(LEGACY_GROUP, CMD_POWER_TABLE, 0, as_bytes(&pwr))?;

        if self.has_capa(CAPA_LAR_SUPPORT) {
            let src = if self.has_api(API_WIFI_MCC_UPDATE) || self.has_capa(CAPA_LAR_MULTI_MCC) {
                MCC_SOURCE_GET_CURRENT
            } else {
                MCC_SOURCE_OLD_FW
            };
            let mcc = MccUpdateCmd {
                mcc: u16::from_be_bytes(*b"ZZ").to_le(),
                source_id: src,
                reserved: 0,
                key: 0,
                reserved2: [0; 5],
            };
            let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_MCC_UPDATE, 0, as_bytes(&mcc));
        }

        let scan_cfg_ver = self.lookup_cmd_ver(LONG_GROUP, CMD_SCAN_CFG);
        let bcast_sta_id = if scan_cfg_ver == FW_CMD_VER_UNKNOWN || scan_cfg_ver < 5 {
            0xFF
        } else {
            0
        };
        let scan_cfg = ScanConfigV5 {
            enable_cam_mode: 0,
            enable_promiscuous_mode: 0,
            bcast_sta_id,
            reserved: 0,
            tx_chains: (self.tx_ant as u32).to_le(),
            rx_chains: (self.rx_ant as u32).to_le(),
        };
        self.send_cmd_sync(LONG_GROUP, CMD_SCAN_CFG, 0, as_bytes(&scan_cfg))?;

        let bf = BeaconFilterCmd { words: [0; 15] };
        self.send_cmd_sync(LEGACY_GROUP, CMD_BEACON_FILTER, 0, as_bytes(&bf))?;
        Ok(())
    }

    fn send_cmd_inner(
        &mut self,
        group: u8,
        opcode: u8,
        version: u8,
        payload: &[u8],
        wait_resp: bool,
    ) -> Result<&[u8], String> {
        let hdr_len = size_of::<CmdHeaderWide>();
        let total = hdr_len + payload.len();
        if total > TX_SLOT_SIZE {
            let mut msg = String::with_capacity(80);
            write_ax200_cmd_err_into(Ax200CmdErrKind::ExceedsSlot(total), group, opcode, &mut msg);
            return Err(msg);
        }

        // Firmware API >= 50 rejects group 0; route legacy commands via LONG_GROUP (1).
        let wire_group = if group == LEGACY_GROUP {
            LONG_GROUP
        } else {
            group
        };

        // Drain any pending completions before checking Q0 slot availability.
        if self.cmd_ring.queued() > 0 || self.cmd_ring.quarantined() > 0 {
            self.poll_hw_internal();
        }
        let idx = self
            .cmd_ring
            .alloc_slot(wire_group, opcode, wait_resp)
            .map_err(String::from)?;
        let slot_phys = self.txq[0].slot_phys(idx);
        {
            let buf = self.txq[0].slot_bytes_mut(idx);
            let hdr = CmdHeaderWide {
                opcode,
                group_id: wire_group,
                idx: idx as u8,
                qid: CMD_QUEUE_ID,
                length: (payload.len() as u16).to_le(),
                reserved: 0,
                version,
            };
            buf[..hdr_len].copy_from_slice(as_bytes(&hdr));
            buf[hdr_len..total].copy_from_slice(payload);
        }

        let desc = self.txq[0].desc_mut(idx);
        *desc = unsafe { core::mem::zeroed() };
        let tb0_len = total.min(FIRST_TB_SIZE);
        desc.tbs[0] = TfhTb {
            tb_len: (tb0_len as u16).to_le(),
            addr: slot_phys.to_le(),
        };
        if total > FIRST_TB_SIZE {
            desc.tbs[1] = TfhTb {
                tb_len: ((total - FIRST_TB_SIZE) as u16).to_le(),
                addr: (slot_phys + FIRST_TB_SIZE as u64).to_le(),
            };
            desc.num_tbs = 2u16.to_le();
        } else {
            desc.num_tbs = 1u16.to_le();
        }

        if wait_resp {
            self.pending_cmd = Some((wire_group, opcode, idx as u8));
            self.pending_cmd_failed = None;
        }

        fence(Ordering::SeqCst);
        let wrptr = ((CMD_QUEUE_ID as u32) << 16) | (self.cmd_ring.cur() as u32);
        w32(self.mmio, HBUS_TARG_WRPTR, wrptr);

        if !wait_resp {
            return Ok(&[]);
        }

        let start = cpu::now_nanos();
        let limit = CMD_TIMEOUT_MS * 1_000_000;
        loop {
            self.poll_hw_internal();
            if let Some(failed) = self.pending_cmd_failed.take() {
                self.pending_cmd = None;
                if failed {
                    let mut msg = String::with_capacity(64);
                    write_ax200_cmd_err_into(
                        Ax200CmdErrKind::Rejected,
                        wire_group,
                        opcode,
                        &mut msg,
                    );
                    return Err(msg);
                }
                return Ok(self.cmd_reply_scratch.as_slice());
            }
            if cpu::now_nanos().saturating_sub(start) >= limit {
                self.pending_cmd = None;
                // Quarantine the timed-out slot so its DMA buffer is never overwritten until
                // firmware delivers its late completion or the device resets.
                self.cmd_ring.quarantine(idx);
                let mut msg = String::with_capacity(64);
                write_ax200_cmd_err_into(Ax200CmdErrKind::TimedOut, wire_group, opcode, &mut msg);
                return Err(msg);
            }
            cpu::busy_wait_us(100);
        }
    }

    fn send_cmd_sync(
        &mut self,
        group: u8,
        opcode: u8,
        version: u8,
        payload: &[u8],
    ) -> Result<&[u8], String> {
        self.send_cmd_inner(group, opcode, version, payload, true)
    }

    fn send_cmd_async(
        &mut self,
        group: u8,
        opcode: u8,
        version: u8,
        payload: &[u8],
    ) -> Result<(), String> {
        self.send_cmd_inner(group, opcode, version, payload, false)
            .map(|_| ())
    }

    // ========================================================================
    // MVM Control Operations (Scan, BSS Bringup, Keys, Teardown)
    // ========================================================================

    pub fn abort_scan_if_active(&mut self) {
        if !self.fw_scan_active {
            return;
        }
        let abort = [0u8; 4];
        let _ = self.send_cmd_sync(LONG_GROUP, CMD_SCAN_ABORT_UMAC, 0, &abort);
        let start = cpu::now_nanos();
        let limit = SCAN_ABORT_TIMEOUT_MS * 1_000_000;
        while self.fw_scan_active && cpu::now_nanos().saturating_sub(start) < limit {
            self.poll_hw_internal();
            cpu::busy_wait_us(200);
        }
        self.fw_scan_active = false;
    }

    pub fn start_scan(&mut self, channels: &[u8]) -> Result<(), String> {
        // Never overlap firmware UMAC scans; cleanly abort any stale/timed-out scan first.
        self.abort_scan_if_active();

        let mut cmd = unsafe { core::mem::zeroed::<ScanReqUmacV14>() };
        cmd.uid = 0;
        cmd.ooc_priority = SCAN_PRIORITY_EXT_6.to_le();

        let bgscan = self.associated;
        let gen_flags = UMAC_SCAN_GEN_V2_PASS_ALL
            | UMAC_SCAN_GEN_V2_NTFY_ITER_COMPLETE
            | UMAC_SCAN_GEN_V2_ADAPTIVE_DWELL
            | UMAC_SCAN_GEN_V2_FORCE_PASSIVE;
        cmd.general_params.flags = gen_flags.to_le();
        cmd.general_params.scan_start_mac_id = 0;
        cmd.general_params.active_dwell = [10, 10];
        cmd.general_params.passive_dwell = [120, 120];
        cmd.general_params.adwell_default_2g = 2;
        cmd.general_params.adwell_default_5g = 8;
        cmd.general_params.adwell_default_social_chn = 10;
        cmd.general_params.adwell_max_budget = if bgscan { 100u16 } else { 300u16 }.to_le();
        cmd.general_params.scan_priority = SCAN_PRIORITY_EXT_6.to_le();
        if bgscan {
            cmd.general_params.max_out_of_time = [120u32.to_le(), 120u32.to_le()];
            cmd.general_params.suspend_time = [120u32.to_le(), 120u32.to_le()];
        }

        cmd.periodic_params.schedule[0].interval = 0;
        cmd.periodic_params.schedule[0].iter_count = 1;

        self.fill_probe_req(&mut cmd.probe_params.preq);

        cmd.channel_params.flags = SCAN_CHANNEL_FLAG_ENABLE_CHAN_ORDER;
        cmd.channel_params.n_aps_override = [10, 2];
        let ext_chan = self.has_api(API_SCAN_EXT_CHAN_VER);
        let max_ch = (self.n_scan_channels as usize).min(67);
        let mut count = 0usize;
        for &ch in channels {
            if count >= max_ch {
                break;
            }
            let Some(freq) = channel_to_freq_mhz(ch) else {
                continue;
            };
            let band = if freq < 5000 { PHY_BAND_24 } else { PHY_BAND_5 };
            let entry = &mut cmd.channel_params.channel_config[count];
            // Passive scan dwell covers DFS channels (e.g., 5 GHz UNII-2e ch 100).
            entry.flags = 0;
            entry.channel_num = ch;
            if ext_chan {
                entry.band = band;
                entry.iter_count = 1;
                entry.iter_interval = 0;
            } else {
                entry.band = 1; // v1 layout puts iter_count in byte 5
                entry.iter_count = 0;
                entry.iter_interval = 0;
            }
            count += 1;
        }
        cmd.channel_params.count = count as u8;

        self.send_cmd_sync(LONG_GROUP, CMD_SCAN_REQ_UMAC, 0, as_bytes(&cmd))?;
        self.fw_scan_active = true;
        Ok(())
    }

    fn fill_probe_req(&self, preq: &mut ScanProbeReq) {
        if let Some(segs) = ax200_build_scan_probe_req_into(
            self.mac,
            self.has_capa(CAPA_DS_PARAM_SET_IE_SUPPORT),
            &mut preq.buf,
        ) {
            preq.mac_header = ScanProbeSegment {
                offset: 0,
                len: segs.mac_header_len.to_le(),
            };
            preq.band_data[0] = ScanProbeSegment {
                offset: segs.band_2g_off.to_le(),
                len: segs.band_2g_len.to_le(),
            };
            preq.band_data[1] = ScanProbeSegment {
                offset: segs.band_5g_off.to_le(),
                len: segs.band_5g_len.to_le(),
            };
            preq.common_data = ScanProbeSegment {
                offset: segs.common_off.to_le(),
                len: 0,
            };
        }
    }

    fn send_phy_context(&mut self, channel: u8, freq_mhz: u16, action: u32) -> Result<(), String> {
        self.send_phy_context_ex(
            channel,
            freq_mhz,
            PHY_CHANNEL_MODE20,
            PHY_VHT_CTRL_POS_1_BELOW,
            1,
            action,
        )
    }

    fn send_phy_context_ex(
        &mut self,
        channel: u8,
        freq_mhz: u16,
        width: u8,
        ctrl_pos: u8,
        rx_chains: u8,
        action: u32,
    ) -> Result<(), String> {
        let is_2g = freq_mhz < 5000;
        let band = if is_2g { PHY_BAND_24 } else { PHY_BAND_5 };
        let lmac_id: u32 = if is_2g || !self.has_capa(CAPA_CDB_SUPPORT) {
            0
        } else {
            1
        };
        let chains = (rx_chains as u32).clamp(1, self.rx_ant.count_ones().clamp(1, 2));
        let use_rlc_v2 = self.lookup_cmd_ver(DATA_PATH_GROUP, DP_RLC_CONFIG) == 2;
        let rxchain_info = if use_rlc_v2 {
            0
        } else {
            ((self.rx_ant as u32) << PHY_RX_CHAIN_VALID_POS)
                | (chains << PHY_RX_CHAIN_CNT_POS)
                | (chains << PHY_RX_CHAIN_MIMO_CNT_POS)
        };

        if self.has_capa(CAPA_ULTRA_HB_CHANNELS) {
            let cmd = PhyContextCmdUhb {
                id_and_color: 0,
                action: action.to_le(),
                channel: (channel as u32).to_le(),
                band,
                width,
                ctrl_pos,
                ci_reserved: 0,
                lmac_id: lmac_id.to_le(),
                rxchain_info: rxchain_info.to_le(),
                dsp_cfg_flags: 0,
                reserved: 0,
            };
            self.send_cmd_sync(LEGACY_GROUP, CMD_PHY_CONTEXT, 0, as_bytes(&cmd))?;
        } else {
            let cmd = PhyContextCmdV1Chan {
                id_and_color: 0,
                action: action.to_le(),
                band,
                channel,
                width,
                ctrl_pos,
                lmac_id: lmac_id.to_le(),
                rxchain_info: rxchain_info.to_le(),
                dsp_cfg_flags: 0,
                reserved: 0,
            };
            self.send_cmd_sync(LEGACY_GROUP, CMD_PHY_CONTEXT, 0, as_bytes(&cmd))?;
        }

        if action != FW_CTXT_ACTION_REMOVE && use_rlc_v2 {
            let rlc = RlcConfigCmd {
                phy_id: 0,
                rx_chain_info: (((self.rx_ant as u32) << PHY_RX_CHAIN_VALID_POS)
                    | (chains << PHY_RX_CHAIN_CNT_POS)
                    | (chains << PHY_RX_CHAIN_MIMO_CNT_POS))
                    .to_le(),
                rlc_reserved: 0,
                chain_a_sad_mode: 0,
                chain_b_sad_mode: 0,
                mac_id: 0,
                sad_reserved: 0,
                flags: 0,
                reserved: [0; 3],
            };
            self.send_cmd_sync(DATA_PATH_GROUP, DP_RLC_CONFIG, 2, as_bytes(&rlc))?;
        }
        Ok(())
    }

    fn build_mac_ctx(
        &self,
        bssid: [u8; 6],
        action: u32,
        assoc: bool,
        aid: u16,
        beacon_interval: u16,
    ) -> MacCtxCmdSta {
        let mut cmd = unsafe { core::mem::zeroed::<MacCtxCmdSta>() };
        cmd.id_and_color = 0;
        cmd.action = action.to_le();
        if action == FW_CTXT_ACTION_REMOVE {
            return cmd;
        }
        cmd.mac_type = FW_MAC_TYPE_BSS_STA.to_le();
        cmd.tsf_id = 0;
        cmd.node_addr = self.mac;
        cmd.bssid_addr = bssid;
        cmd.cck_rates = if self.active_freq_mhz < 5000 {
            0x0Fu32.to_le()
        } else {
            0
        };
        cmd.ofdm_rates = 0x15u32.to_le();
        cmd.short_slot = MAC_FLG_SHORT_SLOT.to_le();
        cmd.filter_flags =
            (MAC_FILTER_ACCEPT_GRP | if !assoc { MAC_FILTER_IN_BEACON } else { 0 }).to_le();
        let mut qos_flags = 0u32;
        if assoc && self.link_config.qos {
            qos_flags |= MAC_QOS_FLG_UPDATE_EDCA;
            if self.link_config.mode != WifiMode::Legacy {
                qos_flags |= MAC_QOS_FLG_TGN;
            }
        }
        cmd.qos_flags = qos_flags.to_le();

        // Standard IEEE 802.11 EDCA parameters mapped to Gen2 FIFOs (BK=0, BE=1, VI=2, VO=3)
        let ac_params: [(u16, u16, u8, u16); 4] = [
            (15, 1023, 7, 0), // BK
            (15, 1023, 3, 0), // BE
            (7, 15, 2, 3008), // VI
            (3, 7, 2, 1504),  // VO
        ];
        for (fifo, &(cw_min, cw_max, aifsn, txop)) in ac_params.iter().enumerate() {
            cmd.ac[fifo] = AcQos {
                cw_min: cw_min.to_le(),
                cw_max: cw_max.to_le(),
                aifsn,
                fifos_mask: 1u8 << fifo,
                edca_txop: txop.to_le(),
            };
        }

        let bi = beacon_interval.max(100) as u32;
        cmd.sta = MacDataSta {
            is_assoc: (if assoc { 1u32 } else { 0u32 }).to_le(),
            dtim_time: 0,
            dtim_tsf: 0,
            bi: bi.to_le(),
            reserved1: 0,
            dtim_interval: bi.to_le(),
            data_policy: 0,
            listen_interval: 10u32.to_le(),
            assoc_id: ((aid & 0x3FFF) as u32).to_le(),
            assoc_beacon_arrive_time: 0,
        };
        cmd
    }

    fn send_binding(&mut self, action: u32) -> Result<(), String> {
        let lmac_id: u32 = if self.active_freq_mhz < 5000 || !self.has_capa(CAPA_CDB_SUPPORT) {
            0
        } else {
            1
        };
        let cmd = BindingCmd {
            id_and_color: 0,
            action: action.to_le(),
            macs: [0, FW_CTXT_INVALID.to_le(), FW_CTXT_INVALID.to_le()],
            phy: 0,
            lmac_id: lmac_id.to_le(),
        };
        let resp = self.send_cmd_sync(LEGACY_GROUP, CMD_BINDING_CONTEXT, 0, as_bytes(&cmd))?;
        if resp.len() >= 4 {
            let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
            if status != 0 {
                let mut msg = String::with_capacity(56);
                write_ax200_dec_status_err_into(
                    "AX200 BINDING_CONTEXT failed status=",
                    status,
                    &mut msg,
                );
                return Err(msg);
            }
        }
        Ok(())
    }

    fn send_add_sta(
        &mut self,
        bssid: [u8; 6],
        update: bool,
        aid: u16,
        link: Option<AssocLinkConfig>,
    ) -> Result<(), String> {
        let mut cmd = unsafe { core::mem::zeroed::<AddStaCmd>() };
        cmd.sta_id = AP_STA_ID;
        cmd.station_type = STA_TYPE_LINK;
        cmd.mac_id_n_color = 0;
        if !update {
            cmd.addr = bssid;
        }
        cmd.add_modify = u8::from(update);
        cmd.assoc_id = (aid & 0x3FFF).to_le();
        let mut flg_msk = STA_FLG_FAT_EN_MSK | STA_FLG_MIMO_EN_MSK;
        let mut flg = STA_FLG_FAT_EN_20MHZ | STA_FLG_MIMO_EN_SISO;
        if let Some(link) = link
            && link.mode != WifiMode::Legacy
        {
            flg_msk |= STA_FLG_MAX_AGG_SIZE_MSK | STA_FLG_AGG_MPDU_DENS_MSK;
            if self.rx_ant.count_ones() >= 2
                && self.tx_ant.count_ones() >= 2
                && link.peer_supports_mimo2()
            {
                flg |= STA_FLG_MIMO_EN_MIMO2;
            }
            flg |= match link.width {
                ChannelWidth::Mhz80 => STA_FLG_FAT_EN_80MHZ,
                ChannelWidth::Mhz40 => STA_FLG_FAT_EN_40MHZ,
                ChannelWidth::Mhz20 => STA_FLG_FAT_EN_20MHZ,
            };
            let agg = (link.max_ampdu_exp as u32).min(7);
            flg |= agg << STA_FLG_MAX_AGG_SIZE_SHIFT;
            flg |= ((link.min_mpdu_spacing as u32) & 0x07) << STA_FLG_AGG_MPDU_DENS_SHIFT;
        }
        cmd.station_flags_msk = flg_msk.to_le();
        cmd.station_flags = flg.to_le();
        let resp = self.send_cmd_sync(LEGACY_GROUP, CMD_ADD_STA, 0, as_bytes(&cmd))?;
        if resp.len() >= 4 {
            let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
            if (status & ADD_STA_STATUS_MASK) != ADD_STA_SUCCESS {
                let mut msg = String::with_capacity(48);
                write_ax200_hex_status_err_into("AX200 ADD_STA failed status=", status, &mut msg);
                return Err(msg);
            }
        }
        Ok(())
    }

    fn enable_mgmt_txq(&mut self) -> Result<(), String> {
        self.txq[1].reset();
        self.tx_ring.reset();
        let scd_ver = self.lookup_cmd_ver(DATA_PATH_GROUP, DP_SCD_QUEUE_CONFIG);
        let resp = if scd_ver != 0 && scd_ver != FW_CMD_VER_UNKNOWN {
            let cmd = ScdQueueCfgV3Add {
                operation: SCD_QUEUE_ADD.to_le(),
                sta_mask: (1u32 << AP_STA_ID).to_le(),
                tid: MGMT_TID,
                reserved: [0; 3],
                flags: 0,
                cb_size: (TFD_QUEUE_CB_SIZE_256 as u32).to_le(),
                bc_dram_addr: self.txq[1].bc_tbl_phys.to_le(),
                tfdq_dram_addr: self.txq[1].desc_phys.to_le(),
            };
            self.send_cmd_sync(DATA_PATH_GROUP, DP_SCD_QUEUE_CONFIG, 0, as_bytes(&cmd))?
        } else {
            let cmd = TxQueueCfgV0 {
                sta_id: AP_STA_ID,
                tid: MGMT_TID,
                flags: TX_QUEUE_CFG_ENABLE_QUEUE.to_le(),
                cb_size: (TFD_QUEUE_CB_SIZE_256 as u32).to_le(),
                byte_cnt_addr: self.txq[1].bc_tbl_phys.to_le(),
                tfdq_addr: self.txq[1].desc_phys.to_le(),
            };
            self.send_cmd_sync(LEGACY_GROUP, CMD_SCD_QUEUE_CFG_LEGACY, 0, as_bytes(&cmd))?
        };
        if resp.len() >= size_of::<TxQueueCfgRsp>() {
            let fw_qid = u16::from_le_bytes([resp[0], resp[1]]);
            if fw_qid != MGMT_DATA_QUEUE_ID as u16 {
                let mut msg = String::with_capacity(64);
                write_ax200_dec_status_err_into(
                    "AX200 SCD_QUEUE_CONFIG returned unexpected qid=",
                    u32::from(fw_qid),
                    &mut msg,
                );
                return Err(msg);
            }
        }
        self.mgmt_txq_active = true;
        Ok(())
    }

    fn disable_mgmt_txq(&mut self) {
        if !self.mgmt_txq_active {
            return;
        }
        let scd_ver = self.lookup_cmd_ver(DATA_PATH_GROUP, DP_SCD_QUEUE_CONFIG);
        if scd_ver != 0 && scd_ver != FW_CMD_VER_UNKNOWN {
            let cmd = ScdQueueCfgV3Remove {
                operation: SCD_QUEUE_REMOVE.to_le(),
                sta_mask: (1u32 << AP_STA_ID).to_le(),
                tid: MGMT_TID,
                reserved: [0; 27],
            };
            let _ = self.send_cmd_sync(DATA_PATH_GROUP, DP_SCD_QUEUE_CONFIG, 0, as_bytes(&cmd));
        } else {
            let cmd = TxQueueCfgV0 {
                sta_id: AP_STA_ID,
                tid: MGMT_TID,
                flags: 0,
                cb_size: 0,
                byte_cnt_addr: 0,
                tfdq_addr: 0,
            };
            let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_SCD_QUEUE_CFG_LEGACY, 0, as_bytes(&cmd));
        }
        self.txq[1].reset();
        self.tx_ring.reset();
        self.mgmt_txq_active = false;
    }

    pub fn tune_and_prepare_bss(
        &mut self,
        bssid: [u8; 6],
        channel: u8,
        freq_mhz: u16,
        beacon_interval: u16,
    ) -> Result<(), String> {
        self.abort_scan_if_active();
        if self.has_active_bss() {
            self.teardown_bss();
        }
        self.active_bssid = bssid;
        self.active_channel = channel;
        self.active_freq_mhz = freq_mhz;
        self.active_beacon_interval = beacon_interval.max(100);

        let setup = (|| -> Result<(), String> {
            self.send_phy_context(channel, freq_mhz, FW_CTXT_ACTION_ADD)?;
            self.phy_active = true;

            let mac_cmd = self.build_mac_ctx(bssid, FW_CTXT_ACTION_ADD, false, 0, beacon_interval);
            self.send_cmd_sync(LEGACY_GROUP, CMD_MAC_CONTEXT, 0, as_bytes(&mac_cmd))?;
            self.mac_active = true;

            self.send_binding(FW_CTXT_ACTION_ADD)?;
            self.binding_active = true;

            self.send_add_sta(bssid, false, 0, None)?;
            self.sta_active = true;

            self.enable_mgmt_txq()?;

            // Protect auth/assoc/4-way handshake from firmware off-channel drift.
            let duration_tu = (self.active_beacon_interval as u32)
                .saturating_mul(9)
                .clamp(900, 3000);
            let sp = SessionProtCmd {
                id_and_color: 0,
                action: FW_CTXT_ACTION_ADD.to_le(),
                conf_id: SESSION_PROTECT_CONF_ASSOC.to_le(),
                duration_tu: duration_tu.to_le(),
                repetition_count: 0,
                interval: 0,
            };
            self.send_cmd_sync(MAC_CONF_GROUP, MAC_SESSION_PROTECTION, 0, as_bytes(&sp))?;
            self.session_prot_active = true;
            Ok(())
        })();

        if let Err(err) = setup {
            self.teardown_bss();
            return Err(err);
        }
        Ok(())
    }

    pub fn configure_associated(
        &mut self,
        bssid: [u8; 6],
        aid: u16,
        beacon_interval: u16,
        link: AssocLinkConfig,
    ) -> Result<(), String> {
        if !self.sta_active || !self.mac_active {
            return Err(String::from(
                "AX200 configure_associated called without active BSS context",
            ));
        }
        self.active_bssid = bssid;
        self.active_beacon_interval = beacon_interval.max(100);
        self.link_config = link;

        let local_mimo = self.rx_ant.count_ones() >= 2 && self.tx_ant.count_ones() >= 2;
        if link.mode != WifiMode::Legacy {
            let (phy_width, ctrl_pos) = match link.width {
                ChannelWidth::Mhz80 => (
                    PHY_CHANNEL_MODE80,
                    vht_ctrl_pos_for_center(self.active_channel, link.vht_center_chan),
                ),
                ChannelWidth::Mhz40 => (
                    PHY_CHANNEL_MODE40,
                    match link.secondary_channel {
                        SecondaryChannel::Below => PHY_VHT_CTRL_POS_1_ABOVE,
                        _ => PHY_VHT_CTRL_POS_1_BELOW,
                    },
                ),
                ChannelWidth::Mhz20 => (PHY_CHANNEL_MODE20, PHY_VHT_CTRL_POS_1_BELOW),
            };
            let rx_chains = if local_mimo { 2 } else { 1 };
            self.send_phy_context_ex(
                self.active_channel,
                self.active_freq_mhz,
                phy_width,
                ctrl_pos,
                rx_chains,
                FW_CTXT_ACTION_MODIFY,
            )?;
        }

        self.send_add_sta(bssid, true, aid, Some(link))?;

        let mac_cmd = self.build_mac_ctx(bssid, FW_CTXT_ACTION_MODIFY, true, aid, beacon_interval);
        self.send_cmd_sync(LEGACY_GROUP, CMD_MAC_CONTEXT, 0, as_bytes(&mac_cmd))?;

        if !self.has_api(API_SMART_FIFO_OFFLOAD) {
            let mut sf = unsafe { core::mem::zeroed::<SfCfgCmd>() };
            sf.state = SF_FULL_ON.to_le();
            sf.watermark = [SF_W_MARK_SCAN.to_le(), SF_W_MARK_LEGACY.to_le()];
            sf.long_delay_timeouts = [[SF_LONG_DELAY_AGING_TIMER.to_le(); 2]; 5];
            sf.full_on_timeouts = [
                [2016u32.to_le(), 320u32.to_le()],
                [2016u32.to_le(), 320u32.to_le()],
                [10016u32.to_le(), 2016u32.to_le()],
                [2016u32.to_le(), 320u32.to_le()],
                [2016u32.to_le(), 320u32.to_le()],
            ];
            let _ = self.send_cmd_async(LEGACY_GROUP, CMD_SF_CFG, 0, as_bytes(&sf));
        }

        // Allow broadcast/multicast reception (ARP, DHCP, LAN discovery) from the AP.
        let mcast = McastFilterCmd {
            filter_own: 1,
            port_id: 0,
            count: 0,
            pass_all: 1,
            bssid,
            reserved: [0; 2],
        };
        let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_MCAST_FILTER, 0, as_bytes(&mcast));

        self.send_tlc_config(link, local_mimo);
        self.link_speed_mbps = link.max_phy_mbps(self.tx_ant.count_ones().clamp(1, 2) as u8);
        self.associated = true;
        kprintln!(
            "[wifi] AX200 link configured: mode={} width={}MHz qos={} mimo={} peak={}Mbps",
            link.mode.as_str(),
            link.width.mhz(),
            link.qos,
            local_mimo && link.peer_supports_mimo2(),
            self.link_speed_mbps
        );
        Ok(())
    }

    fn send_tlc_config(&mut self, link: AssocLinkConfig, local_mimo: bool) {
        let max_ch_width = match link.width {
            ChannelWidth::Mhz80 => TLC_MNG_CH_WIDTH_80MHZ,
            ChannelWidth::Mhz40 => TLC_MNG_CH_WIDTH_40MHZ,
            ChannelWidth::Mhz20 => TLC_MNG_CH_WIDTH_20MHZ,
        };
        let mode = match link.mode {
            WifiMode::Vht => TLC_MNG_MODE_VHT,
            WifiMode::Ht => TLC_MNG_MODE_HT,
            WifiMode::Legacy => TLC_MNG_MODE_NON_HT,
        };
        let mut chains = 0u8;
        if (self.tx_ant & 0x01) != 0 {
            chains |= TLC_MNG_CHAIN_A_MSK;
        }
        if link.mode != WifiMode::Legacy && local_mimo && (self.tx_ant & 0x02) != 0 {
            chains |= TLC_MNG_CHAIN_B_MSK;
        }
        if chains == 0 {
            chains = TLC_MNG_CHAIN_A_MSK;
        }
        let mut sgi = 0u8;
        if link.mode != WifiMode::Legacy {
            if link.sgi_20 {
                sgi |= 1 << TLC_MNG_CH_WIDTH_20MHZ;
            }
            if link.sgi_40 {
                sgi |= 1 << TLC_MNG_CH_WIDTH_40MHZ;
            }
            if link.sgi_80 {
                sgi |= 1 << TLC_MNG_CH_WIDTH_80MHZ;
            }
        }
        let mut flags = 0u16;
        if self.tx_ant.count_ones() >= 2 && link.rx_stbc {
            flags |= TLC_MNG_CFG_FLAGS_STBC_MSK;
        }
        if link.mode != WifiMode::Legacy && link.rx_ldpc {
            flags |= TLC_MNG_CFG_FLAGS_LDPC_MSK;
        }
        let is_20mhz = link.width == ChannelWidth::Mhz20;
        let (nss1_rates, nss2_rates) = match link.mode {
            WifiMode::Vht => (
                vht_mcs_mask_for_nss(link.vht_rx_mcs_map, 1, is_20mhz),
                if local_mimo {
                    vht_mcs_mask_for_nss(link.vht_rx_mcs_map, 2, is_20mhz)
                } else {
                    0
                },
            ),
            WifiMode::Ht => (
                link.ht_rx_mcs[0] as u16,
                if local_mimo {
                    link.ht_rx_mcs[1] as u16
                } else {
                    0
                },
            ),
            WifiMode::Legacy => (0, 0),
        };
        let max_mpdu_len: u16 = match link.mode {
            WifiMode::Vht => 3895,
            WifiMode::Ht => 3839,
            WifiMode::Legacy => 2346,
        };
        let tlc_ver = self.lookup_cmd_ver(DATA_PATH_GROUP, DP_TLC_MNG_CONFIG);
        if tlc_ver != FW_CMD_VER_UNKNOWN && tlc_ver < 4 {
            let mut tlc = unsafe { core::mem::zeroed::<TlcConfigCmdV3>() };
            tlc.sta_id = AP_STA_ID;
            tlc.max_ch_width = max_ch_width;
            tlc.mode = mode;
            tlc.chains = chains;
            tlc.amsdu = u8::from(link.mode != WifiMode::Legacy);
            tlc.flags = flags.to_le();
            tlc.non_ht_rates = link.non_ht_rates.to_le();
            tlc.ht_rates[0][0] = nss1_rates.to_le();
            tlc.ht_rates[1][0] = nss2_rates.to_le();
            tlc.max_mpdu_len = max_mpdu_len.to_le();
            tlc.sgi_ch_width_supp = sgi;
            let _ = self.send_cmd_async(DATA_PATH_GROUP, DP_TLC_MNG_CONFIG, 0, as_bytes(&tlc));
        } else {
            let mut tlc = unsafe { core::mem::zeroed::<TlcConfigCmdV4>() };
            tlc.sta_id = AP_STA_ID;
            tlc.max_ch_width = max_ch_width;
            tlc.mode = mode;
            tlc.chains = chains;
            tlc.sgi_ch_width_supp = sgi;
            tlc.flags = flags.to_le();
            tlc.non_ht_rates = link.non_ht_rates.to_le();
            tlc.ht_rates[0][0] = nss1_rates.to_le();
            tlc.ht_rates[1][0] = nss2_rates.to_le();
            tlc.max_mpdu_len = max_mpdu_len.to_le();
            let _ = self.send_cmd_async(DATA_PATH_GROUP, DP_TLC_MNG_CONFIG, 0, as_bytes(&tlc));
        }
    }

    fn uses_sec_key_cmd(&self) -> bool {
        let ver = self.lookup_cmd_ver(DATA_PATH_GROUP, DP_SEC_KEY);
        ver != 0 && ver != FW_CMD_VER_UNKNOWN
    }

    pub fn install_pairwise_key(&mut self, tk: [u8; 16]) -> Result<(), String> {
        if !self.sta_active {
            return Err(String::from(
                "AX200 install_pairwise_key without active STA",
            ));
        }
        // On Gen2 (22000 / AX200), firmware owns TX CCMP PN incrementing and IV insertion
        // starting from tx_seq=0 (verified against OpenBSD if_iwx.c iwx_tx / Linux iwlwifi).
        if self.uses_sec_key_cmd() {
            let mut cmd = unsafe { core::mem::zeroed::<SecKeyCmd>() };
            cmd.action = FW_CTXT_ACTION_ADD.to_le();
            cmd.sta_mask = (1u32 << AP_STA_ID).to_le();
            cmd.key_id = 0;
            cmd.key_flags = SEC_KEY_FLAG_CIPHER_CCMP.to_le();
            cmd.key[..16].copy_from_slice(&tk);
            let resp = self.send_cmd_sync(DATA_PATH_GROUP, DP_SEC_KEY, 0, as_bytes(&cmd))?;
            if resp.len() >= 4 {
                let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
                if status != 0 {
                    let mut msg = String::with_capacity(56);
                    write_ax200_hex_status_err_into(
                        "AX200 SEC_KEY_CMD (PTK) failed status=",
                        status,
                        &mut msg,
                    );
                    return Err(msg);
                }
            }
        } else {
            let mut cmd = unsafe { core::mem::zeroed::<AddStaKeyCmd>() };
            cmd.sta_id = AP_STA_ID;
            cmd.key_offset = 0;
            cmd.key_flags = (STA_KEY_FLG_CCM | STA_KEY_FLG_WEP_KEY_MAP).to_le();
            cmd.key[..16].copy_from_slice(&tk);
            let resp = self.send_cmd_sync(LEGACY_GROUP, CMD_ADD_STA_KEY, 0, as_bytes(&cmd))?;
            if resp.len() < 4 {
                let mut msg = String::with_capacity(56);
                write_ax200_truncated_key_rsp_err_into("PTK", resp.len(), &mut msg);
                return Err(msg);
            }
            let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
            if (status & ADD_STA_STATUS_MASK) != ADD_STA_SUCCESS {
                let mut msg = String::with_capacity(56);
                write_ax200_hex_status_err_into(
                    "AX200 ADD_STA_KEY (PTK) failed status=",
                    status,
                    &mut msg,
                );
                return Err(msg);
            }
        }
        self.ccmp_replay.install_ptk();
        Ok(())
    }

    pub fn install_group_key(
        &mut self,
        key_id: u8,
        gtk: [u8; 16],
        rsc: [u8; 6],
    ) -> Result<(), String> {
        if !self.sta_active {
            return Err(String::from("AX200 install_group_key without active STA"));
        }
        let kid = key_id & 3;
        let rx_seq_u64 = u64::from_le_bytes([rsc[0], rsc[1], rsc[2], rsc[3], rsc[4], rsc[5], 0, 0]);
        if self.uses_sec_key_cmd() {
            let mut cmd = unsafe { core::mem::zeroed::<SecKeyCmd>() };
            cmd.action = FW_CTXT_ACTION_ADD.to_le();
            cmd.sta_mask = (1u32 << AP_STA_ID).to_le();
            cmd.key_id = (kid as u32).to_le();
            cmd.key_flags = (SEC_KEY_FLAG_CIPHER_CCMP | SEC_KEY_FLAG_MCAST_KEY).to_le();
            cmd.key[..16].copy_from_slice(&gtk);
            cmd.rx_seq = rx_seq_u64.to_le();
            let resp = self.send_cmd_sync(DATA_PATH_GROUP, DP_SEC_KEY, 0, as_bytes(&cmd))?;
            if resp.len() >= 4 {
                let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
                if status != 0 {
                    let mut msg = String::with_capacity(56);
                    write_ax200_hex_status_err_into(
                        "AX200 SEC_KEY_CMD (GTK) failed status=",
                        status,
                        &mut msg,
                    );
                    return Err(msg);
                }
            }
        } else {
            let mut cmd = unsafe { core::mem::zeroed::<AddStaKeyCmd>() };
            cmd.sta_id = AP_STA_ID;
            cmd.key_offset = 1;
            let kid_bits = ((kid as u16) << STA_KEY_FLG_KEYID_POS) & STA_KEY_FLG_KEYID_MSK;
            cmd.key_flags =
                (STA_KEY_FLG_CCM | STA_KEY_FLG_WEP_KEY_MAP | STA_KEY_MULTICAST | kid_bits).to_le();
            cmd.key[..16].copy_from_slice(&gtk);
            let resp = self.send_cmd_sync(LEGACY_GROUP, CMD_ADD_STA_KEY, 0, as_bytes(&cmd))?;
            if resp.len() < 4 {
                let mut msg = String::with_capacity(56);
                write_ax200_truncated_key_rsp_err_into("GTK", resp.len(), &mut msg);
                return Err(msg);
            }
            let status = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
            if (status & ADD_STA_STATUS_MASK) != ADD_STA_SUCCESS {
                let mut msg = String::with_capacity(56);
                write_ax200_hex_status_err_into(
                    "AX200 ADD_STA_KEY (GTK) failed status=",
                    status,
                    &mut msg,
                );
                return Err(msg);
            }
        }
        self.ccmp_replay.install_gtk(kid, rsc);
        Ok(())
    }

    pub fn clear_keys(&mut self) {
        if self.sta_active
            && (self.ccmp_replay.is_ptk_installed() || self.ccmp_replay.is_gtk_installed())
        {
            if self.uses_sec_key_cmd() {
                if self.ccmp_replay.is_ptk_installed() {
                    let mut cmd = unsafe { core::mem::zeroed::<SecKeyCmd>() };
                    cmd.action = FW_CTXT_ACTION_REMOVE.to_le();
                    cmd.sta_mask = (1u32 << AP_STA_ID).to_le();
                    cmd.key_id = 0;
                    cmd.key_flags = SEC_KEY_FLAG_CIPHER_CCMP.to_le();
                    let _ = self.send_cmd_async(DATA_PATH_GROUP, DP_SEC_KEY, 0, as_bytes(&cmd));
                }
                for kid in 0u8..4 {
                    if self.ccmp_replay.is_gtk_key_id_installed(kid) {
                        let mut cmd = unsafe { core::mem::zeroed::<SecKeyCmd>() };
                        cmd.action = FW_CTXT_ACTION_REMOVE.to_le();
                        cmd.sta_mask = (1u32 << AP_STA_ID).to_le();
                        cmd.key_id = (kid as u32).to_le();
                        cmd.key_flags = (SEC_KEY_FLAG_CIPHER_CCMP | SEC_KEY_FLAG_MCAST_KEY).to_le();
                        let _ = self.send_cmd_async(DATA_PATH_GROUP, DP_SEC_KEY, 0, as_bytes(&cmd));
                    }
                }
            } else {
                for offset in [0u8, 1u8] {
                    let mut cmd = unsafe { core::mem::zeroed::<AddStaKeyCmd>() };
                    cmd.sta_id = AP_STA_ID;
                    cmd.key_offset = offset;
                    cmd.key_flags =
                        (STA_KEY_NOT_VALID | STA_KEY_FLG_NO_ENC | STA_KEY_FLG_WEP_KEY_MAP).to_le();
                    let _ = self.send_cmd_async(LEGACY_GROUP, CMD_ADD_STA_KEY, 0, as_bytes(&cmd));
                }
            }
        }
        self.ccmp_replay.clear();
    }

    pub fn teardown_bss(&mut self) {
        self.clear_keys();

        if self.session_prot_active {
            let sp = SessionProtCmd {
                id_and_color: 0,
                action: FW_CTXT_ACTION_REMOVE.to_le(),
                conf_id: SESSION_PROTECT_CONF_ASSOC.to_le(),
                duration_tu: 0,
                repetition_count: 0,
                interval: 0,
            };
            let _ = self.send_cmd_sync(MAC_CONF_GROUP, MAC_SESSION_PROTECTION, 0, as_bytes(&sp));
            self.session_prot_active = false;
        }

        if self.associated {
            if !self.has_api(API_SMART_FIFO_OFFLOAD) {
                let mut sf = unsafe { core::mem::zeroed::<SfCfgCmd>() };
                sf.state = SF_INIT_OFF.to_le();
                let _ = self.send_cmd_async(LEGACY_GROUP, CMD_SF_CFG, 0, as_bytes(&sf));
            }
            if self.mac_active {
                let mac_cmd = self.build_mac_ctx(
                    self.active_bssid,
                    FW_CTXT_ACTION_MODIFY,
                    false,
                    0,
                    self.active_beacon_interval,
                );
                let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_MAC_CONTEXT, 0, as_bytes(&mac_cmd));
            }
            self.associated = false;
        }
        self.link_config = AssocLinkConfig::default();
        self.link_speed_mbps = 0;

        if self.sta_active {
            let flush = TxPathFlushCmd {
                sta_id: (AP_STA_ID as u32).to_le(),
                tid_mask: 0xFFFFu16.to_le(),
                reserved: 0,
            };
            let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_TXPATH_FLUSH, 0, as_bytes(&flush));
            self.disable_mgmt_txq();

            let rm = RemoveStaCmd {
                sta_id: AP_STA_ID,
                reserved: [0; 3],
            };
            let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_REMOVE_STA, 0, as_bytes(&rm));
            self.sta_active = false;
        } else if self.mgmt_txq_active {
            self.disable_mgmt_txq();
        }

        if self.binding_active {
            let _ = self.send_binding(FW_CTXT_ACTION_REMOVE);
            self.binding_active = false;
        }

        if self.mac_active {
            let mac_cmd =
                self.build_mac_ctx(self.active_bssid, FW_CTXT_ACTION_REMOVE, false, 0, 100);
            let _ = self.send_cmd_sync(LEGACY_GROUP, CMD_MAC_CONTEXT, 0, as_bytes(&mac_cmd));
            self.mac_active = false;
        }

        if self.phy_active {
            let _ = self.send_phy_context(
                self.active_channel,
                self.active_freq_mhz,
                FW_CTXT_ACTION_REMOVE,
            );
            self.phy_active = false;
        }
    }

    // ========================================================================
    // Frame Transmit Path (Management, EAPOL, and Data Frames)
    // ========================================================================

    fn legacy_basic_rate(&self) -> u32 {
        let is_5g = self.active_freq_mhz >= 5000;
        if self.rate_n_flags_v2 {
            if is_5g {
                RATE_MCS_ANT_A_MSK | RATE_MCS_LEGACY_OFDM_MSK_V2
            } else {
                RATE_MCS_ANT_A_MSK | RATE_MCS_CCK_MSK_V2
            }
        } else if is_5g {
            RATE_MCS_ANT_A_MSK | 0x0D // 6 Mbps OFDM PLCP
        } else {
            RATE_MCS_ANT_A_MSK | RATE_MCS_CCK_MSK_V1 | 10 // 1 Mbps CCK PLCP
        }
    }

    fn send_80211_frame(&mut self, frame: &[u8], flags: u32, rate_n_flags: u32) -> bool {
        if !self.mgmt_txq_active || frame.len() < 24 {
            return false;
        }
        // Drain completed TX slots if ring is approaching capacity.
        if !self.tx_ring.has_space(16) {
            self.poll_hw_internal();
            if !self.tx_ring.has_space(4) {
                self.tx_errors = self.tx_errors.saturating_add(1);
                return false;
            }
        }

        let fc = u16::from_le_bytes([frame[0], frame[1]]);
        let hdr_len = if (fc & 0x000C) == FC_TYPE_DATA && (fc & FC_SUBTYPE_QOS_DATA) != 0 {
            26usize
        } else {
            24usize
        };
        if frame.len() < hdr_len {
            return false;
        }
        let pad = (4 - (hdr_len & 3)) & 3;
        let payload_len = frame.len() - hdr_len;
        let prefix_len = size_of::<CmdHeader>() + size_of::<TxCmdGen2>() + hdr_len + pad;
        if prefix_len + payload_len > TX_SLOT_SIZE {
            return false;
        }

        let Ok(idx) = self.tx_ring.enqueue() else {
            self.tx_errors = self.tx_errors.saturating_add(1);
            return false;
        };
        let slot_phys = self.txq[1].slot_phys(idx);
        let mut offload_assist = tx_cmd_offld_mh_size((hdr_len / 2) as u16);
        if pad != 0 {
            offload_assist |= TX_CMD_OFFLD_PAD;
        }

        {
            let buf = self.txq[1].slot_bytes_mut(idx);
            let cmd_hdr = CmdHeader {
                code: CMD_TX,
                flags: 0,
                idx: idx as u8,
                qid: MGMT_DATA_QUEUE_ID,
            };
            // Gen2 hardware maintains the CCMP transmit PN counter and inserts the 8-byte IV
            // internally when TX_FLAGS_ENCRYPT_DIS is clear, so pn_low/pn_high stay 0.
            let tx_cmd = TxCmdGen2 {
                len: (frame.len() as u16).to_le(),
                offload_assist: offload_assist.to_le(),
                flags: flags.to_le(),
                pn_low: 0,
                pn_high: 0,
                aux_info: 0,
                rate_n_flags: rate_n_flags.to_le(),
            };
            buf[0..4].copy_from_slice(as_bytes(&cmd_hdr));
            buf[4..24].copy_from_slice(as_bytes(&tx_cmd));
            buf[24..24 + hdr_len].copy_from_slice(&frame[..hdr_len]);
            if pad > 0 {
                buf[24 + hdr_len..prefix_len].fill(0);
            }
            if payload_len > 0 {
                buf[prefix_len..prefix_len + payload_len].copy_from_slice(&frame[hdr_len..]);
            }
        }

        let desc = self.txq[1].desc_mut(idx);
        *desc = unsafe { core::mem::zeroed() };
        desc.tbs[0] = TfhTb {
            tb_len: (FIRST_TB_SIZE as u16).to_le(),
            addr: slot_phys.to_le(),
        };
        desc.tbs[1] = TfhTb {
            tb_len: ((prefix_len - FIRST_TB_SIZE) as u16).to_le(),
            addr: (slot_phys + FIRST_TB_SIZE as u64).to_le(),
        };
        let num_tbs: u16 = if payload_len > 0 {
            desc.tbs[2] = TfhTb {
                tb_len: (payload_len as u16).to_le(),
                addr: (slot_phys + prefix_len as u64).to_le(),
            };
            3
        } else {
            2
        };
        desc.num_tbs = num_tbs.to_le();

        self.txq[1].update_byte_cnt(idx, frame.len() as u16, num_tbs);
        fence(Ordering::SeqCst);

        let wrptr = ((MGMT_DATA_QUEUE_ID as u32) << 16) | (self.tx_ring.cur() as u32);
        w32(self.mmio, HBUS_TARG_WRPTR, wrptr);
        self.tx_packets = self.tx_packets.saturating_add(1);
        true
    }

    pub fn send_mgmt(&mut self, frame: &[u8]) -> Result<(), String> {
        let rate = self.legacy_basic_rate();
        if self.send_80211_frame(frame, TX_FLAGS_CMD_RATE | TX_FLAGS_ENCRYPT_DIS, rate) {
            Ok(())
        } else {
            Err(String::from("AX200 management frame transmit failed"))
        }
    }

    pub fn send_eapol(
        &mut self,
        dst_mac: [u8; 6],
        payload: &[u8],
        protected: bool,
    ) -> Result<(), String> {
        if protected && !self.ccmp_replay.is_ptk_installed() {
            return Err(String::from("AX200 refused protected EAPOL TX without PTK"));
        }
        let seq = self.next_tx_seq();
        let mut scratch = core::mem::take(&mut self.tx_frame_scratch);
        if scratch.len() < TX_SLOT_SIZE {
            scratch.resize(TX_SLOT_SIZE, 0);
        }
        let enc_len = encap_eapol_to_80211_into(
            self.active_bssid,
            dst_mac,
            self.mac,
            payload,
            seq,
            protected,
            &mut scratch,
        );
        let res = if let Some(frame_len) = enc_len {
            let rate = self.legacy_basic_rate();
            let mut flags = TX_FLAGS_HIGH_PRI | TX_FLAGS_CMD_RATE;
            if !protected {
                flags |= TX_FLAGS_ENCRYPT_DIS;
            }
            if self.send_80211_frame(&scratch[..frame_len], flags, rate) {
                Ok(())
            } else {
                Err(String::from("AX200 EAPOL frame transmit failed"))
            }
        } else {
            Err(String::from("AX200 EAPOL 802.11 encapsulation failed"))
        };
        self.tx_frame_scratch = scratch;
        res
    }

    pub fn send_eth_frame(&mut self, eth_frame: &[u8], protected: bool) -> bool {
        if !self.associated {
            return false;
        }
        if protected && !self.ccmp_replay.is_ptk_installed() {
            return false;
        }
        let seq = self.next_tx_seq();
        let qos_tid = self.link_config.qos.then_some(0u8);
        let mut scratch = core::mem::take(&mut self.tx_frame_scratch);
        if scratch.len() < TX_SLOT_SIZE {
            scratch.resize(TX_SLOT_SIZE, 0);
        }
        let sent = if let Some(frame_len) = encap_eth_to_80211_into(
            self.active_bssid,
            eth_frame,
            seq,
            qos_tid,
            protected,
            &mut scratch,
        ) {
            let flags = if protected { 0 } else { TX_FLAGS_ENCRYPT_DIS };
            self.send_80211_frame(&scratch[..frame_len], flags, 0)
        } else {
            false
        };
        self.tx_frame_scratch = scratch;
        sent
    }

    fn next_tx_seq(&mut self) -> u16 {
        let s = self.tx_seq;
        self.tx_seq = ax200_next_tx_seq(s);
        s
    }

    // ========================================================================
    // Hardware Polling, RX Ring Processing & Hardware CCMP Decrypt
    // ========================================================================

    pub fn poll_events(&mut self, out: &mut Vec<WifiRxEvent>) {
        self.poll_hw_internal();
        while let Some(ev) = self.deferred_events.pop_front() {
            out.push(ev);
        }
    }

    fn push_event(&mut self, ev: WifiRxEvent) {
        if self.deferred_events.len() < MAX_DEFERRED_EVENTS {
            self.deferred_events.push_back(ev);
        }
    }

    fn poll_hw_internal(&mut self) {
        let csr_int = r32(self.mmio, CSR_INT);
        if ax200_csr_int_valid(csr_int) {
            w32(self.mmio, CSR_INT, csr_int);
            if (csr_int & CSR_INT_BIT_ALIVE) != 0 {
                self.prime_rx_ring_after_alive();
            }
            if (csr_int & (CSR_INT_BIT_HW_ERR | CSR_INT_BIT_SW_ERR)) != 0 {
                kprintln!(
                    "[wifi] AX200 firmware error interrupt csr_int={:#x}",
                    csr_int
                );
                let mut msg = String::with_capacity(56);
                write_ax200_hex_status_err_into(
                    "AX200 firmware error interrupt csr_int=",
                    csr_int,
                    &mut msg,
                );
                self.push_event(WifiRxEvent::HwError(msg));
            }
            if (csr_int & CSR_INT_BIT_RF_KILL) != 0 {
                let blocked =
                    (r32(self.mmio, CSR_GP_CNTRL) & CSR_GP_CNTRL_REG_FLAG_HW_RF_KILL_SW) == 0;
                let view = self.irq_reg_view(false);
                self.irq.on_rfkill_changed(blocked, &view);
            }
        }
        let fh_int = r32(self.mmio, CSR_FH_INT_STATUS);
        if fh_int != 0 && fh_int != 0xFFFF_FFFF {
            w32(self.mmio, CSR_FH_INT_STATUS, fh_int);
        }

        if !self.rfh_primed {
            return;
        }

        let closed_rb = unsafe {
            let stat = &*(self.rx_stat_phys as *const RbStatus);
            u16::from_le(core::ptr::read_volatile(core::ptr::addr_of!(
                stat.closed_rb_num
            )))
        };
        // Acquire fence AFTER observing producer closed_rb_num and BEFORE reading used_desc
        // descriptors or RX buffer payloads written by RFH DMA.
        fence(Ordering::Acquire);

        let hw_idx = ((closed_rb & 0x0FFF) as usize) & (RX_RING_COUNT - 1);
        if self.rx_ring.used_cur() == hw_idx {
            return;
        }

        let used_base = self.rx_used_desc_phys as *const u32;
        let free_base = self.rx_free_desc_phys as *mut u64;
        let rx_bufs_phys = self.rx_bufs_phys;
        while let Some(rbid) = self.rx_ring.pop_used(hw_idx, |used_slot| unsafe {
            u32::from_le(used_base.add(used_slot).read_volatile())
        }) {
            self.process_rx_buffer(rbid);
            self.rx_ring.stage_repost(rbid, |free_slot, id| {
                Self::write_rx_free_desc(free_base, rx_bufs_phys, free_slot, id);
            });
        }

        self.rx_ring.publish_pending(|trg| {
            fence(Ordering::SeqCst);
            w32(self.mmio, RFH_Q0_FRBDCB_WIDX_TRG, trg);
        });
    }

    fn process_rx_buffer(&mut self, slot: usize) {
        let buf_phys = self.rx_buf_phys(slot);
        let mut payload = core::mem::take(&mut self.rx_pkt_scratch);
        if payload.len() < RX_BUF_SIZE {
            payload.resize(RX_BUF_SIZE, 0);
        }
        let mut offset = 0usize;
        while offset + 8 <= RX_BUF_SIZE {
            let (len_n_flags, code, flags, idx, qid) = unsafe {
                let p = (buf_phys as usize + offset) as *const u8;
                let lnf = u32::from_le((p as *const u32).read_volatile());
                let code = p.add(4).read_volatile();
                let flags = p.add(5).read_volatile();
                let idx = p.add(6).read_volatile();
                let qid = p.add(7).read_volatile();
                (lnf, code, flags, idx, qid)
            };

            if ((qid & !0x80) == 0 && idx == 0 && code == 0 && flags == 0)
                || len_n_flags == FH_RSCSR_FRAME_INVALID
            {
                break;
            }

            let pkt_len = (len_n_flags & FH_RSCSR_FRAME_SIZE_MSK) as usize;
            let total_len = 4 + pkt_len;
            if total_len < 8 || offset + total_len > RX_BUF_SIZE {
                break;
            }

            let payload_len = total_len - 8;
            if payload_len > 0 {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        (buf_phys as usize + offset + 8) as *const u8,
                        payload.as_mut_ptr(),
                        payload_len,
                    );
                }
            }

            self.dispatch_rx_packet(qid, idx, flags, code, &payload[..payload_len]);

            let step = (total_len + (FH_RSCSR_FRAME_ALIGN - 1)) & !(FH_RSCSR_FRAME_ALIGN - 1);
            offset = offset.saturating_add(step);
        }
        self.rx_pkt_scratch = payload;
    }

    fn dispatch_rx_packet(&mut self, raw_qid: u8, idx: u8, flags: u8, code: u8, payload: &[u8]) {
        let is_unsolicited = (raw_qid & 0x80) != 0;
        let qid = raw_qid & !0x80;
        let group = flags & !CMD_FAILED_MSK;

        // Validate and reclaim Q0 host command completions strictly against live/quarantined slots.
        if !is_unsolicited && qid == CMD_QUEUE_ID {
            let wire_group = if group == LEGACY_GROUP {
                LONG_GROUP
            } else {
                group
            };
            match self.cmd_ring.complete(idx as usize, wire_group, code) {
                CmdComplete::Matched { sync } => {
                    self.txq[0].clear_desc(idx as usize);
                    if sync
                        && let Some((exp_group, exp_code, exp_idx)) = self.pending_cmd
                        && idx == exp_idx
                        && code == exp_code
                        && wire_group == exp_group
                    {
                        let failed = (flags & CMD_FAILED_MSK) != 0;
                        self.cmd_reply_scratch.clear();
                        self.cmd_reply_scratch.extend_from_slice(payload);
                        self.pending_cmd_failed = Some(failed);
                    }
                }
                CmdComplete::ReleasedQuarantined => {
                    self.txq[0].clear_desc(idx as usize);
                }
                CmdComplete::Unexpected => {}
            }
            return;
        }

        match (group, code) {
            (LEGACY_GROUP | LONG_GROUP, CMD_ALIVE) if is_unsolicited => {
                if payload.len() >= 2 {
                    let status = u16::from_le_bytes([payload[0], payload[1]]);
                    if status == ALIVE_STATUS_OK {
                        self.alive_ok = true;
                    } else {
                        kprintln!("[wifi] AX200 ALIVE reported bad status {:#x}", status);
                    }
                }
            }
            (LEGACY_GROUP | LONG_GROUP, CMD_INIT_COMPLETE_NOTIF) if is_unsolicited => {
                self.init_complete = true;
            }
            (LEGACY_GROUP | LONG_GROUP, CMD_SCAN_COMPLETE_UMAC | CMD_SCAN_ITER_COMPLETE_UMAC)
                if is_unsolicited =>
            {
                self.fw_scan_active = false;
                self.push_event(WifiRxEvent::ScanComplete);
            }
            (LEGACY_GROUP | LONG_GROUP, CMD_MISSED_BEACONS_NOTIF)
            | (MAC_CONF_GROUP, MAC_MISSED_BEACONS_NOTIF)
                if is_unsolicited =>
            {
                // Missed beacons notification: check consecutive missed count (>= 7 -> beacon loss).
                if payload.len() >= 12 {
                    let missed =
                        u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
                    if missed >= 7 {
                        self.push_event(WifiRxEvent::BeaconLoss);
                    }
                }
            }
            (LEGACY_GROUP | LONG_GROUP, CMD_TX) if qid == MGMT_DATA_QUEUE_ID => {
                self.handle_tx_resp(payload);
            }
            (LEGACY_GROUP | LONG_GROUP, CMD_REPLY_RX_MPDU) if is_unsolicited => {
                self.handle_rx_mpdu(payload);
            }
            (DATA_PATH_GROUP, DP_TLC_MNG_UPDATE_NOTIF) if is_unsolicited => {
                self.handle_tlc_update_notif(payload);
            }
            (LEGACY_GROUP | LONG_GROUP, CMD_REPLY_ERROR) => {
                kprintln!("[wifi] AX200 firmware REPLY_ERROR (len={})", payload.len());
            }
            _ => {}
        }
    }

    fn handle_tlc_update_notif(&mut self, payload: &[u8]) {
        if payload.len() < size_of::<TlcUpdateNotif>() {
            return;
        }
        let notif = unsafe { core::ptr::read_unaligned(payload.as_ptr() as *const TlcUpdateNotif) };
        if notif.sta_id != AP_STA_ID || (u32::from_le(notif.flags) & TLC_NOTIF_FLAG_RATE) == 0 {
            return;
        }
        let notif_ver = self.lookup_notif_ver(DATA_PATH_GROUP, DP_TLC_MNG_UPDATE_NOTIF);
        let is_v2 = notif_ver != FW_CMD_VER_UNKNOWN && notif_ver >= 3;
        if let Some(mbps) = decode_iwl_rate_mbps(u32::from_le(notif.rate), is_v2) {
            self.link_speed_mbps = mbps;
        }
    }

    fn handle_tx_resp(&mut self, payload: &[u8]) {
        if payload.len() < 48 {
            return;
        }
        let frame_count = payload[0];
        if frame_count != 1 {
            return;
        }
        let status = u16::from_le_bytes([payload[40], payload[41]]) & TX_STATUS_MSK;
        if status != TX_STATUS_SUCCESS && status != TX_STATUS_DIRECT_DONE {
            self.tx_errors = self.tx_errors.saturating_add(1);
        }
        let raw_ssn = u32::from_le_bytes([payload[44], payload[45], payload[46], payload[47]]);
        let txq1 = &mut self.txq[1];
        let _ = self.tx_ring.complete_to_ssn(raw_ssn, |slot| {
            txq1.clear_desc(slot);
            txq1.update_byte_cnt(slot, 0, 0);
        });
    }

    fn handle_rx_mpdu(&mut self, payload: &[u8]) {
        let desc_len = size_of::<RxMpduDescV1>();
        if payload.len() < desc_len + 24 {
            return;
        }
        let desc = unsafe { core::ptr::read_unaligned(payload.as_ptr() as *const RxMpduDescV1) };
        let status = u32::from_le(desc.status);
        if (status & RX_MPDU_STATUS_CRC_OK) == 0 || (status & RX_MPDU_STATUS_OVERRUN_OK) == 0 {
            return;
        }
        let mpdu_len = u16::from_le(desc.mpdu_len) as usize;
        if mpdu_len < 24 || desc_len + mpdu_len > payload.len() {
            return;
        }

        let raw_mpdu = &payload[desc_len..desc_len + mpdu_len];
        let is_amsdu = (desc.mac_flags2 & RX_MPDU_MFLG2_AMSDU) != 0;
        let amsdu_subframe = is_amsdu.then_some(desc.amsdu_info & RX_MPDU_AMSDU_SUBFRAME_IDX_MASK);
        let Some(plan) = inspect_ax200_rx_mpdu(
            raw_mpdu,
            Ax200RxMpduFlags {
                has_hw_pad: (desc.mac_flags2 & RX_MPDU_MFLG2_PAD) != 0,
                sec_ccm_enc: (status & RX_MPDU_STATUS_SEC_ENC_MSK) == RX_MPDU_STATUS_SEC_CCM_ENC,
                dec_and_mic_ok: (status & (RX_MPDU_STATUS_DEC_DONE | RX_MPDU_STATUS_MIC_OK))
                    == (RX_MPDU_STATUS_DEC_DONE | RX_MPDU_STATUS_MIC_OK),
                is_amsdu,
                non_qos_tid: NON_QOS_TID,
            },
        ) else {
            return;
        };

        if plan.ftype == FC_TYPE_MGMT {
            if self.deferred_events.len() >= MAX_DEFERRED_EVENTS {
                return;
            }
            let rssi_dbm = ax200_rx_rssi_dbm(desc.energy_a, desc.energy_b);
            let freq_mhz = channel_to_freq_mhz(desc.channel).unwrap_or(self.active_freq_mhz);
            let exact_len =
                ax200_normalized_mpdu_len(raw_mpdu.len(), plan.hdr_len, plan.pad_pos, false);
            let mut mpdu = Vec::with_capacity(exact_len);
            copy_normalized_ax200_mpdu_into(raw_mpdu, plan, false, &mut mpdu);
            if plan.subtype == FC_SUBTYPE_BEACON || plan.subtype == FC_SUBTYPE_PROBE_RESP {
                self.push_event(WifiRxEvent::BeaconOrProbe {
                    frame: mpdu,
                    freq_mhz,
                    rssi_dbm,
                });
            } else {
                self.push_event(WifiRxEvent::Mgmt { frame: mpdu });
            }
            return;
        }

        // Ignore Null Data frames before any copy or allocation.
        if plan.is_null_data {
            return;
        }

        // Verify hardware CCMP-128 decryption and enforce per-key-ID, per-TID 48-bit PN replay
        // protection (allowing repeated PN strictly for verified A-MSDU continuations).
        let was_protected = plan.was_protected;
        match plan.ccmp {
            Ax200CcmpCheck::Unprotected => {
                self.ccmp_replay.break_amsdu_chain();
            }
            Ax200CcmpCheck::Error => {
                self.ccmp_replay.break_amsdu_chain();
                self.rx_ccmp_errors = self.rx_ccmp_errors.saturating_add(1);
                return;
            }
            Ax200CcmpCheck::Valid(meta) => {
                match self.ccmp_replay.check_and_advance(
                    meta.is_mcast,
                    meta.kid,
                    meta.tid,
                    meta.pn,
                    meta.seq_num,
                    amsdu_subframe,
                ) {
                    Ok(()) => {}
                    Err(CcmpReplayError::UninstalledKey) => {
                        self.rx_ccmp_errors = self.rx_ccmp_errors.saturating_add(1);
                        return;
                    }
                    Err(CcmpReplayError::Replay) => {
                        self.rx_replays = self.rx_replays.saturating_add(1);
                        if let Some((last_pn, last_seq)) =
                            self.ccmp_replay
                                .last_accepted(meta.is_mcast, meta.kid, meta.tid)
                        {
                            if meta.is_retry && meta.pn == last_pn && meta.seq_num == last_seq {
                                self.rx_duplicates = self.rx_duplicates.saturating_add(1);
                            } else if meta.pn < last_pn {
                                self.rx_replays_ooo = self.rx_replays_ooo.saturating_add(1);
                            }
                        }
                        return;
                    }
                }
            }
        }

        if ax200_mpdu_needs_normalization(plan.pad_pos, was_protected, plan.clear_amsdu_qos_bit) {
            let mut mpdu = core::mem::take(&mut self.rx_mpdu_scratch);
            copy_normalized_ax200_mpdu_into(raw_mpdu, plan, was_protected, &mut mpdu);
            self.dispatch_decap_data_mpdu(&mpdu, was_protected);
            self.rx_mpdu_scratch = mpdu;
        } else {
            self.dispatch_decap_data_mpdu(raw_mpdu, was_protected);
        }
    }

    fn dispatch_decap_data_mpdu(&mut self, mpdu: &[u8], was_protected: bool) {
        for_each_decap_80211_eth(mpdu, |dst_mac, src_mac, type_and_payload| {
            let Some(eth_type) = ax200_rx_eth_type(type_and_payload) else {
                return;
            };
            if eth_type == ETH_TYPE_EAPOL {
                if self.deferred_events.len() < MAX_DEFERRED_EVENTS {
                    self.push_event(WifiRxEvent::Eapol {
                        src_mac,
                        payload: type_and_payload[2..].to_vec(),
                        was_protected,
                    });
                }
            } else {
                self.rx_packets = self.rx_packets.saturating_add(1);
                if self.deferred_events.len() < MAX_DEFERRED_EVENTS {
                    let mut frame = Vec::with_capacity(12 + type_and_payload.len());
                    ax200_build_eth_frame_into(dst_mac, src_mac, type_and_payload, &mut frame);
                    self.push_event(WifiRxEvent::EthData {
                        frame,
                        was_protected,
                    });
                }
            }
        });
    }

    // ========================================================================
    // Clean DMA Teardown for Reboot / Halt
    // ========================================================================

    pub fn shutdown_dma(&mut self) {
        let view = self.irq_reg_view(false);
        self.irq.on_suspend(&view);
        w32(self.mmio, CSR_INT_MASK, 0);
        w32(self.mmio, CSR_INT, !0);
        pci::disable_msi(self.pci_bus, self.pci_dev, self.pci_func);

        if self.nic_lock() {
            self.write_prph_unlocked(RFH_RXF_DMA_CFG, 0);
            for _ in 0..1000 {
                if (self.read_prph_unlocked(RFH_GEN_STATUS) & RFH_RXF_DMA_IDLE) != 0 {
                    break;
                }
                cpu::busy_wait_us(10);
            }
            self.nic_unlock();
        }

        clr_bits(
            self.mmio,
            CSR_GP_CNTRL,
            CSR_GP_CNTRL_REG_FLAG_MAC_ACCESS_REQ,
        );
        self.nic_locks = 0;

        set_bits(
            self.mmio,
            CSR_DBG_LINK_PWR_MGMT_REG,
            CSR_RESET_LINK_PWR_MGMT_DISABLED,
        );
        set_bits(
            self.mmio,
            CSR_HW_IF_CONFIG_REG,
            CSR_HW_IF_CONFIG_REG_PREPARE | CSR_HW_IF_CONFIG_REG_ENABLE_PME,
        );
        cpu::busy_wait_us(1000);
        clr_bits(
            self.mmio,
            CSR_DBG_LINK_PWR_MGMT_REG,
            CSR_RESET_LINK_PWR_MGMT_DISABLED,
        );
        cpu::busy_wait_us(5000);
        set_bits(self.mmio, CSR_RESET, CSR_RESET_REG_FLAG_STOP_MASTER);
        let _ = self.poll_bit(
            CSR_RESET,
            CSR_RESET_REG_FLAG_MASTER_DISABLED,
            CSR_RESET_REG_FLAG_MASTER_DISABLED,
            2000,
        );
        clr_bits(self.mmio, CSR_GP_CNTRL, CSR_GP_CNTRL_REG_FLAG_INIT_DONE);
        self.sw_reset();
        w32(self.mmio, CSR_INT_MASK, 0);
        pci::disable_msi(self.pci_bus, self.pci_dev, self.pci_func);
        pci::pci_disable_bus_master(self.pci_bus, self.pci_dev, self.pci_func);
        self.rx_ring.reset_empty();
        self.cmd_ring.reset();
        self.tx_ring.reset();
        self.rfh_primed = false;
        self.alive_ok = false;
        self.init_complete = false;
        let reset_view = self.irq_reg_view(false);
        self.irq.on_reset(&reset_view);
    }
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
