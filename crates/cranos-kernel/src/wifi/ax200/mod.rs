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
use cranos_x86::pci::{PCI_CAP_ID_PM, PciS3DeviceState};

use crate::sync::SpinMutex;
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

mod bss;
mod datapath;
mod firmware;
mod hw_init;

const BAR0_MAP_SIZE: u64 = 64 * 1024;
const CMD_TIMEOUT_MS: u64 = 1500;
const SCAN_ABORT_TIMEOUT_MS: u64 = 500;
const TX_SLOT_SIZE: usize = 4096;
const MAX_DEFERRED_EVENTS: usize = 256;

#[derive(Clone, Copy)]
pub(super) enum FwSectionBank {
    Lmac,
    Umac,
    Paging,
}

#[derive(Clone, Copy)]
pub(super) struct Ax200RingDma {
    pub(super) ctxt_info_phys: u64,
    pub(super) rx_free_desc_phys: u64,
    pub(super) rx_used_desc_phys: u64,
    pub(super) rx_stat_phys: u64,
    pub(super) rx_bufs_phys: u64,
    pub(super) txq: [TxRing; 2],
}

struct Ax200DmaPool {
    rings: Ax200RingDma,
    lmac_sec_dma: Vec<(u64, usize)>,
    umac_sec_dma: Vec<(u64, usize)>,
    paging_sec_dma: Vec<(u64, usize)>,
}

static AX200_DMA_POOL: SpinMutex<Option<Ax200DmaPool>> = SpinMutex::new(None);

fn zero_dma_phys(phys: u64, len: usize) {
    if phys != 0 && len > 0 {
        unsafe {
            core::ptr::write_bytes(phys as *mut u8, 0, len);
        }
    }
}

pub(super) fn acquire_ring_dma_pool() -> Result<Ax200RingDma, String> {
    let mut guard = AX200_DMA_POOL.lock();
    if let Some(pool) = guard.as_ref() {
        let r = pool.rings;
        zero_dma_phys(r.ctxt_info_phys, 4096);
        zero_dma_phys(r.rx_free_desc_phys, 4096);
        zero_dma_phys(r.rx_used_desc_phys, 4096);
        zero_dma_phys(r.rx_stat_phys, 4096);
        zero_dma_phys(r.rx_bufs_phys, RX_RING_COUNT * RX_BUF_SIZE);
        for q in &r.txq {
            zero_dma_phys(q.desc_phys, TX_RING_COUNT * size_of::<TfhTfd>());
            zero_dma_phys(q.bc_tbl_phys, 4096);
            zero_dma_phys(q.slot_bufs_phys, TX_RING_COUNT * TX_SLOT_SIZE);
        }
        return Ok(r);
    }

    let rings = Ax200RingDma {
        ctxt_info_phys: mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 context info"))?,
        rx_free_desc_phys: mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX free ring"))?,
        rx_used_desc_phys: mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX used ring"))?,
        rx_stat_phys: mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX status"))?,
        rx_bufs_phys: mem::alloc_dma_zeroed(RX_RING_COUNT * RX_BUF_SIZE, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX buffers"))?,
        txq: [
            TxRing::alloc(CMD_QUEUE_ID)?,
            TxRing::alloc(MGMT_DATA_QUEUE_ID)?,
        ],
    };

    *guard = Some(Ax200DmaPool {
        rings,
        lmac_sec_dma: Vec::new(),
        umac_sec_dma: Vec::new(),
        paging_sec_dma: Vec::new(),
    });

    Ok(rings)
}

pub(super) fn acquire_fw_section_dma(
    bank: FwSectionBank,
    idx: usize,
    min_bytes: usize,
) -> Result<u64, String> {
    let need = (min_bytes.max(4096) + 4095) & !4095;
    let mut guard = AX200_DMA_POOL.lock();
    if let Some(pool) = guard.as_mut() {
        let slots = match bank {
            FwSectionBank::Lmac => &mut pool.lmac_sec_dma,
            FwSectionBank::Umac => &mut pool.umac_sec_dma,
            FwSectionBank::Paging => &mut pool.paging_sec_dma,
        };
        if let Some(&(phys, cap)) = slots.get(idx)
            && cap >= need
        {
            zero_dma_phys(phys, need);
            return Ok(phys);
        }
        let phys = mem::alloc_dma_zeroed(need, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 firmware section"))?;
        if idx < slots.len() {
            slots[idx] = (phys, need);
        } else {
            while slots.len() < idx {
                slots.push((0, 0));
            }
            slots.push((phys, need));
        }
        return Ok(phys);
    }
    mem::alloc_dma_zeroed(need, 4096)
        .ok_or_else(|| String::from("DMA alloc failed for AX200 firmware section"))
}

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

#[derive(Clone, Copy)]
pub(super) struct TxRing {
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

        if let Some(pm_cap) = pci::find_capability(dev.bus, dev.dev, dev.func, PCI_CAP_ID_PM) {
            let pmcsr = pci::pci_read16(dev.bus, dev.dev, dev.func, pm_cap + 4);
            if let Some(d0) = PciS3DeviceState::pmcsr_wake_d0(pmcsr) {
                pci::pci_write16(dev.bus, dev.dev, dev.func, pm_cap + 4, d0);
                cpu::busy_wait_us(10_000);
            }
        }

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
