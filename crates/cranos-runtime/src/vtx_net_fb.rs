//! Pure-safe VirtIO 1.2 `virtio-mmio` v2 Network Device (`VIRTIO_ID_NET = 1`, RX+TX split
//! virtqueues) and Guest Display Framebuffer Surface (`CRFB`) for Intel VT-x guests
//! (`#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`).
//!
//! Completes the core container I/O planes on Intel VT-x alongside `vtx_virtio` (block),
//! `vtx_devices` (LAPIC/IOAPIC/PIT/PCI/COM1), `vtx_smp` (2-vCPU INIT/SIPI + IPI), and
//! `vtx_zygote` (warm Ring-3 Linux EPT CoW fork):
//! - Cycle-checked split-virtqueue TX and RX engines for 12-byte `virtio_net_hdr_v1` + bounded
//!   Ethernet frames (`14..=1514` bytes), with zero panics on adversarial descriptor chains.
//! - IEEE CRC32-verified snapshot/restore (`CRNVTXN1`) of MAC, negotiated features, RX/TX queue
//!   addresses/indices, and packet counters.
//! - Safe RGBA8888 guest framebuffer MMIO control surface (`0xD000_3000`, magic `"CRFB"`) with
//!   bounds checking, non-zero pixel coverage, and IEEE CRC32 verification on `PRESENT_BELL`.
//! - Deterministic 64-bit guest probe image (`populate_vtx_net_fb_probe_ram`) exercising VirtIO-Net
//!   TX/RX loopback with IOAPIC GSI 6 -> vector `0x56` IRQ delivery and live guest-rendered
//!   `64x32` RGBA8888 framebuffer presentation.

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::vtx_ept::{
    DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, VmcsGuestState, VmcsValidationError, VmxCapabilities,
};
use crate::vtx_mmio::crc32_ieee;
use crate::vtx_virtio::{
    REG_CONFIG_BASE, REG_CONFIG_GENERATION, REG_DEVICE_FEATURES, REG_DEVICE_FEATURES_SEL,
    REG_DEVICE_ID, REG_DRIVER_FEATURES, REG_DRIVER_FEATURES_SEL, REG_INTERRUPT_ACK,
    REG_INTERRUPT_STATUS, REG_MAGIC_VALUE, REG_QUEUE_DESC_HIGH, REG_QUEUE_DESC_LOW,
    REG_QUEUE_DEVICE_HIGH, REG_QUEUE_DEVICE_LOW, REG_QUEUE_DRIVER_HIGH, REG_QUEUE_DRIVER_LOW,
    REG_QUEUE_NOTIFY, REG_QUEUE_NUM, REG_QUEUE_NUM_MAX, REG_QUEUE_READY, REG_QUEUE_SEL, REG_STATUS,
    REG_VENDOR_ID, REG_VERSION, VIRTIO_F_VERSION_1, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VERSION_MODERN,
    VIRTIO_STATUS_DRIVER_OK, VIRTIO_STATUS_FAILED, VIRTIO_STATUS_FEATURES_OK,
    VIRTIO_VENDOR_ID_CRANOS, VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
    VTX_VIRTIO_MAX_CHAIN_LEN, VTX_VIRTIO_MMIO_SIZE, VTX_VIRTIO_QUEUE_MAX,
};
use crate::win_snapshot::bin::{BinReader, BinWriter};

// ============================================================================
// VirtIO 1.2 Network Constants
// ============================================================================

/// VirtIO subsystem device ID for network cards (`1`).
pub const VIRTIO_DEVICE_ID_NET: u32 = 1;
/// Feature bit 5: device has a given MAC address in config space (`0x100..0x106`).
pub const VIRTIO_NET_F_MAC: u64 = 1 << 5;
/// Feature bit 16: configuration `status` field at `0x106` is available.
pub const VIRTIO_NET_F_STATUS: u64 = 1 << 16;
/// Network link status flag: link is up (`1`).
pub const VIRTIO_NET_S_LINK_UP: u16 = 1;

/// Size of the VirtIO 1.2 `virtio_net_hdr_v1` header prepended to RX/TX frames (`12` bytes).
pub const VIRTIO_NET_HDR_BYTES: usize = 12;
/// Minimum Ethernet II frame length (6B dst + 6B src + 2B EtherType).
pub const VIRTIO_NET_MIN_ETH_FRAME: usize = 14;
/// Maximum standard non-jumbo Ethernet II frame length (without FCS).
pub const VIRTIO_NET_MAX_ETH_FRAME: usize = 1514;

/// Default VirtIO-MMIO network device base GPA (`0xD000_2000`, matches `virtio-mmio.1`).
pub const VTX_NET_MMIO_GPA: u64 = 0xD000_2000;
/// VirtIO-MMIO network register window size (4 KiB).
pub const VTX_NET_MMIO_SIZE: u64 = VTX_VIRTIO_MMIO_SIZE;
/// Default IOAPIC GSI line for `VtxVirtioNet` (`6`, matches `4K@0xd0002000:6`).
pub const VTX_NET_GSI: u8 = 6;

/// Virtqueue index `0`: guest receive queue (`RX`).
pub const VTX_NET_QUEUE_RX: u32 = 0;
/// Virtqueue index `1`: guest transmit queue (`TX`).
pub const VTX_NET_QUEUE_TX: u32 = 1;

/// Default CranOS virtual NIC MAC address (`52:54:00:c4:a0:09`).
pub const VTX_NET_DEFAULT_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0xC4, 0xA0, 0x09];
/// Maximum queued outbound TX frames retained before dropping newest.
pub const VTX_NET_MAX_TX_QUEUE: usize = 64;

/// Binary magic header for [`VtxVirtioNetSnapshot`] (`CRNVTXN1`).
pub const VTX_NET_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXN1";
/// Binary schema version for [`VtxVirtioNetSnapshot`].
pub const VTX_NET_SNAPSHOT_VERSION: u32 = 1;

// ============================================================================
// Guest Display Framebuffer Surface Constants (`CRFB`)
// ============================================================================

/// Default guest framebuffer MMIO control base GPA (`0xD000_3000`).
pub const VTX_FB_MMIO_GPA: u64 = 0xD000_3000;
/// Guest framebuffer MMIO register window size (4 KiB).
pub const VTX_FB_MMIO_SIZE: u64 = 0x1000;
/// Guest framebuffer magic (`"CRFB"` LE = `0x4246_5243`, or big-endian tag `0x4352_4642`).
pub const VTX_FB_MAGIC: u32 = 0x4352_4642;
/// Guest framebuffer MMIO control version (`1`).
pub const VTX_FB_VERSION: u32 = 1;
/// Pixel format tag for 32-bit little-endian RGBA8888 (`"XR24"`).
pub const VTX_FB_FORMAT_RGBA8888: u32 = 0x3432_5258;
/// Maximum supported framebuffer width in pixels.
pub const VTX_FB_MAX_WIDTH: u32 = 4096;
/// Maximum supported framebuffer height in pixels.
pub const VTX_FB_MAX_HEIGHT: u32 = 4096;
/// Maximum total surface byte size accepted on `PRESENT_BELL` (16 MiB).
pub const VTX_FB_MAX_SURFACE_BYTES: usize = 16 * 1024 * 1024;

/// FB MMIO offset `0x000`: Magic value ([`VTX_FB_MAGIC`]).
pub const FB_REG_MAGIC: u64 = 0x000;
/// FB MMIO offset `0x004`: Control interface version (`1`).
pub const FB_REG_VERSION: u64 = 0x004;
/// FB MMIO offset `0x008`: Framebuffer width in pixels.
pub const FB_REG_WIDTH: u64 = 0x008;
/// FB MMIO offset `0x00C`: Framebuffer height in pixels.
pub const FB_REG_HEIGHT: u64 = 0x00C;
/// FB MMIO offset `0x010`: Row stride in bytes (`>= width * 4`, multiple of 4).
pub const FB_REG_STRIDE: u64 = 0x010;
/// FB MMIO offset `0x014`: Pixel format ([`VTX_FB_FORMAT_RGBA8888`]).
pub const FB_REG_FORMAT: u64 = 0x014;
/// FB MMIO offset `0x018`: Guest framebuffer physical address low 32 bits.
pub const FB_REG_GPA_LO: u64 = 0x018;
/// FB MMIO offset `0x01C`: Guest framebuffer physical address high 32 bits.
pub const FB_REG_GPA_HI: u64 = 0x01C;
/// FB MMIO offset `0x020`: Dirty rect origin `(y << 16) | x`.
pub const FB_REG_DIRTY_XY: u64 = 0x020;
/// FB MMIO offset `0x024`: Dirty rect extent `(h << 16) | w`.
pub const FB_REG_DIRTY_WH: u64 = 0x024;
/// FB MMIO offset `0x028`: Present doorbell (write non-zero to present frame).
pub const FB_REG_PRESENT_BELL: u64 = 0x028;
/// FB MMIO offset `0x02C`: Monotonic count of validated presents.
pub const FB_REG_PRESENT_SEQ: u64 = 0x02C;
/// FB MMIO offset `0x030`: IEEE CRC32 of last presented RGBA8888 frame.
pub const FB_REG_LAST_CRC32: u64 = 0x030;
/// FB MMIO offset `0x034`: Count of non-zero RGBA pixels in last presented frame.
pub const FB_REG_LAST_NONZERO_PIXELS: u64 = 0x034;

// ============================================================================
// VirtIO 1.2 Split-Virtqueue Network Transport (`VtxVirtioNet`)
// ============================================================================

/// Split-virtqueue register and ring tracking state for one VirtIO-Net queue (RX or TX).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioNetQueue {
    pub queue_num: u32,
    pub queue_ready: u32,
    pub desc_addr: u64,
    pub avail_addr: u64,
    pub used_addr: u64,
    pub last_avail_idx: u16,
}

/// Runtime telemetry counters for [`VtxVirtioNet`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioNetStats {
    pub mmio_reads: u64,
    pub mmio_writes: u64,
    pub queue_notifies: u64,
    pub tx_frames_ok: u64,
    pub tx_bytes: u64,
    pub tx_malformed: u64,
    pub tx_dropped: u64,
    pub rx_frames_ok: u64,
    pub rx_bytes: u64,
    pub rx_malformed: u64,
    pub rx_dropped: u64,
    pub irqs_raised: u64,
    pub irqs_acked: u64,
}

/// Side effects reported by [`VtxVirtioNet::mmio_write`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioNetMmioEffect {
    pub notify_queue: Option<u32>,
    pub irq_level: bool,
}

/// Outcome of processing pending descriptors on the VirtIO-Net TX queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioNetTxResult {
    pub frames_dequeued: usize,
    pub malformed: usize,
    pub irq_level: bool,
}

/// Outcome of injecting an inbound Ethernet frame into the VirtIO-Net RX queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxVirtioNetRxStatus {
    /// Frame written into guest RX descriptor chain, Used Ring updated, IRQ asserted.
    Delivered { used_len: u32, irq_level: bool },
    /// Frame length outside `14..=1514` bytes.
    InvalidFrameLength(usize),
    /// Device is not `DRIVER_OK` or RX Queue 0 is not ready.
    QueueNotReady,
    /// Guest has no available RX descriptor buffer posted right now.
    NoAvailableBuffer,
    /// Guest RX descriptor chain was malformed, cyclic, non-writable, too small, or OOB.
    MalformedRxChain,
}

/// Pure-safe VirtIO 1.2 MMIO v2 Network Device (`VIRTIO_ID_NET = 1`, RX Queue 0 + TX Queue 1).
#[derive(Clone, Debug)]
pub struct VtxVirtioNet {
    mmio_base: u64,
    gsi: u8,
    mac: [u8; 6],
    device_features_sel: u32,
    driver_features_sel: u32,
    driver_features: u64,
    queue_sel: u32,
    rx_queue: VtxVirtioNetQueue,
    tx_queue: VtxVirtioNetQueue,
    interrupt_status: u32,
    status: u32,
    config_generation: u32,
    tx_frames: VecDeque<Vec<u8>>,
    stats: VtxVirtioNetStats,
}

impl VtxVirtioNet {
    /// Creates a new modern VirtIO 1.2 network device mapped at `mmio_base` on IOAPIC `gsi`.
    pub fn new(mmio_base: u64, gsi: u8, mac: [u8; 6]) -> Self {
        Self {
            mmio_base,
            gsi,
            mac,
            device_features_sel: 0,
            driver_features_sel: 0,
            driver_features: 0,
            queue_sel: 0,
            rx_queue: VtxVirtioNetQueue::default(),
            tx_queue: VtxVirtioNetQueue::default(),
            interrupt_status: 0,
            status: 0,
            config_generation: 0,
            tx_frames: VecDeque::new(),
            stats: VtxVirtioNetStats::default(),
        }
    }

    /// Returns the MMIO base GPA of this VirtIO-Net transport.
    pub const fn mmio_base(&self) -> u64 {
        self.mmio_base
    }

    /// Returns the IOAPIC GSI line asserted for queue notifications.
    pub const fn gsi(&self) -> u8 {
        self.gsi
    }

    /// Returns the configured 6-byte Ethernet MAC address.
    pub const fn mac(&self) -> [u8; 6] {
        self.mac
    }

    /// Returns `true` when `gpa` falls inside this device's 4 KiB MMIO register window.
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        gpa >= self.mmio_base && gpa < self.mmio_base.saturating_add(VTX_NET_MMIO_SIZE)
    }

    /// Returns the currently asserted interrupt line state (`InterruptStatus != 0`).
    pub const fn irq_level(&self) -> bool {
        self.interrupt_status != 0
    }

    /// Returns the cumulative network transport telemetry counters.
    pub const fn stats(&self) -> VtxVirtioNetStats {
        self.stats
    }

    /// Returns the number of guest-transmitted Ethernet frames waiting in the outbound queue.
    pub fn pending_tx_count(&self) -> usize {
        self.tx_frames.len()
    }

    /// Pops the oldest guest-transmitted Ethernet frame from the outbound queue.
    pub fn take_tx_frame(&mut self) -> Option<Vec<u8>> {
        self.tx_frames.pop_front()
    }

    /// Returns the current RX (`0`) or TX (`1`) split-virtqueue state.
    pub const fn queue(&self, idx: u32) -> Option<VtxVirtioNetQueue> {
        match idx {
            VTX_NET_QUEUE_RX => Some(self.rx_queue),
            VTX_NET_QUEUE_TX => Some(self.tx_queue),
            _ => None,
        }
    }

    /// Resets transport registers and clears queued frames while preserving the MAC address.
    pub fn reset(&mut self) {
        self.device_features_sel = 0;
        self.driver_features_sel = 0;
        self.driver_features = 0;
        self.queue_sel = 0;
        self.rx_queue = VtxVirtioNetQueue::default();
        self.tx_queue = VtxVirtioNetQueue::default();
        self.interrupt_status = 0;
        self.status = 0;
        self.tx_frames.clear();
    }

    const fn offered_features(&self) -> u64 {
        VIRTIO_F_VERSION_1 | VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS
    }

    fn selected_queue(&self) -> Option<&VtxVirtioNetQueue> {
        match self.queue_sel {
            VTX_NET_QUEUE_RX => Some(&self.rx_queue),
            VTX_NET_QUEUE_TX => Some(&self.tx_queue),
            _ => None,
        }
    }

    fn selected_queue_mut(&mut self) -> Option<&mut VtxVirtioNetQueue> {
        match self.queue_sel {
            VTX_NET_QUEUE_RX => Some(&mut self.rx_queue),
            VTX_NET_QUEUE_TX => Some(&mut self.tx_queue),
            _ => None,
        }
    }

    fn read_config_byte(&self, off: usize) -> u8 {
        match off {
            0..=5 => self.mac[off],
            6 => (VIRTIO_NET_S_LINK_UP & 0xFF) as u8,
            7 => (VIRTIO_NET_S_LINK_UP >> 8) as u8,
            _ => 0,
        }
    }

    /// Reads a VirtIO 1.2 MMIO register at `offset` (`0..0x1000`, `width` in `1|2|4`).
    pub fn mmio_read(&mut self, offset: u64, width: u8) -> u32 {
        self.stats.mmio_reads = self.stats.mmio_reads.saturating_add(1);
        if offset >= REG_CONFIG_BASE {
            let base = (offset - REG_CONFIG_BASE) as usize;
            let n = usize::from(width.clamp(1, 4));
            let mut val = 0u32;
            for i in 0..n {
                val |= u32::from(self.read_config_byte(base + i)) << (i * 8);
            }
            return val;
        }
        match offset {
            REG_MAGIC_VALUE => VIRTIO_MMIO_MAGIC,
            REG_VERSION => VIRTIO_MMIO_VERSION_MODERN,
            REG_DEVICE_ID => VIRTIO_DEVICE_ID_NET,
            REG_VENDOR_ID => VIRTIO_VENDOR_ID_CRANOS,
            REG_DEVICE_FEATURES => match self.device_features_sel {
                0 => self.offered_features() as u32,
                1 => (self.offered_features() >> 32) as u32,
                _ => 0,
            },
            REG_QUEUE_NUM_MAX => {
                if self.selected_queue().is_some() {
                    VTX_VIRTIO_QUEUE_MAX
                } else {
                    0
                }
            }
            REG_QUEUE_READY => self.selected_queue().map_or(0, |q| q.queue_ready),
            REG_INTERRUPT_STATUS => self.interrupt_status,
            REG_STATUS => self.status,
            REG_CONFIG_GENERATION => self.config_generation,
            _ => 0,
        }
    }

    /// Writes a VirtIO 1.2 MMIO register at `offset` (`0..0x1000`), returning side effects.
    pub fn mmio_write(&mut self, offset: u64, _width: u8, val: u32) -> VtxVirtioNetMmioEffect {
        self.stats.mmio_writes = self.stats.mmio_writes.saturating_add(1);
        let mut notify_queue = None;
        match offset {
            REG_DEVICE_FEATURES_SEL => self.device_features_sel = val,
            REG_DRIVER_FEATURES_SEL => self.driver_features_sel = val,
            REG_DRIVER_FEATURES => {
                if self.driver_features_sel == 0 {
                    self.driver_features =
                        (self.driver_features & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                } else if self.driver_features_sel == 1 {
                    self.driver_features =
                        (self.driver_features & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_SEL => self.queue_sel = val,
            REG_QUEUE_NUM => {
                if let Some(q) = self.selected_queue_mut() {
                    q.queue_num = val.min(VTX_VIRTIO_QUEUE_MAX);
                }
            }
            REG_QUEUE_READY => {
                if let Some(q) = self.selected_queue_mut() {
                    q.queue_ready = val & 1;
                    if q.queue_ready == 0 {
                        q.last_avail_idx = 0;
                    }
                }
            }
            REG_QUEUE_DESC_LOW => {
                if let Some(q) = self.selected_queue_mut() {
                    q.desc_addr = (q.desc_addr & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DESC_HIGH => {
                if let Some(q) = self.selected_queue_mut() {
                    q.desc_addr = (q.desc_addr & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_DRIVER_LOW => {
                if let Some(q) = self.selected_queue_mut() {
                    q.avail_addr = (q.avail_addr & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DRIVER_HIGH => {
                if let Some(q) = self.selected_queue_mut() {
                    q.avail_addr = (q.avail_addr & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_DEVICE_LOW => {
                if let Some(q) = self.selected_queue_mut() {
                    q.used_addr = (q.used_addr & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DEVICE_HIGH => {
                if let Some(q) = self.selected_queue_mut() {
                    q.used_addr = (q.used_addr & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_NOTIFY => {
                self.stats.queue_notifies = self.stats.queue_notifies.saturating_add(1);
                if val == VTX_NET_QUEUE_RX || val == VTX_NET_QUEUE_TX {
                    notify_queue = Some(val);
                }
            }
            REG_INTERRUPT_ACK => {
                let acked = self.interrupt_status & val;
                if acked != 0 {
                    self.stats.irqs_acked = self.stats.irqs_acked.saturating_add(1);
                }
                self.interrupt_status &= !val;
            }
            REG_STATUS => {
                if val == 0 {
                    self.reset();
                } else {
                    let mut next = val;
                    if (val & VIRTIO_STATUS_FEATURES_OK) != 0
                        && (self.driver_features & VIRTIO_F_VERSION_1) == 0
                    {
                        next &= !VIRTIO_STATUS_FEATURES_OK;
                    }
                    self.status = next;
                }
            }
            _ => {}
        }
        VtxVirtioNetMmioEffect {
            notify_queue,
            irq_level: self.irq_level(),
        }
    }

    fn is_queue_usable(&self, q: &VtxVirtioNetQueue) -> bool {
        if (self.status & VIRTIO_STATUS_DRIVER_OK) == 0 || (self.status & VIRTIO_STATUS_FAILED) != 0
        {
            return false;
        }
        q.queue_ready == 1
            && q.queue_num != 0
            && q.queue_num <= VTX_VIRTIO_QUEUE_MAX
            && q.desc_addr != 0
            && q.avail_addr != 0
            && q.used_addr != 0
    }

    /// Processes all available outbound packets posted on TX Queue 1 (`VTX_NET_QUEUE_TX`).
    pub fn process_tx_queue<R, W>(
        &mut self,
        mut read_gpa: R,
        mut write_gpa: W,
    ) -> VtxVirtioNetTxResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let q = self.tx_queue;
        if !self.is_queue_usable(&q) {
            return VtxVirtioNetTxResult {
                frames_dequeued: 0,
                malformed: 0,
                irq_level: self.irq_level(),
            };
        }
        let qsize = q.queue_num as u16;
        let Some(avail_idx) = read_guest_u16(q.avail_addr, 2, &mut read_gpa) else {
            return VtxVirtioNetTxResult {
                frames_dequeued: 0,
                malformed: 0,
                irq_level: self.irq_level(),
            };
        };

        let mut frames_dequeued = 0usize;
        let mut malformed = 0usize;
        let mut processed = 0usize;
        let max_batch = usize::from(qsize);

        while self.tx_queue.last_avail_idx != avail_idx && processed < max_batch {
            let slot = usize::from(self.tx_queue.last_avail_idx) % usize::from(qsize);
            let Some(head) = read_guest_u16(
                self.tx_queue.avail_addr,
                4 + (slot as u64) * 2,
                &mut read_gpa,
            ) else {
                break;
            };
            self.tx_queue.last_avail_idx = self.tx_queue.last_avail_idx.wrapping_add(1);
            processed += 1;

            match walk_tx_chain(&self.tx_queue, head, qsize, &mut read_gpa) {
                Some(eth_frame) => {
                    if self.tx_frames.len() < VTX_NET_MAX_TX_QUEUE {
                        self.stats.tx_frames_ok = self.stats.tx_frames_ok.saturating_add(1);
                        self.stats.tx_bytes =
                            self.stats.tx_bytes.saturating_add(eth_frame.len() as u64);
                        self.tx_frames.push_back(eth_frame);
                        frames_dequeued += 1;
                    } else {
                        self.stats.tx_dropped = self.stats.tx_dropped.saturating_add(1);
                    }
                }
                None => {
                    self.stats.tx_malformed = self.stats.tx_malformed.saturating_add(1);
                    malformed += 1;
                }
            }

            if push_used_entry(
                self.tx_queue.used_addr,
                qsize,
                head,
                0,
                &mut read_gpa,
                &mut write_gpa,
            ) {
                self.raise_used_irq();
            }
        }

        VtxVirtioNetTxResult {
            frames_dequeued,
            malformed,
            irq_level: self.irq_level(),
        }
    }

    /// Injects an inbound Ethernet frame (`14..=1514` bytes) into the next posted guest RX
    /// descriptor chain on Queue 0, updates the RX Used Ring, and asserts IOAPIC GSI 6.
    pub fn inject_rx_frame<R, W>(
        &mut self,
        eth_frame: &[u8],
        mut read_gpa: R,
        mut write_gpa: W,
    ) -> VtxVirtioNetRxStatus
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if eth_frame.len() < VIRTIO_NET_MIN_ETH_FRAME || eth_frame.len() > VIRTIO_NET_MAX_ETH_FRAME
        {
            self.stats.rx_dropped = self.stats.rx_dropped.saturating_add(1);
            return VtxVirtioNetRxStatus::InvalidFrameLength(eth_frame.len());
        }
        let q = self.rx_queue;
        if !self.is_queue_usable(&q) {
            self.stats.rx_dropped = self.stats.rx_dropped.saturating_add(1);
            return VtxVirtioNetRxStatus::QueueNotReady;
        }
        let qsize = q.queue_num as u16;
        let Some(avail_idx) = read_guest_u16(q.avail_addr, 2, &mut read_gpa) else {
            self.stats.rx_malformed = self.stats.rx_malformed.saturating_add(1);
            return VtxVirtioNetRxStatus::MalformedRxChain;
        };
        if self.rx_queue.last_avail_idx == avail_idx {
            self.stats.rx_dropped = self.stats.rx_dropped.saturating_add(1);
            return VtxVirtioNetRxStatus::NoAvailableBuffer;
        }

        let slot = usize::from(self.rx_queue.last_avail_idx) % usize::from(qsize);
        let Some(head) = read_guest_u16(
            self.rx_queue.avail_addr,
            4 + (slot as u64) * 2,
            &mut read_gpa,
        ) else {
            self.stats.rx_malformed = self.stats.rx_malformed.saturating_add(1);
            return VtxVirtioNetRxStatus::MalformedRxChain;
        };
        self.rx_queue.last_avail_idx = self.rx_queue.last_avail_idx.wrapping_add(1);

        let total_len = VIRTIO_NET_HDR_BYTES + eth_frame.len();
        let Some(segs) =
            walk_rx_writable_chain(&self.rx_queue, head, qsize, total_len, &mut read_gpa)
        else {
            self.stats.rx_malformed = self.stats.rx_malformed.saturating_add(1);
            return VtxVirtioNetRxStatus::MalformedRxChain;
        };

        // VirtIO 1.2 `virtio_net_hdr_v1`: zero flags/gso + `num_buffers = 1` (LE at bytes 10..12).
        let mut pkt = Vec::with_capacity(total_len);
        let mut hdr = [0u8; VIRTIO_NET_HDR_BYTES];
        hdr[10..12].copy_from_slice(&1u16.to_le_bytes());
        pkt.extend_from_slice(&hdr);
        pkt.extend_from_slice(eth_frame);

        let mut written = 0usize;
        for (addr, len) in segs {
            if written >= pkt.len() {
                break;
            }
            let take = (pkt.len() - written).min(len as usize);
            if !write_gpa(addr, &pkt[written..written + take]) {
                self.stats.rx_malformed = self.stats.rx_malformed.saturating_add(1);
                return VtxVirtioNetRxStatus::MalformedRxChain;
            }
            written += take;
        }

        let used_len = total_len as u32;
        if !push_used_entry(
            self.rx_queue.used_addr,
            qsize,
            head,
            used_len,
            &mut read_gpa,
            &mut write_gpa,
        ) {
            self.stats.rx_malformed = self.stats.rx_malformed.saturating_add(1);
            return VtxVirtioNetRxStatus::MalformedRxChain;
        }

        self.stats.rx_frames_ok = self.stats.rx_frames_ok.saturating_add(1);
        self.stats.rx_bytes = self.stats.rx_bytes.saturating_add(eth_frame.len() as u64);
        self.raise_used_irq();

        VtxVirtioNetRxStatus::Delivered {
            used_len,
            irq_level: self.irq_level(),
        }
    }

    fn raise_used_irq(&mut self) {
        if (self.interrupt_status & 1) == 0 {
            self.stats.irqs_raised = self.stats.irqs_raised.saturating_add(1);
        }
        self.interrupt_status |= 1;
    }

    /// Captures a serializable [`VtxVirtioNetSnapshot`] (`CRNVTXN1`).
    pub fn capture_snapshot(&self) -> VtxVirtioNetSnapshot {
        VtxVirtioNetSnapshot {
            mmio_base: self.mmio_base,
            gsi: self.gsi,
            mac: self.mac,
            device_features_sel: self.device_features_sel,
            driver_features_sel: self.driver_features_sel,
            driver_features: self.driver_features,
            queue_sel: self.queue_sel,
            rx_queue: self.rx_queue,
            tx_queue: self.tx_queue,
            interrupt_status: self.interrupt_status,
            status: self.status,
            config_generation: self.config_generation,
            stats: self.stats,
        }
    }

    /// Restores VirtIO-Net transport registers, RX/TX queue state, and counters from `snap`.
    pub fn restore_snapshot(&mut self, snap: &VtxVirtioNetSnapshot) {
        self.mmio_base = snap.mmio_base;
        self.gsi = snap.gsi;
        self.mac = snap.mac;
        self.device_features_sel = snap.device_features_sel;
        self.driver_features_sel = snap.driver_features_sel;
        self.driver_features = snap.driver_features;
        self.queue_sel = snap.queue_sel;
        self.rx_queue = snap.rx_queue;
        self.tx_queue = snap.tx_queue;
        self.interrupt_status = snap.interrupt_status;
        self.status = snap.status;
        self.config_generation = snap.config_generation;
        self.stats = snap.stats;
        self.tx_frames.clear();
    }
}

fn read_guest_u16<R: FnMut(u64, &mut [u8]) -> bool>(
    base: u64,
    off: u64,
    read_gpa: &mut R,
) -> Option<u16> {
    let addr = base.checked_add(off)?;
    let mut b = [0u8; 2];
    if !read_gpa(addr, &mut b) {
        return None;
    }
    Some(u16::from_le_bytes(b))
}

fn read_desc<R: FnMut(u64, &mut [u8]) -> bool>(
    desc_base: u64,
    idx: u16,
    read_gpa: &mut R,
) -> Option<(u64, u32, u16, u16)> {
    let off = desc_base.checked_add(u64::from(idx) * 16)?;
    let mut raw = [0u8; 16];
    if !read_gpa(off, &mut raw) {
        return None;
    }
    let addr = u64::from_le_bytes(raw[0..8].try_into().ok()?);
    let len = u32::from_le_bytes(raw[8..12].try_into().ok()?);
    let flags = u16::from_le_bytes([raw[12], raw[13]]);
    let next = u16::from_le_bytes([raw[14], raw[15]]);
    Some((addr, len, flags, next))
}

fn walk_tx_chain<R: FnMut(u64, &mut [u8]) -> bool>(
    q: &VtxVirtioNetQueue,
    head: u16,
    qsize: u16,
    read_gpa: &mut R,
) -> Option<Vec<u8>> {
    const MAX_TOTAL: usize = VIRTIO_NET_HDR_BYTES + VIRTIO_NET_MAX_ETH_FRAME;
    let mut visited: u128 = 0;
    let mut cur = head;
    let mut count = 0usize;
    let mut raw = Vec::new();

    loop {
        if cur >= qsize || count >= VTX_VIRTIO_MAX_CHAIN_LEN {
            return None;
        }
        let bit = 1u128 << cur;
        if (visited & bit) != 0 {
            return None;
        }
        visited |= bit;
        count += 1;

        let (addr, len, flags, next) = read_desc(q.desc_addr, cur, read_gpa)?;
        if (flags & VIRTQ_DESC_F_INDIRECT) != 0 || (flags & VIRTQ_DESC_F_WRITE) != 0 {
            return None;
        }
        let len_usize = len as usize;
        if len_usize == 0 || raw.len().checked_add(len_usize)? > MAX_TOTAL {
            return None;
        }
        let _ = addr.checked_add(u64::from(len))?;
        let prev = raw.len();
        raw.resize(prev + len_usize, 0);
        if !read_gpa(addr, &mut raw[prev..]) {
            return None;
        }

        if (flags & VIRTQ_DESC_F_NEXT) != 0 {
            cur = next;
        } else {
            break;
        }
    }

    if raw.len() < VIRTIO_NET_HDR_BYTES + VIRTIO_NET_MIN_ETH_FRAME {
        return None;
    }
    Some(raw[VIRTIO_NET_HDR_BYTES..].to_vec())
}

fn walk_rx_writable_chain<R: FnMut(u64, &mut [u8]) -> bool>(
    q: &VtxVirtioNetQueue,
    head: u16,
    qsize: u16,
    needed_bytes: usize,
    read_gpa: &mut R,
) -> Option<Vec<(u64, u32)>> {
    let mut visited: u128 = 0;
    let mut cur = head;
    let mut segs = Vec::with_capacity(4);
    let mut total_cap = 0usize;

    loop {
        if cur >= qsize || segs.len() >= VTX_VIRTIO_MAX_CHAIN_LEN {
            return None;
        }
        let bit = 1u128 << cur;
        if (visited & bit) != 0 {
            return None;
        }
        visited |= bit;

        let (addr, len, flags, next) = read_desc(q.desc_addr, cur, read_gpa)?;
        if (flags & VIRTQ_DESC_F_INDIRECT) != 0 || (flags & VIRTQ_DESC_F_WRITE) == 0 || len == 0 {
            return None;
        }
        let _ = addr.checked_add(u64::from(len))?;
        total_cap = total_cap.saturating_add(len as usize);
        segs.push((addr, len));

        if (flags & VIRTQ_DESC_F_NEXT) != 0 {
            cur = next;
        } else {
            break;
        }
    }

    if total_cap < needed_bytes {
        return None;
    }
    Some(segs)
}

fn push_used_entry<R: FnMut(u64, &mut [u8]) -> bool, W: FnMut(u64, &[u8]) -> bool>(
    used_addr: u64,
    qsize: u16,
    head: u16,
    written_len: u32,
    read_gpa: &mut R,
    write_gpa: &mut W,
) -> bool {
    let Some(used_idx) = read_guest_u16(used_addr, 2, read_gpa) else {
        return false;
    };
    let slot = usize::from(used_idx) % usize::from(qsize);
    let Some(elem_addr) = used_addr.checked_add(4 + (slot as u64) * 8) else {
        return false;
    };
    let mut elem = [0u8; 8];
    elem[0..4].copy_from_slice(&u32::from(head).to_le_bytes());
    elem[4..8].copy_from_slice(&written_len.to_le_bytes());
    if !write_gpa(elem_addr, &elem) {
        return false;
    }
    let Some(idx_addr) = used_addr.checked_add(2) else {
        return false;
    };
    let next_idx = used_idx.wrapping_add(1);
    write_gpa(idx_addr, &next_idx.to_le_bytes())
}

// ============================================================================
// CRC32-Verified VirtIO-Net Snapshot (`CRNVTXN1`)
// ============================================================================

/// Error decoding a [`VtxVirtioNetSnapshot`] (`CRNVTXN1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxVirtioNetSnapshotError {
    TooShort,
    InvalidMagic,
    UnsupportedVersion(u32),
    LengthMismatch,
    ChecksumMismatch { expected: u32, actual: u32 },
    InvalidPayload(&'static str),
}

/// Serializable CRC32-protected snapshot of [`VtxVirtioNet`] (`CRNVTXN1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioNetSnapshot {
    pub mmio_base: u64,
    pub gsi: u8,
    pub mac: [u8; 6],
    pub device_features_sel: u32,
    pub driver_features_sel: u32,
    pub driver_features: u64,
    pub queue_sel: u32,
    pub rx_queue: VtxVirtioNetQueue,
    pub tx_queue: VtxVirtioNetQueue,
    pub interrupt_status: u32,
    pub status: u32,
    pub config_generation: u32,
    pub stats: VtxVirtioNetStats,
}

impl VtxVirtioNetSnapshot {
    /// Serializes this snapshot into the `CRNVTXN1` wire format with trailing IEEE CRC32.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(256);
        w.put_u64(self.mmio_base);
        w.put_u8(self.gsi);
        for b in self.mac {
            w.put_u8(b);
        }
        w.put_u32(self.device_features_sel);
        w.put_u32(self.driver_features_sel);
        w.put_u64(self.driver_features);
        w.put_u32(self.queue_sel);
        for q in [self.rx_queue, self.tx_queue] {
            w.put_u32(q.queue_num);
            w.put_u32(q.queue_ready);
            w.put_u64(q.desc_addr);
            w.put_u64(q.avail_addr);
            w.put_u64(q.used_addr);
            w.put_u16(q.last_avail_idx);
        }
        w.put_u32(self.interrupt_status);
        w.put_u32(self.status);
        w.put_u32(self.config_generation);
        for c in [
            self.stats.mmio_reads,
            self.stats.mmio_writes,
            self.stats.queue_notifies,
            self.stats.tx_frames_ok,
            self.stats.tx_bytes,
            self.stats.tx_malformed,
            self.stats.tx_dropped,
            self.stats.rx_frames_ok,
            self.stats.rx_bytes,
            self.stats.rx_malformed,
            self.stats.rx_dropped,
            self.stats.irqs_raised,
            self.stats.irqs_acked,
        ] {
            w.put_u64(c);
        }
        let payload = w.into_vec();

        let mut out = Vec::with_capacity(16 + payload.len() + 4);
        out.extend_from_slice(&VTX_NET_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_NET_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and CRC32-verifies a `CRNVTXN1` binary snapshot fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxVirtioNetSnapshotError> {
        if bytes.len() < 20 {
            return Err(VtxVirtioNetSnapshotError::TooShort);
        }
        if bytes[0..8] != VTX_NET_SNAPSHOT_MAGIC {
            return Err(VtxVirtioNetSnapshotError::InvalidMagic);
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != VTX_NET_SNAPSHOT_VERSION {
            return Err(VtxVirtioNetSnapshotError::UnsupportedVersion(version));
        }
        let payload_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        if bytes.len() != 16 + payload_len + 4 {
            return Err(VtxVirtioNetSnapshotError::LengthMismatch);
        }
        let crc_off = 16 + payload_len;
        let expected_crc = u32::from_le_bytes([
            bytes[crc_off],
            bytes[crc_off + 1],
            bytes[crc_off + 2],
            bytes[crc_off + 3],
        ]);
        let actual_crc = crc32_ieee(&bytes[..crc_off]);
        if expected_crc != actual_crc {
            return Err(VtxVirtioNetSnapshotError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let mut r = BinReader::new(&bytes[16..crc_off]);
        let err = VtxVirtioNetSnapshotError::InvalidPayload;
        let mmio_base = r.take_u64().map_err(err)?;
        let gsi = r.take_u8().map_err(err)?;
        let mut mac = [0u8; 6];
        for slot in &mut mac {
            *slot = r.take_u8().map_err(err)?;
        }
        let device_features_sel = r.take_u32().map_err(err)?;
        let driver_features_sel = r.take_u32().map_err(err)?;
        let driver_features = r.take_u64().map_err(err)?;
        let queue_sel = r.take_u32().map_err(err)?;
        let read_queue =
            |r: &mut BinReader<'_>| -> Result<VtxVirtioNetQueue, VtxVirtioNetSnapshotError> {
                Ok(VtxVirtioNetQueue {
                    queue_num: r.take_u32().map_err(err)?,
                    queue_ready: r.take_u32().map_err(err)?,
                    desc_addr: r.take_u64().map_err(err)?,
                    avail_addr: r.take_u64().map_err(err)?,
                    used_addr: r.take_u64().map_err(err)?,
                    last_avail_idx: r.take_u16().map_err(err)?,
                })
            };
        let rx_queue = read_queue(&mut r)?;
        let tx_queue = read_queue(&mut r)?;
        let interrupt_status = r.take_u32().map_err(err)?;
        let status = r.take_u32().map_err(err)?;
        let config_generation = r.take_u32().map_err(err)?;
        let stats = VtxVirtioNetStats {
            mmio_reads: r.take_u64().map_err(err)?,
            mmio_writes: r.take_u64().map_err(err)?,
            queue_notifies: r.take_u64().map_err(err)?,
            tx_frames_ok: r.take_u64().map_err(err)?,
            tx_bytes: r.take_u64().map_err(err)?,
            tx_malformed: r.take_u64().map_err(err)?,
            tx_dropped: r.take_u64().map_err(err)?,
            rx_frames_ok: r.take_u64().map_err(err)?,
            rx_bytes: r.take_u64().map_err(err)?,
            rx_malformed: r.take_u64().map_err(err)?,
            rx_dropped: r.take_u64().map_err(err)?,
            irqs_raised: r.take_u64().map_err(err)?,
            irqs_acked: r.take_u64().map_err(err)?,
        };
        r.finish().map_err(err)?;

        Ok(Self {
            mmio_base,
            gsi,
            mac,
            device_features_sel,
            driver_features_sel,
            driver_features,
            queue_sel,
            rx_queue,
            tx_queue,
            interrupt_status,
            status,
            config_generation,
            stats,
        })
    }
}

// ============================================================================
// Pure-Safe Guest Display Framebuffer Surface (`VtxGuestFramebuffer`)
// ============================================================================

/// Error presenting a guest framebuffer surface via [`VtxGuestFramebuffer::present`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxFbError {
    InvalidDimensions { width: u32, height: u32 },
    InvalidStride { stride: u32, min_stride: u32 },
    SurfaceTooLarge(usize),
    InvalidFramebufferGpa(u64),
    InvalidDirtyRect,
    GuestReadFailed(u64),
}

/// Verified metadata emitted on each valid `PRESENT_BELL` ring of [`VtxGuestFramebuffer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxFbPresentInfo {
    pub seq: u32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub fb_gpa: u64,
    pub total_bytes: usize,
    pub crc32: u32,
    pub nonzero_pixels: u32,
}

/// Pure-safe MMIO control surface for a guest-rendered RGBA8888 display framebuffer (`CRFB`).
#[derive(Clone, Debug)]
pub struct VtxGuestFramebuffer {
    mmio_base: u64,
    width: u32,
    height: u32,
    stride: u32,
    fb_gpa: u64,
    dirty_xy: u32,
    dirty_wh: u32,
    present_seq: u32,
    last_crc32: u32,
    last_nonzero_pixels: u32,
    last_present: Option<VtxFbPresentInfo>,
    rejected_presents: u64,
}

impl VtxGuestFramebuffer {
    /// Creates a new guest display framebuffer MMIO control window at `mmio_base`.
    pub const fn new(mmio_base: u64) -> Self {
        Self {
            mmio_base,
            width: 0,
            height: 0,
            stride: 0,
            fb_gpa: 0,
            dirty_xy: 0,
            dirty_wh: 0,
            present_seq: 0,
            last_crc32: 0,
            last_nonzero_pixels: 0,
            last_present: None,
            rejected_presents: 0,
        }
    }

    /// Returns the MMIO base GPA of this framebuffer control window.
    pub const fn mmio_base(&self) -> u64 {
        self.mmio_base
    }

    /// Returns `true` when `gpa` falls inside this framebuffer's 4 KiB MMIO register window.
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        gpa >= self.mmio_base && gpa < self.mmio_base.saturating_add(VTX_FB_MMIO_SIZE)
    }

    /// Returns the total count of validated presents completed so far.
    pub const fn present_seq(&self) -> u32 {
        self.present_seq
    }

    /// Returns the number of malformed presents rejected fail-closed.
    pub const fn rejected_presents(&self) -> u64 {
        self.rejected_presents
    }

    /// Returns metadata from the most recent validated present, if any.
    pub const fn last_present(&self) -> Option<VtxFbPresentInfo> {
        self.last_present
    }

    /// Reads a framebuffer MMIO control register at `offset` (`0..0x1000`).
    pub const fn mmio_read(&self, offset: u64) -> u32 {
        match offset {
            FB_REG_MAGIC => VTX_FB_MAGIC,
            FB_REG_VERSION => VTX_FB_VERSION,
            FB_REG_WIDTH => self.width,
            FB_REG_HEIGHT => self.height,
            FB_REG_STRIDE => self.stride,
            FB_REG_FORMAT => VTX_FB_FORMAT_RGBA8888,
            FB_REG_GPA_LO => self.fb_gpa as u32,
            FB_REG_GPA_HI => (self.fb_gpa >> 32) as u32,
            FB_REG_DIRTY_XY => self.dirty_xy,
            FB_REG_DIRTY_WH => self.dirty_wh,
            FB_REG_PRESENT_SEQ => self.present_seq,
            FB_REG_LAST_CRC32 => self.last_crc32,
            FB_REG_LAST_NONZERO_PIXELS => self.last_nonzero_pixels,
            _ => 0,
        }
    }

    /// Writes a framebuffer MMIO control register at `offset`; returns `true` when `PRESENT_BELL`
    /// is rung with a non-zero value and the caller should invoke [`Self::present`].
    pub fn mmio_write(&mut self, offset: u64, val: u32) -> bool {
        match offset {
            FB_REG_WIDTH => self.width = val,
            FB_REG_HEIGHT => self.height = val,
            FB_REG_STRIDE => self.stride = val,
            FB_REG_GPA_LO => {
                self.fb_gpa = (self.fb_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
            }
            FB_REG_GPA_HI => {
                self.fb_gpa = (self.fb_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
            }
            FB_REG_DIRTY_XY => self.dirty_xy = val,
            FB_REG_DIRTY_WH => self.dirty_wh = val,
            FB_REG_PRESENT_BELL => return val != 0,
            _ => {}
        }
        false
    }

    /// Validates framebuffer geometry and dirty rect, reads RGBA8888 pixels via `read_gpa`,
    /// computes deterministic IEEE CRC32 + non-zero pixel coverage, and advances `present_seq`.
    pub fn present<R>(&mut self, mut read_gpa: R) -> Result<VtxFbPresentInfo, VtxFbError>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
    {
        if self.width == 0
            || self.height == 0
            || self.width > VTX_FB_MAX_WIDTH
            || self.height > VTX_FB_MAX_HEIGHT
        {
            self.rejected_presents = self.rejected_presents.saturating_add(1);
            return Err(VtxFbError::InvalidDimensions {
                width: self.width,
                height: self.height,
            });
        }
        let min_stride = self.width.saturating_mul(4);
        if self.stride < min_stride || !self.stride.is_multiple_of(4) {
            self.rejected_presents = self.rejected_presents.saturating_add(1);
            return Err(VtxFbError::InvalidStride {
                stride: self.stride,
                min_stride,
            });
        }
        let total_span = (self.stride as usize).saturating_mul(self.height as usize);
        if total_span == 0 || total_span > VTX_FB_MAX_SURFACE_BYTES {
            self.rejected_presents = self.rejected_presents.saturating_add(1);
            return Err(VtxFbError::SurfaceTooLarge(total_span));
        }
        if self.fb_gpa == 0
            || !self.fb_gpa.is_multiple_of(4)
            || self.fb_gpa.checked_add(total_span as u64).is_none()
        {
            self.rejected_presents = self.rejected_presents.saturating_add(1);
            return Err(VtxFbError::InvalidFramebufferGpa(self.fb_gpa));
        }
        if self.dirty_wh != 0 {
            let dx = self.dirty_xy & 0xFFFF;
            let dy = self.dirty_xy >> 16;
            let dw = self.dirty_wh & 0xFFFF;
            let dh = self.dirty_wh >> 16;
            if dw == 0
                || dh == 0
                || dx.saturating_add(dw) > self.width
                || dy.saturating_add(dh) > self.height
            {
                self.rejected_presents = self.rejected_presents.saturating_add(1);
                return Err(VtxFbError::InvalidDirtyRect);
            }
        }

        let row_bytes = min_stride as usize;
        let packed_bytes = row_bytes * (self.height as usize);
        let mut packed = vec![0u8; packed_bytes];
        let mut nonzero_pixels = 0u32;

        for y in 0..self.height {
            let row_gpa = self
                .fb_gpa
                .checked_add(u64::from(y) * u64::from(self.stride))
                .ok_or(VtxFbError::InvalidFramebufferGpa(self.fb_gpa))?;
            let dst_off = (y as usize) * row_bytes;
            if !read_gpa(row_gpa, &mut packed[dst_off..dst_off + row_bytes]) {
                self.rejected_presents = self.rejected_presents.saturating_add(1);
                return Err(VtxFbError::GuestReadFailed(row_gpa));
            }
            for px in packed[dst_off..dst_off + row_bytes].as_chunks::<4>().0 {
                if *px != [0, 0, 0, 0] {
                    nonzero_pixels = nonzero_pixels.saturating_add(1);
                }
            }
        }

        let crc32 = crc32_ieee(&packed);
        self.present_seq = self.present_seq.wrapping_add(1);
        self.last_crc32 = crc32;
        self.last_nonzero_pixels = nonzero_pixels;
        let info = VtxFbPresentInfo {
            seq: self.present_seq,
            width: self.width,
            height: self.height,
            stride: self.stride,
            fb_gpa: self.fb_gpa,
            total_bytes: packed_bytes,
            crc32,
            nonzero_pixels,
        };
        self.last_present = Some(info);
        Ok(info)
    }
}

// ============================================================================
// Deterministic Loopback Frame & Probe Framebuffer Pattern Helpers
// ============================================================================

/// Custom EtherType used by the live Intel VT-x VirtIO-Net loopback probe (`0xC4A0`).
pub const VTX_NET_PROBE_ETHERTYPE: u16 = 0xC4A0;
/// Payload length in bytes for the live Intel VT-x VirtIO-Net loopback probe (`64` bytes).
pub const VTX_NET_PROBE_PAYLOAD_LEN: usize = 64;
/// Total Ethernet frame length for the loopback probe (`14 + 64 = 78` bytes).
pub const VTX_NET_PROBE_FRAME_LEN: usize = VIRTIO_NET_MIN_ETH_FRAME + VTX_NET_PROBE_PAYLOAD_LEN;
/// Byte XOR mask applied by the host loopback echo to every payload byte (`0x5A`).
pub const VTX_NET_LOOPBACK_XOR: u8 = 0x5A;

/// Probe framebuffer dimensions (`64 x 32` RGBA8888 = `8192` bytes).
pub const VTX_FB_PROBE_WIDTH: u32 = 64;
pub const VTX_FB_PROBE_HEIGHT: u32 = 32;
pub const VTX_FB_PROBE_STRIDE: u32 = VTX_FB_PROBE_WIDTH * 4;

/// Builds the exact 78-byte outbound Ethernet frame transmitted by the probe guest.
pub fn build_probe_tx_eth_frame(guest_mac: [u8; 6]) -> Vec<u8> {
    let host_mac = [0x02, 0x43, 0x52, 0x41, 0x4E, 0x01];
    let mut frame = Vec::with_capacity(VTX_NET_PROBE_FRAME_LEN);
    frame.extend_from_slice(&host_mac);
    frame.extend_from_slice(&guest_mac);
    frame.extend_from_slice(&VTX_NET_PROBE_ETHERTYPE.to_be_bytes());
    for i in 0..VTX_NET_PROBE_PAYLOAD_LEN {
        frame.push((0xA0u8).wrapping_add(i as u8));
    }
    frame
}

/// Transforms a guest-transmitted Ethernet frame into a deterministic loopback reply frame
/// (swapping dst/src MAC addresses and XORing every payload byte with [`VTX_NET_LOOPBACK_XOR`]).
pub fn build_loopback_reply_frame(tx_frame: &[u8]) -> Option<Vec<u8>> {
    if tx_frame.len() < VIRTIO_NET_MIN_ETH_FRAME || tx_frame.len() > VIRTIO_NET_MAX_ETH_FRAME {
        return None;
    }
    let mut reply = Vec::with_capacity(tx_frame.len());
    // Swap 6-byte destination and source MAC addresses.
    reply.extend_from_slice(&tx_frame[6..12]);
    reply.extend_from_slice(&tx_frame[0..6]);
    reply.extend_from_slice(&tx_frame[12..14]);
    for &b in &tx_frame[14..] {
        reply.push(b ^ VTX_NET_LOOPBACK_XOR);
    }
    Some(reply)
}

/// Computes the deterministic RGBA8888 pixel word drawn by the guest probe at `(x, y)`.
pub const fn expected_probe_fb_pixel(x: u32, y: u32) -> u32 {
    0xFF00_0000 | (((x ^ y) & 0xFF) << 16) | ((y * 8) << 8) | (x * 4)
}

/// Builds the exact expected `64x32` RGBA8888 framebuffer byte buffer, IEEE CRC32, and
/// non-zero pixel count for host verification.
pub fn build_expected_probe_fb_surface() -> (Vec<u8>, u32, u32) {
    let mut buf = Vec::with_capacity((VTX_FB_PROBE_STRIDE * VTX_FB_PROBE_HEIGHT) as usize);
    let mut nonzero = 0u32;
    for y in 0..VTX_FB_PROBE_HEIGHT {
        for x in 0..VTX_FB_PROBE_WIDTH {
            let px = expected_probe_fb_pixel(x, y);
            if px != 0 {
                nonzero += 1;
            }
            buf.extend_from_slice(&px.to_le_bytes());
        }
    }
    let crc = crc32_ieee(&buf);
    (buf, crc, nonzero)
}

// ============================================================================
// Verified 64-Bit Net + Framebuffer Probe Guest (`POST /vm/vtx_net_fb_probe`)
// ============================================================================

/// Size of guest RAM used by `POST /vm/vtx_net_fb_probe` (2 MiB).
pub const VTX_NF_RAM_BYTES: usize = PAGE_2M as usize;
/// Guest PML4 GPA inside Net+FB probe RAM.
pub const VTX_NF_PML4_GPA: u64 = 0x0000_1000;
/// Guest PDPT GPA inside Net+FB probe RAM.
pub const VTX_NF_PDPT_GPA: u64 = 0x0000_2000;
/// Base GPA of 4 guest PD pages mapping `[0, 4 GiB)` via 2 MiB identity pages.
pub const VTX_NF_PD_BASE_GPA: u64 = 0x0000_3000;
/// Guest 64-bit GDT GPA.
pub const VTX_NF_GDT_GPA: u64 = 0x0000_8000;
/// Guest 64-bit Busy TSS GPA.
pub const VTX_NF_TSS_GPA: u64 = 0x0000_9000;
/// Guest 64-bit IDT GPA.
pub const VTX_NF_IDT_GPA: u64 = 0x0000_A000;
/// Guest scratch results page GPA (`[0xB000..0xB060]`).
pub const VTX_NF_SCRATCH_GPA: u64 = 0x0000_B000;
/// RX Queue 0 descriptor / avail / used ring GPAs.
pub const VTX_NF_RX_DESC_GPA: u64 = 0x0000_C000;
pub const VTX_NF_RX_AVAIL_GPA: u64 = 0x0000_C200;
pub const VTX_NF_RX_USED_GPA: u64 = 0x0000_C400;
/// TX Queue 1 descriptor / avail / used ring GPAs.
pub const VTX_NF_TX_DESC_GPA: u64 = 0x0000_C800;
pub const VTX_NF_TX_AVAIL_GPA: u64 = 0x0000_CA00;
pub const VTX_NF_TX_USED_GPA: u64 = 0x0000_CC00;
/// Guest TX packet buffer (`12B hdr + 78B Eth frame = 90B`).
pub const VTX_NF_TX_BUF_GPA: u64 = 0x0000_D000;
/// Guest RX packet buffer (`12B hdr + 1514B Eth frame = 1526B`).
pub const VTX_NF_RX_BUF_GPA: u64 = 0x0000_E000;
/// Entry point GPA for the Net+FB guest probe code.
pub const VTX_NF_CODE_GPA: u64 = 0x0001_0000;
/// Guest 64-bit ISR GPA for vector `0x56` (`VTX_NF_IRQ_VECTOR`).
pub const VTX_NF_ISR_GPA: u64 = 0x0001_0400;
/// Initial guest stack top GPA.
pub const VTX_NF_STACK_TOP_GPA: u64 = 0x0002_0000;
/// Guest `64x32` RGBA8888 framebuffer GPA (`0x0003_0000..0x0003_2000`, drawn live by guest).
pub const VTX_NF_FB_GPA: u64 = 0x0003_0000;

/// IDT vector programmed on IOAPIC GSI 6 for VirtIO-Net RX completion IRQs.
pub const VTX_NF_IRQ_VECTOR: u8 = 0x56;
/// `VMCALL` number reporting `(rdi=irq_count, rsi=fb_seq, rdx=fb_crc32)`.
pub const VTX_NF_VMCALL_REPORT: u64 = 70;

/// Verified 64-bit guest ISR at `VTX_NF_ISR_GPA` for vector `0x56`:
/// acknowledges VirtIO-Net `InterruptAck` (`[0xD000_2064] = 1`), increments `[0xB000]`,
/// acknowledges LAPIC EOI (`[0xFEE0_00B0] = 0`), and returns via `iretq`.
pub const VTX_NF_ISR_CODE: &[u8] = &[
    0x50, // push rax
    0xB8, 0x64, 0x20, 0x00, 0xD0, // mov eax, 0xD0002064 (Net InterruptAck)
    0xC7, 0x00, 0x01, 0x00, 0x00, 0x00, // mov dword ptr [rax], 1
    0x48, 0xFF, 0x04, 0x25, 0x00, 0xB0, 0x00, 0x00, // inc qword ptr [0x0000B000]
    0xB8, 0xB0, 0x00, 0xE0, 0xFE, // mov eax, 0xFEE000B0 (LAPIC EOI)
    0xC7, 0x00, 0x00, 0x00, 0x00, 0x00, // mov dword ptr [rax], 0
    0x58, // pop rax
    0x48, 0xCF, // iretq
];

/// Builds the verified 64-bit guest micro-program exercising VirtIO 1.2 Net discovery
/// (`0xD000_2000`), MAC read, feature negotiation, RX Queue 0 + TX Queue 1 setup,
/// TX->loopback->RX interrupt completion over IOAPIC GSI 6 -> vector `0x56`, live `64x32`
/// RGBA8888 framebuffer rendering into `0x30000`, `PRESENT_BELL` at `0xD000_3000`, `VMCALL(70)`,
/// and clean `cli; hlt`.
pub fn build_vtx_net_fb_guest_code() -> Vec<u8> {
    let mut c = Vec::with_capacity(512);
    // Helper: `mov dword ptr [rbx + disp], imm32` (always uses disp8 when < 0x80, else disp32).
    let wr_rbx = |c: &mut Vec<u8>, off: u32, imm: u32| {
        if off == 0 {
            c.extend_from_slice(&[0xC7, 0x03]);
        } else if off < 0x80 {
            c.extend_from_slice(&[0xC7, 0x43, off as u8]);
        } else {
            c.extend_from_slice(&[0xC7, 0x83]);
            c.extend_from_slice(&off.to_le_bytes());
        }
        c.extend_from_slice(&imm.to_le_bytes());
    };
    // Helper: `mov eax, dword ptr [rbx + disp]`.
    let rd_rbx = |c: &mut Vec<u8>, off: u32| {
        if off == 0 {
            c.extend_from_slice(&[0x8B, 0x03]);
        } else if off < 0x80 {
            c.extend_from_slice(&[0x8B, 0x43, off as u8]);
        } else {
            c.extend_from_slice(&[0x8B, 0x83]);
            c.extend_from_slice(&off.to_le_bytes());
        }
    };
    // Helper: `mov qword ptr [abs32], rax`.
    let st_qword_rax = |c: &mut Vec<u8>, gpa: u32| {
        c.extend_from_slice(&[0x48, 0x89, 0x04, 0x25]);
        c.extend_from_slice(&gpa.to_le_bytes());
    };
    // Helper: `mov dword ptr [abs32], eax`.
    let st_dword_eax = |c: &mut Vec<u8>, gpa: u32| {
        c.extend_from_slice(&[0x89, 0x04, 0x25]);
        c.extend_from_slice(&gpa.to_le_bytes());
    };
    // Helper: `mov word ptr [abs32], imm16`.
    let st_word_imm = |c: &mut Vec<u8>, gpa: u32, imm: u16| {
        c.extend_from_slice(&[0x66, 0xC7, 0x04, 0x25]);
        c.extend_from_slice(&gpa.to_le_bytes());
        c.extend_from_slice(&imm.to_le_bytes());
    };

    // 1. Read VirtIO-Net Magic, Version, DeviceID, and 6-byte MAC + link status from 0xD000_2000.
    c.push(0xBB);
    c.extend_from_slice(&(VTX_NET_MMIO_GPA as u32).to_le_bytes()); // mov ebx, 0xD0002000
    rd_rbx(&mut c, REG_MAGIC_VALUE as u32);
    st_qword_rax(&mut c, (VTX_NF_SCRATCH_GPA + 0x08) as u32);
    rd_rbx(&mut c, REG_VERSION as u32);
    st_qword_rax(&mut c, (VTX_NF_SCRATCH_GPA + 0x10) as u32);
    rd_rbx(&mut c, REG_DEVICE_ID as u32);
    st_qword_rax(&mut c, (VTX_NF_SCRATCH_GPA + 0x18) as u32);
    rd_rbx(&mut c, REG_CONFIG_BASE as u32);
    st_dword_eax(&mut c, (VTX_NF_SCRATCH_GPA + 0x20) as u32);
    rd_rbx(&mut c, (REG_CONFIG_BASE + 4) as u32);
    st_dword_eax(&mut c, (VTX_NF_SCRATCH_GPA + 0x24) as u32);

    // 2. Enable LAPIC SVR = 0x1FF and route IOAPIC GSI 6 -> vector 0x56 (level-triggered).
    c.extend_from_slice(&[0xBD, 0x00, 0x00, 0xE0, 0xFE]); // mov ebp, 0xFEE00000
    c.extend_from_slice(&[0xC7, 0x85, 0xF0, 0x00, 0x00, 0x00, 0xFF, 0x01, 0x00, 0x00]); // SVR=0x1FF
    c.extend_from_slice(&[0xBE, 0x00, 0x00, 0xC0, 0xFE]); // mov esi, 0xFEC00000
    c.extend_from_slice(&[0xC7, 0x06, 0x1D, 0x00, 0x00, 0x00]); // IOREGSEL = 0x1D (GSI 6 hi)
    c.extend_from_slice(&[0xC7, 0x46, 0x10, 0x00, 0x00, 0x00, 0x00]); // IOWIN = 0
    c.extend_from_slice(&[0xC7, 0x06, 0x1C, 0x00, 0x00, 0x00]); // IOREGSEL = 0x1C (GSI 6 lo)
    c.extend_from_slice(&[0xC7, 0x46, 0x10, VTX_NF_IRQ_VECTOR, 0x80, 0x00, 0x00]); // level + vec 0x56

    // 3. VirtIO 1.2 handshake + RX Queue 0 + TX Queue 1 ring setup.
    wr_rbx(&mut c, REG_STATUS as u32, 0);
    wr_rbx(&mut c, REG_STATUS as u32, 0x01); // ACKNOWLEDGE
    wr_rbx(&mut c, REG_STATUS as u32, 0x03); // ACKNOWLEDGE | DRIVER
    wr_rbx(&mut c, REG_DRIVER_FEATURES_SEL as u32, 0);
    wr_rbx(
        &mut c,
        REG_DRIVER_FEATURES as u32,
        (VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS) as u32,
    );
    wr_rbx(&mut c, REG_DRIVER_FEATURES_SEL as u32, 1);
    wr_rbx(&mut c, REG_DRIVER_FEATURES as u32, 1); // VIRTIO_F_VERSION_1
    wr_rbx(&mut c, REG_STATUS as u32, 0x0B); // | FEATURES_OK

    // Queue 0 (RX)
    wr_rbx(&mut c, REG_QUEUE_SEL as u32, VTX_NET_QUEUE_RX);
    wr_rbx(&mut c, REG_QUEUE_NUM as u32, 16);
    wr_rbx(&mut c, REG_QUEUE_DESC_LOW as u32, VTX_NF_RX_DESC_GPA as u32);
    wr_rbx(&mut c, REG_QUEUE_DESC_HIGH as u32, 0);
    wr_rbx(
        &mut c,
        REG_QUEUE_DRIVER_LOW as u32,
        VTX_NF_RX_AVAIL_GPA as u32,
    );
    wr_rbx(&mut c, REG_QUEUE_DRIVER_HIGH as u32, 0);
    wr_rbx(
        &mut c,
        REG_QUEUE_DEVICE_LOW as u32,
        VTX_NF_RX_USED_GPA as u32,
    );
    wr_rbx(&mut c, REG_QUEUE_DEVICE_HIGH as u32, 0);
    wr_rbx(&mut c, REG_QUEUE_READY as u32, 1);

    // Queue 1 (TX)
    wr_rbx(&mut c, REG_QUEUE_SEL as u32, VTX_NET_QUEUE_TX);
    wr_rbx(&mut c, REG_QUEUE_NUM as u32, 16);
    wr_rbx(&mut c, REG_QUEUE_DESC_LOW as u32, VTX_NF_TX_DESC_GPA as u32);
    wr_rbx(&mut c, REG_QUEUE_DESC_HIGH as u32, 0);
    wr_rbx(
        &mut c,
        REG_QUEUE_DRIVER_LOW as u32,
        VTX_NF_TX_AVAIL_GPA as u32,
    );
    wr_rbx(&mut c, REG_QUEUE_DRIVER_HIGH as u32, 0);
    wr_rbx(
        &mut c,
        REG_QUEUE_DEVICE_LOW as u32,
        VTX_NF_TX_USED_GPA as u32,
    );
    wr_rbx(&mut c, REG_QUEUE_DEVICE_HIGH as u32, 0);
    wr_rbx(&mut c, REG_QUEUE_READY as u32, 1);
    wr_rbx(&mut c, REG_STATUS as u32, 0x0F); // | DRIVER_OK

    // 4. Post RX desc 0 on Queue 0, submit TX desc 0 on Queue 1, notify TX Queue 1, wait for IRQ.
    st_word_imm(&mut c, (VTX_NF_RX_AVAIL_GPA + 4) as u32, 0);
    st_word_imm(&mut c, (VTX_NF_RX_AVAIL_GPA + 2) as u32, 1);
    st_word_imm(&mut c, (VTX_NF_TX_AVAIL_GPA + 4) as u32, 0);
    st_word_imm(&mut c, (VTX_NF_TX_AVAIL_GPA + 2) as u32, 1);
    wr_rbx(&mut c, REG_QUEUE_NOTIFY as u32, VTX_NET_QUEUE_TX);
    c.extend_from_slice(&[0xFB, 0xF4, 0xFA]); // sti; hlt; cli

    // 5. Record RX used.idx, used.ring[0].len, and first 16 bytes of received payload in scratch.
    c.extend_from_slice(&[0x0F, 0xB7, 0x04, 0x25]); // movzx eax, word ptr [VTX_NF_RX_USED_GPA + 2]
    c.extend_from_slice(&((VTX_NF_RX_USED_GPA + 2) as u32).to_le_bytes());
    st_qword_rax(&mut c, (VTX_NF_SCRATCH_GPA + 0x28) as u32);

    c.extend_from_slice(&[0x8B, 0x04, 0x25]); // mov eax, dword ptr [VTX_NF_RX_USED_GPA + 8]
    c.extend_from_slice(&((VTX_NF_RX_USED_GPA + 8) as u32).to_le_bytes());
    st_qword_rax(&mut c, (VTX_NF_SCRATCH_GPA + 0x30) as u32);

    let rx_payload_gpa =
        (VTX_NF_RX_BUF_GPA + (VIRTIO_NET_HDR_BYTES + VIRTIO_NET_MIN_ETH_FRAME) as u64) as u32;
    c.extend_from_slice(&[0x48, 0x8B, 0x04, 0x25]); // mov rax, qword ptr [rx_payload_gpa]
    c.extend_from_slice(&rx_payload_gpa.to_le_bytes());
    st_qword_rax(&mut c, (VTX_NF_SCRATCH_GPA + 0x38) as u32);
    c.extend_from_slice(&[0x48, 0x8B, 0x04, 0x25]); // mov rax, qword ptr [rx_payload_gpa + 8]
    c.extend_from_slice(&(rx_payload_gpa + 8).to_le_bytes());
    st_qword_rax(&mut c, (VTX_NF_SCRATCH_GPA + 0x40) as u32);

    // 6. Render deterministic 64x32 RGBA8888 checkerboard/gradient LIVE into guest RAM 0x30000.
    c.push(0xBF);
    c.extend_from_slice(&(VTX_NF_FB_GPA as u32).to_le_bytes()); // mov edi, 0x00030000
    c.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (y = 0)
    let y_loop = c.len();
    c.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx (x = 0)
    let x_loop = c.len();
    c.extend_from_slice(&[0x89, 0xC8]); // mov eax, ecx (x)
    c.extend_from_slice(&[0x31, 0xD0]); // xor eax, edx (x ^ y)
    c.extend_from_slice(&[0xC1, 0xE0, 0x10]); // shl eax, 16 (R)
    c.extend_from_slice(&[0x41, 0x89, 0xD0]); // mov r8d, edx (y)
    c.extend_from_slice(&[0x41, 0xC1, 0xE0, 0x0B]); // shl r8d, 11 (G = (y * 8) << 8)
    c.extend_from_slice(&[0x44, 0x09, 0xC0]); // or eax, r8d
    c.extend_from_slice(&[0x41, 0x89, 0xC8]); // mov r8d, ecx (x)
    c.extend_from_slice(&[0x41, 0xC1, 0xE0, 0x02]); // shl r8d, 2 (B = x * 4)
    c.extend_from_slice(&[0x44, 0x09, 0xC0]); // or eax, r8d
    c.extend_from_slice(&[0x0D, 0x00, 0x00, 0x00, 0xFF]); // or eax, 0xFF000000 (A = 0xFF)
    c.extend_from_slice(&[0x89, 0x07]); // mov dword ptr [rdi], eax
    c.extend_from_slice(&[0x48, 0x83, 0xC7, 0x04]); // add rdi, 4
    c.extend_from_slice(&[0xFF, 0xC1]); // inc ecx
    c.extend_from_slice(&[0x83, 0xF9, VTX_FB_PROBE_WIDTH as u8]); // cmp ecx, 64
    let jb_x_rel = ((x_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x72, jb_x_rel as u8]); // jb x_loop
    c.extend_from_slice(&[0xFF, 0xC2]); // inc edx
    c.extend_from_slice(&[0x83, 0xFA, VTX_FB_PROBE_HEIGHT as u8]); // cmp edx, 32
    let jb_y_rel = ((y_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x72, jb_y_rel as u8]); // jb y_loop

    // 7. Program VtxGuestFramebuffer at 0xD000_3000, ring PRESENT_BELL, read back seq & CRC32.
    c.push(0xBB);
    c.extend_from_slice(&(VTX_FB_MMIO_GPA as u32).to_le_bytes()); // mov ebx, 0xD0003000
    rd_rbx(&mut c, FB_REG_MAGIC as u32);
    st_qword_rax(&mut c, (VTX_NF_SCRATCH_GPA + 0x48) as u32);
    wr_rbx(&mut c, FB_REG_WIDTH as u32, VTX_FB_PROBE_WIDTH);
    wr_rbx(&mut c, FB_REG_HEIGHT as u32, VTX_FB_PROBE_HEIGHT);
    wr_rbx(&mut c, FB_REG_STRIDE as u32, VTX_FB_PROBE_STRIDE);
    wr_rbx(&mut c, FB_REG_GPA_LO as u32, VTX_NF_FB_GPA as u32);
    wr_rbx(&mut c, FB_REG_GPA_HI as u32, 0);
    wr_rbx(&mut c, FB_REG_DIRTY_XY as u32, 0);
    wr_rbx(
        &mut c,
        FB_REG_DIRTY_WH as u32,
        (VTX_FB_PROBE_HEIGHT << 16) | VTX_FB_PROBE_WIDTH,
    );
    wr_rbx(&mut c, FB_REG_PRESENT_BELL as u32, 1);
    rd_rbx(&mut c, FB_REG_PRESENT_SEQ as u32);
    st_qword_rax(&mut c, (VTX_NF_SCRATCH_GPA + 0x50) as u32);
    rd_rbx(&mut c, FB_REG_LAST_CRC32 as u32);
    st_qword_rax(&mut c, (VTX_NF_SCRATCH_GPA + 0x58) as u32);

    // 8. Report `(rdi = irq_count, rsi = fb_seq, rdx = fb_crc32)` via VMCALL(70) and halt.
    c.extend_from_slice(&[0x48, 0x8B, 0x3C, 0x25]); // mov rdi, [0xB000]
    c.extend_from_slice(&(VTX_NF_SCRATCH_GPA as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8B, 0x34, 0x25]); // mov rsi, [0xB050]
    c.extend_from_slice(&((VTX_NF_SCRATCH_GPA + 0x50) as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8B, 0x14, 0x25]); // mov rdx, [0xB058]
    c.extend_from_slice(&((VTX_NF_SCRATCH_GPA + 0x58) as u32).to_le_bytes());
    c.push(0xB8);
    c.extend_from_slice(&(VTX_NF_VMCALL_REPORT as u32).to_le_bytes()); // mov eax, 70
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall
    c.extend_from_slice(&[0xFA, 0xF4]); // cli; hlt
    c
}

/// Populates a 2 MiB guest RAM buffer for `POST /vm/vtx_net_fb_probe` with 4-level identity
/// paging covering `[0, 4 GiB)`, GDT/TSS/IDT (vector `0x56` -> ISR at `0x10400`), pre-wired RX/TX
/// descriptor entries, outbound TX Ethernet frame, and the 64-bit guest probe code.
pub fn populate_vtx_net_fb_probe_ram(ram: &mut [u8]) -> Result<(), VtxVirtioNetSnapshotError> {
    if ram.len() < VTX_NF_RAM_BYTES {
        return Err(VtxVirtioNetSnapshotError::TooShort);
    }
    ram[..VTX_NF_RAM_BYTES].fill(0);

    let wr64 = |buf: &mut [u8], gpa: u64, val: u64| {
        let off = gpa as usize;
        buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
    };
    let wr32 = |buf: &mut [u8], gpa: u64, val: u32| {
        let off = gpa as usize;
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };
    let wr16 = |buf: &mut [u8], gpa: u64, val: u16| {
        let off = gpa as usize;
        buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
    };

    // Identity 4-level page tables mapping [0, 4 GiB) via 2 MiB pages.
    wr64(ram, VTX_NF_PML4_GPA, VTX_NF_PDPT_GPA | 0x03);
    for gib in 0..4u64 {
        let pd_gpa = VTX_NF_PD_BASE_GPA + gib * PAGE_4K;
        wr64(ram, VTX_NF_PDPT_GPA + gib * 8, pd_gpa | 0x03);
        for idx in 0..512u64 {
            let paddr = (gib << 30) | (idx << 21);
            wr64(ram, pd_gpa + idx * 8, paddr | 0x83);
        }
    }

    // 64-bit GDT: null, 0x08 code64, 0x10 data64, 0x18..0x27 64-bit Busy TSS.
    wr64(ram, VTX_NF_GDT_GPA, 0);
    wr64(ram, VTX_NF_GDT_GPA + 8, 0x00AF_9A00_0000_FFFF);
    wr64(ram, VTX_NF_GDT_GPA + 16, 0x00CF_9200_0000_FFFF);
    let tss_lo = (0x67u64)
        | ((VTX_NF_TSS_GPA & 0x00FF_FFFF) << 16)
        | (0x8Bu64 << 40)
        | (((VTX_NF_TSS_GPA >> 24) & 0xFF) << 56);
    wr64(ram, VTX_NF_GDT_GPA + 24, tss_lo);
    wr64(ram, VTX_NF_GDT_GPA + 32, VTX_NF_TSS_GPA >> 32);

    // 64-bit IDT gate for vector 0x56 (VTX_NF_IRQ_VECTOR) -> VTX_NF_ISR_GPA.
    let gate_gpa = VTX_NF_IDT_GPA + u64::from(VTX_NF_IRQ_VECTOR) * 16;
    let lo = (VTX_NF_ISR_GPA & 0xFFFF)
        | (0x0008u64 << 16)
        | (0x8E00u64 << 32)
        | (((VTX_NF_ISR_GPA >> 16) & 0xFFFF) << 48);
    wr64(ram, gate_gpa, lo);
    wr64(ram, gate_gpa + 8, VTX_NF_ISR_GPA >> 32);

    // RX Queue 0 desc 0: single writable buffer at VTX_NF_RX_BUF_GPA (12 + 1514 bytes).
    wr64(ram, VTX_NF_RX_DESC_GPA, VTX_NF_RX_BUF_GPA);
    wr32(
        ram,
        VTX_NF_RX_DESC_GPA + 8,
        (VIRTIO_NET_HDR_BYTES + VIRTIO_NET_MAX_ETH_FRAME) as u32,
    );
    wr16(ram, VTX_NF_RX_DESC_GPA + 12, VIRTQ_DESC_F_WRITE);
    wr16(ram, VTX_NF_RX_DESC_GPA + 14, 0);

    // TX Queue 1 desc 0: single device-readable buffer at VTX_NF_TX_BUF_GPA (12 + 78 = 90 bytes).
    let tx_eth = build_probe_tx_eth_frame(VTX_NET_DEFAULT_MAC);
    let tx_total = VIRTIO_NET_HDR_BYTES + tx_eth.len();
    let tx_off = VTX_NF_TX_BUF_GPA as usize;
    ram[tx_off..tx_off + VIRTIO_NET_HDR_BYTES].fill(0);
    ram[tx_off + VIRTIO_NET_HDR_BYTES..tx_off + tx_total].copy_from_slice(&tx_eth);

    wr64(ram, VTX_NF_TX_DESC_GPA, VTX_NF_TX_BUF_GPA);
    wr32(ram, VTX_NF_TX_DESC_GPA + 8, tx_total as u32);
    wr16(ram, VTX_NF_TX_DESC_GPA + 12, 0);
    wr16(ram, VTX_NF_TX_DESC_GPA + 14, 0);

    // Install guest probe code and vector 0x56 ISR.
    let code = build_vtx_net_fb_guest_code();
    let code_off = VTX_NF_CODE_GPA as usize;
    ram[code_off..code_off + code.len()].copy_from_slice(&code);
    let isr_off = VTX_NF_ISR_GPA as usize;
    ram[isr_off..isr_off + VTX_NF_ISR_CODE.len()].copy_from_slice(VTX_NF_ISR_CODE);
    Ok(())
}

/// Builds the validated initial 64-bit VMCS guest state for `POST /vm/vtx_net_fb_probe`.
pub fn net_fb_probe_guest_state(
    caps: &VmxCapabilities,
) -> Result<VmcsGuestState, VmcsValidationError> {
    let mut state = VmcsGuestState::identity_long_mode_64(
        caps,
        VTX_NF_PML4_GPA,
        VTX_NF_GDT_GPA,
        VTX_NF_TSS_GPA,
        VTX_NF_CODE_GPA,
        VTX_NF_STACK_TOP_GPA,
    )?;
    state.idtr_base = VTX_NF_IDT_GPA;
    state.idtr_limit = 0x0FFF;
    state.ia32_pat = DEFAULT_GUEST_PAT;
    state.ia32_efer = EFER_LME | EFER_LMA;
    state.validate(caps)?;
    Ok(state)
}
