//! Pure-safe VirtIO 1.2 `virtio-mmio` v2 Input Device (`VIRTIO_ID_INPUT = 18`), cohesive
//! multi-plane Intel VT-x container session (`VtxContainerSession`), and Ring-3 Linux 6.18.65
//! container end-to-end probe builder (`#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`).
//!
//! Completes the full container runtime device plane on Intel VT-x:
//! - Modern VirtIO 1.2 `virtio-mmio` v2 Input transport (`ID_NAME`, `ID_SERIAL`, `ID_DEVIDS`,
//!   `PROP_BITS`, `EV_BITS` for `EV_SYN`/`EV_KEY`/`EV_REL`/`EV_ABS`, `ABS_INFO` `0..32767`,
//!   `eventq` Queue 0 + `statusq` Queue 1), with zero heap allocations in steady-state event
//!   queuing and split-virtqueue delivery, bounded backpressure, cycle-checked descriptor walks,
//!   and IEEE CRC32-authenticated snapshot/restore (`CRNVTXI1`).
//! - Cohesive [`VtxContainerSession`] combining `VtxDeviceBus` + `VtxVirtioBlk` (`0xD000_1000`,
//!   GSI 5) + `VtxVirtioNet` (`0xD000_2000`, GSI 6) + `VtxGuestFramebuffer` (`0xD000_3000`) +
//!   `VtxVirtioInput` (`0xD000_4000`, GSI 3), plus IPv4/UDP loopback validation and the Ring-3
//!   Linux 6.18.65 graphical/interactive/networked/block + CoW zygote `/init` ELF builder.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

use crate::npt_plan::PAGE_4K;
use crate::vtx_devices::VtxDeviceBus;
use crate::vtx_mmio::crc32_ieee;
use crate::vtx_net_fb::{
    VTX_FB_MMIO_GPA, VTX_FB_PROBE_HEIGHT, VTX_FB_PROBE_STRIDE, VTX_FB_PROBE_WIDTH,
    VTX_NET_DEFAULT_MAC, VTX_NET_GSI, VTX_NET_MMIO_GPA, VtxGuestFramebuffer, VtxVirtioNet,
    build_expected_probe_fb_surface, expected_probe_fb_pixel,
};
use crate::vtx_smp::build_vtx_initramfs_with_init;
use crate::vtx_virtio::{
    REG_CONFIG_BASE, REG_CONFIG_GENERATION, REG_DEVICE_FEATURES, REG_DEVICE_FEATURES_SEL,
    REG_DEVICE_ID, REG_DRIVER_FEATURES, REG_DRIVER_FEATURES_SEL, REG_INTERRUPT_ACK,
    REG_INTERRUPT_STATUS, REG_MAGIC_VALUE, REG_QUEUE_DESC_HIGH, REG_QUEUE_DESC_LOW,
    REG_QUEUE_DEVICE_HIGH, REG_QUEUE_DEVICE_LOW, REG_QUEUE_DRIVER_HIGH, REG_QUEUE_DRIVER_LOW,
    REG_QUEUE_NOTIFY, REG_QUEUE_NUM, REG_QUEUE_NUM_MAX, REG_QUEUE_READY, REG_QUEUE_SEL, REG_STATUS,
    REG_VENDOR_ID, REG_VERSION, VIRTIO_F_VERSION_1, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VERSION_MODERN,
    VIRTIO_STATUS_DRIVER_OK, VIRTIO_STATUS_FAILED, VIRTIO_STATUS_FEATURES_OK,
    VIRTIO_VENDOR_ID_CRANOS, VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
    VTX_VIRTIO_GSI, VTX_VIRTIO_MAX_CHAIN_LEN, VTX_VIRTIO_MMIO_SIZE, VTX_VIRTIO_QUEUE_MAX,
    VtxVirtioBlk, build_vtx_virtio_probe_disk,
};
use crate::win_snapshot::bin::{BinReader, BinWriter};

// ============================================================================
// VirtIO 1.2 Input Architectural Constants (VirtIO Spec §5.8)
// ============================================================================

/// VirtIO subsystem device ID for input devices (`18`).
pub const VIRTIO_DEVICE_ID_INPUT: u32 = 18;
/// Default VirtIO-MMIO input device base GPA (`0xD000_4000`, matches `virtio-mmio.3`).
pub const VTX_INPUT_MMIO_GPA: u64 = 0xD000_4000;
/// VirtIO-MMIO input register window size (4 KiB).
pub const VTX_INPUT_MMIO_SIZE: u64 = VTX_VIRTIO_MMIO_SIZE;
/// Default IOAPIC GSI line for `VtxVirtioInput` (`3`, matches `4K@0xd0004000:3`).
pub const VTX_INPUT_GSI: u8 = 3;

/// Virtqueue index `0`: device-to-guest input event queue (`eventq`).
pub const VTX_INPUT_QUEUE_EVENT: u32 = 0;
/// Virtqueue index `1`: guest-to-device LED/status feedback queue (`statusq`).
pub const VTX_INPUT_QUEUE_STATUS: u32 = 1;

/// Fixed capacity of the inline zero-alloc pending event ring buffer (`64` events).
pub const VTX_INPUT_MAX_PENDING: usize = 64;
/// Encoded byte size of one Linux `struct virtio_input_event` (`8` bytes).
pub const VIRTIO_INPUT_EVENT_BYTES: usize = 8;

/// Config `select` value: unset (`0x00`).
pub const VIRTIO_INPUT_CFG_UNSET: u8 = 0x00;
/// Config `select` value: human-readable device name (`0x01`).
pub const VIRTIO_INPUT_CFG_ID_NAME: u8 = 0x01;
/// Config `select` value: device serial string (`0x02`).
pub const VIRTIO_INPUT_CFG_ID_SERIAL: u8 = 0x02;
/// Config `select` value: `virtio_input_devids` struct (`0x03`).
pub const VIRTIO_INPUT_CFG_ID_DEVIDS: u8 = 0x03;
/// Config `select` value: `INPUT_PROP_*` bitmap (`0x10`).
pub const VIRTIO_INPUT_CFG_PROP_BITS: u8 = 0x10;
/// Config `select` value: supported event codes bitmap for `subsel = EV_*` (`0x11`).
pub const VIRTIO_INPUT_CFG_EV_BITS: u8 = 0x11;
/// Config `select` value: `virtio_input_absinfo` for `subsel = ABS_*` (`0x12`).
pub const VIRTIO_INPUT_CFG_ABS_INFO: u8 = 0x12;

/// Linux `EV_SYN` synchronization event type (`0`).
pub const EV_SYN: u16 = 0x00;
/// Linux `EV_KEY` key/button event type (`1`).
pub const EV_KEY: u16 = 0x01;
/// Linux `EV_REL` relative axis event type (`2`).
pub const EV_REL: u16 = 0x02;
/// Linux `EV_ABS` absolute axis event type (`3`).
pub const EV_ABS: u16 = 0x03;

/// Linux `SYN_REPORT` code (`0`).
pub const SYN_REPORT: u16 = 0;
/// Linux `KEY_ENTER` code (`28`).
pub const KEY_ENTER: u16 = 28;
/// Linux `KEY_A` code (`30`).
pub const KEY_A: u16 = 30;
/// Linux `BTN_LEFT` mouse button code (`0x110`).
pub const BTN_LEFT: u16 = 0x110;
/// Linux `REL_X` code (`0`).
pub const REL_X: u16 = 0;
/// Linux `REL_Y` code (`1`).
pub const REL_Y: u16 = 1;
/// Linux `ABS_X` code (`0`).
pub const ABS_X: u16 = 0;
/// Linux `ABS_Y` code (`1`).
pub const ABS_Y: u16 = 1;
/// Maximum absolute pointer coordinate (`32767`).
pub const VTX_INPUT_ABS_MAX: u32 = 32_767;

/// Human-readable device name exposed via `VIRTIO_INPUT_CFG_ID_NAME`.
pub const VTX_INPUT_DEVICE_NAME: &[u8] = b"CranOS VT-x Keyboard+Pointer";
/// Device serial string exposed via `VIRTIO_INPUT_CFG_ID_SERIAL`.
pub const VTX_INPUT_DEVICE_SERIAL: &[u8] = b"CRNVTX-INP-0001";

/// Binary magic header for [`VtxVirtioInputSnapshot`] (`CRNVTXI1`).
pub const VTX_INPUT_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXI1";
/// Binary schema version for [`VtxVirtioInputSnapshot`].
pub const VTX_INPUT_SNAPSHOT_VERSION: u32 = 1;

// ============================================================================
// VirtIO Input Event & Split-Virtqueue Transport (`VtxVirtioInput`)
// ============================================================================

/// 8-byte Linux `struct virtio_input_event` (`type_le16`, `code_le16`, `value_le32`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VirtioInputEvent {
    pub ev_type: u16,
    pub code: u16,
    pub value: u32,
}

impl VirtioInputEvent {
    /// Creates a new [`VirtioInputEvent`].
    pub const fn new(ev_type: u16, code: u16, value: u32) -> Self {
        Self {
            ev_type,
            code,
            value,
        }
    }

    /// Creates a standard `EV_SYN / SYN_REPORT` frame delimiter event.
    pub const fn syn_report() -> Self {
        Self::new(EV_SYN, SYN_REPORT, 0)
    }

    /// Encodes this event into its 8-byte little-endian VirtIO wire layout.
    pub const fn to_le_bytes(self) -> [u8; VIRTIO_INPUT_EVENT_BYTES] {
        let t = self.ev_type.to_le_bytes();
        let c = self.code.to_le_bytes();
        let v = self.value.to_le_bytes();
        [t[0], t[1], c[0], c[1], v[0], v[1], v[2], v[3]]
    }

    /// Encodes this event into a single little-endian `u64` word.
    pub const fn to_u64(self) -> u64 {
        u64::from_le_bytes(self.to_le_bytes())
    }

    /// Decodes an 8-byte little-endian VirtIO wire record into a [`VirtioInputEvent`].
    pub const fn from_le_bytes(bytes: [u8; VIRTIO_INPUT_EVENT_BYTES]) -> Self {
        Self {
            ev_type: u16::from_le_bytes([bytes[0], bytes[1]]),
            code: u16::from_le_bytes([bytes[2], bytes[3]]),
            value: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        }
    }
}

/// Split-virtqueue register and index state for one VirtIO-Input queue (`eventq` or `statusq`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioInputQueue {
    pub queue_num: u32,
    pub queue_ready: u32,
    pub desc_addr: u64,
    pub avail_addr: u64,
    pub used_addr: u64,
    pub last_avail_idx: u16,
}

/// Cumulative runtime telemetry for [`VtxVirtioInput`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioInputStats {
    pub mmio_reads: u64,
    pub mmio_writes: u64,
    pub queue_notifies: u64,
    pub events_pushed: u64,
    pub events_delivered: u64,
    pub events_dropped: u64,
    pub status_events_rx: u64,
    pub malformed_chains: u64,
    pub irqs_raised: u64,
    pub irqs_acked: u64,
}

/// Side effects reported by [`VtxVirtioInput::mmio_write`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioInputMmioEffect {
    pub notify_queue: Option<u32>,
    pub irq_level: bool,
}

/// Result of delivering queued input events into `eventq` (Queue 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioInputDeliverResult {
    pub delivered: usize,
    pub malformed: usize,
    pub remaining: usize,
    pub irq_level: bool,
}

/// Result of draining guest LED/status feedback descriptors from `statusq` (Queue 1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioInputStatusResult {
    pub drained: usize,
    pub malformed: usize,
    pub irq_level: bool,
}

/// Pure-safe VirtIO 1.2 `virtio-mmio` v2 Input device with zero-alloc inline event ring buffer.
#[derive(Clone, Debug)]
pub struct VtxVirtioInput {
    mmio_base: u64,
    gsi: u8,
    device_features_sel: u32,
    driver_features_sel: u32,
    driver_features: u64,
    queue_sel: u32,
    event_queue: VtxVirtioInputQueue,
    status_queue: VtxVirtioInputQueue,
    interrupt_status: u32,
    status: u32,
    config_generation: u32,
    cfg_select: u8,
    cfg_subsel: u8,
    pending_buf: [VirtioInputEvent; VTX_INPUT_MAX_PENDING],
    pending_head: usize,
    pending_len: usize,
    stats: VtxVirtioInputStats,
}

impl VtxVirtioInput {
    /// Creates a new modern VirtIO 1.2 Input device mapped at `mmio_base` on IOAPIC `gsi`.
    pub const fn new(mmio_base: u64, gsi: u8) -> Self {
        Self {
            mmio_base,
            gsi,
            device_features_sel: 0,
            driver_features_sel: 0,
            driver_features: 0,
            queue_sel: 0,
            event_queue: VtxVirtioInputQueue {
                queue_num: 0,
                queue_ready: 0,
                desc_addr: 0,
                avail_addr: 0,
                used_addr: 0,
                last_avail_idx: 0,
            },
            status_queue: VtxVirtioInputQueue {
                queue_num: 0,
                queue_ready: 0,
                desc_addr: 0,
                avail_addr: 0,
                used_addr: 0,
                last_avail_idx: 0,
            },
            interrupt_status: 0,
            status: 0,
            config_generation: 0,
            cfg_select: 0,
            cfg_subsel: 0,
            pending_buf: [VirtioInputEvent {
                ev_type: 0,
                code: 0,
                value: 0,
            }; VTX_INPUT_MAX_PENDING],
            pending_head: 0,
            pending_len: 0,
            stats: VtxVirtioInputStats {
                mmio_reads: 0,
                mmio_writes: 0,
                queue_notifies: 0,
                events_pushed: 0,
                events_delivered: 0,
                events_dropped: 0,
                status_events_rx: 0,
                malformed_chains: 0,
                irqs_raised: 0,
                irqs_acked: 0,
            },
        }
    }

    /// Returns the MMIO base GPA of this VirtIO-Input transport.
    pub const fn mmio_base(&self) -> u64 {
        self.mmio_base
    }

    /// Returns the IOAPIC GSI line asserted for queue notifications.
    pub const fn gsi(&self) -> u8 {
        self.gsi
    }

    /// Returns `true` when `gpa` falls inside this device's 4 KiB MMIO register window.
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        gpa >= self.mmio_base && gpa < self.mmio_base.saturating_add(VTX_INPUT_MMIO_SIZE)
    }

    /// Returns the currently asserted interrupt line state (`InterruptStatus != 0`).
    pub const fn irq_level(&self) -> bool {
        self.interrupt_status != 0
    }

    /// Returns cumulative input transport telemetry counters.
    pub const fn stats(&self) -> VtxVirtioInputStats {
        self.stats
    }

    /// Returns the number of queued host input events awaiting guest consumption.
    pub const fn pending_len(&self) -> usize {
        self.pending_len
    }

    /// Returns the current `eventq` (`0`) or `statusq` (`1`) split-virtqueue state.
    pub const fn queue(&self, idx: u32) -> Option<VtxVirtioInputQueue> {
        match idx {
            VTX_INPUT_QUEUE_EVENT => Some(self.event_queue),
            VTX_INPUT_QUEUE_STATUS => Some(self.status_queue),
            _ => None,
        }
    }

    /// Enqueues one [`VirtioInputEvent`] into the fixed inline ring buffer (zero heap allocation).
    /// Returns `false` and increments `events_dropped` when the 64-slot buffer is full.
    pub fn push_event(&mut self, ev: VirtioInputEvent) -> bool {
        if self.pending_len >= VTX_INPUT_MAX_PENDING {
            self.stats.events_dropped = self.stats.events_dropped.saturating_add(1);
            return false;
        }
        let tail = (self.pending_head + self.pending_len) % VTX_INPUT_MAX_PENDING;
        self.pending_buf[tail] = ev;
        self.pending_len += 1;
        self.stats.events_pushed = self.stats.events_pushed.saturating_add(1);
        true
    }

    /// Enqueues a keyboard/button press or release followed by `EV_SYN / SYN_REPORT`.
    /// Rejects atomically (pushes neither event) if fewer than 2 slots remain.
    pub fn push_key(&mut self, code: u16, pressed: bool) -> bool {
        if self.pending_len + 2 > VTX_INPUT_MAX_PENDING {
            self.stats.events_dropped = self.stats.events_dropped.saturating_add(2);
            return false;
        }
        let _ = self.push_event(VirtioInputEvent::new(EV_KEY, code, u32::from(pressed)));
        let _ = self.push_event(VirtioInputEvent::syn_report());
        true
    }

    /// Enqueues an absolute pointer move `(x, y)` clamped to `0..=32767` followed by `EV_SYN`.
    /// Rejects atomically if fewer than 3 slots remain.
    pub fn push_abs_pointer(&mut self, x: u32, y: u32) -> bool {
        if self.pending_len + 3 > VTX_INPUT_MAX_PENDING {
            self.stats.events_dropped = self.stats.events_dropped.saturating_add(3);
            return false;
        }
        let _ = self.push_event(VirtioInputEvent::new(
            EV_ABS,
            ABS_X,
            x.min(VTX_INPUT_ABS_MAX),
        ));
        let _ = self.push_event(VirtioInputEvent::new(
            EV_ABS,
            ABS_Y,
            y.min(VTX_INPUT_ABS_MAX),
        ));
        let _ = self.push_event(VirtioInputEvent::syn_report());
        true
    }

    /// Pops the oldest pending [`VirtioInputEvent`] directly (used by Ring-3 hypercall bridges
    /// and internal `eventq` delivery) with zero heap allocations.
    pub fn pop_pending_event(&mut self) -> Option<VirtioInputEvent> {
        if self.pending_len == 0 {
            return None;
        }
        let ev = self.pending_buf[self.pending_head];
        self.pending_head = (self.pending_head + 1) % VTX_INPUT_MAX_PENDING;
        self.pending_len -= 1;
        self.stats.events_delivered = self.stats.events_delivered.saturating_add(1);
        Some(ev)
    }

    fn peek_pending_event(&self) -> Option<VirtioInputEvent> {
        if self.pending_len == 0 {
            None
        } else {
            Some(self.pending_buf[self.pending_head])
        }
    }

    /// Resets VirtIO transport registers and clears queued events.
    pub fn reset(&mut self) {
        self.device_features_sel = 0;
        self.driver_features_sel = 0;
        self.driver_features = 0;
        self.queue_sel = 0;
        self.event_queue = VtxVirtioInputQueue::default();
        self.status_queue = VtxVirtioInputQueue::default();
        self.interrupt_status = 0;
        self.status = 0;
        self.cfg_select = 0;
        self.cfg_subsel = 0;
        self.pending_head = 0;
        self.pending_len = 0;
    }

    fn selected_queue(&self) -> Option<&VtxVirtioInputQueue> {
        match self.queue_sel {
            VTX_INPUT_QUEUE_EVENT => Some(&self.event_queue),
            VTX_INPUT_QUEUE_STATUS => Some(&self.status_queue),
            _ => None,
        }
    }

    fn selected_queue_mut(&mut self) -> Option<&mut VtxVirtioInputQueue> {
        match self.queue_sel {
            VTX_INPUT_QUEUE_EVENT => Some(&mut self.event_queue),
            VTX_INPUT_QUEUE_STATUS => Some(&mut self.status_queue),
            _ => None,
        }
    }

    fn config_payload(&self) -> (u8, [u8; 128]) {
        let mut buf = [0u8; 128];
        let size = match self.cfg_select {
            VIRTIO_INPUT_CFG_ID_NAME => {
                let n = VTX_INPUT_DEVICE_NAME.len().min(128);
                buf[..n].copy_from_slice(&VTX_INPUT_DEVICE_NAME[..n]);
                n as u8
            }
            VIRTIO_INPUT_CFG_ID_SERIAL => {
                let n = VTX_INPUT_DEVICE_SERIAL.len().min(128);
                buf[..n].copy_from_slice(&VTX_INPUT_DEVICE_SERIAL[..n]);
                n as u8
            }
            VIRTIO_INPUT_CFG_ID_DEVIDS => {
                // struct virtio_input_devids { bustype: u16, vendor: u16, product: u16, version: u16 }
                buf[0..2].copy_from_slice(&0x0006u16.to_le_bytes()); // BUS_VIRTUAL
                buf[2..4].copy_from_slice(&0xC4A0u16.to_le_bytes()); // CranOS vendor
                buf[4..6].copy_from_slice(&0x0010u16.to_le_bytes()); // VT-x input product
                buf[6..8].copy_from_slice(&0x0001u16.to_le_bytes()); // version 1
                8
            }
            VIRTIO_INPUT_CFG_PROP_BITS => {
                // INPUT_PROP_DIRECT (bit 1) for absolute tablet/pointer coordinates.
                buf[0] = 1 << 1;
                1
            }
            VIRTIO_INPUT_CFG_EV_BITS => match self.cfg_subsel {
                0 => {
                    // Supported EV_* types: EV_SYN(0), EV_KEY(1), EV_REL(2), EV_ABS(3).
                    buf[0] = (1 << EV_SYN) | (1 << EV_KEY) | (1 << EV_REL) | (1 << EV_ABS);
                    1
                }
                1 => {
                    // EV_KEY bitmap: standard keys 1..=127 plus BTN_LEFT..BTN_MIDDLE (0x110..0x112).
                    for byte in &mut buf[0..16] {
                        *byte = 0xFF;
                    }
                    buf[0] &= !1; // key 0 reserved
                    buf[0x110 / 8] |= 0x07; // BTN_LEFT, BTN_RIGHT, BTN_MIDDLE
                    (0x110 / 8 + 1) as u8
                }
                2 => {
                    // EV_REL bitmap: REL_X(0), REL_Y(1).
                    buf[0] = (1 << REL_X) | (1 << REL_Y);
                    1
                }
                3 => {
                    // EV_ABS bitmap: ABS_X(0), ABS_Y(1).
                    buf[0] = (1 << ABS_X) | (1 << ABS_Y);
                    1
                }
                _ => 0,
            },
            VIRTIO_INPUT_CFG_ABS_INFO if self.cfg_subsel <= 1 => {
                // struct virtio_input_absinfo { min, max, fuzz, flat, res: u32 }
                buf[0..4].copy_from_slice(&0u32.to_le_bytes());
                buf[4..8].copy_from_slice(&VTX_INPUT_ABS_MAX.to_le_bytes());
                20
            }
            _ => 0,
        };
        (size, buf)
    }

    fn read_config_byte(&self, off: usize) -> u8 {
        match off {
            0 => self.cfg_select,
            1 => self.cfg_subsel,
            2 => self.config_payload().0,
            3..=7 => 0,
            8..=135 => self.config_payload().1[off - 8],
            _ => 0,
        }
    }

    /// Reads a VirtIO 1.2 Input MMIO register at `offset` (`0..0x1000`, `width` in `1|2|4`).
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
            REG_DEVICE_ID => VIRTIO_DEVICE_ID_INPUT,
            REG_VENDOR_ID => VIRTIO_VENDOR_ID_CRANOS,
            REG_DEVICE_FEATURES => match self.device_features_sel {
                0 => 0,
                1 => (VIRTIO_F_VERSION_1 >> 32) as u32,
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

    /// Writes a VirtIO 1.2 Input MMIO register at `offset` (`0..0x1000`), returning side effects.
    pub fn mmio_write(&mut self, offset: u64, width: u8, val: u32) -> VtxVirtioInputMmioEffect {
        self.stats.mmio_writes = self.stats.mmio_writes.saturating_add(1);
        if offset >= REG_CONFIG_BASE {
            let base = (offset - REG_CONFIG_BASE) as usize;
            let n = usize::from(width.clamp(1, 4));
            for i in 0..n {
                let b = ((val >> (i * 8)) & 0xFF) as u8;
                match base + i {
                    0 => self.cfg_select = b,
                    1 => self.cfg_subsel = b,
                    _ => {}
                }
            }
            return VtxVirtioInputMmioEffect {
                notify_queue: None,
                irq_level: self.irq_level(),
            };
        }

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
                if val == VTX_INPUT_QUEUE_EVENT || val == VTX_INPUT_QUEUE_STATUS {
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
        VtxVirtioInputMmioEffect {
            notify_queue,
            irq_level: self.irq_level(),
        }
    }

    fn is_queue_usable(&self, q: &VtxVirtioInputQueue) -> bool {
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

    /// Delivers queued input events into guest-posted writable `eventq` (Queue 0) buffers with
    /// zero heap allocations, cycle checks, and IOAPIC IRQ signaling.
    pub fn deliver_pending_to_eventq<R, W>(
        &mut self,
        mut read_gpa: R,
        mut write_gpa: W,
    ) -> VtxVirtioInputDeliverResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let q = self.event_queue;
        if self.pending_len == 0 || !self.is_queue_usable(&q) {
            return VtxVirtioInputDeliverResult {
                delivered: 0,
                malformed: 0,
                remaining: self.pending_len,
                irq_level: self.irq_level(),
            };
        }
        let qsize = q.queue_num as u16;
        let Some(avail_idx) = read_u16(q.avail_addr, 2, &mut read_gpa) else {
            self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
            return VtxVirtioInputDeliverResult {
                delivered: 0,
                malformed: 1,
                remaining: self.pending_len,
                irq_level: self.irq_level(),
            };
        };

        let mut delivered = 0usize;
        let mut malformed = 0usize;
        let mut steps = 0usize;
        let max_steps = usize::from(qsize);

        while self.pending_len > 0
            && self.event_queue.last_avail_idx != avail_idx
            && steps < max_steps
        {
            let slot = usize::from(self.event_queue.last_avail_idx) % usize::from(qsize);
            let Some(head) = read_u16(
                self.event_queue.avail_addr,
                4 + (slot as u64) * 2,
                &mut read_gpa,
            ) else {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                malformed += 1;
                break;
            };
            self.event_queue.last_avail_idx = self.event_queue.last_avail_idx.wrapping_add(1);
            steps += 1;

            let Some((segs, seg_count)) = walk_chain_stack(
                &self.event_queue,
                head,
                qsize,
                true,
                VIRTIO_INPUT_EVENT_BYTES,
                &mut read_gpa,
            ) else {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                malformed += 1;
                continue;
            };

            let Some(ev) = self.peek_pending_event() else {
                break;
            };
            let raw = ev.to_le_bytes();
            let mut written = 0usize;
            let mut write_ok = true;
            for &(addr, len) in &segs[..seg_count] {
                if written >= raw.len() {
                    break;
                }
                let take = (raw.len() - written).min(len as usize);
                if !write_gpa(addr, &raw[written..written + take]) {
                    write_ok = false;
                    break;
                }
                written += take;
            }
            if !write_ok
                || !push_used(
                    self.event_queue.used_addr,
                    qsize,
                    head,
                    VIRTIO_INPUT_EVENT_BYTES as u32,
                    &mut read_gpa,
                    &mut write_gpa,
                )
            {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                malformed += 1;
                continue;
            }

            let _ = self.pop_pending_event();
            delivered += 1;
            self.raise_used_irq();
        }

        VtxVirtioInputDeliverResult {
            delivered,
            malformed,
            remaining: self.pending_len,
            irq_level: self.irq_level(),
        }
    }

    /// Drains guest LED/status events posted on `statusq` (Queue 1) with cycle/bounds checks.
    pub fn process_statusq<R, W>(
        &mut self,
        mut read_gpa: R,
        mut write_gpa: W,
    ) -> VtxVirtioInputStatusResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let q = self.status_queue;
        if !self.is_queue_usable(&q) {
            return VtxVirtioInputStatusResult {
                drained: 0,
                malformed: 0,
                irq_level: self.irq_level(),
            };
        }
        let qsize = q.queue_num as u16;
        let Some(avail_idx) = read_u16(q.avail_addr, 2, &mut read_gpa) else {
            self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
            return VtxVirtioInputStatusResult {
                drained: 0,
                malformed: 1,
                irq_level: self.irq_level(),
            };
        };

        let mut drained = 0usize;
        let mut malformed = 0usize;
        let mut steps = 0usize;
        let max_steps = usize::from(qsize);

        while self.status_queue.last_avail_idx != avail_idx && steps < max_steps {
            let slot = usize::from(self.status_queue.last_avail_idx) % usize::from(qsize);
            let Some(head) = read_u16(
                self.status_queue.avail_addr,
                4 + (slot as u64) * 2,
                &mut read_gpa,
            ) else {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                malformed += 1;
                break;
            };
            self.status_queue.last_avail_idx = self.status_queue.last_avail_idx.wrapping_add(1);
            steps += 1;

            if let Some((segs, seg_count)) = walk_chain_stack(
                &self.status_queue,
                head,
                qsize,
                false,
                VIRTIO_INPUT_EVENT_BYTES,
                &mut read_gpa,
            ) {
                let mut raw = [0u8; VIRTIO_INPUT_EVENT_BYTES];
                let mut got = 0usize;
                let mut read_ok = true;
                for &(addr, len) in &segs[..seg_count] {
                    if got >= raw.len() {
                        break;
                    }
                    let take = (raw.len() - got).min(len as usize);
                    if !read_gpa(addr, &mut raw[got..got + take]) {
                        read_ok = false;
                        break;
                    }
                    got += take;
                }
                if read_ok && got == VIRTIO_INPUT_EVENT_BYTES {
                    self.stats.status_events_rx = self.stats.status_events_rx.saturating_add(1);
                    drained += 1;
                } else {
                    self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                    malformed += 1;
                }
            } else {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                malformed += 1;
            }

            if push_used(
                self.status_queue.used_addr,
                qsize,
                head,
                0,
                &mut read_gpa,
                &mut write_gpa,
            ) {
                self.raise_used_irq();
            }
        }

        VtxVirtioInputStatusResult {
            drained,
            malformed,
            irq_level: self.irq_level(),
        }
    }

    fn raise_used_irq(&mut self) {
        if (self.interrupt_status & 1) == 0 {
            self.stats.irqs_raised = self.stats.irqs_raised.saturating_add(1);
        }
        self.interrupt_status |= 1;
    }

    /// Captures a serializable [`VtxVirtioInputSnapshot`] (`CRNVTXI1`).
    pub fn capture_snapshot(&self) -> VtxVirtioInputSnapshot {
        let mut pending_events = Vec::with_capacity(self.pending_len);
        for i in 0..self.pending_len {
            let idx = (self.pending_head + i) % VTX_INPUT_MAX_PENDING;
            pending_events.push(self.pending_buf[idx]);
        }
        VtxVirtioInputSnapshot {
            mmio_base: self.mmio_base,
            gsi: self.gsi,
            device_features_sel: self.device_features_sel,
            driver_features_sel: self.driver_features_sel,
            driver_features: self.driver_features,
            queue_sel: self.queue_sel,
            event_queue: self.event_queue,
            status_queue: self.status_queue,
            interrupt_status: self.interrupt_status,
            status: self.status,
            config_generation: self.config_generation,
            cfg_select: self.cfg_select,
            cfg_subsel: self.cfg_subsel,
            pending_events,
            stats: self.stats,
        }
    }

    /// Restores VirtIO-Input registers, queue indices, pending events, and counters from `snap`.
    pub fn restore_snapshot(
        &mut self,
        snap: &VtxVirtioInputSnapshot,
    ) -> Result<(), VtxVirtioInputSnapshotError> {
        if snap.pending_events.len() > VTX_INPUT_MAX_PENDING {
            return Err(VtxVirtioInputSnapshotError::TooManyPendingEvents(
                snap.pending_events.len(),
            ));
        }
        self.mmio_base = snap.mmio_base;
        self.gsi = snap.gsi;
        self.device_features_sel = snap.device_features_sel;
        self.driver_features_sel = snap.driver_features_sel;
        self.driver_features = snap.driver_features;
        self.queue_sel = snap.queue_sel;
        self.event_queue = snap.event_queue;
        self.status_queue = snap.status_queue;
        self.interrupt_status = snap.interrupt_status;
        self.status = snap.status;
        self.config_generation = snap.config_generation;
        self.cfg_select = snap.cfg_select;
        self.cfg_subsel = snap.cfg_subsel;
        self.pending_head = 0;
        self.pending_len = snap.pending_events.len();
        for (i, &ev) in snap.pending_events.iter().enumerate() {
            self.pending_buf[i] = ev;
        }
        self.stats = snap.stats;
        Ok(())
    }
}

fn read_u16<R: FnMut(u64, &mut [u8]) -> bool>(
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

fn walk_chain_stack<R: FnMut(u64, &mut [u8]) -> bool>(
    q: &VtxVirtioInputQueue,
    head: u16,
    qsize: u16,
    expect_writable: bool,
    min_bytes: usize,
    read_gpa: &mut R,
) -> Option<([(u64, u32); VTX_VIRTIO_MAX_CHAIN_LEN], usize)> {
    let mut segs = [(0u64, 0u32); VTX_VIRTIO_MAX_CHAIN_LEN];
    let mut count = 0usize;
    let mut visited: u128 = 0;
    let mut cur = head;
    let mut total = 0usize;

    loop {
        if cur >= qsize || count >= VTX_VIRTIO_MAX_CHAIN_LEN {
            return None;
        }
        let bit = 1u128 << cur;
        if (visited & bit) != 0 {
            return None;
        }
        visited |= bit;

        let off = q.desc_addr.checked_add(u64::from(cur) * 16)?;
        let mut raw = [0u8; 16];
        if !read_gpa(off, &mut raw) {
            return None;
        }
        let addr = u64::from_le_bytes(raw[0..8].try_into().ok()?);
        let len = u32::from_le_bytes(raw[8..12].try_into().ok()?);
        let flags = u16::from_le_bytes([raw[12], raw[13]]);
        let next = u16::from_le_bytes([raw[14], raw[15]]);

        let is_write = (flags & VIRTQ_DESC_F_WRITE) != 0;
        if (flags & VIRTQ_DESC_F_INDIRECT) != 0 || is_write != expect_writable || len == 0 {
            return None;
        }
        let _ = addr.checked_add(u64::from(len))?;
        segs[count] = (addr, len);
        count += 1;
        total = total.saturating_add(len as usize);

        if (flags & VIRTQ_DESC_F_NEXT) != 0 {
            cur = next;
        } else {
            break;
        }
    }

    if total < min_bytes {
        return None;
    }
    Some((segs, count))
}

fn push_used<R: FnMut(u64, &mut [u8]) -> bool, W: FnMut(u64, &[u8]) -> bool>(
    used_addr: u64,
    qsize: u16,
    head: u16,
    written_len: u32,
    read_gpa: &mut R,
    write_gpa: &mut W,
) -> bool {
    let Some(used_idx) = read_u16(used_addr, 2, read_gpa) else {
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
// CRC32-Authenticated VirtIO-Input Snapshot (`CRNVTXI1`)
// ============================================================================

/// Error decoding a [`VtxVirtioInputSnapshot`] (`CRNVTXI1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxVirtioInputSnapshotError {
    TooShort,
    InvalidMagic,
    UnsupportedVersion(u32),
    LengthMismatch,
    ChecksumMismatch { expected: u32, actual: u32 },
    TooManyPendingEvents(usize),
    InvalidPayload(&'static str),
}

/// Serializable CRC32-protected snapshot of [`VtxVirtioInput`] (`CRNVTXI1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioInputSnapshot {
    pub mmio_base: u64,
    pub gsi: u8,
    pub device_features_sel: u32,
    pub driver_features_sel: u32,
    pub driver_features: u64,
    pub queue_sel: u32,
    pub event_queue: VtxVirtioInputQueue,
    pub status_queue: VtxVirtioInputQueue,
    pub interrupt_status: u32,
    pub status: u32,
    pub config_generation: u32,
    pub cfg_select: u8,
    pub cfg_subsel: u8,
    pub pending_events: Vec<VirtioInputEvent>,
    pub stats: VtxVirtioInputStats,
}

impl VtxVirtioInputSnapshot {
    /// Serializes this snapshot into the `CRNVTXI1` binary format with trailing IEEE CRC32.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(256 + self.pending_events.len() * 8);
        w.put_u64(self.mmio_base);
        w.put_u8(self.gsi);
        w.put_u32(self.device_features_sel);
        w.put_u32(self.driver_features_sel);
        w.put_u64(self.driver_features);
        w.put_u32(self.queue_sel);
        for q in [self.event_queue, self.status_queue] {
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
        w.put_u8(self.cfg_select);
        w.put_u8(self.cfg_subsel);
        w.put_u32(self.pending_events.len() as u32);
        for ev in &self.pending_events {
            w.put_u16(ev.ev_type);
            w.put_u16(ev.code);
            w.put_u32(ev.value);
        }
        for c in [
            self.stats.mmio_reads,
            self.stats.mmio_writes,
            self.stats.queue_notifies,
            self.stats.events_pushed,
            self.stats.events_delivered,
            self.stats.events_dropped,
            self.stats.status_events_rx,
            self.stats.malformed_chains,
            self.stats.irqs_raised,
            self.stats.irqs_acked,
        ] {
            w.put_u64(c);
        }
        let payload = w.into_vec();

        let mut out = Vec::with_capacity(16 + payload.len() + 4);
        out.extend_from_slice(&VTX_INPUT_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_INPUT_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and CRC32-verifies a `CRNVTXI1` binary snapshot fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxVirtioInputSnapshotError> {
        if bytes.len() < 20 {
            return Err(VtxVirtioInputSnapshotError::TooShort);
        }
        if bytes[0..8] != VTX_INPUT_SNAPSHOT_MAGIC {
            return Err(VtxVirtioInputSnapshotError::InvalidMagic);
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != VTX_INPUT_SNAPSHOT_VERSION {
            return Err(VtxVirtioInputSnapshotError::UnsupportedVersion(version));
        }
        let payload_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        if bytes.len() != 16 + payload_len + 4 {
            return Err(VtxVirtioInputSnapshotError::LengthMismatch);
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
            return Err(VtxVirtioInputSnapshotError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let mut r = BinReader::new(&bytes[16..crc_off]);
        let err = VtxVirtioInputSnapshotError::InvalidPayload;
        let mmio_base = r.take_u64().map_err(err)?;
        let gsi = r.take_u8().map_err(err)?;
        let device_features_sel = r.take_u32().map_err(err)?;
        let driver_features_sel = r.take_u32().map_err(err)?;
        let driver_features = r.take_u64().map_err(err)?;
        let queue_sel = r.take_u32().map_err(err)?;
        let read_q =
            |r: &mut BinReader<'_>| -> Result<VtxVirtioInputQueue, VtxVirtioInputSnapshotError> {
                Ok(VtxVirtioInputQueue {
                    queue_num: r.take_u32().map_err(err)?,
                    queue_ready: r.take_u32().map_err(err)?,
                    desc_addr: r.take_u64().map_err(err)?,
                    avail_addr: r.take_u64().map_err(err)?,
                    used_addr: r.take_u64().map_err(err)?,
                    last_avail_idx: r.take_u16().map_err(err)?,
                })
            };
        let event_queue = read_q(&mut r)?;
        let status_queue = read_q(&mut r)?;
        let interrupt_status = r.take_u32().map_err(err)?;
        let status = r.take_u32().map_err(err)?;
        let config_generation = r.take_u32().map_err(err)?;
        let cfg_select = r.take_u8().map_err(err)?;
        let cfg_subsel = r.take_u8().map_err(err)?;
        let pending_count = r.take_u32().map_err(err)? as usize;
        if pending_count > VTX_INPUT_MAX_PENDING {
            return Err(VtxVirtioInputSnapshotError::TooManyPendingEvents(
                pending_count,
            ));
        }
        let mut pending_events = Vec::with_capacity(pending_count);
        for _ in 0..pending_count {
            let ev_type = r.take_u16().map_err(err)?;
            let code = r.take_u16().map_err(err)?;
            let value = r.take_u32().map_err(err)?;
            pending_events.push(VirtioInputEvent::new(ev_type, code, value));
        }
        let stats = VtxVirtioInputStats {
            mmio_reads: r.take_u64().map_err(err)?,
            mmio_writes: r.take_u64().map_err(err)?,
            queue_notifies: r.take_u64().map_err(err)?,
            events_pushed: r.take_u64().map_err(err)?,
            events_delivered: r.take_u64().map_err(err)?,
            events_dropped: r.take_u64().map_err(err)?,
            status_events_rx: r.take_u64().map_err(err)?,
            malformed_chains: r.take_u64().map_err(err)?,
            irqs_raised: r.take_u64().map_err(err)?,
            irqs_acked: r.take_u64().map_err(err)?,
        };
        r.finish().map_err(err)?;

        Ok(Self {
            mmio_base,
            gsi,
            device_features_sel,
            driver_features_sel,
            driver_features,
            queue_sel,
            event_queue,
            status_queue,
            interrupt_status,
            status,
            config_generation,
            cfg_select,
            cfg_subsel,
            pending_events,
            stats,
        })
    }
}

// ============================================================================
// Multi-Plane Container Session (`VtxContainerSession`) + IPv4/UDP Loopback
// ============================================================================

/// Default `virtio-blk` MMIO GPA matching Linux guest `virtio-mmio.0` (`4K@0xd0001000:5`).
pub const VTX_CONTAINER_BLK_MMIO_GPA: u64 = 0xD000_1000;

/// Cohesive multi-plane virtual device set for a live Linux 6.18.65 Intel VT-x container.
pub struct VtxContainerSession {
    pub bus: VtxDeviceBus,
    pub blk: VtxVirtioBlk,
    pub net: VtxVirtioNet,
    pub fb: VtxGuestFramebuffer,
    pub input: VtxVirtioInput,
    pub net_rx_reply: Option<Vec<u8>>,
    pub net_udp_tx_count: u32,
    pub net_udp_rx_count: u32,
}

impl VtxContainerSession {
    /// Initializes a full 5-plane Intel VT-x container session (`bus`, `blk`, `net`, `fb`, `input`).
    pub fn new(tsc_hz: u64) -> Self {
        Self {
            bus: VtxDeviceBus::new(tsc_hz),
            blk: VtxVirtioBlk::new(
                VTX_CONTAINER_BLK_MMIO_GPA,
                VTX_VIRTIO_GSI,
                build_vtx_virtio_probe_disk(),
            ),
            net: VtxVirtioNet::new(VTX_NET_MMIO_GPA, VTX_NET_GSI, VTX_NET_DEFAULT_MAC),
            fb: VtxGuestFramebuffer::new(VTX_FB_MMIO_GPA),
            input: VtxVirtioInput::new(VTX_INPUT_MMIO_GPA, VTX_INPUT_GSI),
            net_rx_reply: None,
            net_udp_tx_count: 0,
            net_udp_rx_count: 0,
        }
    }

    /// Processes an outbound guest Ethernet + IPv4 + UDP frame through the container network plane,
    /// validating headers and staging the deterministic UDP echo reply for guest reception.
    pub fn submit_guest_udp_eth(&mut self, eth_frame: &[u8]) -> Option<usize> {
        let reply = build_container_udp_reply(eth_frame)?;
        self.net_udp_tx_count = self.net_udp_tx_count.saturating_add(1);
        self.net_rx_reply = Some(reply);
        Some(eth_frame.len())
    }

    /// Pops the staged inbound UDP Ethernet reply frame for delivery to Ring-3 userspace.
    pub fn take_guest_udp_reply(&mut self) -> Option<Vec<u8>> {
        let reply = self.net_rx_reply.take()?;
        self.net_udp_rx_count = self.net_udp_rx_count.saturating_add(1);
        Some(reply)
    }
}

/// 8-byte UDP payload transmitted by the Ring-3 Linux container `/init` (`"CRAN_UDP"`).
pub const VTX_CTR_UDP_REQ_PAYLOAD: [u8; 8] = *b"CRAN_UDP";
/// 8-byte UDP payload echoed back by the host network plane (`"CRAN_ACK"`).
pub const VTX_CTR_UDP_ACK_PAYLOAD: [u8; 8] = *b"CRAN_ACK";
/// Total byte length of the Ethernet + IPv4 + UDP probe packet (`14 + 20 + 8 + 8 = 50`).
pub const VTX_CTR_UDP_FRAME_LEN: usize = 50;

fn ipv4_header_checksum(hdr: &[u8; 20]) -> u16 {
    let mut sum = 0u32;
    for chunk in hdr.as_chunks::<2>().0 {
        sum += u32::from(u16::from_be_bytes(*chunk));
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

/// Builds the exact 50-byte Ethernet + IPv4 + UDP request packet sent by Ring-3 `/init`
/// (`10.0.2.15:4000 -> 10.0.2.2:4001`, payload `"CRAN_UDP"`).
pub fn build_container_udp_request_frame() -> [u8; VTX_CTR_UDP_FRAME_LEN] {
    let mut pkt = [0u8; VTX_CTR_UDP_FRAME_LEN];
    // Ethernet header: dst = host MAC, src = VTX_NET_DEFAULT_MAC, EtherType = 0x0800 (IPv4).
    pkt[0..6].copy_from_slice(&[0x02, 0x43, 0x52, 0x41, 0x4E, 0x01]);
    pkt[6..12].copy_from_slice(&VTX_NET_DEFAULT_MAC);
    pkt[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    // IPv4 header (20 bytes): ver=4, ihl=5, total_len=36, proto=17 (UDP), 10.0.2.15 -> 10.0.2.2.
    let mut ip = [0u8; 20];
    ip[0] = 0x45;
    ip[2..4].copy_from_slice(&36u16.to_be_bytes());
    ip[4..6].copy_from_slice(&0x1234u16.to_be_bytes());
    ip[8] = 64; // TTL
    ip[9] = 17; // UDP
    ip[12..16].copy_from_slice(&[10, 0, 2, 15]);
    ip[16..20].copy_from_slice(&[10, 0, 2, 2]);
    let csum = ipv4_header_checksum(&ip);
    ip[10..12].copy_from_slice(&csum.to_be_bytes());
    pkt[14..34].copy_from_slice(&ip);
    // UDP header (8 bytes): sport=4000, dport=4001, len=16, csum=0.
    pkt[34..36].copy_from_slice(&4000u16.to_be_bytes());
    pkt[36..38].copy_from_slice(&4001u16.to_be_bytes());
    pkt[38..40].copy_from_slice(&16u16.to_be_bytes());
    pkt[40..42].copy_from_slice(&0u16.to_be_bytes());
    pkt[42..50].copy_from_slice(&VTX_CTR_UDP_REQ_PAYLOAD);
    pkt
}

/// Validates an inbound guest Ethernet + IPv4 + UDP frame and builds the swapped loopback reply
/// (`"CRAN_UDP"` -> `"CRAN_ACK"`), returning `None` if any header or checksum is invalid.
pub fn build_container_udp_reply(eth_frame: &[u8]) -> Option<Vec<u8>> {
    if eth_frame.len() < 42 || eth_frame.len() > 1514 {
        return None;
    }
    if u16::from_be_bytes([eth_frame[12], eth_frame[13]]) != 0x0800 {
        return None;
    }
    let ip: [u8; 20] = eth_frame[14..34].try_into().ok()?;
    if ip[0] != 0x45 || ip[9] != 17 {
        return None;
    }
    let ip_total = usize::from(u16::from_be_bytes([ip[2], ip[3]]));
    if ip_total < 28 || 14 + ip_total > eth_frame.len() {
        return None;
    }
    if ipv4_header_checksum(&ip) != 0 {
        return None;
    }
    let udp_len = usize::from(u16::from_be_bytes([eth_frame[38], eth_frame[39]]));
    if udp_len < 8 || 20 + udp_len > ip_total {
        return None;
    }

    let mut reply = eth_frame[..14 + ip_total].to_vec();
    // Swap Ethernet MACs.
    reply[0..6].copy_from_slice(&eth_frame[6..12]);
    reply[6..12].copy_from_slice(&eth_frame[0..6]);
    // Swap IPv4 src/dst and recompute IPv4 header checksum.
    let mut rip = ip;
    rip[10..12].fill(0);
    rip[12..16].copy_from_slice(&ip[16..20]);
    rip[16..20].copy_from_slice(&ip[12..16]);
    let rcsum = ipv4_header_checksum(&rip);
    rip[10..12].copy_from_slice(&rcsum.to_be_bytes());
    reply[14..34].copy_from_slice(&rip);
    // Swap UDP src/dst ports and clear UDP checksum (valid per RFC 768 for IPv4).
    reply[34..36].copy_from_slice(&eth_frame[36..38]);
    reply[36..38].copy_from_slice(&eth_frame[34..36]);
    reply[40..42].fill(0);
    // Transform `"CRAN_UDP"` -> `"CRAN_ACK"` when matched.
    if reply.len() >= 50 && reply[42..50] == VTX_CTR_UDP_REQ_PAYLOAD {
        reply[42..50].copy_from_slice(&VTX_CTR_UDP_ACK_PAYLOAD);
    }
    Some(reply)
}

// ============================================================================
// Ring-3 Linux 6.18.65 Multi-Plane Container + Zygote CoW Probe ABI & ELF
// ============================================================================

/// Ring-3 container `VMCALL`: send Ethernet/IPv4/UDP frame (`rdi = gva`, `rsi = len`).
pub const VTX_CTR_VMCALL_NET_SEND: u64 = 0xC4A0_0200;
/// Ring-3 container `VMCALL`: receive Ethernet/IPv4/UDP reply (`rdi = gva`, `rsi = cap`).
pub const VTX_CTR_VMCALL_NET_RECV: u64 = 0xC4A0_0201;
/// Ring-3 container `VMCALL`: poll next 8-byte `virtio_input_event` (`rdi = gva`).
pub const VTX_CTR_VMCALL_INPUT_POLL: u64 = 0xC4A0_0202;
/// Ring-3 container `VMCALL`: present guest RGBA8888 surface (`rdi = gva`, `rsi = h<<16|w`, `rdx = stride`).
pub const VTX_CTR_VMCALL_FB_PRESENT: u64 = 0xC4A0_0203;
/// Ring-3 container `VMCALL`: checkpoint warm container (`rdi = state_va`, `rsi = blk_magic`, `rdx = input_digest`).
pub const VTX_CTR_VMCALL_CHECKPOINT: u64 = 0xC4A0_0204;
/// Ring-3 container `VMCALL`: finish forked CoW clone (`rdi = clone_id`, `rsi = mutated`, `rdx = clone_fb_crc32`).
pub const VTX_CTR_VMCALL_DONE: u64 = 0xC4A0_0205;

/// Base VA of the 16 KiB Ring-3 RW data segment mapped by the container `/init` ELF.
pub const VTX_CTR_RW_BASE_VA: u64 = 0x0040_1000;
/// Virtual address of the Ring-3 8 KiB `64x32` RGBA8888 framebuffer (`0x0040_2000..0x0040_4000`).
pub const VTX_CTR_FB_VA: u64 = 0x0040_2000;
/// Initial 64-bit state sentinel written at `VTX_CTR_RW_BASE_VA` before checkpointing.
pub const VTX_CTR_STATE_SENTINEL: u64 = 0x4354_5230;
/// Clone tag delivered in `RAX` to the resumed CoW container clone.
pub const VTX_CTR_CLONE_ID: u32 = 0xC010_0001;
/// RGB XOR mask applied by the forked CoW clone to every pixel of its private framebuffer.
pub const VTX_CTR_CLONE_FB_XOR: u32 = 0x0011_2233;

/// Banner emitted by Ring-3 container `/init` right before `VTX_CTR_VMCALL_CHECKPOINT`.
pub const VTX_CTR_READY_BANNER: &str = "CRANOS_VTX_CONTAINER_READY\n";
/// Banner emitted by the resumed CoW clone right before `VTX_CTR_VMCALL_DONE`.
pub const VTX_CTR_CLONE_BANNER: &str = "CRANOS_VTX_CONTAINER_CLONE_OK\n";

/// Deterministic pre-checkpoint input event sequence injected into `VtxVirtioInput`:
/// `KEY_A` press + `SYN_REPORT`, followed by `ABS_X=16384`, `ABS_Y=8192` + `SYN_REPORT`.
pub const VTX_CTR_PRE_FORK_EVENTS: [VirtioInputEvent; 5] = [
    VirtioInputEvent::new(EV_KEY, KEY_A, 1),
    VirtioInputEvent::syn_report(),
    VirtioInputEvent::new(EV_ABS, ABS_X, 16_384),
    VirtioInputEvent::new(EV_ABS, ABS_Y, 8_192),
    VirtioInputEvent::syn_report(),
];

/// Post-fork keyboard event injected exclusively into the resumed CoW clone.
pub const VTX_CTR_POST_FORK_EVENT: VirtioInputEvent = VirtioInputEvent::new(EV_KEY, KEY_ENTER, 1);

/// Computes the deterministic rolling digest (`rotl7 ^ event_u64`) accumulated by Ring-3 `/init`
/// over [`VTX_CTR_PRE_FORK_EVENTS`].
pub const fn expected_container_input_digest() -> u64 {
    let mut acc = 0u64;
    let mut i = 0usize;
    while i < VTX_CTR_PRE_FORK_EVENTS.len() {
        acc = acc.rotate_left(7) ^ VTX_CTR_PRE_FORK_EVENTS[i].to_u64();
        i += 1;
    }
    acc
}

/// Computes the expected post-fork mutated state word (`sentinel ^ clone_id ^ post_fork_event`).
pub const fn expected_container_clone_mutated(clone_id: u32) -> u64 {
    VTX_CTR_STATE_SENTINEL ^ (clone_id as u64) ^ VTX_CTR_POST_FORK_EVENT.to_u64()
}

/// Computes the expected IEEE CRC32 and non-zero pixel count for the clone's mutated `64x32`
/// RGBA8888 framebuffer (`pixel ^ VTX_CTR_CLONE_FB_XOR`).
pub fn expected_container_clone_fb_crc32() -> (u32, u32) {
    let mut buf = Vec::with_capacity((VTX_FB_PROBE_STRIDE * VTX_FB_PROBE_HEIGHT) as usize);
    let mut nonzero = 0u32;
    for y in 0..VTX_FB_PROBE_HEIGHT {
        for x in 0..VTX_FB_PROBE_WIDTH {
            let px = expected_probe_fb_pixel(x, y) ^ VTX_CTR_CLONE_FB_XOR;
            if px != 0 {
                nonzero += 1;
            }
            buf.extend_from_slice(&px.to_le_bytes());
        }
    }
    (crc32_ieee(&buf), nonzero)
}

/// Builds a tiny static 64-bit x86-64 Linux ELF `/init` binary that exercises all 5 Intel VT-x
/// container planes inside real Linux 6.18.65 (`/mnt/vda` block read, IPv4/UDP network loopback,
/// keyboard+pointer input events, `64x32` RGBA8888 framebuffer render/present) and checkpoints
/// into an isolated CoW clone receiving a post-fork `KEY_ENTER` event + second graphical present.
pub fn build_vtx_container_init_elf() -> Vec<u8> {
    const BASE_VADDR: u64 = 0x0040_0000;
    const ELF_HDR_LEN: usize = 64;
    const PHDR_LEN: usize = 56;
    const PHDR_COUNT: usize = 2;
    const CODE_OFF: usize = ELF_HDR_LEN + PHDR_LEN * PHDR_COUNT; // 0xB0

    let udp_req = build_container_udp_request_frame();
    let ready_msg = VTX_CTR_READY_BANNER.as_bytes();
    let clone_msg = VTX_CTR_CLONE_BANNER.as_bytes();
    let devtmpfs_str = b"devtmpfs\0";
    let mnt_str = b"/mnt\0";
    let vda_str = b"/mnt/vda\0";

    let mut c = Vec::with_capacity(640);
    let mut patches: Vec<(usize, usize, usize)> = Vec::new(); // (disp_off, next_ip, label_id)
    // Label IDs: 0=devtmpfs, 1=mnt, 2=vda, 3=udp_req, 4=ready_msg, 5=clone_msg
    let emit_lea_rsi = |c: &mut Vec<u8>, patches: &mut Vec<(usize, usize, usize)>, label: usize| {
        c.extend_from_slice(&[0x48, 0x8D, 0x35, 0, 0, 0, 0]);
        patches.push((c.len() - 4, c.len(), label));
    };
    let emit_lea_rdi = |c: &mut Vec<u8>, patches: &mut Vec<(usize, usize, usize)>, label: usize| {
        c.extend_from_slice(&[0x48, 0x8D, 0x3D, 0, 0, 0, 0]);
        patches.push((c.len() - 4, c.len(), label));
    };
    let emit_lea_rdx = |c: &mut Vec<u8>, patches: &mut Vec<(usize, usize, usize)>, label: usize| {
        c.extend_from_slice(&[0x48, 0x8D, 0x15, 0, 0, 0, 0]);
        patches.push((c.len() - 4, c.len(), label));
    };

    // 1. Initialize RW data base `rbx = 0x0040_1000` and pre-touch all 3 RW pages (0x1000..0x3FFF).
    c.push(0xBB);
    c.extend_from_slice(&(VTX_CTR_RW_BASE_VA as u32).to_le_bytes()); // mov ebx, 0x00401000
    c.extend_from_slice(&[0x48, 0xC7, 0x03]); // mov qword ptr [rbx], VTX_CTR_STATE_SENTINEL
    c.extend_from_slice(&(VTX_CTR_STATE_SENTINEL as u32).to_le_bytes());
    c.extend_from_slice(&[0xC7, 0x83, 0x00, 0x10, 0x00, 0x00, 0, 0, 0, 0]); // [rbx+0x1000] = 0
    c.extend_from_slice(&[0xC7, 0x83, 0x00, 0x20, 0x00, 0x00, 0, 0, 0, 0]); // [rbx+0x2000] = 0

    // 2. Mount devtmpfs at /mnt and read 512 bytes from /mnt/vda (real Linux virtio_blk + IRQ 5!).
    // SYS_mount("devtmpfs", "/mnt", "devtmpfs", 0, 0) -> rax = 165
    c.extend_from_slice(&[0xB8, 0xA5, 0x00, 0x00, 0x00]); // mov eax, 165
    emit_lea_rdi(&mut c, &mut patches, 0);
    emit_lea_rsi(&mut c, &mut patches, 1);
    emit_lea_rdx(&mut c, &mut patches, 0);
    c.extend_from_slice(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
    c.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
    c.extend_from_slice(&[0x0F, 0x05]); // syscall (mount)

    // SYS_openat(AT_FDCWD=-100, "/mnt/vda", O_RDONLY=0, 0) -> rax = 257
    c.extend_from_slice(&[0xB8, 0x01, 0x01, 0x00, 0x00]); // mov eax, 257
    c.extend_from_slice(&[0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF]); // mov rdi, -100
    emit_lea_rsi(&mut c, &mut patches, 2);
    c.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (O_RDONLY)
    c.extend_from_slice(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
    c.extend_from_slice(&[0x0F, 0x05]); // syscall (openat)
    c.extend_from_slice(&[0x49, 0x89, 0xC4]); // mov r12, rax (fd)

    // SYS_read(r12, rbx + 0x100, 512) -> rax = 0
    c.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (SYS_read)
    c.extend_from_slice(&[0x4C, 0x89, 0xE7]); // mov rdi, r12
    c.extend_from_slice(&[0x48, 0x8D, 0xB3, 0x00, 0x01, 0x00, 0x00]); // lea rsi, [rbx + 0x100]
    c.extend_from_slice(&[0xBA, 0x00, 0x02, 0x00, 0x00]); // mov edx, 512
    c.extend_from_slice(&[0x0F, 0x05]); // syscall (read)

    // SYS_close(r12) -> rax = 3
    c.extend_from_slice(&[0xB8, 0x03, 0x00, 0x00, 0x00]); // mov eax, 3
    c.extend_from_slice(&[0x4C, 0x89, 0xE7]); // mov rdi, r12
    c.extend_from_slice(&[0x0F, 0x05]); // syscall (close)

    // r13 = block sector-0 magic (`[rbx + 0x100]`), save at `[rbx + 0x10]`.
    c.extend_from_slice(&[0x4C, 0x8B, 0xAB, 0x00, 0x01, 0x00, 0x00]); // mov r13, [rbx + 0x100]
    c.extend_from_slice(&[0x4C, 0x89, 0x6B, 0x10]); // mov [rbx + 0x10], r13

    // 3. Network plane: transmit 50-byte IPv4/UDP Ethernet frame and receive loopback reply.
    c.push(0xB8);
    c.extend_from_slice(&(VTX_CTR_VMCALL_NET_SEND as u32).to_le_bytes());
    emit_lea_rdi(&mut c, &mut patches, 3);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_CTR_UDP_FRAME_LEN as u32).to_le_bytes()); // mov esi, 50
    c.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (NET_SEND)

    c.push(0xB8);
    c.extend_from_slice(&(VTX_CTR_VMCALL_NET_RECV as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x04, 0x00, 0x00]); // lea rdi, [rbx + 0x400]
    c.extend_from_slice(&[0xBE, 0x40, 0x00, 0x00, 0x00]); // mov esi, 64
    c.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (NET_RECV)
    // Copy 8-byte UDP reply payload (`[rbx + 0x42A]`) -> `[rbx + 0x18]`.
    c.extend_from_slice(&[0x48, 0x8B, 0x83, 0x2A, 0x04, 0x00, 0x00]); // mov rax, [rbx + 0x42A]
    c.extend_from_slice(&[0x48, 0x89, 0x43, 0x18]); // mov [rbx + 0x18], rax

    // 4. Input plane: drain all queued VtxVirtioInput events into rolling digest `r14`.
    c.extend_from_slice(&[0x45, 0x31, 0xF6]); // xor r14d, r14d
    let inp_loop = c.len();
    c.push(0xB8);
    c.extend_from_slice(&(VTX_CTR_VMCALL_INPUT_POLL as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8D, 0x7B, 0x30]); // lea rdi, [rbx + 0x30]
    c.extend_from_slice(&[0x31, 0xF6, 0x31, 0xD2]); // xor esi, esi; xor edx, edx
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (INPUT_POLL)
    c.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
    c.extend_from_slice(&[0x74, 0x0A]); // jz +10 (skip 4+4+2 = 10 bytes)
    c.extend_from_slice(&[0x49, 0xC1, 0xC6, 0x07]); // rol r14, 7 (4B)
    c.extend_from_slice(&[0x4C, 0x33, 0x73, 0x30]); // xor r14, qword ptr [rbx + 0x30] (4B)
    let jmp_inp_rel = ((inp_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0xEB, jmp_inp_rel as u8]); // jmp inp_loop (2B)
    c.extend_from_slice(&[0x4C, 0x89, 0x73, 0x20]); // mov [rbx + 0x20], r14

    // 5. Display plane: render 64x32 RGBA8888 window frame into 0x0040_2000..0x0040_4000.
    c.push(0xBF);
    c.extend_from_slice(&(VTX_CTR_FB_VA as u32).to_le_bytes()); // mov edi, 0x00402000
    c.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (y = 0)
    let y_loop = c.len();
    c.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx (x = 0)
    let x_loop = c.len();
    c.extend_from_slice(&[0x89, 0xC8]); // mov eax, ecx
    c.extend_from_slice(&[0x31, 0xD0]); // xor eax, edx
    c.extend_from_slice(&[0xC1, 0xE0, 0x10]); // shl eax, 16
    c.extend_from_slice(&[0x41, 0x89, 0xD0]); // mov r8d, edx
    c.extend_from_slice(&[0x41, 0xC1, 0xE0, 0x0B]); // shl r8d, 11
    c.extend_from_slice(&[0x44, 0x09, 0xC0]); // or eax, r8d
    c.extend_from_slice(&[0x41, 0x89, 0xC8]); // mov r8d, ecx
    c.extend_from_slice(&[0x41, 0xC1, 0xE0, 0x02]); // shl r8d, 2
    c.extend_from_slice(&[0x44, 0x09, 0xC0]); // or eax, r8d
    c.extend_from_slice(&[0x0D, 0x00, 0x00, 0x00, 0xFF]); // or eax, 0xFF000000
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

    // Present base frame via VTX_CTR_VMCALL_FB_PRESENT(0x0040_2000, 32<<16|64, 256).
    c.push(0xB8);
    c.extend_from_slice(&(VTX_CTR_VMCALL_FB_PRESENT as u32).to_le_bytes());
    c.push(0xBF);
    c.extend_from_slice(&(VTX_CTR_FB_VA as u32).to_le_bytes());
    c.push(0xBE);
    c.extend_from_slice(&((VTX_FB_PROBE_HEIGHT << 16) | VTX_FB_PROBE_WIDTH).to_le_bytes());
    c.push(0xBA);
    c.extend_from_slice(&VTX_FB_PROBE_STRIDE.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (FB_PRESENT)

    // 6. Emit CRANOS_VTX_CONTAINER_READY\n + TCSBRK drain, then checkpoint via VMCALL.
    c.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // SYS_write
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    emit_lea_rsi(&mut c, &mut patches, 4);
    c.push(0xBA);
    c.extend_from_slice(&(ready_msg.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x05]);

    c.extend_from_slice(&[0xB8, 0x10, 0x00, 0x00, 0x00]); // SYS_ioctl(1, TCSBRK, 1)
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBE, 0x09, 0x54, 0x00, 0x00]);
    c.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0x0F, 0x05]);

    c.push(0xB8);
    c.extend_from_slice(&(VTX_CTR_VMCALL_CHECKPOINT as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0xDF]); // mov rdi, rbx (state_va = 0x0040_1000)
    c.extend_from_slice(&[0x4C, 0x89, 0xEE]); // mov rsi, r13 (block_magic)
    c.extend_from_slice(&[0x4C, 0x89, 0xF2]); // mov rdx, r14 (input_digest)
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (CHECKPOINT)

    // 7. Post-resume inside forked CoW clone (`eax` = clone_id):
    //    - Poll post-fork KEY_ENTER input event -> r15
    //    - Mutate private CoW state `[rbx] = old ^ clone_id ^ key_event` -> r13
    //    - XOR every pixel in `0x0040_2000..0x0040_4000` with VTX_CTR_CLONE_FB_XOR (CoW!)
    //    - Present clone framebuffer -> r14 = clone_fb_crc32
    //    - Print CRANOS_VTX_CONTAINER_CLONE_OK\n + TCSBRK, issue DONE VMCALL!
    c.extend_from_slice(&[0x41, 0x89, 0xC4]); // mov r12d, eax (clone_id)

    c.push(0xB8);
    c.extend_from_slice(&(VTX_CTR_VMCALL_INPUT_POLL as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8D, 0x7B, 0x30]); // lea rdi, [rbx + 0x30]
    c.extend_from_slice(&[0x31, 0xF6, 0x31, 0xD2]);
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (INPUT_POLL post-fork)
    c.extend_from_slice(&[0x4C, 0x8B, 0x7B, 0x30]); // mov r15, [rbx + 0x30]
    c.extend_from_slice(&[0x4C, 0x89, 0x7B, 0x28]); // mov [rbx + 0x28], r15

    c.extend_from_slice(&[0x4C, 0x8B, 0x2B]); // mov r13, [rbx] (untouched base sentinel)
    c.extend_from_slice(&[0x4D, 0x31, 0xE5]); // xor r13, r12
    c.extend_from_slice(&[0x4D, 0x31, 0xFD]); // xor r13, r15
    c.extend_from_slice(&[0x4C, 0x89, 0x2B]); // mov [rbx], r13 (CoW split on 0x0040_1000!)
    c.extend_from_slice(&[0x4C, 0x8B, 0x2B]); // mov r13, [rbx] (readback)

    // Mutate all 2048 pixels in `0x0040_2000..0x0040_4000` (CoW split on BOTH FB pages!).
    c.push(0xBF);
    c.extend_from_slice(&(VTX_CTR_FB_VA as u32).to_le_bytes()); // mov edi, 0x00402000
    c.push(0xB9);
    c.extend_from_slice(&(VTX_FB_PROBE_WIDTH * VTX_FB_PROBE_HEIGHT).to_le_bytes()); // mov ecx, 2048
    let xor_loop = c.len();
    c.extend_from_slice(&[0x81, 0x37]); // xor dword ptr [rdi], imm32
    c.extend_from_slice(&VTX_CTR_CLONE_FB_XOR.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0xC7, 0x04]); // add rdi, 4
    c.extend_from_slice(&[0xFF, 0xC9]); // dec ecx
    let jnz_xor_rel = ((xor_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x75, jnz_xor_rel as u8]); // jnz xor_loop

    // Present clone framebuffer -> low 32 bits of `rax` hold `clone_fb_crc32`.
    c.push(0xB8);
    c.extend_from_slice(&(VTX_CTR_VMCALL_FB_PRESENT as u32).to_le_bytes());
    c.push(0xBF);
    c.extend_from_slice(&(VTX_CTR_FB_VA as u32).to_le_bytes());
    c.push(0xBE);
    c.extend_from_slice(&((VTX_FB_PROBE_HEIGHT << 16) | VTX_FB_PROBE_WIDTH).to_le_bytes());
    c.push(0xBA);
    c.extend_from_slice(&VTX_FB_PROBE_STRIDE.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (FB_PRESENT clone)
    c.extend_from_slice(&[0x41, 0x89, 0xC6]); // mov r14d, eax (zero-extended clone_fb_crc32)

    // Emit CRANOS_VTX_CONTAINER_CLONE_OK\n + TCSBRK drain, then DONE VMCALL.
    c.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // SYS_write
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    emit_lea_rsi(&mut c, &mut patches, 5);
    c.push(0xBA);
    c.extend_from_slice(&(clone_msg.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x05]);

    c.extend_from_slice(&[0xB8, 0x10, 0x00, 0x00, 0x00]); // SYS_ioctl(1, TCSBRK, 1)
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBE, 0x09, 0x54, 0x00, 0x00]);
    c.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0x0F, 0x05]);

    c.push(0xB8);
    c.extend_from_slice(&(VTX_CTR_VMCALL_DONE as u32).to_le_bytes());
    c.extend_from_slice(&[0x4C, 0x89, 0xE7]); // mov rdi, r12 (clone_id)
    c.extend_from_slice(&[0x4C, 0x89, 0xEE]); // mov rsi, r13 (mutated state)
    c.extend_from_slice(&[0x4C, 0x89, 0xF2]); // mov rdx, r14 (clone_fb_crc32)
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (DONE)
    c.extend_from_slice(&[0xEB, 0xFE]); // jmp short -2

    // Append read-only data blobs and patch RIP-relative displacements.
    let mut label_offs = [0usize; 6];
    let blobs: [&[u8]; 6] = [
        devtmpfs_str,
        mnt_str,
        vda_str,
        &udp_req,
        ready_msg,
        clone_msg,
    ];
    for (idx, blob) in blobs.iter().enumerate() {
        label_offs[idx] = c.len();
        c.extend_from_slice(blob);
    }
    for (disp_off, next_ip, label) in patches {
        let rel = ((label_offs[label] as isize) - (next_ip as isize)) as i32;
        c[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
    }

    let total_len = (CODE_OFF + c.len()) as u64;
    let mut elf = Vec::with_capacity(total_len as usize);

    // 64-byte ELF64 header (ET_EXEC, EM_X86_64, entry = BASE_VADDR + CODE_OFF).
    elf.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    elf.extend_from_slice(&2u16.to_le_bytes());
    elf.extend_from_slice(&62u16.to_le_bytes());
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&(BASE_VADDR + CODE_OFF as u64).to_le_bytes());
    elf.extend_from_slice(&(ELF_HDR_LEN as u64).to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&0u32.to_le_bytes());
    elf.extend_from_slice(&(ELF_HDR_LEN as u16).to_le_bytes());
    elf.extend_from_slice(&(PHDR_LEN as u16).to_le_bytes());
    elf.extend_from_slice(&(PHDR_COUNT as u16).to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());

    // PT_LOAD #0: RX code + read-only data at 0x0040_0000.
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    // PT_LOAD #1: 16 KiB zero-initialized RW BSS at 0x0040_1000..0x0040_5000.
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&6u32.to_le_bytes()); // PF_R | PF_W
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&VTX_CTR_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&VTX_CTR_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&(4 * PAGE_4K).to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    elf.extend_from_slice(&c);
    elf
}

/// Builds an SVR4 `070701` newc CPIO initramfs containing `/dev`, `/dev/console`, `/mnt` (for
/// `devtmpfs` mounting `/mnt/vda`), and the static Ring-3 container `/init` ELF.
pub fn build_vtx_container_initramfs() -> Vec<u8> {
    let init_elf = build_vtx_container_init_elf();
    // Append a `/mnt` directory entry cleanly before `TRAILER!!!`.
    let base = build_vtx_initramfs_with_init(&init_elf);
    let trailer_marker = b"0707010000000000000000";
    let Some(trailer_pos) = base
        .windows(trailer_marker.len())
        .rposition(|w| w == trailer_marker)
    else {
        return base;
    };
    let mut out = Vec::with_capacity(base.len() + 128);
    out.extend_from_slice(&base[..trailer_pos]);
    // SVR4 newc entry for directory `mnt` (ino=4, mode=0o040755, nlink=2, namesize=4).
    out.extend_from_slice(
        b"07070100000004000041ED0000000000000000000000020000000000000000000000000000000000000000000000000000000400000000",
    );
    out.extend_from_slice(b"mnt\0");
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
    out.extend_from_slice(&base[trailer_pos..]);
    out
}

/// Pure host-testable summary of the end-to-end Intel VT-x Linux 6.18.65 container probe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxContainerProbeSummary {
    pub block_magic: u64,
    pub udp_tx_count: u32,
    pub udp_rx_count: u32,
    pub udp_ack_match: bool,
    pub pre_fork_input_digest: u64,
    pub base_fb_crc32: u32,
    pub base_fb_nonzero: u32,
    pub checkpoint_cpl: u8,
    pub clone_cpl: u8,
    pub clone_resume_us: u64,
    pub clone_cow_pages: usize,
    pub clone_mutated: u64,
    pub clone_fb_crc32: u32,
    pub base_sentinel_preserved: bool,
    pub input_snapshot_crc_ok: bool,
    pub net_snapshot_crc_ok: bool,
    pub zygote_snapshot_crc_ok: bool,
    pub clone_serial: String,
    pub arena_bytes_after: usize,
}

impl VtxContainerProbeSummary {
    /// Evaluates every end-to-end invariant across all 5 planes and the forked CoW clone.
    pub fn all_passed(&self, expected_block_magic: u64) -> bool {
        let (_, expected_base_fb_crc, expected_base_fb_nonzero) = build_expected_probe_fb_surface();
        let (expected_clone_fb_crc, _) = expected_container_clone_fb_crc32();
        self.block_magic == expected_block_magic
            && self.udp_tx_count >= 1
            && self.udp_rx_count >= 1
            && self.udp_ack_match
            && self.pre_fork_input_digest == expected_container_input_digest()
            && self.base_fb_crc32 == expected_base_fb_crc
            && self.base_fb_nonzero == expected_base_fb_nonzero
            && self.checkpoint_cpl == 3
            && self.clone_cpl == 3
            && self.clone_cow_pages >= 3
            && self.clone_mutated == expected_container_clone_mutated(VTX_CTR_CLONE_ID)
            && self.clone_fb_crc32 == expected_clone_fb_crc
            && self.base_sentinel_preserved
            && self.input_snapshot_crc_ok
            && self.net_snapshot_crc_ok
            && self.zygote_snapshot_crc_ok
            && self.clone_serial.contains(VTX_CTR_CLONE_BANNER.trim_end())
            && self.arena_bytes_after == 0
    }
}
