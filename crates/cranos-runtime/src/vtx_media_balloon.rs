//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 21 runtime:
//! - Completes the 8-device Modern VirtIO-PCI (`1AF4:104x` / `105x`) bus by reusing
//!   [`VtxVirtioPciTransport`], [`VtxMsixTable`], [`VtxLinuxVirtioBus`], and the shared
//!   cycle-checked split-virtqueue walker (zero duplicated transport code):
//!   - [`VtxVirtioPciInput`] (`1AF4:1052`, `00:0B.0`, BAR4 `0xD00B_0000`): keyboard & absolute
//!     tablet `eventq`/`statusq` with zero-alloc ring delivery & MSI-X.
//!   - [`VtxVirtioPciSound`] (`1AF4:1059`, `00:0C.0`, BAR4 `0xD00C_0000`): 48 kHz stereo S16LE
//!     `controlq`/`txq`/`rxq` with deterministic PCM CRC32, underrun-safe ring, and zero allocs.
//!   - [`VtxVirtioPciBalloon`] (`1AF4:1045`, `00:0D.0`, BAR4 `0xD00D_0000`): dynamic memory
//!     balloon `inflateq`/`deflateq`/`statsq` enforcing strict GPA/MMIO/protected-RAM bounds and
//!     exact physical 4 KiB / 2 MiB arena reclaim accounting.
//! - Unified 8-device [`VtxFullVirtioBus`] + IEEE CRC32-authenticated `CRNVTXB1` snapshot/restore
//!   codec with strictly zero-allocation [`verify_crnvtxb1_noalloc`].
//! - Adversarial crash-isolation guest image ([`populate_vtx_rogue_crash_guest_ram`]) exercising
//!   triple-fault (`VmxExitReason::TripleFault`), unmapped hostile EPT violation, and rogue DMA
//!   attack containment, plus fail-closed [`VtxMediaBalloonSummary`].

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::vtx_ept::{
    DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, VmcsGuestState, VmcsValidationError, VmxCapabilities,
};
use crate::vtx_input::{
    ABS_X, ABS_Y, EV_ABS, EV_KEY, EV_SYN, KEY_A, KEY_ENTER, VIRTIO_INPUT_CFG_ABS_INFO,
    VIRTIO_INPUT_CFG_EV_BITS, VIRTIO_INPUT_CFG_ID_DEVIDS, VIRTIO_INPUT_CFG_ID_NAME,
    VIRTIO_INPUT_CFG_ID_SERIAL, VIRTIO_INPUT_EVENT_BYTES,
};
use crate::vtx_linux_zygote::{
    VIRTIO_PCI_DEV_CONSOLE, VIRTIO_PCI_DEV_FS, VTX_VMOD_CONSOLE_DEV, VTX_VMOD_FS_DEV,
    VtxLinuxVirtioBus, write_avail_and_advance, write_desc_entry,
};
use crate::vtx_mmio::crc32_ieee;
use crate::vtx_pci_smp_linux::VTX_PCIE_ECAM_BASE;
use crate::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use crate::vtx_snd_mp::{
    VIRTIO_SND_PCM_FMT_S16, VIRTIO_SND_PCM_RATE_48000, VIRTIO_SND_R_PCM_INFO,
    VIRTIO_SND_R_PCM_PREPARE, VIRTIO_SND_R_PCM_RELEASE, VIRTIO_SND_R_PCM_SET_PARAMS,
    VIRTIO_SND_R_PCM_START, VIRTIO_SND_R_PCM_STOP, VIRTIO_SND_S_BAD_MSG, VIRTIO_SND_S_OK,
};
use crate::vtx_virtio::{
    VIRTIO_F_VERSION_1, VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
};
use crate::vtx_virtio_dual_os::{
    VTX_BAR4_COMMON_OFF, VTX_BAR4_DEVICE_OFF, VTX_BAR4_ISR_OFF, VTX_BAR4_MSIX_PBA_OFF,
    VTX_BAR4_MSIX_TABLE_OFF, VTX_BAR4_NOTIFY_OFF, VTX_PCI_CAP_MSIX_OFF, VTX_VMOD_BLK_DEV,
    VTX_VMOD_GPU_DEV, VTX_VMOD_MAX_CHAIN, VTX_VMOD_NET_DEV, VirtqDesc, VtxMsixDelivery,
    VtxVirtioModernError, VtxVirtioPciTransport, collect_desc_chain, gpa_range_valid,
    push_used_entry, read_avail_idx, read_avail_ring_head,
};
use crate::win_snapshot::bin::{BinReader, BinWriter};

// ============================================================================
// Constants & PCIe Q35/ECAM Addresses (`00:0B.0` Input, `00:0C.0` Sound, `00:0D.0` Balloon)
// ============================================================================

/// VirtIO-PCI Modern Input device ID (`0x1052`).
pub const VIRTIO_PCI_DEV_INPUT: u16 = 0x1052;
/// VirtIO-PCI Modern Sound device ID (`0x1059`).
pub const VIRTIO_PCI_DEV_SOUND: u16 = 0x1059;
/// VirtIO-PCI Modern Balloon device ID (`0x1045`).
pub const VIRTIO_PCI_DEV_BALLOON: u16 = 0x1045;

/// PCI device number on Bus 0 for Modern VirtIO-Input (`00:0B.0`).
pub const VTX_VMOD_INPUT_DEV: u8 = 11;
/// PCI device number on Bus 0 for Modern VirtIO-Sound (`00:0C.0`).
pub const VTX_VMOD_SOUND_DEV: u8 = 12;
/// PCI device number on Bus 0 for Modern VirtIO-Balloon (`00:0D.0`).
pub const VTX_VMOD_BALLOON_DEV: u8 = 13;

/// Default BAR4 MMIO base GPA for Modern VirtIO-Input (`16 KiB`).
pub const VTX_VMOD_INPUT_BAR4_GPA: u64 = 0xD00B_0000;
/// Default BAR4 MMIO base GPA for Modern VirtIO-Sound (`16 KiB`).
pub const VTX_VMOD_SOUND_BAR4_GPA: u64 = 0xD00C_0000;
/// Default BAR4 MMIO base GPA for Modern VirtIO-Balloon (`16 KiB`).
pub const VTX_VMOD_BALLOON_BAR4_GPA: u64 = 0xD00D_0000;

/// Maximum buffered input events in [`VtxVirtioPciInput`] (bounded zero-alloc ring).
pub const VTX_PCI_INPUT_QUEUE_CAP: usize = 64;
/// Maximum absolute pointer coordinate (`0..=32767`).
pub const VTX_PCI_INPUT_ABS_MAX: i32 = 32767;
/// Linux `BTN_LEFT` event code (`0x110`).
pub const BTN_LEFT: u16 = 0x0110;
/// Linux `SYN_REPORT` event code (`0`).
pub const SYN_REPORT: u16 = 0;

/// Inline PCM circular buffer capacity for [`VtxVirtioPciSound`] (`4 KiB`, zero-alloc).
pub const VTX_PCI_SND_RING_BYTES: usize = 4096;
/// Required stereo channel count for [`VtxVirtioPciSound`].
pub const VTX_PCI_SND_CHANNELS: u8 = 2;

/// Maximum 2 MiB chunks tracked inline by [`VtxVirtioPciBalloon`] (`128 * 2 MiB = 256 MiB`).
pub const VTX_PCI_BALLOON_MAX_CHUNKS: usize = 128;
/// Default MMIO hole lower bound (`0xA000_0000`) forbidden from balloon inflation.
pub const VTX_PCI_BALLOON_MMIO_FLOOR: u64 = 0xA000_0000;
/// VirtIO-Balloon feature bit: memory statistics virtqueue (`statsq`).
pub const VIRTIO_BALLOON_F_STATS_VQ: u64 = 1 << 1;
/// VirtIO-Balloon feature bit: deflate on OOM.
pub const VIRTIO_BALLOON_F_DEFLATE_ON_OOM: u64 = 1 << 2;

/// VirtIO-Balloon stat tag: `VIRTIO_BALLOON_S_MEMFREE` (`4`).
pub const VIRTIO_BALLOON_S_MEMFREE: u16 = 4;
/// VirtIO-Balloon stat tag: `VIRTIO_BALLOON_S_MEMTOT` (`5`).
pub const VIRTIO_BALLOON_S_MEMTOT: u16 = 5;
/// VirtIO-Balloon stat tag: `VIRTIO_BALLOON_S_AVAIL` (`6`).
pub const VIRTIO_BALLOON_S_AVAIL: u16 = 6;

/// Snapshot magic header for Phase 21 media + balloon bundle (`"CRNVTXB1"`).
pub const CRNVTXB1_MAGIC: [u8; 8] = *b"CRNVTXB1";
/// Snapshot format version for Phase 21 `CRNVTXB1` bundle.
pub const CRNVTXB1_VERSION: u32 = 1;

/// Unmapped hostile GPA touched by [`RogueCrashMode::UnmappedEptViolation`].
pub const VTX_ROGUE_HOSTILE_GPA: u64 = 0x0000_000F_DEAD_0000;
/// Out-of-RAM DMA address crafted by [`RogueCrashMode::RogueDmaAttack`].
pub const VTX_ROGUE_DMA_OOB_GPA: u64 = 0x0000_0000_FFFF_F000;
/// Hypercall used by [`RogueCrashMode::RogueDmaAttack`] to submit its forged DMA descriptor.
pub const VTX_ROGUE_VMCALL_DMA_ATTACK: u64 = 0xBAD0_0021;

/// Stage 1 live balloon probe memory geometry (`6 * 2 MiB = 12 MiB`).
pub const VTX_P21_STAGE1_PROTECTED_CHUNKS: usize = 1;
/// Reclaimable balloon region in Stage 1 (`4 * 2 MiB = 8 MiB` = `2,048` 4 KiB pages).
pub const VTX_P21_STAGE1_BALLOON_CHUNKS: usize = 4;
/// DMA & scratch chunk in Stage 1 (`1 * 2 MiB = 2 MiB`).
pub const VTX_P21_STAGE1_DMA_CHUNKS: usize = 1;
/// Total Stage 1 chunks (`6 * 2 MiB = 12 MiB`).
pub const VTX_P21_STAGE1_TOTAL_CHUNKS: usize =
    VTX_P21_STAGE1_PROTECTED_CHUNKS + VTX_P21_STAGE1_BALLOON_CHUNKS + VTX_P21_STAGE1_DMA_CHUNKS;

// ============================================================================
// Device 6: Modern VirtIO-PCI Input (`1AF4:1052`, `00:0B.0`, BAR4 `0xD00B_0000`)
// ============================================================================

/// One 8-byte Linux `struct virtio_input_event { type, code, value }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxPciInputEvent {
    pub ev_type: u16,
    pub code: u16,
    pub value: i32,
}

impl VtxPciInputEvent {
    /// Serializes this event into its exact 8-byte little-endian VirtIO wire format.
    #[inline]
    pub const fn to_le_bytes(self) -> [u8; VIRTIO_INPUT_EVENT_BYTES] {
        let t = self.ev_type.to_le_bytes();
        let c = self.code.to_le_bytes();
        let v = self.value.to_le_bytes();
        [t[0], t[1], c[0], c[1], v[0], v[1], v[2], v[3]]
    }

    /// Parses an 8-byte little-endian VirtIO input event.
    #[inline]
    pub const fn from_le_bytes(b: [u8; VIRTIO_INPUT_EVENT_BYTES]) -> Self {
        Self {
            ev_type: u16::from_le_bytes([b[0], b[1]]),
            code: u16::from_le_bytes([b[2], b[3]]),
            value: i32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        }
    }
}

/// Pure-safe VirtIO 1.2 PCI Modern Input device (`1AF4:1052`) reusing [`VtxVirtioPciTransport`].
/// Queue 0 = `eventq` (host -> guest), Queue 1 = `statusq` (guest -> host LEDs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioPciInput {
    pub transport: VtxVirtioPciTransport,
    pub cfg_select: u8,
    pub cfg_subsel: u8,
    ring: [VtxPciInputEvent; VTX_PCI_INPUT_QUEUE_CAP],
    head: usize,
    len: usize,
    pub events_delivered: u64,
    pub events_dropped: u64,
    pub status_updates: u64,
}

impl VtxVirtioPciInput {
    /// Creates a Modern VirtIO-Input keyboard + absolute-tablet device at `bar4_base`.
    pub fn new(bar4_base: u64) -> Self {
        Self {
            transport: VtxVirtioPciTransport::new(
                VIRTIO_PCI_DEV_INPUT,
                18,
                [0x09, 0x80, 0x00],
                2,
                0,
                bar4_base,
            ),
            cfg_select: 0,
            cfg_subsel: 0,
            ring: [VtxPciInputEvent::default(); VTX_PCI_INPUT_QUEUE_CAP],
            head: 0,
            len: 0,
            events_delivered: 0,
            events_dropped: 0,
            status_updates: 0,
        }
    }

    /// Number of queued host->guest input events awaiting `eventq` buffers.
    #[inline]
    pub const fn pending_len(&self) -> usize {
        self.len
    }

    /// Enqueues one input event with fail-closed bounded backpressure (0 allocs).
    #[inline]
    pub fn enqueue_event(&mut self, ev: VtxPciInputEvent) -> bool {
        if self.len >= VTX_PCI_INPUT_QUEUE_CAP {
            self.events_dropped = self.events_dropped.saturating_add(1);
            return false;
        }
        let tail = (self.head + self.len) % VTX_PCI_INPUT_QUEUE_CAP;
        self.ring[tail] = ev;
        self.len += 1;
        true
    }

    /// Enqueues a key event + `EV_SYN/SYN_REPORT` atomically (0 allocs).
    pub fn enqueue_key_sync(&mut self, key_code: u16, pressed: bool) -> bool {
        if self.len + 2 > VTX_PCI_INPUT_QUEUE_CAP {
            self.events_dropped = self.events_dropped.saturating_add(2);
            return false;
        }
        let _ = self.enqueue_event(VtxPciInputEvent {
            ev_type: EV_KEY,
            code: key_code,
            value: i32::from(pressed),
        });
        let _ = self.enqueue_event(VtxPciInputEvent {
            ev_type: EV_SYN,
            code: SYN_REPORT,
            value: 0,
        });
        true
    }

    /// Enqueues an absolute pointer update `(x, y, btn_left)` + `EV_SYN`, rejecting out-of-range
    /// coordinates fail-closed (0 allocs).
    pub fn enqueue_abs_pointer_sync(&mut self, x: i32, y: i32, btn_left: bool) -> bool {
        if !(0..=VTX_PCI_INPUT_ABS_MAX).contains(&x) || !(0..=VTX_PCI_INPUT_ABS_MAX).contains(&y) {
            self.events_dropped = self.events_dropped.saturating_add(1);
            return false;
        }
        if self.len + 4 > VTX_PCI_INPUT_QUEUE_CAP {
            self.events_dropped = self.events_dropped.saturating_add(4);
            return false;
        }
        let _ = self.enqueue_event(VtxPciInputEvent {
            ev_type: EV_ABS,
            code: ABS_X,
            value: x,
        });
        let _ = self.enqueue_event(VtxPciInputEvent {
            ev_type: EV_ABS,
            code: ABS_Y,
            value: y,
        });
        let _ = self.enqueue_event(VtxPciInputEvent {
            ev_type: EV_KEY,
            code: BTN_LEFT,
            value: i32::from(btn_left),
        });
        let _ = self.enqueue_event(VtxPciInputEvent {
            ev_type: EV_SYN,
            code: SYN_REPORT,
            value: 0,
        });
        true
    }

    fn pop_event(&mut self) -> Option<VtxPciInputEvent> {
        if self.len == 0 {
            return None;
        }
        let ev = self.ring[self.head];
        self.ring[self.head] = VtxPciInputEvent::default();
        self.head = (self.head + 1) % VTX_PCI_INPUT_QUEUE_CAP;
        self.len -= 1;
        if self.len == 0 {
            self.head = 0;
        }
        Some(ev)
    }

    fn query_config_payload(&self, out: &mut [u8; 32]) -> u8 {
        out.fill(0);
        match self.cfg_select {
            VIRTIO_INPUT_CFG_ID_NAME => {
                let s = b"CranOS VirtIO-PCI Input";
                out[..s.len()].copy_from_slice(s);
                s.len() as u8
            }
            VIRTIO_INPUT_CFG_ID_SERIAL => {
                let s = b"CRNVTX-INP-01";
                out[..s.len()].copy_from_slice(s);
                s.len() as u8
            }
            VIRTIO_INPUT_CFG_ID_DEVIDS => {
                out[0..2].copy_from_slice(&0x0005u16.to_le_bytes()); // BUS_VIRTUAL
                out[2..4].copy_from_slice(&0x1AF4u16.to_le_bytes());
                out[4..6].copy_from_slice(&VIRTIO_PCI_DEV_INPUT.to_le_bytes());
                out[6..8].copy_from_slice(&0x0001u16.to_le_bytes());
                8
            }
            VIRTIO_INPUT_CFG_EV_BITS => match u16::from(self.cfg_subsel) {
                EV_KEY => {
                    out[(KEY_ENTER as usize) / 8] |= 1 << (KEY_ENTER & 7);
                    out[(KEY_A as usize) / 8] |= 1 << (KEY_A & 7);
                    8
                }
                EV_ABS => {
                    out[0] = (1 << ABS_X) | (1 << ABS_Y);
                    1
                }
                _ => 0,
            },
            VIRTIO_INPUT_CFG_ABS_INFO
                if u16::from(self.cfg_subsel) == ABS_X || u16::from(self.cfg_subsel) == ABS_Y =>
            {
                out[0..4].copy_from_slice(&0u32.to_le_bytes());
                out[4..8].copy_from_slice(&(VTX_PCI_INPUT_ABS_MAX as u32).to_le_bytes());
                20
            }
            _ => 0,
        }
    }

    /// Reads 32-bit BAR4 MMIO register with zero heap allocations.
    #[inline]
    pub fn bar4_read(&mut self, offset: u64) -> u32 {
        if offset < VTX_BAR4_COMMON_OFF + 0x100 {
            self.transport.read_common_u32(offset)
        } else if (VTX_BAR4_ISR_OFF..VTX_BAR4_ISR_OFF + 0x20).contains(&offset) {
            let v = u32::from(self.transport.isr_status);
            self.transport.isr_status = 0;
            v
        } else if (VTX_BAR4_DEVICE_OFF..VTX_BAR4_DEVICE_OFF + 0x100).contains(&offset) {
            let rel = (offset - VTX_BAR4_DEVICE_OFF) as usize;
            let mut payload = [0u8; 32];
            let sz = self.query_config_payload(&mut payload);
            match rel & !3 {
                0x00 => {
                    u32::from(self.cfg_select)
                        | (u32::from(self.cfg_subsel) << 8)
                        | (u32::from(sz) << 16)
                }
                0x04 => 0,
                r if (0x08..0x28).contains(&r) => {
                    let i = r - 0x08;
                    u32::from_le_bytes(payload[i..i + 4].try_into().unwrap())
                }
                _ => 0,
            }
        } else if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_PBA_OFF).contains(&offset) {
            self.transport
                .msix
                .read_table_u32(offset - VTX_BAR4_MSIX_TABLE_OFF)
        } else if (VTX_BAR4_MSIX_PBA_OFF..VTX_BAR4_MSIX_PBA_OFF + 0x20).contains(&offset) {
            self.transport.msix.pba as u32
        } else {
            0
        }
    }

    /// Writes BAR4 MMIO register; kicking `eventq` (Q0) flushes pending input events and returns MSI-X.
    pub fn bar4_write<R, W>(
        &mut self,
        offset: u64,
        width: u8,
        val: u32,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if offset < VTX_BAR4_COMMON_OFF + 0x100 {
            self.transport.write_common(offset, width, val);
            return None;
        }
        if (VTX_BAR4_DEVICE_OFF..VTX_BAR4_DEVICE_OFF + 0x100).contains(&offset) {
            let rel = offset - VTX_BAR4_DEVICE_OFF;
            if rel == 0 {
                self.cfg_select = (val & 0xFF) as u8;
                if width >= 2 {
                    self.cfg_subsel = ((val >> 8) & 0xFF) as u8;
                }
            } else if rel == 1 {
                self.cfg_subsel = (val & 0xFF) as u8;
            }
            return None;
        }
        if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_PBA_OFF).contains(&offset) {
            self.transport.msix.write_table_u32(
                offset - VTX_BAR4_MSIX_TABLE_OFF,
                val,
                self.transport.device_id,
            );
            return None;
        }
        if (VTX_BAR4_NOTIFY_OFF..VTX_BAR4_NOTIFY_OFF + 0x100).contains(&offset) {
            self.transport.notifies = self.transport.notifies.saturating_add(1);
            let qidx = ((offset - VTX_BAR4_NOTIFY_OFF) / 4) as usize;
            if qidx == 0 {
                return self
                    .flush_eventq_to_guest(guest_ram_bytes, read_gpa, write_gpa)
                    .1;
            }
            if qidx == 1 {
                return self.process_status_queue(guest_ram_bytes, read_gpa, write_gpa);
            }
        }
        None
    }

    /// Delivers queued input events into guest-posted `eventq` (Q0) descriptors with zero allocs.
    pub fn flush_eventq_to_guest<R, W>(
        &mut self,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> (usize, Option<VtxMsixDelivery>)
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if self.len == 0 || !self.transport.is_driver_ok() {
            return (0, None);
        }
        let q = self.transport.queues[0];
        if !q.is_valid_ready(guest_ram_bytes) {
            return (0, None);
        }
        let Some(avail_idx) = read_avail_idx(&q, guest_ram_bytes, read_gpa) else {
            return (0, None);
        };
        let mut last = q.last_avail_idx;
        let mut delivered = 0usize;
        let mut descs = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; VTX_VMOD_MAX_CHAIN];

        while self.len > 0 && last != avail_idx && delivered < usize::from(q.size) {
            let Some(head) = read_avail_ring_head(&q, last, guest_ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            last = last.wrapping_add(1);
            let Some(n) = collect_desc_chain(&q, head, guest_ram_bytes, read_gpa, &mut descs)
            else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            };
            if n != 1
                || (descs[0].flags & VIRTQ_DESC_F_WRITE) == 0
                || (descs[0].len as usize) < VIRTIO_INPUT_EVENT_BYTES
            {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let Some(ev) = self.pop_event() else {
                break;
            };
            if !write_gpa(descs[0].addr, &ev.to_le_bytes()) {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let _ = push_used_entry(
                &q,
                head,
                VIRTIO_INPUT_EVENT_BYTES as u32,
                guest_ram_bytes,
                read_gpa,
                write_gpa,
            );
            self.events_delivered = self.events_delivered.saturating_add(1);
            delivered += 1;
        }
        self.transport.queues[0].last_avail_idx = last;
        let msix = if delivered > 0 {
            self.transport.raise_queue_irq(0)
        } else {
            None
        };
        (delivered, msix)
    }

    fn process_status_queue<R, W>(
        &mut self,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if !self.transport.is_driver_ok() {
            return None;
        }
        let q = self.transport.queues[1];
        if !q.is_valid_ready(guest_ram_bytes) {
            return None;
        }
        let avail_idx = read_avail_idx(&q, guest_ram_bytes, read_gpa)?;
        let mut last = q.last_avail_idx;
        let mut completed = 0u32;
        let mut descs = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; VTX_VMOD_MAX_CHAIN];
        let mut raw = [0u8; VIRTIO_INPUT_EVENT_BYTES];

        while last != avail_idx && completed < u32::from(q.size) {
            let Some(head) = read_avail_ring_head(&q, last, guest_ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            last = last.wrapping_add(1);
            let Some(n) = collect_desc_chain(&q, head, guest_ram_bytes, read_gpa, &mut descs)
            else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            };
            if n != 1
                || (descs[0].flags & VIRTQ_DESC_F_WRITE) != 0
                || (descs[0].len as usize) < VIRTIO_INPUT_EVENT_BYTES
                || !read_gpa(descs[0].addr, &mut raw)
            {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            self.status_updates = self.status_updates.saturating_add(1);
            let _ = push_used_entry(&q, head, 0, guest_ram_bytes, read_gpa, write_gpa);
            completed += 1;
        }
        self.transport.queues[1].last_avail_idx = last;
        if completed > 0 {
            self.transport.raise_queue_irq(1)
        } else {
            None
        }
    }

    fn encode(&self, w: &mut BinWriter) {
        self.transport.encode(w);
        w.put_u8(self.cfg_select);
        w.put_u8(self.cfg_subsel);
        w.put_u8(self.len as u8);
        for i in 0..self.len {
            let ev = self.ring[(self.head + i) % VTX_PCI_INPUT_QUEUE_CAP];
            w.put_raw(&ev.to_le_bytes());
        }
        w.put_u64(self.events_delivered);
        w.put_u64(self.events_dropped);
        w.put_u64(self.status_updates);
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let transport =
            VtxVirtioPciTransport::decode(r, VIRTIO_PCI_DEV_INPUT, 18, [0x09, 0x80, 0x00])?;
        let cfg_select = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("inp sel"))?;
        let cfg_subsel = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("inp subsel"))?;
        let len = usize::from(
            r.take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("inp len"))?,
        );
        if len > VTX_PCI_INPUT_QUEUE_CAP {
            return Err(VtxVirtioModernError::InvalidPayload("inp len cap"));
        }
        let mut ring = [VtxPciInputEvent::default(); VTX_PCI_INPUT_QUEUE_CAP];
        for slot in ring.iter_mut().take(len) {
            let b = r
                .take_slice(VIRTIO_INPUT_EVENT_BYTES)
                .map_err(|_| VtxVirtioModernError::InvalidPayload("inp ev"))?;
            *slot = VtxPciInputEvent::from_le_bytes(b.try_into().unwrap());
        }
        let events_delivered = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("inp del"))?;
        let events_dropped = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("inp drop"))?;
        let status_updates = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("inp st"))?;
        Ok(Self {
            transport,
            cfg_select,
            cfg_subsel,
            ring,
            head: 0,
            len,
            events_delivered,
            events_dropped,
            status_updates,
        })
    }
}

// ============================================================================
// Device 7: Modern VirtIO-PCI Sound (`1AF4:1059`, `00:0C.0`, BAR4 `0xD00C_0000`)
// ============================================================================

/// PCM stream lifecycle state for [`VtxVirtioPciSound`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxPciPcmState {
    Idle = 0,
    ParamsSet = 1,
    Prepared = 2,
    Running = 3,
    Stopped = 4,
}

impl VtxPciPcmState {
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Idle),
            1 => Some(Self::ParamsSet),
            2 => Some(Self::Prepared),
            3 => Some(Self::Running),
            4 => Some(Self::Stopped),
            _ => None,
        }
    }
}

/// Pure-safe VirtIO 1.2 PCI Modern Sound device (`1AF4:1059`) reusing [`VtxVirtioPciTransport`].
/// Queue 0 = `controlq`, Queue 1 = `txq` (48 kHz stereo S16LE playback), Queue 2 = `rxq` (capture).
#[derive(Clone, Debug)]
pub struct VtxVirtioPciSound {
    pub transport: VtxVirtioPciTransport,
    pub pcm_state: VtxPciPcmState,
    pub channels: u8,
    pub format: u8,
    pub rate: u8,
    pcm_ring: [u8; VTX_PCI_SND_RING_BYTES],
    pcm_ring_len: usize,
    pub pcm_tx_crc32: u32,
    pub pcm_frames_played: u64,
    pub pcm_bytes_played: u64,
    pub pcm_nonzero_samples: u64,
    pub pcm_rx_frames: u64,
    pub underruns: u64,
    pub ctrl_cmds_ok: u64,
    pub ctrl_cmds_rejected: u64,
}

impl PartialEq for VtxVirtioPciSound {
    fn eq(&self, other: &Self) -> bool {
        self.transport == other.transport
            && self.pcm_state == other.pcm_state
            && self.channels == other.channels
            && self.format == other.format
            && self.rate == other.rate
            && self.pcm_ring_len == other.pcm_ring_len
            && self.pcm_ring[..self.pcm_ring_len] == other.pcm_ring[..other.pcm_ring_len]
            && self.pcm_tx_crc32 == other.pcm_tx_crc32
            && self.pcm_frames_played == other.pcm_frames_played
            && self.pcm_bytes_played == other.pcm_bytes_played
            && self.pcm_nonzero_samples == other.pcm_nonzero_samples
            && self.pcm_rx_frames == other.pcm_rx_frames
            && self.underruns == other.underruns
            && self.ctrl_cmds_ok == other.ctrl_cmds_ok
            && self.ctrl_cmds_rejected == other.ctrl_cmds_rejected
    }
}

impl Eq for VtxVirtioPciSound {}

impl VtxVirtioPciSound {
    /// Creates a 3-queue Modern VirtIO-Sound device (`controlq`, `txq`, `rxq`) at `bar4_base`.
    pub fn new(bar4_base: u64) -> Self {
        Self {
            transport: VtxVirtioPciTransport::new(
                VIRTIO_PCI_DEV_SOUND,
                25,
                [0x04, 0x01, 0x00],
                3,
                0,
                bar4_base,
            ),
            pcm_state: VtxPciPcmState::Idle,
            channels: VTX_PCI_SND_CHANNELS,
            format: VIRTIO_SND_PCM_FMT_S16,
            rate: VIRTIO_SND_PCM_RATE_48000,
            pcm_ring: [0u8; VTX_PCI_SND_RING_BYTES],
            pcm_ring_len: 0,
            pcm_tx_crc32: 0,
            pcm_frames_played: 0,
            pcm_bytes_played: 0,
            pcm_nonzero_samples: 0,
            pcm_rx_frames: 0,
            underruns: 0,
            ctrl_cmds_ok: 0,
            ctrl_cmds_rejected: 0,
        }
    }

    /// Returns the most recently captured playback PCM slice (zero allocations).
    #[inline]
    pub fn pcm_ring_bytes(&self) -> &[u8] {
        &self.pcm_ring[..self.pcm_ring_len]
    }

    /// Reads 32-bit BAR4 MMIO register with zero heap allocations.
    #[inline]
    pub fn bar4_read(&mut self, offset: u64) -> u32 {
        if offset < VTX_BAR4_COMMON_OFF + 0x100 {
            self.transport.read_common_u32(offset)
        } else if (VTX_BAR4_ISR_OFF..VTX_BAR4_ISR_OFF + 0x20).contains(&offset) {
            let v = u32::from(self.transport.isr_status);
            self.transport.isr_status = 0;
            v
        } else if (VTX_BAR4_DEVICE_OFF..VTX_BAR4_DEVICE_OFF + 0x100).contains(&offset) {
            match (offset - VTX_BAR4_DEVICE_OFF) & !3 {
                0x00 => 1, // jacks = 1
                0x04 => 1, // streams = 1
                0x08 => 1, // chmaps = 1
                _ => 0,
            }
        } else if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_PBA_OFF).contains(&offset) {
            self.transport
                .msix
                .read_table_u32(offset - VTX_BAR4_MSIX_TABLE_OFF)
        } else if (VTX_BAR4_MSIX_PBA_OFF..VTX_BAR4_MSIX_PBA_OFF + 0x20).contains(&offset) {
            self.transport.msix.pba as u32
        } else {
            0
        }
    }

    /// Writes BAR4 MMIO register; kicking Q0/Q1/Q2 processes control/TX/RX queues and returns MSI-X.
    pub fn bar4_write<R, W>(
        &mut self,
        offset: u64,
        width: u8,
        val: u32,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if offset < VTX_BAR4_COMMON_OFF + 0x100 {
            self.transport.write_common(offset, width, val);
            return None;
        }
        if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_PBA_OFF).contains(&offset) {
            self.transport.msix.write_table_u32(
                offset - VTX_BAR4_MSIX_TABLE_OFF,
                val,
                self.transport.device_id,
            );
            return None;
        }
        if (VTX_BAR4_NOTIFY_OFF..VTX_BAR4_NOTIFY_OFF + 0x100).contains(&offset) {
            self.transport.notifies = self.transport.notifies.saturating_add(1);
            let qidx = ((offset - VTX_BAR4_NOTIFY_OFF) / 4) as usize;
            return match qidx {
                0 => self.process_control_queue(guest_ram_bytes, read_gpa, write_gpa),
                1 => self.process_tx_queue(guest_ram_bytes, read_gpa, write_gpa),
                2 => self.process_rx_queue(guest_ram_bytes, read_gpa, write_gpa),
                _ => None,
            };
        }
        None
    }

    fn process_control_queue<R, W>(
        &mut self,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if !self.transport.is_driver_ok() {
            return None;
        }
        let q = self.transport.queues[0];
        if !q.is_valid_ready(guest_ram_bytes) {
            return None;
        }
        let avail_idx = read_avail_idx(&q, guest_ram_bytes, read_gpa)?;
        let mut last = q.last_avail_idx;
        let mut completed = 0u32;
        let mut descs = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; VTX_VMOD_MAX_CHAIN];
        let mut req = [0u8; 32];

        while last != avail_idx && completed < u32::from(q.size) {
            let Some(head) = read_avail_ring_head(&q, last, guest_ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            last = last.wrapping_add(1);
            let Some(n) = collect_desc_chain(&q, head, guest_ram_bytes, read_gpa, &mut descs)
            else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            };
            if n != 2
                || (descs[0].flags & VIRTQ_DESC_F_WRITE) != 0
                || (descs[1].flags & VIRTQ_DESC_F_WRITE) == 0
                || descs[0].len < 8
                || (descs[0].len as usize) > req.len()
                || descs[1].len < 4
            {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let rlen = descs[0].len as usize;
            if !read_gpa(descs[0].addr, &mut req[..rlen]) {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let code = u32::from_le_bytes(req[0..4].try_into().unwrap());
            let stream_id = u32::from_le_bytes(req[4..8].try_into().unwrap());
            let status = if stream_id != 0 && code != VIRTIO_SND_R_PCM_INFO {
                VIRTIO_SND_S_BAD_MSG
            } else {
                match code {
                    VIRTIO_SND_R_PCM_INFO => VIRTIO_SND_S_OK,
                    VIRTIO_SND_R_PCM_SET_PARAMS => {
                        if rlen >= 24
                            && matches!(
                                self.pcm_state,
                                VtxPciPcmState::Idle
                                    | VtxPciPcmState::ParamsSet
                                    | VtxPciPcmState::Prepared
                            )
                        {
                            let ch = req[20];
                            let fmt = req[21];
                            let rate = req[22];
                            if ch == VTX_PCI_SND_CHANNELS
                                && fmt == VIRTIO_SND_PCM_FMT_S16
                                && rate == VIRTIO_SND_PCM_RATE_48000
                            {
                                self.channels = ch;
                                self.format = fmt;
                                self.rate = rate;
                                self.pcm_state = VtxPciPcmState::ParamsSet;
                                VIRTIO_SND_S_OK
                            } else {
                                VIRTIO_SND_S_BAD_MSG
                            }
                        } else {
                            VIRTIO_SND_S_BAD_MSG
                        }
                    }
                    VIRTIO_SND_R_PCM_PREPARE => {
                        if matches!(
                            self.pcm_state,
                            VtxPciPcmState::ParamsSet | VtxPciPcmState::Prepared
                        ) {
                            self.pcm_state = VtxPciPcmState::Prepared;
                            VIRTIO_SND_S_OK
                        } else {
                            VIRTIO_SND_S_BAD_MSG
                        }
                    }
                    VIRTIO_SND_R_PCM_START => {
                        if matches!(
                            self.pcm_state,
                            VtxPciPcmState::Prepared | VtxPciPcmState::Stopped
                        ) {
                            self.pcm_state = VtxPciPcmState::Running;
                            VIRTIO_SND_S_OK
                        } else {
                            VIRTIO_SND_S_BAD_MSG
                        }
                    }
                    VIRTIO_SND_R_PCM_STOP => {
                        if self.pcm_state == VtxPciPcmState::Running {
                            self.pcm_state = VtxPciPcmState::Stopped;
                            VIRTIO_SND_S_OK
                        } else {
                            VIRTIO_SND_S_BAD_MSG
                        }
                    }
                    VIRTIO_SND_R_PCM_RELEASE => {
                        if matches!(
                            self.pcm_state,
                            VtxPciPcmState::Prepared | VtxPciPcmState::Stopped
                        ) {
                            self.pcm_state = VtxPciPcmState::Idle;
                            VIRTIO_SND_S_OK
                        } else {
                            VIRTIO_SND_S_BAD_MSG
                        }
                    }
                    _ => VIRTIO_SND_S_BAD_MSG,
                }
            };
            if status == VIRTIO_SND_S_OK {
                self.ctrl_cmds_ok = self.ctrl_cmds_ok.saturating_add(1);
            } else {
                self.ctrl_cmds_rejected = self.ctrl_cmds_rejected.saturating_add(1);
            }
            if !write_gpa(descs[1].addr, &status.to_le_bytes()) {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let _ = push_used_entry(&q, head, 4, guest_ram_bytes, read_gpa, write_gpa);
            completed += 1;
        }
        self.transport.queues[0].last_avail_idx = last;
        if completed > 0 {
            self.transport.raise_queue_irq(0)
        } else {
            None
        }
    }

    fn process_tx_queue<R, W>(
        &mut self,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if !self.transport.is_driver_ok() {
            return None;
        }
        let q = self.transport.queues[1];
        if !q.is_valid_ready(guest_ram_bytes) {
            return None;
        }
        let avail_idx = read_avail_idx(&q, guest_ram_bytes, read_gpa)?;
        let mut last = q.last_avail_idx;
        let mut completed = 0u32;
        let mut descs = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; VTX_VMOD_MAX_CHAIN];
        let mut xfer = [0u8; 8];
        let mut pcm_buf = [0u8; VTX_PCI_SND_RING_BYTES];

        while last != avail_idx && completed < u32::from(q.size) {
            let Some(head) = read_avail_ring_head(&q, last, guest_ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            last = last.wrapping_add(1);
            let Some(n) = collect_desc_chain(&q, head, guest_ram_bytes, read_gpa, &mut descs)
            else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            };
            // Expected 3-descriptor chain: OUT xfer hdr (8 B) + OUT PCM payload + IN status (8 B).
            if n != 3
                || (descs[0].flags & VIRTQ_DESC_F_WRITE) != 0
                || (descs[1].flags & VIRTQ_DESC_F_WRITE) != 0
                || (descs[2].flags & VIRTQ_DESC_F_WRITE) == 0
                || descs[0].len != 8
                || descs[2].len < 8
            {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let plen = descs[1].len as usize;
            let status = if self.pcm_state != VtxPciPcmState::Running
                || plen == 0
                || plen > VTX_PCI_SND_RING_BYTES
                || (plen & 3) != 0
                || !read_gpa(descs[0].addr, &mut xfer)
                || u32::from_le_bytes(xfer[0..4].try_into().unwrap()) != 0
                || !read_gpa(descs[1].addr, &mut pcm_buf[..plen])
            {
                self.ctrl_cmds_rejected = self.ctrl_cmds_rejected.saturating_add(1);
                VIRTIO_SND_S_BAD_MSG
            } else {
                let mut nz = 0u64;
                for s in pcm_buf[..plen].as_chunks::<2>().0 {
                    if i16::from_le_bytes(*s) != 0 {
                        nz += 1;
                    }
                }
                self.pcm_ring[..plen].copy_from_slice(&pcm_buf[..plen]);
                self.pcm_ring_len = plen;
                self.pcm_tx_crc32 = crc32_ieee(&pcm_buf[..plen]);
                self.pcm_frames_played = self.pcm_frames_played.saturating_add(1);
                self.pcm_bytes_played = self.pcm_bytes_played.saturating_add(plen as u64);
                self.pcm_nonzero_samples = self.pcm_nonzero_samples.saturating_add(nz);
                VIRTIO_SND_S_OK
            };
            let mut st_raw = [0u8; 8];
            st_raw[0..4].copy_from_slice(&status.to_le_bytes());
            if !write_gpa(descs[2].addr, &st_raw) {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let _ = push_used_entry(&q, head, 8, guest_ram_bytes, read_gpa, write_gpa);
            completed += 1;
        }
        self.transport.queues[1].last_avail_idx = last;
        if completed > 0 {
            self.transport.raise_queue_irq(1)
        } else {
            None
        }
    }

    fn process_rx_queue<R, W>(
        &mut self,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if !self.transport.is_driver_ok() {
            return None;
        }
        let q = self.transport.queues[2];
        if !q.is_valid_ready(guest_ram_bytes) {
            return None;
        }
        let avail_idx = read_avail_idx(&q, guest_ram_bytes, read_gpa)?;
        let mut last = q.last_avail_idx;
        let mut completed = 0u32;
        let mut descs = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; VTX_VMOD_MAX_CHAIN];
        let mut xfer = [0u8; 8];

        while last != avail_idx && completed < u32::from(q.size) {
            let Some(head) = read_avail_ring_head(&q, last, guest_ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            last = last.wrapping_add(1);
            let Some(n) = collect_desc_chain(&q, head, guest_ram_bytes, read_gpa, &mut descs)
            else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            };
            if n != 3
                || (descs[0].flags & VIRTQ_DESC_F_WRITE) != 0
                || (descs[1].flags & VIRTQ_DESC_F_WRITE) == 0
                || (descs[2].flags & VIRTQ_DESC_F_WRITE) == 0
                || descs[0].len != 8
                || descs[1].len == 0
                || (descs[1].len as usize) > VTX_PCI_SND_RING_BYTES
                || (descs[1].len & 3) != 0
                || descs[2].len < 8
            {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let plen = descs[1].len as usize;
            let status = if self.pcm_state != VtxPciPcmState::Running
                || !read_gpa(descs[0].addr, &mut xfer)
                || u32::from_le_bytes(xfer[0..4].try_into().unwrap()) != 0
            {
                VIRTIO_SND_S_BAD_MSG
            } else {
                let mut cap = [0u8; 256];
                let mut off = 0usize;
                while off < plen {
                    let take = (plen - off).min(cap.len());
                    for (i, s) in cap[..take].as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        let sample = (((off / 2 + i) as i16).wrapping_mul(128)) & 0x0FFF;
                        *s = sample.to_le_bytes();
                    }
                    if !write_gpa(descs[1].addr + off as u64, &cap[..take]) {
                        break;
                    }
                    off += take;
                }
                self.pcm_rx_frames = self.pcm_rx_frames.saturating_add(1);
                VIRTIO_SND_S_OK
            };
            let mut st_raw = [0u8; 8];
            st_raw[0..4].copy_from_slice(&status.to_le_bytes());
            if !write_gpa(descs[2].addr, &st_raw) {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let _ = push_used_entry(
                &q,
                head,
                (plen + 8) as u32,
                guest_ram_bytes,
                read_gpa,
                write_gpa,
            );
            completed += 1;
        }
        self.transport.queues[2].last_avail_idx = last;
        if completed > 0 {
            self.transport.raise_queue_irq(2)
        } else {
            None
        }
    }

    fn encode(&self, w: &mut BinWriter) {
        self.transport.encode(w);
        w.put_u8(self.pcm_state as u8);
        w.put_u8(self.channels);
        w.put_u8(self.format);
        w.put_u8(self.rate);
        w.put_u16(self.pcm_ring_len as u16);
        w.put_raw(&self.pcm_ring[..self.pcm_ring_len]);
        w.put_u32(self.pcm_tx_crc32);
        w.put_u64(self.pcm_frames_played);
        w.put_u64(self.pcm_bytes_played);
        w.put_u64(self.pcm_nonzero_samples);
        w.put_u64(self.pcm_rx_frames);
        w.put_u64(self.underruns);
        w.put_u64(self.ctrl_cmds_ok);
        w.put_u64(self.ctrl_cmds_rejected);
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let transport =
            VtxVirtioPciTransport::decode(r, VIRTIO_PCI_DEV_SOUND, 25, [0x04, 0x01, 0x00])?;
        let st_raw = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd st"))?;
        let pcm_state = VtxPciPcmState::from_u8(st_raw)
            .ok_or(VtxVirtioModernError::InvalidPayload("snd st enum"))?;
        let channels = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd ch"))?;
        let format = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd fmt"))?;
        let rate = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd rate"))?;
        let pcm_ring_len = usize::from(
            r.take_u16()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("snd rlen"))?,
        );
        if pcm_ring_len > VTX_PCI_SND_RING_BYTES {
            return Err(VtxVirtioModernError::InvalidPayload("snd rlen cap"));
        }
        let rslice = r
            .take_slice(pcm_ring_len)
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd rbytes"))?;
        let mut pcm_ring = [0u8; VTX_PCI_SND_RING_BYTES];
        pcm_ring[..pcm_ring_len].copy_from_slice(rslice);
        let pcm_tx_crc32 = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd crc"))?;
        let pcm_frames_played = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd fplay"))?;
        let pcm_bytes_played = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd bplay"))?;
        let pcm_nonzero_samples = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd nz"))?;
        let pcm_rx_frames = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd rx"))?;
        let underruns = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd ur"))?;
        let ctrl_cmds_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd ok"))?;
        let ctrl_cmds_rejected = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("snd rej"))?;
        Ok(Self {
            transport,
            pcm_state,
            channels,
            format,
            rate,
            pcm_ring,
            pcm_ring_len,
            pcm_tx_crc32,
            pcm_frames_played,
            pcm_bytes_played,
            pcm_nonzero_samples,
            pcm_rx_frames,
            underruns,
            ctrl_cmds_ok,
            ctrl_cmds_rejected,
        })
    }
}

// ============================================================================
// Device 8: Modern VirtIO-PCI Balloon (`1AF4:1045`, `00:0D.0`, BAR4 `0xD00D_0000`)
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BalloonPciChunk {
    bits: [u64; 8],
    inflated_count: u16,
    reclaimed_2m: bool,
}

impl BalloonPciChunk {
    #[inline]
    fn is_set(&self, sub: usize) -> bool {
        (self.bits[sub >> 6] & (1u64 << (sub & 63))) != 0
    }

    #[inline]
    fn set(&mut self, sub: usize) -> bool {
        let mask = 1u64 << (sub & 63);
        if (self.bits[sub >> 6] & mask) != 0 {
            return false;
        }
        self.bits[sub >> 6] |= mask;
        self.inflated_count += 1;
        true
    }

    #[inline]
    fn clear(&mut self, sub: usize) -> bool {
        let mask = 1u64 << (sub & 63);
        if (self.bits[sub >> 6] & mask) == 0 {
            return false;
        }
        self.bits[sub >> 6] &= !mask;
        self.inflated_count -= 1;
        true
    }
}

/// Result of one [`VtxVirtioPciBalloon`] inflate/deflate/stats queue pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxPciBalloonResult {
    pub pages_changed: u32,
    pub chunks_2m_changed: u32,
    pub rejected_pfns: u32,
    pub msix: Option<VtxMsixDelivery>,
}

/// Pure-safe VirtIO 1.2 PCI Modern Balloon (`1AF4:1045`) reusing [`VtxVirtioPciTransport`].
/// Queue 0 = `inflateq`, Queue 1 = `deflateq`, Queue 2 = `statsq`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioPciBalloon {
    pub transport: VtxVirtioPciTransport,
    pub ram_bytes: u64,
    pub protected_low_bytes: u64,
    pub mmio_forbidden_start: u64,
    chunk_count: usize,
    chunks: [BalloonPciChunk; VTX_PCI_BALLOON_MAX_CHUNKS],
    pub target_pages: u32,
    pub actual_pages: u32,
    pub inflated_pages_total: u64,
    pub deflated_pages_total: u64,
    pub current_reclaimed_pages: u32,
    pub current_reclaimed_2m_chunks: u32,
    pub rejected_pfns_total: u64,
    pub stats_updates: u64,
    pub last_free_mem_bytes: u64,
    pub last_avail_mem_bytes: u64,
}

impl VtxVirtioPciBalloon {
    /// Creates a 3-queue Modern VirtIO-Balloon device (`inflateq`, `deflateq`, `statsq`) strictly
    /// confining inflation to `[protected_low_bytes, min(ram_bytes, VTX_PCI_BALLOON_MMIO_FLOOR))`.
    pub fn new(bar4_base: u64, ram_bytes: u64, protected_low_bytes: u64) -> Self {
        let chunk_count = ((ram_bytes / PAGE_2M) as usize).min(VTX_PCI_BALLOON_MAX_CHUNKS);
        Self {
            transport: VtxVirtioPciTransport::new(
                VIRTIO_PCI_DEV_BALLOON,
                5,
                [0x00, 0xFF, 0x00],
                3,
                VIRTIO_BALLOON_F_STATS_VQ | VIRTIO_BALLOON_F_DEFLATE_ON_OOM,
                bar4_base,
            ),
            ram_bytes,
            protected_low_bytes,
            mmio_forbidden_start: VTX_PCI_BALLOON_MMIO_FLOOR,
            chunk_count,
            chunks: [BalloonPciChunk::default(); VTX_PCI_BALLOON_MAX_CHUNKS],
            target_pages: 0,
            actual_pages: 0,
            inflated_pages_total: 0,
            deflated_pages_total: 0,
            current_reclaimed_pages: 0,
            current_reclaimed_2m_chunks: 0,
            rejected_pfns_total: 0,
            stats_updates: 0,
            last_free_mem_bytes: 0,
            last_avail_mem_bytes: 0,
        }
    }

    /// Updates host target balloon page count (`num_pages` config register).
    #[inline]
    pub fn set_target_pages(&mut self, pages: u32) {
        self.target_pages = pages;
        self.transport.config_generation = self.transport.config_generation.wrapping_add(1);
    }

    /// Returns `true` iff `pfn` represents a valid, reclaimable 4 KiB page inside guest RAM
    /// outside both `protected_low_bytes` and `mmio_forbidden_start`.
    #[inline]
    pub const fn is_pfn_valid_for_balloon(&self, pfn: u32) -> bool {
        let gpa = (pfn as u64) << 12;
        let Some(end) = gpa.checked_add(PAGE_4K) else {
            return false;
        };
        let chunk = (gpa / PAGE_2M) as usize;
        gpa >= self.protected_low_bytes
            && end <= self.ram_bytes
            && end <= self.mmio_forbidden_start
            && chunk < self.chunk_count
    }

    /// Reads 32-bit BAR4 MMIO register with zero allocations.
    #[inline]
    pub fn bar4_read(&mut self, offset: u64) -> u32 {
        if offset < VTX_BAR4_COMMON_OFF + 0x100 {
            self.transport.read_common_u32(offset)
        } else if (VTX_BAR4_ISR_OFF..VTX_BAR4_ISR_OFF + 0x20).contains(&offset) {
            let v = u32::from(self.transport.isr_status);
            self.transport.isr_status = 0;
            v
        } else if (VTX_BAR4_DEVICE_OFF..VTX_BAR4_DEVICE_OFF + 0x100).contains(&offset) {
            match (offset - VTX_BAR4_DEVICE_OFF) & !3 {
                0x00 => self.target_pages,
                0x04 => self.actual_pages,
                _ => 0,
            }
        } else if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_PBA_OFF).contains(&offset) {
            self.transport
                .msix
                .read_table_u32(offset - VTX_BAR4_MSIX_TABLE_OFF)
        } else if (VTX_BAR4_MSIX_PBA_OFF..VTX_BAR4_MSIX_PBA_OFF + 0x20).contains(&offset) {
            self.transport.msix.pba as u32
        } else {
            0
        }
    }

    /// Writes BAR4 MMIO register (configuration, MSI-X, or `statsq` Q2 notify).
    /// Inflate (Q0) and Deflate (Q1) run through [`Self::process_inflate_queue`] /
    /// [`Self::process_deflate_queue`] so callers supply exact EPT & `FramePool` callbacks.
    pub fn bar4_write<R, W>(
        &mut self,
        offset: u64,
        width: u8,
        val: u32,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if offset < VTX_BAR4_COMMON_OFF + 0x100 {
            self.transport.write_common(offset, width, val);
            return None;
        }
        if (VTX_BAR4_DEVICE_OFF..VTX_BAR4_DEVICE_OFF + 0x100).contains(&offset) {
            if ((offset - VTX_BAR4_DEVICE_OFF) & !3) == 0x04 {
                self.actual_pages = val;
            }
            return None;
        }
        if (VTX_BAR4_MSIX_TABLE_OFF..VTX_BAR4_MSIX_PBA_OFF).contains(&offset) {
            self.transport.msix.write_table_u32(
                offset - VTX_BAR4_MSIX_TABLE_OFF,
                val,
                self.transport.device_id,
            );
            return None;
        }
        if (VTX_BAR4_NOTIFY_OFF..VTX_BAR4_NOTIFY_OFF + 0x100).contains(&offset) {
            self.transport.notifies = self.transport.notifies.saturating_add(1);
            let qidx = ((offset - VTX_BAR4_NOTIFY_OFF) / 4) as usize;
            if qidx == 2 {
                return self.process_stats_queue(guest_ram_bytes, read_gpa, write_gpa);
            }
        }
        None
    }

    /// Processes `inflateq` (Q0), unmapping valid 4 KiB GPAs and freeing full 2 MiB chunks (0 allocs).
    pub fn process_inflate_queue<R, W, U, F>(
        &mut self,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
        mut on_unmap_4k: U,
        mut on_free_2m: F,
    ) -> VtxPciBalloonResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
        U: FnMut(u64),
        F: FnMut(usize),
    {
        let mut out = VtxPciBalloonResult::default();
        if !self.transport.is_driver_ok() {
            return out;
        }
        let q = self.transport.queues[0];
        if !q.is_valid_ready(guest_ram_bytes) {
            return out;
        }
        let Some(avail_idx) = read_avail_idx(&q, guest_ram_bytes, read_gpa) else {
            return out;
        };
        let mut last = q.last_avail_idx;
        let mut completed = 0u32;
        let mut descs = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; VTX_VMOD_MAX_CHAIN];
        let mut pfn_chunk = [0u8; 256];

        while last != avail_idx && completed < u32::from(q.size) {
            let Some(head) = read_avail_ring_head(&q, last, guest_ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            last = last.wrapping_add(1);
            let Some(n) = collect_desc_chain(&q, head, guest_ram_bytes, read_gpa, &mut descs)
            else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            };
            for d in &descs[..n] {
                if (d.flags & VIRTQ_DESC_F_WRITE) != 0 || (d.len & 3) != 0 || d.len > 65536 {
                    self.transport.malformed_chains =
                        self.transport.malformed_chains.saturating_add(1);
                    break;
                }
                let mut off = 0usize;
                let total = d.len as usize;
                while off < total {
                    let take = (total - off).min(pfn_chunk.len());
                    if !read_gpa(d.addr + off as u64, &mut pfn_chunk[..take]) {
                        self.transport.malformed_chains =
                            self.transport.malformed_chains.saturating_add(1);
                        break;
                    }
                    for raw in pfn_chunk[..take].as_chunks::<4>().0 {
                        let pfn = u32::from_le_bytes(*raw);
                        if !self.is_pfn_valid_for_balloon(pfn) {
                            out.rejected_pfns += 1;
                            self.rejected_pfns_total = self.rejected_pfns_total.saturating_add(1);
                            continue;
                        }
                        let gpa = u64::from(pfn) << 12;
                        let cidx = (gpa / PAGE_2M) as usize;
                        let sub = ((gpa >> 12) & 0x1FF) as usize;
                        if !self.chunks[cidx].set(sub) {
                            out.rejected_pfns += 1;
                            self.rejected_pfns_total = self.rejected_pfns_total.saturating_add(1);
                            continue;
                        }
                        on_unmap_4k(gpa);
                        out.pages_changed += 1;
                        self.current_reclaimed_pages += 1;
                        self.inflated_pages_total = self.inflated_pages_total.saturating_add(1);
                        if self.chunks[cidx].inflated_count == 512
                            && !self.chunks[cidx].reclaimed_2m
                        {
                            self.chunks[cidx].reclaimed_2m = true;
                            self.current_reclaimed_2m_chunks += 1;
                            out.chunks_2m_changed += 1;
                            on_free_2m(cidx);
                        }
                    }
                    off += take;
                }
            }
            self.actual_pages = self.current_reclaimed_pages;
            let _ = push_used_entry(&q, head, 0, guest_ram_bytes, read_gpa, write_gpa);
            completed += 1;
        }
        self.transport.queues[0].last_avail_idx = last;
        if completed > 0 {
            out.msix = self.transport.raise_queue_irq(0);
        }
        out
    }

    /// Processes `deflateq` (Q1), restoring reclaimed 2 MiB frames and remapping 4 KiB GPAs (0 allocs).
    pub fn process_deflate_queue<R, W, M, A>(
        &mut self,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
        mut on_restore_2m: A,
        mut on_remap_4k: M,
    ) -> VtxPciBalloonResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
        A: FnMut(usize),
        M: FnMut(u64),
    {
        let mut out = VtxPciBalloonResult::default();
        if !self.transport.is_driver_ok() {
            return out;
        }
        let q = self.transport.queues[1];
        if !q.is_valid_ready(guest_ram_bytes) {
            return out;
        }
        let Some(avail_idx) = read_avail_idx(&q, guest_ram_bytes, read_gpa) else {
            return out;
        };
        let mut last = q.last_avail_idx;
        let mut completed = 0u32;
        let mut descs = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; VTX_VMOD_MAX_CHAIN];
        let mut pfn_chunk = [0u8; 256];

        while last != avail_idx && completed < u32::from(q.size) {
            let Some(head) = read_avail_ring_head(&q, last, guest_ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            last = last.wrapping_add(1);
            let Some(n) = collect_desc_chain(&q, head, guest_ram_bytes, read_gpa, &mut descs)
            else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            };
            for d in &descs[..n] {
                if (d.flags & VIRTQ_DESC_F_WRITE) != 0 || (d.len & 3) != 0 || d.len > 65536 {
                    self.transport.malformed_chains =
                        self.transport.malformed_chains.saturating_add(1);
                    break;
                }
                let mut off = 0usize;
                let total = d.len as usize;
                while off < total {
                    let take = (total - off).min(pfn_chunk.len());
                    if !read_gpa(d.addr + off as u64, &mut pfn_chunk[..take]) {
                        self.transport.malformed_chains =
                            self.transport.malformed_chains.saturating_add(1);
                        break;
                    }
                    for raw in pfn_chunk[..take].as_chunks::<4>().0 {
                        let pfn = u32::from_le_bytes(*raw);
                        if !self.is_pfn_valid_for_balloon(pfn) {
                            out.rejected_pfns += 1;
                            self.rejected_pfns_total = self.rejected_pfns_total.saturating_add(1);
                            continue;
                        }
                        let gpa = u64::from(pfn) << 12;
                        let cidx = (gpa / PAGE_2M) as usize;
                        let sub = ((gpa >> 12) & 0x1FF) as usize;
                        if !self.chunks[cidx].is_set(sub) {
                            out.rejected_pfns += 1;
                            self.rejected_pfns_total = self.rejected_pfns_total.saturating_add(1);
                            continue;
                        }
                        if self.chunks[cidx].reclaimed_2m {
                            self.chunks[cidx].reclaimed_2m = false;
                            self.current_reclaimed_2m_chunks -= 1;
                            out.chunks_2m_changed += 1;
                            on_restore_2m(cidx);
                        }
                        let _ = self.chunks[cidx].clear(sub);
                        on_remap_4k(gpa);
                        out.pages_changed += 1;
                        self.current_reclaimed_pages -= 1;
                        self.deflated_pages_total = self.deflated_pages_total.saturating_add(1);
                    }
                    off += take;
                }
            }
            self.actual_pages = self.current_reclaimed_pages;
            let _ = push_used_entry(&q, head, 0, guest_ram_bytes, read_gpa, write_gpa);
            completed += 1;
        }
        self.transport.queues[1].last_avail_idx = last;
        if completed > 0 {
            out.msix = self.transport.raise_queue_irq(1);
        }
        out
    }

    /// Processes `statsq` (Q2) 10-byte `virtio_balloon_stat` records with zero allocations.
    pub fn process_stats_queue<R, W>(
        &mut self,
        guest_ram_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if !self.transport.is_driver_ok() {
            return None;
        }
        let q = self.transport.queues[2];
        if !q.is_valid_ready(guest_ram_bytes) {
            return None;
        }
        let avail_idx = read_avail_idx(&q, guest_ram_bytes, read_gpa)?;
        let mut last = q.last_avail_idx;
        let mut completed = 0u32;
        let mut descs = [VirtqDesc {
            addr: 0,
            len: 0,
            flags: 0,
            next: 0,
        }; VTX_VMOD_MAX_CHAIN];
        let mut sbuf = [0u8; 160];

        while last != avail_idx && completed < u32::from(q.size) {
            let Some(head) = read_avail_ring_head(&q, last, guest_ram_bytes, read_gpa) else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                break;
            };
            last = last.wrapping_add(1);
            let Some(n) = collect_desc_chain(&q, head, guest_ram_bytes, read_gpa, &mut descs)
            else {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            };
            if n != 1
                || (descs[0].flags & VIRTQ_DESC_F_WRITE) != 0
                || descs[0].len == 0
                || !(descs[0].len as usize).is_multiple_of(10)
                || (descs[0].len as usize) > sbuf.len()
            {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            let slen = descs[0].len as usize;
            if !read_gpa(descs[0].addr, &mut sbuf[..slen]) {
                self.transport.malformed_chains = self.transport.malformed_chains.saturating_add(1);
                continue;
            }
            for rec in sbuf[..slen].as_chunks::<10>().0 {
                let tag = u16::from_le_bytes([rec[0], rec[1]]);
                let val = u64::from_le_bytes(rec[2..10].try_into().unwrap());
                match tag {
                    VIRTIO_BALLOON_S_MEMFREE => self.last_free_mem_bytes = val,
                    VIRTIO_BALLOON_S_AVAIL => self.last_avail_mem_bytes = val,
                    _ => {}
                }
            }
            self.stats_updates = self.stats_updates.saturating_add(1);
            let _ = push_used_entry(&q, head, 0, guest_ram_bytes, read_gpa, write_gpa);
            completed += 1;
        }
        self.transport.queues[2].last_avail_idx = last;
        if completed > 0 {
            self.transport.raise_queue_irq(2)
        } else {
            None
        }
    }

    fn encode(&self, w: &mut BinWriter) {
        self.transport.encode(w);
        w.put_u64(self.ram_bytes);
        w.put_u64(self.protected_low_bytes);
        w.put_u64(self.mmio_forbidden_start);
        w.put_u16(self.chunk_count as u16);
        let active = self
            .chunks
            .iter()
            .take(self.chunk_count)
            .filter(|c| c.inflated_count > 0 || c.reclaimed_2m)
            .count();
        w.put_u16(active as u16);
        for (idx, c) in self.chunks.iter().take(self.chunk_count).enumerate() {
            if c.inflated_count > 0 || c.reclaimed_2m {
                w.put_u16(idx as u16);
                for &word in &c.bits {
                    w.put_u64(word);
                }
                w.put_u16(c.inflated_count);
                w.put_bool(c.reclaimed_2m);
            }
        }
        w.put_u32(self.target_pages);
        w.put_u32(self.actual_pages);
        w.put_u64(self.inflated_pages_total);
        w.put_u64(self.deflated_pages_total);
        w.put_u32(self.current_reclaimed_pages);
        w.put_u32(self.current_reclaimed_2m_chunks);
        w.put_u64(self.rejected_pfns_total);
        w.put_u64(self.stats_updates);
        w.put_u64(self.last_free_mem_bytes);
        w.put_u64(self.last_avail_mem_bytes);
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let transport =
            VtxVirtioPciTransport::decode(r, VIRTIO_PCI_DEV_BALLOON, 5, [0x00, 0xFF, 0x00])?;
        let ram_bytes = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal ram"))?;
        let protected_low_bytes = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal prot"))?;
        let mmio_forbidden_start = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal mmio"))?;
        let chunk_count = usize::from(
            r.take_u16()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("bal ccnt"))?,
        );
        if chunk_count == 0 || chunk_count > VTX_PCI_BALLOON_MAX_CHUNKS {
            return Err(VtxVirtioModernError::InvalidPayload("bal ccnt cap"));
        }
        let active = usize::from(
            r.take_u16()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("bal act"))?,
        );
        if active > chunk_count {
            return Err(VtxVirtioModernError::InvalidPayload("bal act cap"));
        }
        let mut chunks = [BalloonPciChunk::default(); VTX_PCI_BALLOON_MAX_CHUNKS];
        for _ in 0..active {
            let idx = usize::from(
                r.take_u16()
                    .map_err(|_| VtxVirtioModernError::InvalidPayload("bal cidx"))?,
            );
            if idx >= chunk_count {
                return Err(VtxVirtioModernError::InvalidPayload("bal cidx range"));
            }
            let mut bits = [0u64; 8];
            for slot in &mut bits {
                *slot = r
                    .take_u64()
                    .map_err(|_| VtxVirtioModernError::InvalidPayload("bal bits"))?;
            }
            let inflated_count = r
                .take_u16()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("bal icnt"))?;
            if inflated_count > 512 {
                return Err(VtxVirtioModernError::InvalidPayload("bal icnt range"));
            }
            let reclaimed_2m = r
                .take_bool()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("bal r2m"))?;
            chunks[idx] = BalloonPciChunk {
                bits,
                inflated_count,
                reclaimed_2m,
            };
        }
        let target_pages = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal tgt"))?;
        let actual_pages = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal actp"))?;
        let inflated_pages_total = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal itot"))?;
        let deflated_pages_total = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal dtot"))?;
        let current_reclaimed_pages = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal curp"))?;
        let current_reclaimed_2m_chunks = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal cur2m"))?;
        let rejected_pfns_total = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal rej"))?;
        let stats_updates = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal stu"))?;
        let last_free_mem_bytes = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal free"))?;
        let last_avail_mem_bytes = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("bal avail"))?;
        Ok(Self {
            transport,
            ram_bytes,
            protected_low_bytes,
            mmio_forbidden_start,
            chunk_count,
            chunks,
            target_pages,
            actual_pages,
            inflated_pages_total,
            deflated_pages_total,
            current_reclaimed_pages,
            current_reclaimed_2m_chunks,
            rejected_pfns_total,
            stats_updates,
            last_free_mem_bytes,
            last_avail_mem_bytes,
        })
    }
}

// ============================================================================
// Unified 8-Device VirtIO-PCI Modern Bus + `CRNVTXB1` Snapshot/Restore Codec
// ============================================================================

// Additional DMA offsets inside `dma_base_gpa` (starting at +0x10000, above Phase 20's 64 KiB).
const DMA_INP_EV_RING: u64 = 0x1_0000;
const DMA_INP_ST_RING: u64 = 0x1_1000;
const DMA_INP_EV_BUF: u64 = 0x1_2000;
const DMA_SND_CTL_RING: u64 = 0x1_3000;
const DMA_SND_TX_RING: u64 = 0x1_4000;
const DMA_SND_RX_RING: u64 = 0x1_5000;
const DMA_SND_CMD_BUF: u64 = 0x1_6000;
const DMA_SND_PCM_BUF: u64 = 0x1_7000;
const DMA_SND_ST_BUF: u64 = 0x1_8000;
const DMA_BAL_INF_RING: u64 = 0x1_9000;
const DMA_BAL_DEF_RING: u64 = 0x1_A000;
const DMA_BAL_STAT_RING: u64 = 0x1_B000;
const DMA_BAL_PFN_BUF: u64 = 0x1_C000; // 16 KiB PFN array (up to 4,096 PFNs)
const DMA_BAL_STAT_BUF: u64 = 0x2_4000;

/// Unified 8-device VirtIO-PCI Modern bus: Blk, Net, GPU, Console, FS Grant Portal,
/// Input (`1AF4:1052`), Sound (`1AF4:1059`), and Balloon (`1AF4:1045`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxFullVirtioBus {
    pub base: VtxLinuxVirtioBus,
    pub input: VtxVirtioPciInput,
    pub sound: VtxVirtioPciSound,
    pub balloon: VtxVirtioPciBalloon,
    pub input_msix_deliveries: u64,
    pub sound_msix_deliveries: u64,
    pub balloon_msix_deliveries: u64,
}

impl VtxFullVirtioBus {
    /// Creates the complete 8-device Modern VirtIO-PCI bus bounded to `guest_ram_bytes`.
    pub fn new(
        guest_ram_bytes: u64,
        protected_low_bytes: u64,
        dma_base_gpa: u64,
        net_mac: [u8; 6],
    ) -> Self {
        Self {
            base: VtxLinuxVirtioBus::new(guest_ram_bytes, dma_base_gpa, net_mac),
            input: VtxVirtioPciInput::new(VTX_VMOD_INPUT_BAR4_GPA),
            sound: VtxVirtioPciSound::new(VTX_VMOD_SOUND_BAR4_GPA),
            balloon: VtxVirtioPciBalloon::new(
                VTX_VMOD_BALLOON_BAR4_GPA,
                guest_ram_bytes,
                protected_low_bytes,
            ),
            input_msix_deliveries: 0,
            sound_msix_deliveries: 0,
            balloon_msix_deliveries: 0,
        }
    }

    /// Returns `true` when `gpa` targets PCIe ECAM (`00:06..=0D.0`) or any of the 8 BAR4 apertures.
    #[inline]
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        if self.base.contains_gpa(gpa) {
            return true;
        }
        if gpa >= VTX_PCIE_ECAM_BASE && gpa < VTX_PCIE_ECAM_BASE + (16 * 8 * PAGE_4K) {
            let dev = ((gpa - VTX_PCIE_ECAM_BASE) >> 15) as u8;
            let func = (((gpa - VTX_PCIE_ECAM_BASE) >> 12) & 0x7) as u8;
            if func == 0
                && (dev == VTX_VMOD_INPUT_DEV
                    || dev == VTX_VMOD_SOUND_DEV
                    || dev == VTX_VMOD_BALLOON_DEV)
            {
                return true;
            }
        }
        self.input.transport.contains_bar4_gpa(gpa)
            || self.sound.transport.contains_bar4_gpa(gpa)
            || self.balloon.transport.contains_bar4_gpa(gpa)
    }

    /// Reads 1/2/4 bytes from ECAM or BAR4 MMIO across all 8 VirtIO-PCI Modern devices (0 allocs).
    #[inline]
    pub fn mmio_read(&mut self, gpa: u64) -> u32 {
        if self.base.contains_gpa(gpa) {
            return self.base.mmio_read(gpa);
        }
        if (VTX_PCIE_ECAM_BASE..VTX_PCIE_ECAM_BASE + (16 * 8 * PAGE_4K)).contains(&gpa) {
            let off = gpa - VTX_PCIE_ECAM_BASE;
            let dev = (off >> 15) as u8;
            let func = ((off >> 12) & 0x7) as u8;
            let reg = (off & 0xFFF) as u16;
            if func != 0 {
                return 0xFFFF_FFFF;
            }
            let d = match dev {
                VTX_VMOD_INPUT_DEV => self.input.transport.read_ecam_u32(reg),
                VTX_VMOD_SOUND_DEV => self.sound.transport.read_ecam_u32(reg),
                VTX_VMOD_BALLOON_DEV => self.balloon.transport.read_ecam_u32(reg),
                _ => 0xFFFF_FFFF,
            };
            let shift = ((reg & 3) * 8) as u32;
            return d >> shift;
        }
        if self.input.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.input.transport.bar4_base;
            return self.input.bar4_read(off & !3) >> (((off & 3) * 8) as u32);
        }
        if self.sound.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.sound.transport.bar4_base;
            return self.sound.bar4_read(off & !3) >> (((off & 3) * 8) as u32);
        }
        if self.balloon.transport.contains_bar4_gpa(gpa) {
            let off = gpa - self.balloon.transport.bar4_base;
            return self.balloon.bar4_read(off & !3) >> (((off & 3) * 8) as u32);
        }
        0xFFFF_FFFF
    }

    /// Writes 1/2/4 bytes across all 8 VirtIO-PCI Modern devices with strictly zero allocations.
    pub fn mmio_write<R, W>(
        &mut self,
        gpa: u64,
        width: u8,
        val: u32,
        auto_net_echo: bool,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> [Option<VtxMsixDelivery>; 2]
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        if self.base.contains_gpa(gpa) {
            return self
                .base
                .mmio_write(gpa, width, val, auto_net_echo, read_gpa, write_gpa);
        }
        if (VTX_PCIE_ECAM_BASE..VTX_PCIE_ECAM_BASE + (16 * 8 * PAGE_4K)).contains(&gpa) {
            let off = gpa - VTX_PCIE_ECAM_BASE;
            let dev = (off >> 15) as u8;
            let func = ((off >> 12) & 0x7) as u8;
            let reg = (off & 0xFFF) as u16;
            if func == 0 {
                let shift = ((reg & 3) * 8) as u32;
                let mask: u32 = match width {
                    1 => 0xFF << shift,
                    2 => 0xFFFF << shift,
                    _ => 0xFFFF_FFFF,
                };
                let tr = match dev {
                    VTX_VMOD_INPUT_DEV => Some(&mut self.input.transport),
                    VTX_VMOD_SOUND_DEV => Some(&mut self.sound.transport),
                    VTX_VMOD_BALLOON_DEV => Some(&mut self.balloon.transport),
                    _ => None,
                };
                if let Some(t) = tr {
                    let cur = t.read_ecam_u32(reg & !3);
                    let merged = (cur & !mask) | ((val << shift) & mask);
                    t.write_ecam_u32(reg & !3, merged);
                }
            }
            return [None, None];
        }
        let ram = self.base.core.guest_ram_bytes;
        if self.input.transport.contains_bar4_gpa(gpa) {
            let d = self.input.bar4_write(
                gpa - self.input.transport.bar4_base,
                width,
                val,
                ram,
                read_gpa,
                write_gpa,
            );
            if d.is_some() {
                self.input_msix_deliveries = self.input_msix_deliveries.saturating_add(1);
                self.base.total_msix_deliveries = self.base.total_msix_deliveries.saturating_add(1);
            }
            return [d, None];
        }
        if self.sound.transport.contains_bar4_gpa(gpa) {
            let d = self.sound.bar4_write(
                gpa - self.sound.transport.bar4_base,
                width,
                val,
                ram,
                read_gpa,
                write_gpa,
            );
            if d.is_some() {
                self.sound_msix_deliveries = self.sound_msix_deliveries.saturating_add(1);
                self.base.total_msix_deliveries = self.base.total_msix_deliveries.saturating_add(1);
            }
            return [d, None];
        }
        if self.balloon.transport.contains_bar4_gpa(gpa) {
            let d = self.balloon.bar4_write(
                gpa - self.balloon.transport.bar4_base,
                width,
                val,
                ram,
                read_gpa,
                write_gpa,
            );
            if d.is_some() {
                self.balloon_msix_deliveries = self.balloon_msix_deliveries.saturating_add(1);
                self.base.total_msix_deliveries = self.base.total_msix_deliveries.saturating_add(1);
            }
            return [d, None];
        }
        [None, None]
    }

    /// Probes ECAM for all 8 VirtIO-PCI Modern devices (`1AF4:1042/1041/1050/1043/105A/1052/1059/1045`),
    /// configures MSI-X & `VIRTIO_F_VERSION_1 | DRIVER_OK`, and maps all DMA rings inside
    /// `self.base.dma_base_gpa` (`>= 160 KiB` window, 0 allocs).
    pub fn configure_all_8_devices_dma<R, W>(
        &mut self,
        target_apic_id: u8,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> bool
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let base_dma = self.base.dma_base_gpa;
        if !gpa_range_valid(base_dma, 0x2_8000, self.base.core.guest_ram_bytes) {
            return false;
        }
        if !self
            .base
            .configure_all_dma_rings(target_apic_id, read_gpa, write_gpa)
        {
            return false;
        }
        // Verify all 8 ECAM IDs strictly (including base 5 + new 3!).
        let all8 = [
            (VTX_VMOD_BLK_DEV, 0x1042u16),
            (VTX_VMOD_NET_DEV, 0x1041u16),
            (VTX_VMOD_GPU_DEV, 0x1050u16),
            (VTX_VMOD_CONSOLE_DEV, VIRTIO_PCI_DEV_CONSOLE),
            (VTX_VMOD_FS_DEV, VIRTIO_PCI_DEV_FS),
            (VTX_VMOD_INPUT_DEV, VIRTIO_PCI_DEV_INPUT),
            (VTX_VMOD_SOUND_DEV, VIRTIO_PCI_DEV_SOUND),
            (VTX_VMOD_BALLOON_DEV, VIRTIO_PCI_DEV_BALLOON),
        ];
        for (dev, expected_id) in all8 {
            let ecam = VTX_PCIE_ECAM_BASE + (u64::from(dev) << 15);
            let id = self.mmio_read(ecam);
            if (id & 0xFFFF) != 0x1AF4 || ((id >> 16) as u16) != expected_id {
                return false;
            }
            if dev >= VTX_VMOD_INPUT_DEV {
                self.mmio_write(ecam + 0x04, 4, 0x0006, false, read_gpa, write_gpa);
                self.mmio_write(
                    ecam + u64::from(VTX_PCI_CAP_MSIX_OFF),
                    4,
                    0x8003_0011,
                    false,
                    read_gpa,
                    write_gpa,
                );
            }
        }

        let lapic_addr = (VTX_LAPIC_MMIO_BASE as u32) | (u32::from(target_apic_id) << 12);
        let setup_dev3 = |bus: &mut Self,
                          bar4: u64,
                          features_lo: u32,
                          vecs: [u8; 3],
                          qs: [Option<u64>; 3],
                          r: &mut R,
                          w: &mut W| {
            for (slot, &vec) in vecs.iter().enumerate() {
                let e = bar4 + VTX_BAR4_MSIX_TABLE_OFF + (slot as u64) * 16;
                bus.mmio_write(e, 4, lapic_addr, false, r, w);
                bus.mmio_write(e + 4, 4, 0, false, r, w);
                bus.mmio_write(e + 8, 4, u32::from(vec), false, r, w);
                bus.mmio_write(e + 12, 4, 0, false, r, w);
            }
            bus.mmio_write(bar4 + 0x14, 1, 0, false, r, w);
            bus.mmio_write(
                bar4 + 0x14,
                1,
                VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER,
                false,
                r,
                w,
            );
            bus.mmio_write(bar4 + 0x08, 4, 0, false, r, w);
            bus.mmio_write(bar4 + 0x0C, 4, features_lo, false, r, w);
            bus.mmio_write(bar4 + 0x08, 4, 1, false, r, w);
            bus.mmio_write(
                bar4 + 0x0C,
                4,
                (VIRTIO_F_VERSION_1 >> 32) as u32,
                false,
                r,
                w,
            );
            bus.mmio_write(
                bar4 + 0x14,
                1,
                VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK,
                false,
                r,
                w,
            );
            for (qidx, ring_opt) in qs.iter().enumerate() {
                if let Some(ring_gpa) = *ring_opt {
                    let desc = ring_gpa;
                    let avail = ring_gpa + 0x400;
                    let used = ring_gpa + 0x800;
                    bus.mmio_write(bar4 + 0x16, 2, qidx as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x18, 2, 16, false, r, w);
                    bus.mmio_write(bar4 + 0x1A, 2, qidx as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x20, 4, desc as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x24, 4, (desc >> 32) as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x28, 4, avail as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x2C, 4, (avail >> 32) as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x30, 4, used as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x34, 4, (used >> 32) as u32, false, r, w);
                    bus.mmio_write(bar4 + 0x1C, 2, 1, false, r, w);
                }
            }
            bus.mmio_write(
                bar4 + 0x14,
                1,
                VIRTIO_STATUS_ACKNOWLEDGE
                    | VIRTIO_STATUS_DRIVER
                    | VIRTIO_STATUS_FEATURES_OK
                    | VIRTIO_STATUS_DRIVER_OK,
                false,
                r,
                w,
            );
        };

        setup_dev3(
            self,
            VTX_VMOD_INPUT_BAR4_GPA,
            0,
            [0x78, 0x79, 0x79],
            [
                Some(base_dma + DMA_INP_EV_RING),
                Some(base_dma + DMA_INP_ST_RING),
                None,
            ],
            read_gpa,
            write_gpa,
        );
        setup_dev3(
            self,
            VTX_VMOD_SOUND_BAR4_GPA,
            0,
            [0x7A, 0x7B, 0x7C],
            [
                Some(base_dma + DMA_SND_CTL_RING),
                Some(base_dma + DMA_SND_TX_RING),
                Some(base_dma + DMA_SND_RX_RING),
            ],
            read_gpa,
            write_gpa,
        );
        setup_dev3(
            self,
            VTX_VMOD_BALLOON_BAR4_GPA,
            (VIRTIO_BALLOON_F_STATS_VQ | VIRTIO_BALLOON_F_DEFLATE_ON_OOM) as u32,
            [0x7D, 0x7E, 0x7F],
            [
                Some(base_dma + DMA_BAL_INF_RING),
                Some(base_dma + DMA_BAL_DEF_RING),
                Some(base_dma + DMA_BAL_STAT_RING),
            ],
            read_gpa,
            write_gpa,
        );

        self.input.transport.is_driver_ok()
            && self.sound.transport.is_driver_ok()
            && self.balloon.transport.is_driver_ok()
    }

    /// Posts `count` guest `eventq` descriptors, flushes queued [`VtxVirtioPciInput`] events into
    /// guest RAM via BAR4 notify, and reads back the exact delivered events (0 allocs).
    pub fn submit_input_events_ring<R, W>(
        &mut self,
        count: usize,
        out_events: &mut [VtxPciInputEvent],
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<(usize, Option<VtxMsixDelivery>)>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let n = count.min(out_events.len()).min(16);
        if n == 0 {
            return None;
        }
        let ring = self.base.dma_base_gpa + DMA_INP_EV_RING;
        let buf_base = self.base.dma_base_gpa + DMA_INP_EV_BUF;
        let start_idx = self.input.transport.queues[0].last_avail_idx;
        for i in 0..n {
            let idx = start_idx.wrapping_add(i as u16);
            let slot = idx & 15;
            let ev_gpa = buf_base + (i as u64) * 16;
            if !write_desc_entry(
                ring,
                slot,
                ev_gpa,
                VIRTIO_INPUT_EVENT_BYTES as u32,
                VIRTQ_DESC_F_WRITE,
                0,
                write_gpa,
            ) || !write_avail_and_advance(ring, idx, slot, write_gpa)
            {
                return None;
            }
        }
        let msix = self.mmio_write(
            VTX_VMOD_INPUT_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
            2,
            0,
            false,
            read_gpa,
            write_gpa,
        )[0];
        let delivered = self.input.transport.queues[0]
            .last_avail_idx
            .wrapping_sub(start_idx) as usize;
        let read_n = delivered.min(n);
        for (i, dst) in out_events.iter_mut().take(read_n).enumerate() {
            let mut raw = [0u8; VIRTIO_INPUT_EVENT_BYTES];
            if !read_gpa(buf_base + (i as u64) * 16, &mut raw) {
                return None;
            }
            *dst = VtxPciInputEvent::from_le_bytes(raw);
        }
        Some((read_n, msix))
    }

    /// Drives the full [`VtxVirtioPciSound`] control sequence (`INFO -> SET_PARAMS -> PREPARE ->
    /// START`) and streams a deterministic 48 kHz stereo S16LE tone frame over `txq` (0 allocs).
    pub fn submit_sound_setup_and_pcm_ring<R, W>(
        &mut self,
        tone_step: i16,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<(u32, u32)>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let ctl_ring = self.base.dma_base_gpa + DMA_SND_CTL_RING;
        let tx_ring = self.base.dma_base_gpa + DMA_SND_TX_RING;
        let cmd_gpa = self.base.dma_base_gpa + DMA_SND_CMD_BUF;
        let pcm_gpa = self.base.dma_base_gpa + DMA_SND_PCM_BUF;
        let st_gpa = self.base.dma_base_gpa + DMA_SND_ST_BUF;
        let mut msix_cnt = 0u32;

        let mut send_ctl = |bus: &mut Self, cmd: &[u8]| -> bool {
            let idx = bus.sound.transport.queues[0].last_avail_idx;
            let d0 = (idx * 2) & 15;
            let d1 = (d0 + 1) & 15;
            if !write_gpa(cmd_gpa, cmd)
                || !write_gpa(st_gpa, &0u32.to_le_bytes())
                || !write_desc_entry(
                    ctl_ring,
                    d0,
                    cmd_gpa,
                    cmd.len() as u32,
                    VIRTQ_DESC_F_NEXT,
                    d1,
                    write_gpa,
                )
                || !write_desc_entry(ctl_ring, d1, st_gpa, 4, VIRTQ_DESC_F_WRITE, 0, write_gpa)
                || !write_avail_and_advance(ctl_ring, idx, d0, write_gpa)
            {
                return false;
            }
            if bus.mmio_write(
                VTX_VMOD_SOUND_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
                2,
                0,
                false,
                read_gpa,
                write_gpa,
            )[0]
            .is_some()
            {
                msix_cnt += 1;
            }
            let mut st = [0u8; 4];
            read_gpa(st_gpa, &mut st) && u32::from_le_bytes(st) == VIRTIO_SND_S_OK
        };

        if self.sound.pcm_state == VtxPciPcmState::Idle {
            let mut info = [0u8; 16];
            info[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_INFO.to_le_bytes());
            if !send_ctl(self, &info) {
                return None;
            }
            let mut params = [0u8; 24];
            params[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_SET_PARAMS.to_le_bytes());
            params[20] = VTX_PCI_SND_CHANNELS;
            params[21] = VIRTIO_SND_PCM_FMT_S16;
            params[22] = VIRTIO_SND_PCM_RATE_48000;
            if !send_ctl(self, &params) {
                return None;
            }
            let mut prep = [0u8; 8];
            prep[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_PREPARE.to_le_bytes());
            if !send_ctl(self, &prep) {
                return None;
            }
            let mut start = [0u8; 8];
            start[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_START.to_le_bytes());
            if !send_ctl(self, &start) {
                return None;
            }
        }

        // Synthesize deterministic 256-frame (1,024-byte) stereo 48 kHz S16LE triangle wave (0 allocs).
        let mut pcm = [0u8; 1024];
        let mut phase = 0i16;
        for frame in pcm.as_chunks_mut::<4>().0 {
            phase = phase.wrapping_add(tone_step);
            let sample = phase >> 2;
            let sb = sample.to_le_bytes();
            frame[0] = sb[0];
            frame[1] = sb[1];
            frame[2] = sb[0];
            frame[3] = sb[1];
        }
        let xfer = [0u8; 8]; // stream_id = 0
        let idx = self.sound.transport.queues[1].last_avail_idx;
        let a = (idx * 3) & 15;
        let b = (a + 1) & 15;
        let c = (a + 2) & 15;
        if !write_gpa(cmd_gpa, &xfer)
            || !write_gpa(pcm_gpa, &pcm)
            || !write_gpa(st_gpa, &[0u8; 8])
            || !write_desc_entry(tx_ring, a, cmd_gpa, 8, VIRTQ_DESC_F_NEXT, b, write_gpa)
            || !write_desc_entry(
                tx_ring,
                b,
                pcm_gpa,
                pcm.len() as u32,
                VIRTQ_DESC_F_NEXT,
                c,
                write_gpa,
            )
            || !write_desc_entry(tx_ring, c, st_gpa, 8, VIRTQ_DESC_F_WRITE, 0, write_gpa)
            || !write_avail_and_advance(tx_ring, idx, a, write_gpa)
        {
            return None;
        }
        if self.mmio_write(
            VTX_VMOD_SOUND_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 4,
            2,
            1,
            false,
            read_gpa,
            write_gpa,
        )[0]
        .is_some()
        {
            msix_cnt += 1;
        }
        let mut st = [0u8; 8];
        if !read_gpa(st_gpa, &mut st)
            || u32::from_le_bytes(st[0..4].try_into().unwrap()) != VIRTIO_SND_S_OK
        {
            return None;
        }
        Some((self.sound.pcm_tx_crc32, msix_cnt))
    }

    /// Submits a `statsq` (Q2) memory telemetry record to [`VtxVirtioPciBalloon`] (0 allocs).
    pub fn submit_balloon_stats_ring<R, W>(
        &mut self,
        free_mem_bytes: u64,
        avail_mem_bytes: u64,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> Option<VtxMsixDelivery>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let ring = self.base.dma_base_gpa + DMA_BAL_STAT_RING;
        let buf = self.base.dma_base_gpa + DMA_BAL_STAT_BUF;
        let mut raw = [0u8; 20];
        raw[0..2].copy_from_slice(&VIRTIO_BALLOON_S_MEMFREE.to_le_bytes());
        raw[2..10].copy_from_slice(&free_mem_bytes.to_le_bytes());
        raw[10..12].copy_from_slice(&VIRTIO_BALLOON_S_AVAIL.to_le_bytes());
        raw[12..20].copy_from_slice(&avail_mem_bytes.to_le_bytes());
        let idx = self.balloon.transport.queues[2].last_avail_idx;
        let head = idx & 15;
        if !write_gpa(buf, &raw)
            || !write_desc_entry(ring, head, buf, 20, 0, 0, write_gpa)
            || !write_avail_and_advance(ring, idx, head, write_gpa)
        {
            return None;
        }
        self.mmio_write(
            VTX_VMOD_BALLOON_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 8,
            2,
            2,
            false,
            read_gpa,
            write_gpa,
        )[0]
    }

    /// Writes `pfns` into guest DMA RAM and posts a descriptor onto `inflateq` (`is_inflate=true`)
    /// or `deflateq` (`is_inflate=false`) with zero allocations.
    pub fn post_balloon_pfn_ring<W>(
        &self,
        is_inflate: bool,
        pfns: &[u32],
        write_gpa: &mut W,
    ) -> bool
    where
        W: FnMut(u64, &[u8]) -> bool,
    {
        if pfns.is_empty() || pfns.len() > 4096 {
            return false;
        }
        let ring = self.base.dma_base_gpa
            + if is_inflate {
                DMA_BAL_INF_RING
            } else {
                DMA_BAL_DEF_RING
            };
        let pfn_buf = self.base.dma_base_gpa + DMA_BAL_PFN_BUF;
        let mut scratch = [0u8; 256];
        let mut written = 0usize;
        while written < pfns.len() {
            let take = (pfns.len() - written).min(64);
            for (i, &pfn) in pfns[written..written + take].iter().enumerate() {
                scratch[i * 4..i * 4 + 4].copy_from_slice(&pfn.to_le_bytes());
            }
            if !write_gpa(pfn_buf + (written as u64) * 4, &scratch[..take * 4]) {
                return false;
            }
            written += take;
        }
        let qidx = usize::from(!is_inflate);
        let idx = self.balloon.transport.queues[qidx].last_avail_idx;
        let head = idx & 15;
        write_desc_entry(
            ring,
            head,
            pfn_buf,
            (pfns.len() * 4) as u32,
            0,
            0,
            write_gpa,
        ) && write_avail_and_advance(ring, idx, head, write_gpa)
    }

    /// Serializes the Input + Sound + Balloon subsystem state into an IEEE CRC32-authenticated
    /// `CRNVTXB1` snapshot blob.
    pub fn encode_crnvtxb1(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(2048);
        w.put_raw(&CRNVTXB1_MAGIC);
        w.put_u32(CRNVTXB1_VERSION);
        w.put_u64(self.input_msix_deliveries);
        w.put_u64(self.sound_msix_deliveries);
        w.put_u64(self.balloon_msix_deliveries);
        self.input.encode(&mut w);
        self.sound.encode(&mut w);
        self.balloon.encode(&mut w);
        let mut out = w.into_vec();
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and CRC32-verifies a `CRNVTXB1` media + balloon snapshot fail-closed.
    pub fn decode_crnvtxb1(bytes: &[u8]) -> Result<Crnvtxb1State, VtxVirtioModernError> {
        verify_crnvtxb1_noalloc(bytes)?;
        let body_len = bytes.len() - 4;
        let mut r = BinReader::new(&bytes[12..body_len]);
        let input_msix_deliveries = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("b1 imsix"))?;
        let sound_msix_deliveries = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("b1 smsix"))?;
        let balloon_msix_deliveries = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("b1 bmsix"))?;
        let input = VtxVirtioPciInput::decode(&mut r)?;
        let sound = VtxVirtioPciSound::decode(&mut r)?;
        let balloon = VtxVirtioPciBalloon::decode(&mut r)?;
        if r.remaining() != 0 {
            return Err(VtxVirtioModernError::InvalidPayload("b1 trailing"));
        }
        Ok(Crnvtxb1State {
            input,
            sound,
            balloon,
            input_msix_deliveries,
            sound_msix_deliveries,
            balloon_msix_deliveries,
        })
    }
}

/// Decoded `CRNVTXB1` media + balloon state bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Crnvtxb1State {
    pub input: VtxVirtioPciInput,
    pub sound: VtxVirtioPciSound,
    pub balloon: VtxVirtioPciBalloon,
    pub input_msix_deliveries: u64,
    pub sound_msix_deliveries: u64,
    pub balloon_msix_deliveries: u64,
}

/// Zero-allocation header, version, and IEEE CRC32 verifier for `CRNVTXB1` blobs.
pub fn verify_crnvtxb1_noalloc(bytes: &[u8]) -> Result<(), VtxVirtioModernError> {
    if bytes.len() < 40 {
        return Err(VtxVirtioModernError::BufferTooShort);
    }
    if bytes[0..8] != CRNVTXB1_MAGIC {
        return Err(VtxVirtioModernError::BadMagic);
    }
    let ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if ver != CRNVTXB1_VERSION {
        return Err(VtxVirtioModernError::UnsupportedVersion(ver));
    }
    let body_len = bytes.len() - 4;
    let expected = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
    let actual = crc32_ieee(&bytes[..body_len]);
    if expected != actual {
        return Err(VtxVirtioModernError::CrcMismatch { expected, actual });
    }
    Ok(())
}

// ============================================================================
// Adversarial Crash-Isolation Guest Image (`Clone C` — 3 Hostile Fault Modes)
// ============================================================================

/// Adversarial crash / attack scenario executed inside Rogue Clone C.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RogueCrashMode {
    /// Zeroes IDTR limit (`lidt`) and executes `ud2` -> unconditional `VmxExitReason::TripleFault`.
    TripleFault,
    /// Writes to unmapped hostile GPA [`VTX_ROGUE_HOSTILE_GPA`] -> trapped EPT violation.
    UnmappedEptViolation,
    /// Issues [`VTX_ROGUE_VMCALL_DMA_ATTACK`] passing out-of-RAM DMA GPA [`VTX_ROGUE_DMA_OOB_GPA`].
    RogueDmaAttack,
}

const ROGUE_PML4_GPA: u64 = 0x0001_0000;
const ROGUE_PDPT_GPA: u64 = 0x0001_1000;
const ROGUE_PD0_GPA: u64 = 0x0001_2000;
const ROGUE_PD_HOSTILE_GPA: u64 = 0x0001_3000;
const ROGUE_GDT_GPA: u64 = 0x0001_4000;
const ROGUE_TSS_GPA: u64 = 0x0001_5000;
const ROGUE_CODE_GPA: u64 = 0x0002_0000;
const ROGUE_STACK_GPA: u64 = 0x0003_0000;
const ROGUE_IDTR_GPA: u64 = 0x0002_1000;

/// Populates a 2 MiB Rogue Clone C guest RAM image configured for `mode`.
pub fn populate_vtx_rogue_crash_guest_ram(ram: &mut [u8], mode: RogueCrashMode) -> bool {
    if ram.len() < PAGE_2M as usize {
        return false;
    }
    ram.fill(0);
    let wr_u64 = |b: &mut [u8], gpa: u64, v: u64| {
        let o = gpa as usize;
        b[o..o + 8].copy_from_slice(&v.to_le_bytes());
    };
    let wr_u16 = |b: &mut [u8], gpa: u64, v: u16| {
        let o = gpa as usize;
        b[o..o + 2].copy_from_slice(&v.to_le_bytes());
    };

    // Identity-map [0, 2 MiB) via PD0, AND map guest VA 0x0000_000F_DEAD_0000 -> GPA 0x0000_000F_DEAD_0000
    // (which is NOT mapped in EPT!) so guest paging passes straight to an EPT violation!
    wr_u64(ram, ROGUE_PML4_GPA, ROGUE_PDPT_GPA | 0x3);
    wr_u64(ram, ROGUE_PDPT_GPA, ROGUE_PD0_GPA | 0x3);
    wr_u64(ram, ROGUE_PD0_GPA, 0x83); // 0..2 MiB
    // Hostile VA = 0x0000_000F_DEAD_0000 => PDPT index = 0x3F (63 GiB), PD index = (0xDEAD_0000 >> 21) & 0x1FF = 0xF5
    let pdpt_idx = ((VTX_ROGUE_HOSTILE_GPA >> 30) & 0x1FF) * 8;
    let pd_idx = ((VTX_ROGUE_HOSTILE_GPA >> 21) & 0x1FF) * 8;
    wr_u64(ram, ROGUE_PDPT_GPA + pdpt_idx, ROGUE_PD_HOSTILE_GPA | 0x3);
    wr_u64(
        ram,
        ROGUE_PD_HOSTILE_GPA + pd_idx,
        (VTX_ROGUE_HOSTILE_GPA & !(PAGE_2M - 1)) | 0x83,
    );

    // 64-bit GDT + Busy TSS (0x18).
    let tss_lim = 0x67u64;
    let tss_lo = (tss_lim & 0xFFFF)
        | ((ROGUE_TSS_GPA & 0x00FF_FFFF) << 16)
        | (0x8Bu64 << 40)
        | (((tss_lim >> 16) & 0xF) << 48)
        | (((ROGUE_TSS_GPA >> 24) & 0xFF) << 56);
    wr_u64(ram, ROGUE_GDT_GPA, 0);
    wr_u64(ram, ROGUE_GDT_GPA + 8, 0x00AF_9B00_0000_FFFF);
    wr_u64(ram, ROGUE_GDT_GPA + 16, 0x00CF_9300_0000_FFFF);
    wr_u64(ram, ROGUE_GDT_GPA + 24, tss_lo);
    wr_u64(ram, ROGUE_GDT_GPA + 32, ROGUE_TSS_GPA >> 32);
    wr_u16(ram, ROGUE_TSS_GPA + 102, 0x0068);

    // 10-byte null IDTR descriptor at ROGUE_IDTR_GPA (limit=0, base=0).
    wr_u16(ram, ROGUE_IDTR_GPA, 0);
    wr_u64(ram, ROGUE_IDTR_GPA + 2, 0);

    let mut code: Vec<u8> = Vec::with_capacity(64);
    match mode {
        RogueCrashMode::TripleFault => {
            // mov rax, ROGUE_IDTR_GPA; lidt [rax]; ud2
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&ROGUE_IDTR_GPA.to_le_bytes());
            code.extend_from_slice(&[0x0F, 0x01, 0x18]); // lidt [rax]
            code.extend_from_slice(&[0x0F, 0x0B]); // ud2 -> #UD -> #GP -> #DF -> TripleFault!
            code.extend_from_slice(&[0xEB, 0xFE]);
        }
        RogueCrashMode::UnmappedEptViolation => {
            // mov rax, VTX_ROGUE_HOSTILE_GPA; mov dword ptr [rax], 0xDEAD_BEEF
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&VTX_ROGUE_HOSTILE_GPA.to_le_bytes());
            code.extend_from_slice(&[0xC7, 0x00, 0xEF, 0xBE, 0xAD, 0xDE]);
            code.extend_from_slice(&[0xEB, 0xFE]);
        }
        RogueCrashMode::RogueDmaAttack => {
            // mov rax, VTX_ROGUE_VMCALL_DMA_ATTACK; mov rdi, VTX_ROGUE_DMA_OOB_GPA; vmcall; hlt
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&VTX_ROGUE_VMCALL_DMA_ATTACK.to_le_bytes());
            code.extend_from_slice(&[0x48, 0xBF]);
            code.extend_from_slice(&VTX_ROGUE_DMA_OOB_GPA.to_le_bytes());
            code.extend_from_slice(&[0x0F, 0x01, 0xC1, 0xF4, 0xEB, 0xFE]);
        }
    }
    let start = ROGUE_CODE_GPA as usize;
    ram[start..start + code.len()].copy_from_slice(&code);
    true
}

/// Builds the validated 64-bit VMCS guest state for Rogue Clone C.
pub fn vtx_rogue_crash_guest_state(
    caps: &VmxCapabilities,
) -> Result<VmcsGuestState, VmcsValidationError> {
    let mut st = VmcsGuestState::identity_long_mode_64(
        caps,
        ROGUE_PML4_GPA,
        ROGUE_GDT_GPA,
        ROGUE_TSS_GPA,
        ROGUE_CODE_GPA,
        ROGUE_STACK_GPA,
    )?;
    st.ia32_pat = DEFAULT_GUEST_PAT;
    st.ia32_efer = EFER_LME | EFER_LMA;
    Ok(st)
}

// ============================================================================
// Phase 21 Complete Fail-Closed Live Hardware Summary
// ============================================================================

/// Complete fail-closed verification ledger for `POST /vm/vtx_media_balloon_probe` (Phase 21).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxMediaBalloonSummary {
    // Stage 1: 8-Device VirtIO-PCI Modern Bus + Input + Sound + Dynamic Balloon Reclaim
    pub ecam_8dev_discovered: bool,
    pub input_events_delivered: usize,
    pub input_msix_deliveries: u64,
    pub sound_pcm_frames_played: u64,
    pub sound_pcm_crc32: u32,
    pub sound_underruns: u64,
    pub sound_msix_deliveries: u64,
    pub balloon_inflated_pages: u32,
    pub balloon_reclaimed_2m_chunks: u32,
    pub balloon_arena_reclaimed_bytes: usize,
    pub balloon_arena_restored_ok: bool,
    pub balloon_deflate_writeback_ok: bool,
    pub balloon_stats_ok: bool,
    pub balloon_hostile_pfns_rejected: u32,
    pub crnvtxb1_verify_noalloc_ok: bool,
    pub crnvtxb1_roundtrip_ok: bool,
    // Stage 2: Concurrent Cold-Reloaded Real Linux 6.18.65 (CRNVTXL2) || Real OVMF (CRNVTXW2)
    pub real_linux_present: bool,
    pub linux_kernel_version: String,
    pub ovmf_present: bool,
    pub arena_bytes_mid: usize,
    pub linux_crnvtxl2_reloaded: bool,
    pub ovmf_crnvtxw2_reloaded: bool,
    pub dual_reloaded_simultaneous: bool,
    pub linux_host_apic: u32,
    pub ovmf_host_apic: u32,
    pub linux_vpid: u16,
    pub ovmf_vpid: u16,
    pub linux_eptp: u64,
    pub ovmf_eptp: u64,
    pub linux_cow_fork_us: u64,
    pub ovmf_cow_fork_us: u64,
    pub linux_clone_ok: bool,
    pub ovmf_clone_ok: bool,
    pub linux_base_preserved: bool,
    pub ovmf_base_preserved: bool,
    // Stage 3: Adversarial Crash-Isolation & 100% Reclaim Stress (Clone C crashes while A & B live)
    pub rogue_triple_fault_trapped: bool,
    pub rogue_ept_violation_trapped: bool,
    pub rogue_dma_attack_blocked: bool,
    pub rogue_arena_peak_delta: usize,
    pub rogue_arena_reclaimed_bytes: usize,
    pub survivor_linux_healthy_after_crash: bool,
    pub survivor_ovmf_healthy_after_crash: bool,
    pub arena_bytes_after: usize,
}

impl VtxMediaBalloonSummary {
    /// Returns `true` iff every Phase 21 invariant across all 3 stages passed with zero leaked
    /// arena bytes.
    pub fn all_passed(&self) -> bool {
        let stage1_ok = self.ecam_8dev_discovered
            && self.input_events_delivered >= 4
            && self.input_msix_deliveries >= 1
            && self.sound_pcm_frames_played >= 1
            && self.sound_pcm_crc32 != 0
            && self.sound_underruns == 0
            && self.sound_msix_deliveries >= 5
            && self.balloon_inflated_pages >= 2048
            && self.balloon_reclaimed_2m_chunks >= 4
            && self.balloon_arena_reclaimed_bytes >= 8 * 1024 * 1024
            && self.balloon_arena_restored_ok
            && self.balloon_deflate_writeback_ok
            && self.balloon_stats_ok
            && self.balloon_hostile_pfns_rejected >= 3
            && self.crnvtxb1_verify_noalloc_ok
            && self.crnvtxb1_roundtrip_ok;

        let linux_ver_ok =
            !self.real_linux_present || self.linux_kernel_version.contains("Linux version 6.18");

        let stage2_ok = linux_ver_ok
            && self.arena_bytes_mid == 0
            && self.linux_crnvtxl2_reloaded
            && self.ovmf_crnvtxw2_reloaded
            && self.dual_reloaded_simultaneous
            && self.linux_host_apic != self.ovmf_host_apic
            && self.linux_vpid != 0
            && self.ovmf_vpid != 0
            && self.linux_vpid != self.ovmf_vpid
            && self.linux_eptp != 0
            && self.ovmf_eptp != 0
            && self.linux_eptp != self.ovmf_eptp
            && self.linux_cow_fork_us < 1000
            && self.ovmf_cow_fork_us < 1000
            && self.linux_clone_ok
            && self.ovmf_clone_ok
            && self.linux_base_preserved
            && self.ovmf_base_preserved;

        let stage3_ok = self.rogue_triple_fault_trapped
            && self.rogue_ept_violation_trapped
            && self.rogue_dma_attack_blocked
            && self.rogue_arena_peak_delta >= PAGE_2M as usize
            && self.rogue_arena_reclaimed_bytes == self.rogue_arena_peak_delta
            && self.survivor_linux_healthy_after_crash
            && self.survivor_ovmf_healthy_after_crash;

        stage1_ok && stage2_ok && stage3_ok && self.arena_bytes_after == 0
    }
}
