use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::start_record::StartRecord;
use cranos_runtime::storage_service::{STORAGE_PART_MMIO_BASE, STORAGE_PART_MMIO_STRIDE};
use cranos_runtime::venus_bridge::VenusBridge;
use cranos_runtime::virtio_balloon::BalloonTracker;

use super::super::addr::{
    BALLOON_BASE, BALLOON_END, FCH_PM_BASE, FCH_PM_END, GPU_CTRL_BASE, GPU_CTRL_END, IOAPIC_BASE,
    IOAPIC_END, LAPIC_BASE, LAPIC_END, RENDER_BASE, RENDER_END, STORAGE_PARTS_END, VIRTIO_BLK_END,
    VIRTIO_BLK_MMIO_BASE, VIRTIO_BLK_RW_END, VIRTIO_BLK_RW_MMIO_BASE, VIRTIO_CON_END,
    VIRTIO_DEV_CONSOLE, VIRTIO_MMIO_BASE, VOLUME_BASE, VOLUME_END, VR_BUS_BASE, VR_BUS_END,
};
use super::super::blk::{BlkBacking, BlkDevice, Counters};
use super::super::ctrl::GpuCtrlRole;
use super::super::device::VirtioMmioDev;
use super::super::{render_queue, venus_queue};

/// Guest-visible MMIO peripheral bus backed by disposable slices or streamed read-only ext4 files.
pub struct MmioBus<'a> {
    // The kernel has built-in virtio drivers. PID 1 must see neither disk until the fork.
    pub(in super::super) disks_absent: bool,
    pub(in super::super) lapic_tpr: u32,
    pub(in super::super) lapic_ldr: u32,
    pub(in super::super) lapic_dfr: u32,
    pub(in super::super) lapic_svr: u32,
    pub(in super::super) lapic_icr_lo: u32,
    pub(in super::super) lapic_icr_hi: u32,
    pub(in super::super) lapic_lvt: [u32; 6],
    pub(in super::super) lapic_timer_init: u32,
    pub(in super::super) lapic_timer_dcr: u32,
    pub(in super::super) console: VirtioMmioDev,
    pub(in super::super) blk: BlkDevice<'a>,
    pub(in super::super) blk_rw: BlkDevice<'a>,
    pub(in super::super) volume: Option<BlkDevice<'a>>,
    pub(in super::super) builder_toolchain: Option<BlkDevice<'a>>,
    pub(in super::super) render: Option<render_queue::Control>,
    pub(in super::super) venus: Option<venus_queue::VenusDevice>,
    pub(in super::super) local_venus_bridge: Option<&'a mut VenusBridge>,
    pub(in super::super) gpu_ctrl: Option<(VirtioMmioDev, GpuCtrlRole)>,
    pub(in super::super) vr_bus: Option<(VirtioMmioDev, ClientGrant)>,
    pub(in super::super) balloon: Option<(VirtioMmioDev, BalloonTracker)>,
    pub(in super::super) balloon_reclaims: Vec<u64>,
    pub(in super::super) storage_parts: Vec<BlkDevice<'a>>,
    pub(in super::super) console_out: Vec<u8>,
    pub(in super::super) console_rx: &'a [u8],
    pub(in super::super) console_rx_pos: usize,
    pub(in super::super) blk_counters: Counters,
}

impl<'a> MmioBus<'a> {
    /// Creates an MMIO bus with read-only (`0xD000_1000`) and optional read-write (`0xD000_2000`) disks.
    pub fn new_with_rw(
        blk_ro: BlkBacking<'a>,
        blk_rw_backing: BlkBacking<'a>,
        console_rx: &'a [u8],
    ) -> Self {
        Self {
            disks_absent: false,
            lapic_tpr: 0,
            lapic_ldr: 0,
            lapic_dfr: 0xFFFF_FFFF,
            lapic_svr: 0x0000_01FF,
            lapic_icr_lo: 0,
            lapic_icr_hi: 0,
            lapic_lvt: [0x0001_0000; 6],
            lapic_timer_init: 0,
            lapic_timer_dcr: 0,
            render: None,
            venus: None,
            local_venus_bridge: None,
            gpu_ctrl: None,
            vr_bus: None,
            balloon: None,
            balloon_reclaims: Vec::new(),
            storage_parts: Vec::new(),
            console: VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2),
            blk: BlkDevice::new(blk_ro, "cranos-virtio-blk"),
            volume: None,
            builder_toolchain: None,
            blk_rw: BlkDevice::new(blk_rw_backing, "cranos-blk-rw"),
            console_out: Vec::new(),
            console_rx,
            console_rx_pos: 0,
            blk_counters: Counters::default(),
        }
    }

    pub fn hide_disks_before_fork(&mut self) {
        self.disks_absent = true;
    }

    /// Returns `true` when `gpa` targets an emulated MMIO peripheral window.
    pub fn handles(gpa: u64) -> bool {
        (VIRTIO_MMIO_BASE..VIRTIO_CON_END).contains(&gpa)
            || (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_END).contains(&gpa)
            || (VIRTIO_BLK_RW_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa)
            || (VOLUME_BASE..VOLUME_END).contains(&gpa)
            || (RENDER_BASE..RENDER_END).contains(&gpa)
            || (GPU_CTRL_BASE..GPU_CTRL_END).contains(&gpa)
            || (VR_BUS_BASE..VR_BUS_END).contains(&gpa)
            || (BALLOON_BASE..BALLOON_END).contains(&gpa)
            || ((STORAGE_PART_MMIO_BASE..STORAGE_PARTS_END).contains(&gpa)
                && ((gpa - STORAGE_PART_MMIO_BASE) % STORAGE_PART_MMIO_STRIDE) < 0x200)
            || (IOAPIC_BASE..IOAPIC_END).contains(&gpa)
            || (FCH_PM_BASE..FCH_PM_END).contains(&gpa)
            || (LAPIC_BASE..LAPIC_END).contains(&gpa)
    }

    /// The reads of the program and its requests to the card belong to this start.
    pub fn record(&mut self, start: &Arc<StartRecord>) {
        self.blk.record = Some(start.clone());
        if let Some(venus) = &mut self.venus {
            venus.start = Some(start.clone());
        }
    }

    /// Returns the guest-written status register for `virtio-console`.
    pub fn virtio_status(&self) -> u32 {
        self.console.status
    }

    /// Returns the bytes captured on `virtio-console` TX queue `1`.
    pub fn console_out(&self) -> &[u8] {
        &self.console_out
    }

    /// Returns completed `virtio-blk` read count, rejected write count, and total queue notifies.
    pub fn virtio_counters(&self) -> (u32, u32, u32) {
        (
            self.blk_counters.reads,
            self.blk_counters.rejected,
            self.console.notifies + self.blk.dev.notifies + self.blk_rw.dev.notifies,
        )
    }
}
