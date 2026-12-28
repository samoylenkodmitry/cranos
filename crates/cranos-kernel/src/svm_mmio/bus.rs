use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::blk_channel::ApBlkChannel;
use crate::npt::NptTable;
use crate::storage_bridge::Service;
use cranos_runtime::gpu_service::{ClientGrant, ShmWindow};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::render;
use cranos_runtime::start_record::StartRecord;
use cranos_runtime::storage_service::{
    LeasedPartitionSlot, MAX_STORAGE_PARTITIONS, STORAGE_PART_MMIO_BASE, STORAGE_PART_MMIO_STRIDE,
};
use cranos_runtime::venus_bridge::VenusBridge;
use cranos_runtime::virtio_balloon::{
    BALLOON_NUM_QUEUES, BalloonTracker, VIRTIO_BALLOON_FEATURES_LO, VIRTIO_DEV_BALLOON,
};

use super::addr::{
    BALLOON_BASE, BALLOON_END, FCH_PM_BASE, FCH_PM_END, GPU_CTRL_BASE, GPU_CTRL_END, IOAPIC_BASE,
    IOAPIC_END, LAPIC_BASE, LAPIC_END, RENDER_BASE, RENDER_END, STORAGE_PARTS_END, VIRTIO_BLK_END,
    VIRTIO_BLK_MMIO_BASE, VIRTIO_BLK_RW_END, VIRTIO_BLK_RW_MMIO_BASE, VIRTIO_CON_END,
    VIRTIO_DEV_CONSOLE, VIRTIO_MMIO_BASE, VOLUME_BASE, VOLUME_END, VR_BUS_BASE, VR_BUS_END,
};
use super::blk::{BlkBacking, BlkDevice, Counters};
use super::ctrl::{GpuCtrlRole, pump_console_ctrl};
use super::device::{QUEUE_NOTIFY, VirtioMmioDev};
use super::image::GuestDiskFile;
use super::{render_queue, venus_queue};

/// Guest-visible MMIO peripheral bus backed by disposable slices or streamed read-only ext4 files.
pub struct MmioBus<'a> {
    // The kernel has built-in virtio drivers. PID 1 must see neither disk until the fork.
    pub(super) disks_absent: bool,
    pub(super) lapic_tpr: u32,
    pub(super) lapic_ldr: u32,
    pub(super) lapic_dfr: u32,
    pub(super) lapic_svr: u32,
    pub(super) lapic_icr_lo: u32,
    pub(super) lapic_icr_hi: u32,
    pub(super) lapic_lvt: [u32; 6],
    pub(super) lapic_timer_init: u32,
    pub(super) lapic_timer_dcr: u32,
    pub(super) console: VirtioMmioDev,
    pub(super) blk: BlkDevice<'a>,
    pub(super) blk_rw: BlkDevice<'a>,
    pub(super) volume: Option<BlkDevice<'a>>,
    pub(super) builder_toolchain: Option<BlkDevice<'a>>,
    pub(super) render: Option<render_queue::Control>,
    pub(super) venus: Option<venus_queue::VenusDevice>,
    pub(super) local_venus_bridge: Option<&'a mut VenusBridge>,
    pub(super) gpu_ctrl: Option<(VirtioMmioDev, GpuCtrlRole)>,
    pub(super) vr_bus: Option<(VirtioMmioDev, ClientGrant)>,
    pub(super) balloon: Option<(VirtioMmioDev, BalloonTracker)>,
    pub(super) balloon_reclaims: Vec<u64>,
    pub(super) storage_parts: Vec<BlkDevice<'a>>,
    pub(super) console_out: Vec<u8>,
    pub(super) console_rx: &'a [u8],
    pub(super) console_rx_pos: usize,
    pub(super) blk_counters: Counters,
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

    /// Returns `true` when `gpa` targets the `0xD000_5000` GPU/NVENC or `0xD000_6000` VR-bus window.
    pub const fn is_gpu_ctrl_mmio(gpa: u64) -> bool {
        (gpa >= GPU_CTRL_BASE && gpa < GPU_CTRL_END) || (gpa >= VR_BUS_BASE && gpa < VR_BUS_END)
    }

    pub fn enable_render(
        &mut self,
        owner: cranos_runtime::surface::Binding,
        backend: render::Backend,
    ) {
        self.render = Some(render_queue::Control::new(owner, backend));
    }

    pub fn enable_venus(&mut self, grant: ClientGrant, shm: ShmWindow) {
        self.render = None;
        self.venus = Some(venus_queue::VenusDevice::new(grant, shm, false));
    }

    pub fn enable_venus_local(
        &mut self,
        grant: ClientGrant,
        shm: ShmWindow,
        bridge: &'a mut VenusBridge,
    ) {
        self.render = None;
        self.venus = Some(venus_queue::VenusDevice::new(grant, shm, true));
        self.local_venus_bridge = Some(bridge);
    }

    pub fn enable_gpu_ctrl(&mut self) {
        self.gpu_ctrl = Some((
            VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2),
            GpuCtrlRole::Service,
        ));
    }

    pub fn enable_guest_nvenc(&mut self, grant: ClientGrant) {
        self.gpu_ctrl = Some((
            VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2),
            GpuCtrlRole::GuestNvenc(grant),
        ));
    }

    pub fn enable_guest_vr_bus(&mut self, grant: ClientGrant) {
        self.vr_bus = Some((VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2), grant));
    }

    /// Attaches the `virtio-balloon` (`0xD000_7000`, IRQ 3) free-page reporting & reclaim device.
    pub fn enable_balloon(&mut self, ram_bytes: usize, protected_low_bytes: usize) {
        self.balloon = Some((
            VirtioMmioDev::new(
                VIRTIO_DEV_BALLOON,
                VIRTIO_BALLOON_FEATURES_LO,
                BALLOON_NUM_QUEUES,
            ),
            BalloonTracker::new(ram_bytes, protected_low_bytes),
        ));
    }

    pub fn balloon_irq_pending(&self) -> bool {
        self.balloon
            .as_ref()
            .is_some_and(|(dev, _)| (dev.irq_status & 1) != 0)
    }

    /// Returns whether `virtio-balloon` has queued 2 MiB GPA chunks ready for NPT reclaim.
    pub fn has_balloon_reclaims(&self) -> bool {
        !self.balloon_reclaims.is_empty()
    }

    /// Drains all newly-reported 2 MiB GPA chunks from `virtio-balloon` for NPT unmap & return.
    pub fn drain_balloon_reclaims(&mut self) -> alloc::vec::Drain<'_, u64> {
        self.balloon_reclaims.drain(..)
    }

    /// Total 2 MiB chunks reported/reclaimed by `virtio-balloon` over this VM's lifetime.
    pub fn balloon_reclaimed_2m_chunks(&self) -> u64 {
        self.balloon
            .as_ref()
            .map_or(0, |(_, t)| t.reclaimed_2m_chunks())
    }

    pub fn has_gpu_ctrl(&self) -> bool {
        self.gpu_ctrl.is_some() || self.vr_bus.is_some()
    }

    pub fn render_irq_pending(&self) -> bool {
        self.render
            .as_ref()
            .is_some_and(|gpu| gpu.dev.irq_status & 1 != 0)
            || self
                .venus
                .as_ref()
                .is_some_and(|gpu| gpu.dev.irq_status & 1 != 0)
    }

    pub fn gpu_ctrl_irq_pending(&self) -> bool {
        self.gpu_ctrl
            .as_ref()
            .is_some_and(|(dev, _)| (dev.irq_status & 1) != 0)
            || self
                .vr_bus
                .as_ref()
                .is_some_and(|(dev, _)| (dev.irq_status & 1) != 0)
    }

    /// The reads of the program and its requests to the card belong to this start.
    pub fn record(&mut self, start: &Arc<StartRecord>) {
        self.blk.record = Some(start.clone());
        if let Some(venus) = &mut self.venus {
            venus.start = Some(start.clone());
        }
    }

    /// Returns the guest-side Venus client grant when VirtIO-GPU Venus is attached.
    pub fn venus_grant(&self) -> Option<ClientGrant> {
        self.venus.as_ref().map(venus_queue::VenusDevice::grant)
    }

    /// Drains ready Venus completions (and applies NPT blob map/unmap actions with `flush_tlb`)
    /// onto this guest's `NptTable`.
    pub unsafe fn pump_venus_completions(
        &mut self,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
        alloc_frame: impl FnMut() -> Option<u64>,
        mem: &GuestMemTable,
    ) -> bool {
        let Some(venus) = self.venus.as_mut() else {
            return false;
        };
        unsafe {
            venus.pump_completions(
                npt,
                flush_tlb,
                alloc_frame,
                mem,
                self.local_venus_bridge.as_deref_mut(),
            )
        }
    }

    /// Feeds queued host->guest framed requests into available RX buffers on `0xD000_5000`
    /// (GPU service / NVENC) and `0xD000_6000` (VR session bus).
    pub unsafe fn pump_gpu_ctrl_with_ram(
        &mut self,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize) -> bool,
    ) -> bool {
        let mut progressed = false;
        if let Some((dev, role)) = self.gpu_ctrl.as_mut() {
            let role = *role;
            progressed |= unsafe { pump_console_ctrl(dev, role, mem, ensure_ram) };
        }
        if let Some((dev, grant)) = self.vr_bus.as_mut() {
            let grant = *grant;
            progressed |=
                unsafe { pump_console_ctrl(dev, GpuCtrlRole::GuestVrBus(grant), mem, ensure_ram) };
        }
        progressed
    }

    pub fn local_venus_bridge_mut(&mut self) -> Option<&mut VenusBridge> {
        self.local_venus_bridge.as_deref_mut()
    }

    pub fn attach_volume(&mut self, volume: crate::guest_volume::Volume) {
        self.volume = Some(BlkDevice::new(BlkBacking::Volume(volume), "cranos-volume"));
    }

    pub fn attach_builder_cache(&mut self, disk: crate::builder_volumes::BuilderScratchDisk) {
        self.volume = Some(BlkDevice::new(
            BlkBacking::BuilderCache(disk),
            cranos_runtime::builder_volumes::BUILDER_CACHE_SERIAL,
        ));
    }

    pub fn attach_builder_toolchain(&mut self, file: GuestDiskFile) {
        self.builder_toolchain = Some(BlkDevice::new(
            BlkBacking::File(file),
            cranos_runtime::builder_volumes::BUILDER_TOOLCHAIN_SERIAL,
        ));
    }

    /// See [`crate::guest_volume::Volume::superblock_fingerprint`]. Returns 0 without an open home.
    pub fn home_fingerprint(&mut self) -> u64 {
        match self.volume.as_mut().map(|device| &mut device.backing) {
            Some(BlkBacking::Volume(volume)) => volume.superblock_fingerprint(),
            _ => 0,
        }
    }

    pub fn attach_volume_proxy(&mut self, len: u64, channel: &'a ApBlkChannel) {
        let backing = BlkBacking::ApVolumeProxy { len, channel };
        self.volume = Some(BlkDevice::new(backing, "cranos-volume"));
    }

    pub fn attach_storage_partitions(
        &mut self,
        service: &'static Service,
        slots: &[LeasedPartitionSlot],
    ) {
        self.gpu_ctrl = Some((
            VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2),
            GpuCtrlRole::StorageBell(service),
        ));
        let cap = slots.len().min(MAX_STORAGE_PARTITIONS);
        self.storage_parts.clear();
        self.storage_parts.reserve(cap);
        for part in slots.iter().take(MAX_STORAGE_PARTITIONS) {
            if let Some(channel) = service.disks.part(part.slot) {
                let backing = BlkBacking::StoragePartProxy {
                    channel,
                    len: part.desc.byte_len,
                    rw: part.rw,
                };
                self.storage_parts
                    .push(BlkDevice::new(backing, &part.serial));
            }
        }
    }

    pub fn volume_irq_pending(&self) -> bool {
        self.volume
            .iter()
            .chain(&self.builder_toolchain)
            .chain(&self.storage_parts)
            .any(BlkDevice::irq_pending)
    }

    pub fn volume_failed(&self) -> bool {
        self.volume
            .as_ref()
            .is_some_and(|device| device.backing.failed())
    }

    /// Puts the finished disk requests into the memory of the guest and starts the next ones.
    /// Without `start` the other requests stay in their queues. So does a request without memory for its answer:
    /// `ensure_ram` returns `false` for it, and the guest calls this function again when it has memory. Returns `true`
    /// when no request runs.
    pub unsafe fn pump_blk(
        &mut self,
        start: bool,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize) -> bool,
    ) -> bool {
        let mut idle = true;
        let disks = [&mut self.blk, &mut self.blk_rw];
        for device in disks
            .into_iter()
            .chain(&mut self.volume)
            .chain(&mut self.builder_toolchain)
            .chain(&mut self.storage_parts)
        {
            unsafe { device.pump(start, mem, ensure_ram, &mut self.blk_counters) };
            idle &= device.is_idle();
        }
        idle
    }

    /// The guest CPU wrote to `gpa`. Returns the way of the reply when this started a request to a
    /// disk that answers fast.
    pub fn fast_reply(&self, gpa: u64) -> Option<&'a ApBlkChannel> {
        let (device, base) = if (STORAGE_PART_MMIO_BASE..STORAGE_PARTS_END).contains(&gpa) {
            let index = (gpa - STORAGE_PART_MMIO_BASE) / STORAGE_PART_MMIO_STRIDE;
            let base = STORAGE_PART_MMIO_BASE + index * STORAGE_PART_MMIO_STRIDE;
            (self.storage_parts.get(index as usize)?, base)
        } else if (VOLUME_BASE..VOLUME_END).contains(&gpa) {
            (self.volume.as_ref()?, VOLUME_BASE)
        } else if (GPU_CTRL_BASE..GPU_CTRL_END).contains(&gpa) && self.gpu_ctrl.is_none() {
            (self.builder_toolchain.as_ref()?, GPU_CTRL_BASE)
        } else if (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_END).contains(&gpa) {
            (&self.blk, VIRTIO_BLK_MMIO_BASE)
        } else if (VIRTIO_BLK_RW_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa) {
            (&self.blk_rw, VIRTIO_BLK_RW_MMIO_BASE)
        } else {
            return None;
        };
        if (gpa - base) as u32 == QUEUE_NOTIFY {
            device.fast_reply()
        } else {
            None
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

    /// Returns `true` while the read-only `virtio-blk` device holds an unacknowledged interrupt bit.
    pub fn blk_irq_pending(&self) -> bool {
        self.blk.irq_pending()
    }

    /// Returns `true` while the read-write workspace `virtio-blk` device holds an unacknowledged interrupt bit.
    pub fn blk_rw_irq_pending(&self) -> bool {
        self.blk_rw.irq_pending()
    }
}
