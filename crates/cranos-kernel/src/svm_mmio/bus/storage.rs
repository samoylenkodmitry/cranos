use crate::blk_channel::ApBlkChannel;
use crate::storage_bridge::Service;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::storage_service::{
    LeasedPartitionSlot, MAX_STORAGE_PARTITIONS, STORAGE_PART_MMIO_BASE, STORAGE_PART_MMIO_STRIDE,
};

use super::super::addr::{
    GPU_CTRL_BASE, GPU_CTRL_END, STORAGE_PARTS_END, VIRTIO_BLK_END, VIRTIO_BLK_MMIO_BASE,
    VIRTIO_BLK_RW_END, VIRTIO_BLK_RW_MMIO_BASE, VIRTIO_DEV_CONSOLE, VOLUME_BASE, VOLUME_END,
};
use super::super::blk::{BlkBacking, BlkDevice};
use super::super::ctrl::GpuCtrlRole;
use super::super::device::{QUEUE_NOTIFY, VirtioMmioDev};
use super::super::image::GuestDiskFile;
use super::MmioBus;

impl<'a> MmioBus<'a> {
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

    /// Returns `true` while the read-only `virtio-blk` device holds an unacknowledged interrupt bit.
    pub fn blk_irq_pending(&self) -> bool {
        self.blk.irq_pending()
    }

    /// Returns `true` while the read-write workspace `virtio-blk` device holds an unacknowledged interrupt bit.
    pub fn blk_rw_irq_pending(&self) -> bool {
        self.blk_rw.irq_pending()
    }
}
