use cranos_runtime::storage_service::{STORAGE_PART_MMIO_BASE, STORAGE_PART_MMIO_STRIDE};

use super::super::addr::{
    BALLOON_BASE, BALLOON_END, GPU_CTRL_BASE, GPU_CTRL_END, LAPIC_BASE, LAPIC_END, RENDER_BASE,
    RENDER_END, STORAGE_PARTS_END, VIRTIO_BLK_END, VIRTIO_BLK_MMIO_BASE, VIRTIO_BLK_RW_END,
    VIRTIO_BLK_RW_MMIO_BASE, VIRTIO_CON_END, VIRTIO_MMIO_BASE, VOLUME_BASE, VOLUME_END,
    VR_BUS_BASE, VR_BUS_END,
};
use super::super::bus::MmioBus;

impl<'a> MmioBus<'a> {
    pub(in crate::svm_mmio) fn read32(&self, gpa: u64) -> u32 {
        if self.disks_absent && (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa) {
            return 0;
        }
        if (STORAGE_PART_MMIO_BASE..STORAGE_PARTS_END).contains(&gpa) {
            let rel = gpa - STORAGE_PART_MMIO_BASE;
            let idx = (rel / STORAGE_PART_MMIO_STRIDE) as usize;
            let off = (rel % STORAGE_PART_MMIO_STRIDE) as u32;
            if off < 0x200 {
                return self
                    .storage_parts
                    .get(idx)
                    .map_or(0, |device| device.read32(off));
            }
            return 0;
        }
        if (VOLUME_BASE..VOLUME_END).contains(&gpa) {
            let off = (gpa - VOLUME_BASE) as u32;
            return self.volume.as_ref().map_or(0, |device| device.read32(off));
        }
        if (GPU_CTRL_BASE..GPU_CTRL_END).contains(&gpa) {
            if let Some((dev, _)) = self.gpu_ctrl.as_ref() {
                return dev.read32((gpa - GPU_CTRL_BASE) as u32, 0);
            }
            return self
                .builder_toolchain
                .as_ref()
                .map_or(0, |device| device.read32((gpa - GPU_CTRL_BASE) as u32));
        }
        if (VR_BUS_BASE..VR_BUS_END).contains(&gpa) {
            return self
                .vr_bus
                .as_ref()
                .map_or(0, |(dev, _)| dev.read32((gpa - VR_BUS_BASE) as u32, 0));
        }
        if (BALLOON_BASE..BALLOON_END).contains(&gpa) {
            return self.balloon.as_ref().map_or(0, |(dev, tracker)| {
                let off = (gpa - BALLOON_BASE) as u32;
                let cfg = u64::from(tracker.read_config32(0x00))
                    | (u64::from(tracker.read_config32(0x04)) << 32);
                dev.read32(off, cfg)
            });
        }
        if (RENDER_BASE..RENDER_END).contains(&gpa) {
            if let Some(venus) = self.venus.as_ref() {
                return venus.read32((gpa - RENDER_BASE) as u32);
            }
            return self
                .render
                .as_ref()
                .map_or(0, |gpu| gpu.dev.read32((gpa - RENDER_BASE) as u32, 0));
        }
        if (VIRTIO_MMIO_BASE..VIRTIO_CON_END).contains(&gpa) {
            return self.console.read32((gpa - VIRTIO_MMIO_BASE) as u32, 0);
        }
        if (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_END).contains(&gpa) {
            return self.blk.read32((gpa - VIRTIO_BLK_MMIO_BASE) as u32);
        }
        if (VIRTIO_BLK_RW_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa) {
            return self.blk_rw.read32((gpa - VIRTIO_BLK_RW_MMIO_BASE) as u32);
        }
        if (LAPIC_BASE..LAPIC_END).contains(&gpa) {
            let off = (gpa - LAPIC_BASE) as u32;
            return match off {
                0x020 => 0,
                0x030 => 0x0005_0014,
                0x080 => self.lapic_tpr,
                0x0D0 => self.lapic_ldr,
                0x0E0 => self.lapic_dfr,
                0x0F0 => self.lapic_svr,
                0x300 => self.lapic_icr_lo & !(1 << 12),
                0x310 => self.lapic_icr_hi,
                0x320..=0x370 if (off & 0xF) == 0 => self.lapic_lvt[((off - 0x320) >> 4) as usize],
                0x380 => self.lapic_timer_init,
                0x3E0 => self.lapic_timer_dcr,
                _ => 0,
            };
        }
        0
    }
}
