use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::storage_service::{STORAGE_PART_MMIO_BASE, STORAGE_PART_MMIO_STRIDE};

use super::super::addr::{
    BALLOON_BASE, BALLOON_END, GPU_CTRL_BASE, GPU_CTRL_END, LAPIC_BASE, LAPIC_END, RENDER_BASE,
    RENDER_END, STORAGE_PARTS_END, VIRTIO_BLK_END, VIRTIO_BLK_MMIO_BASE, VIRTIO_BLK_RW_END,
    VIRTIO_BLK_RW_MMIO_BASE, VIRTIO_CON_END, VIRTIO_MMIO_BASE, VOLUME_BASE, VOLUME_END,
    VR_BUS_BASE, VR_BUS_END,
};
use super::super::bus::MmioBus;
use super::super::ctrl::{
    GpuCtrlRole, pump_console_ctrl, service_balloon_queue, service_gpu_ctrl_tx,
};

impl<'a> MmioBus<'a> {
    pub(in crate::svm_mmio) unsafe fn write32(
        &mut self,
        gpa: u64,
        val: u32,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize) -> bool,
    ) {
        if self.disks_absent && (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa) {
            return;
        }
        if (STORAGE_PART_MMIO_BASE..STORAGE_PARTS_END).contains(&gpa) {
            let rel = gpa - STORAGE_PART_MMIO_BASE;
            let idx = (rel / STORAGE_PART_MMIO_STRIDE) as usize;
            let off = (rel % STORAGE_PART_MMIO_STRIDE) as u32;
            if off < 0x200
                && let Some(device) = self.storage_parts.get_mut(idx)
            {
                device.write32(off, val, mem, ensure_ram, &mut self.blk_counters);
            }
            return;
        }
        if (VOLUME_BASE..VOLUME_END).contains(&gpa) {
            if let Some(device) = &mut self.volume {
                let off = (gpa - VOLUME_BASE) as u32;
                device.write32(off, val, mem, ensure_ram, &mut self.blk_counters);
            }
            return;
        }
        if (GPU_CTRL_BASE..GPU_CTRL_END).contains(&gpa) {
            if let Some((dev, role)) = self.gpu_ctrl.as_mut() {
                let role = *role;
                if let Some(qidx) = dev.write32((gpa - GPU_CTRL_BASE) as u32, val) {
                    if qidx == 1 {
                        unsafe { service_gpu_ctrl_tx(dev, role, mem, ensure_ram) };
                        unsafe {
                            let _ = pump_console_ctrl(dev, role, mem, ensure_ram);
                        }
                    } else if qidx == 0 {
                        unsafe {
                            let _ = pump_console_ctrl(dev, role, mem, ensure_ram);
                        }
                    }
                }
            } else if let Some(device) = &mut self.builder_toolchain {
                let off = (gpa - GPU_CTRL_BASE) as u32;
                device.write32(off, val, mem, ensure_ram, &mut self.blk_counters);
            }
            return;
        }
        if (VR_BUS_BASE..VR_BUS_END).contains(&gpa) {
            if let Some((dev, grant)) = self.vr_bus.as_mut() {
                let role = GpuCtrlRole::GuestVrBus(*grant);
                if let Some(qidx) = dev.write32((gpa - VR_BUS_BASE) as u32, val) {
                    if qidx == 1 {
                        unsafe { service_gpu_ctrl_tx(dev, role, mem, ensure_ram) };
                        unsafe {
                            let _ = pump_console_ctrl(dev, role, mem, ensure_ram);
                        }
                    } else if qidx == 0 {
                        unsafe {
                            let _ = pump_console_ctrl(dev, role, mem, ensure_ram);
                        }
                    }
                }
            } else if let Some(device) = &mut self.builder_toolchain {
                let off = (gpa - GPU_CTRL_BASE) as u32;
                device.write32(off, val, mem, ensure_ram, &mut self.blk_counters);
            }
            return;
        }
        if (BALLOON_BASE..BALLOON_END).contains(&gpa) {
            if let Some((dev, tracker)) = self.balloon.as_mut() {
                let off = (gpa - BALLOON_BASE) as u32;
                if off >= 0x100 {
                    tracker.write_config32(u64::from(off - 0x100), val);
                } else if let Some(qidx) = dev.write32(off, val) {
                    unsafe {
                        service_balloon_queue(
                            dev,
                            tracker,
                            &mut self.balloon_reclaims,
                            qidx,
                            mem,
                            ensure_ram,
                        );
                    }
                }
            }
            return;
        }
        if (RENDER_BASE..RENDER_END).contains(&gpa) {
            if let Some(venus) = self.venus.as_mut() {
                let off = (gpa - RENDER_BASE) as u32;
                if venus.is_local_only() {
                    if let Some(bridge) = self.local_venus_bridge.as_deref_mut() {
                        unsafe {
                            venus.write32(off, val, mem, |g, tok, req, cap| {
                                bridge.submit_guest_cmd(g, tok, req, cap)
                            });
                        }
                    }
                } else {
                    unsafe {
                        venus.write32(off, val, mem, crate::gpu_bridge::submit_guest_cmd);
                    }
                }
                return;
            }
            if let Some(gpu) = &mut self.render {
                unsafe { gpu.write((gpa - RENDER_BASE) as u32, val, mem, ensure_ram) };
            }
            return;
        }
        if (VIRTIO_MMIO_BASE..VIRTIO_CON_END).contains(&gpa) {
            if let Some(qidx) = self.console.write32((gpa - VIRTIO_MMIO_BASE) as u32, val) {
                unsafe { self.service_console(qidx, mem, ensure_ram) };
            }
            return;
        }
        if (VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_END).contains(&gpa) {
            let off = (gpa - VIRTIO_BLK_MMIO_BASE) as u32;
            self.blk
                .write32(off, val, mem, ensure_ram, &mut self.blk_counters);
            return;
        }
        if (VIRTIO_BLK_RW_MMIO_BASE..VIRTIO_BLK_RW_END).contains(&gpa) {
            let off = (gpa - VIRTIO_BLK_RW_MMIO_BASE) as u32;
            self.blk_rw
                .write32(off, val, mem, ensure_ram, &mut self.blk_counters);
            return;
        }
        if (LAPIC_BASE..LAPIC_END).contains(&gpa) {
            let off = (gpa - LAPIC_BASE) as u32;
            match off {
                0x080 => self.lapic_tpr = val,
                0x0D0 => self.lapic_ldr = val,
                0x0E0 => self.lapic_dfr = val,
                0x0F0 => self.lapic_svr = val,
                0x300 => self.lapic_icr_lo = val & !(1 << 12),
                0x310 => self.lapic_icr_hi = val,
                0x320..=0x370 if (off & 0xF) == 0 => {
                    self.lapic_lvt[((off - 0x320) >> 4) as usize] = val
                }
                0x380 => self.lapic_timer_init = val,
                0x3E0 => self.lapic_timer_dcr = val,
                _ => {}
            }
        }
    }
}
