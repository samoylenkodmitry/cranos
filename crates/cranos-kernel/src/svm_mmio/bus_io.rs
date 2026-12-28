use alloc::vec::Vec;

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::storage_service::{STORAGE_PART_MMIO_BASE, STORAGE_PART_MMIO_STRIDE};
use cranos_runtime::vm_snapshot::{LapicSnapshot, VirtioDevSnapshot};

use super::addr::{
    BALLOON_BASE, BALLOON_END, GPU_CTRL_BASE, GPU_CTRL_END, LAPIC_BASE, LAPIC_END,
    MAX_CONSOLE_BYTES, RENDER_BASE, RENDER_END, STORAGE_PARTS_END, VIRTIO_BLK_END,
    VIRTIO_BLK_MMIO_BASE, VIRTIO_BLK_RW_END, VIRTIO_BLK_RW_MMIO_BASE, VIRTIO_CON_END,
    VIRTIO_MMIO_BASE, VOLUME_BASE, VOLUME_END, VR_BUS_BASE, VR_BUS_END,
};
use super::bus::MmioBus;
use super::ctrl::{GpuCtrlRole, pump_console_ctrl, service_balloon_queue, service_gpu_ctrl_tx};
use super::device::{MAX_QUEUE_SIZE, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, next_request};

impl<'a> MmioBus<'a> {
    pub(super) fn read32(&self, gpa: u64) -> u32 {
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

    unsafe fn service_console(
        &mut self,
        qidx: usize,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize) -> bool,
    ) {
        let mut budget = MAX_QUEUE_SIZE;
        while budget > 0 {
            budget -= 1;
            let Some(head) =
                (unsafe { next_request(&mut self.console.queues[qidx], mem, ensure_ram) })
            else {
                break;
            };
            let mut idx = head;
            let mut written = 0u32;
            for _ in 0..MAX_QUEUE_SIZE {
                let Some((addr, len, flags, next)) =
                    (unsafe { self.console.queues[qidx].read_desc(mem, idx) })
                else {
                    break;
                };
                let is_write = (flags & VRING_DESC_F_WRITE) != 0;
                if qidx == 1 && !is_write {
                    let take = (len as usize)
                        .min(MAX_CONSOLE_BYTES.saturating_sub(self.console_out.len()));
                    if take > 0 && mem.layout().gpa_to_offset(addr, take).is_some() {
                        ensure_ram(addr, take);
                        let start = self.console_out.len();
                        self.console_out.resize(start + take, 0);
                        if !unsafe { mem.read_bytes(addr, &mut self.console_out[start..]) } {
                            self.console_out.truncate(start);
                        }
                    }
                } else if qidx == 0 && is_write {
                    let avail = self.console_rx.len().saturating_sub(self.console_rx_pos);
                    let take = (len as usize).min(avail);
                    if take > 0 && mem.layout().gpa_to_offset(addr, take).is_some() {
                        ensure_ram(addr, take);
                        if unsafe {
                            mem.write_bytes(
                                addr,
                                &self.console_rx[self.console_rx_pos..self.console_rx_pos + take],
                            )
                        } {
                            self.console_rx_pos += take;
                            written = written.saturating_add(take as u32);
                        }
                    }
                }
                if (flags & VRING_DESC_F_NEXT) == 0 {
                    break;
                }
                idx = next;
            }
            if unsafe { self.console.queues[qidx].push_used(mem, head, written) } {
                self.console.irq_status |= 1;
            }
        }
    }

    pub(super) unsafe fn write32(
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

    /// Captures emulated xAPIC/LAPIC state into a `CRANSNP2` [`LapicSnapshot`].
    pub fn snapshot_lapic(&self, apic_base: u64) -> LapicSnapshot {
        LapicSnapshot {
            apic_base,
            tpr: self.lapic_tpr,
            ldr: self.lapic_ldr,
            dfr: self.lapic_dfr,
            svr: self.lapic_svr,
            icr_lo: self.lapic_icr_lo,
            icr_hi: self.lapic_icr_hi,
            lvt: self.lapic_lvt,
            timer_init: self.lapic_timer_init,
            timer_dcr: self.lapic_timer_dcr,
        }
    }

    /// Restores emulated xAPIC/LAPIC registers from a `CRANSNP2` [`LapicSnapshot`].
    pub fn restore_lapic(&mut self, s: &LapicSnapshot) {
        self.lapic_tpr = s.tpr;
        self.lapic_ldr = s.ldr;
        self.lapic_dfr = s.dfr;
        self.lapic_svr = s.svr;
        self.lapic_icr_lo = s.icr_lo;
        self.lapic_icr_hi = s.icr_hi;
        self.lapic_lvt = s.lvt;
        self.lapic_timer_init = s.timer_init;
        self.lapic_timer_dcr = s.timer_dcr;
    }

    /// Captures all active `virtio-mmio` v2 register and split-virtqueue states.
    pub fn snapshot_virtio(&self) -> Vec<VirtioDevSnapshot> {
        let mut out = Vec::with_capacity(6);
        out.push(self.console.snapshot(VIRTIO_MMIO_BASE));
        if !self.disks_absent {
            out.push(self.blk.dev.snapshot(VIRTIO_BLK_MMIO_BASE));
            out.push(self.blk_rw.dev.snapshot(VIRTIO_BLK_RW_MMIO_BASE));
        }
        if let Some(ref device) = self.volume {
            out.push(device.dev.snapshot(VOLUME_BASE));
        }
        if let Some(ref venus) = self.venus {
            out.push(venus.dev.snapshot(RENDER_BASE));
        }
        if let Some((ref dev, _)) = self.balloon {
            out.push(dev.snapshot(BALLOON_BASE));
        }
        out
    }

    /// Restores `virtio-mmio` v2 register and split-virtqueue states by `base_gpa`.
    pub fn restore_virtio(&mut self, devs: &[VirtioDevSnapshot]) {
        for d in devs {
            match d.base_gpa {
                VIRTIO_MMIO_BASE => self.console.restore(d),
                VIRTIO_BLK_MMIO_BASE => self.blk.restore(d),
                VIRTIO_BLK_RW_MMIO_BASE => self.blk_rw.restore(d),
                VOLUME_BASE => {
                    if let Some(ref mut device) = self.volume {
                        device.restore(d);
                    }
                }
                RENDER_BASE => {
                    if let Some(ref mut venus) = self.venus {
                        venus.dev.restore(d);
                    }
                }
                BALLOON_BASE => {
                    if let Some((ref mut dev, _)) = self.balloon {
                        dev.restore(d);
                    }
                }
                _ => {}
            }
        }
    }
}
