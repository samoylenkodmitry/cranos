use alloc::vec::Vec;

use cranos_runtime::vm_snapshot::{LapicSnapshot, VirtioDevSnapshot};

use super::super::addr::{
    BALLOON_BASE, RENDER_BASE, VIRTIO_BLK_MMIO_BASE, VIRTIO_BLK_RW_MMIO_BASE, VIRTIO_MMIO_BASE,
    VOLUME_BASE,
};
use super::super::bus::MmioBus;

impl<'a> MmioBus<'a> {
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
