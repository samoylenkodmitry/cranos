//! The registers and the split queues of a `virtio-mmio` v2 device.
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_submod_snap_mmio_blk_hotpath::vring_slot_index;
use cranos_runtime::vm_snapshot::{VirtioDevSnapshot, VirtioQueueSnapshot};

const VIRTIO_MAGIC: u32 = 0x7472_6976;
const VIRTIO_VENDOR_CRAN: u32 = 0x4352_414E;
pub(super) const MAX_QUEUE_SIZE: u16 = 64;
pub(super) const QUEUE_NOTIFY: u32 = 0x050;
pub(super) const VRING_DESC_F_NEXT: u16 = 1;
pub(super) const VRING_DESC_F_WRITE: u16 = 2;

#[derive(Clone, Copy, Default)]
pub(super) struct SplitQueue {
    pub(super) num: u16,
    pub(super) ready: bool,
    pub(super) desc: u64,
    pub(super) driver: u64,
    pub(super) device: u64,
    pub(super) last_avail: u16,
    pub(super) used_idx: u16,
}

impl SplitQueue {
    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }

    pub(super) unsafe fn pop_avail(&mut self, mem: &GuestMemTable) -> Option<u16> {
        if !self.ready || self.num == 0 {
            return None;
        }
        fence(Ordering::Acquire);
        let avail_idx = unsafe { mem.read_u16(self.driver.checked_add(2)?)? };
        if self.last_avail == avail_idx {
            return None;
        }
        let slot = vring_slot_index(self.last_avail, self.num) as u64;
        let head = unsafe { mem.read_u16(self.driver.checked_add(4 + slot * 2)?)? };
        self.last_avail = self.last_avail.wrapping_add(1);
        (head < self.num).then_some(head)
    }

    /// Leaves the last request of [`Self::pop_avail`] in the queue.
    pub(super) fn give_back(&mut self) {
        self.last_avail = self.last_avail.wrapping_sub(1);
    }

    pub(super) unsafe fn read_desc(
        &self,
        mem: &GuestMemTable,
        idx: u16,
    ) -> Option<(u64, u32, u16, u16)> {
        if idx >= self.num {
            return None;
        }
        let base = self.desc.checked_add((idx as u64) * 16)?;
        let addr = unsafe { mem.read_u64(base)? };
        let len = unsafe { mem.read_u32(base + 8)? };
        let flags = unsafe { mem.read_u16(base + 12)? };
        let next = unsafe { mem.read_u16(base + 14)? };
        Some((addr, len, flags, next))
    }

    pub(super) unsafe fn push_used(
        &mut self,
        mem: &GuestMemTable,
        head: u16,
        written: u32,
    ) -> bool {
        // The guest can change its queue while a request runs.
        if self.num == 0 {
            return false;
        }
        let Some(slot_off) = self
            .device
            .checked_add(4 + (vring_slot_index(self.used_idx, self.num) as u64) * 8)
        else {
            return false;
        };
        let Some(idx_off) = self.device.checked_add(2) else {
            return false;
        };
        if !unsafe { mem.write_u32(slot_off, head as u32) }
            || !unsafe { mem.write_u32(slot_off + 4, written) }
        {
            return false;
        }
        fence(Ordering::Release);
        self.used_idx = self.used_idx.wrapping_add(1);
        unsafe { mem.write_u16(idx_off, self.used_idx) }
    }
}

pub(super) struct VirtioMmioDev {
    pub(super) device_id: u32,
    pub(super) feat_lo: u32,
    pub(super) queue_count: usize,
    pub(super) queue_size: u16,
    pub(super) dev_feat_sel: u32,
    pub(super) drv_feat_sel: u32,
    pub(super) drv_feat: [u32; 2],
    pub(super) queue_sel: u32,
    pub(super) status: u32,
    pub(super) irq_status: u32,
    pub(super) queues: [SplitQueue; 3],
    pub(super) notifies: u32,
}

impl VirtioMmioDev {
    pub(super) fn new(device_id: u32, feat_lo: u32, queue_count: usize) -> Self {
        Self {
            device_id,
            feat_lo,
            queue_count: queue_count.min(3),
            queue_size: MAX_QUEUE_SIZE,
            dev_feat_sel: 0,
            drv_feat_sel: 0,
            drv_feat: [0; 2],
            queue_sel: 0,
            status: 0,
            irq_status: 0,
            queues: [SplitQueue::default(); 3],
            notifies: 0,
        }
    }

    pub(super) fn selected_queue(&self) -> Option<&SplitQueue> {
        let idx = self.queue_sel as usize;
        (idx < self.queue_count).then(|| &self.queues[idx])
    }

    pub(super) fn selected_queue_mut(&mut self) -> Option<&mut SplitQueue> {
        let idx = self.queue_sel as usize;
        (idx < self.queue_count).then(|| &mut self.queues[idx])
    }

    pub(super) fn read32(&self, off: u32, cfg_u64: u64) -> u32 {
        match off {
            0x000 => VIRTIO_MAGIC,
            0x004 => 2,
            0x008 => self.device_id,
            0x00C => VIRTIO_VENDOR_CRAN,
            0x010 => match self.dev_feat_sel {
                0 => self.feat_lo,
                1 => 1, // VIRTIO_F_VERSION_1
                _ => 0,
            },
            0x034 => {
                if self.selected_queue().is_some() {
                    self.queue_size as u32
                } else {
                    0
                }
            }
            0x044 => self.selected_queue().map_or(0, |q| u32::from(q.ready)),
            0x060 => self.irq_status,
            0x070 => self.status,
            // Virtio MMIO reports an absent shared memory region with all bits set.
            0x0B0 | 0x0B4 => u32::MAX,
            0x0FC => 0,
            0x100 => cfg_u64 as u32,
            0x104 => (cfg_u64 >> 32) as u32,
            _ => 0,
        }
    }

    pub(super) fn write32(&mut self, off: u32, val: u32) -> Option<usize> {
        match off {
            0x014 => self.dev_feat_sel = val,
            0x020 => {
                if let Some(slot) = self.drv_feat.get_mut(self.drv_feat_sel as usize) {
                    *slot = val;
                }
            }
            0x024 => self.drv_feat_sel = val,
            0x030 => self.queue_sel = val,
            0x038 => {
                let size = self.queue_size;
                if let Some(q) = self.selected_queue_mut() {
                    q.num = (val as u16).min(size);
                }
            }
            0x044 => {
                if let Some(q) = self.selected_queue_mut() {
                    q.ready = (val & 1) != 0;
                }
            }
            QUEUE_NOTIFY => {
                self.notifies = self.notifies.saturating_add(1);
                let qidx = val as usize;
                if qidx < self.queue_count {
                    return Some(qidx);
                }
            }
            0x064 => self.irq_status &= !val,
            0x070 => {
                if val == 0 {
                    self.status = 0;
                    self.irq_status = 0;
                    for q in &mut self.queues {
                        q.reset();
                    }
                } else {
                    self.status = val;
                }
            }
            0x080 => set_lo(&mut self.selected_queue_mut().map(|q| &mut q.desc), val),
            0x084 => set_hi(&mut self.selected_queue_mut().map(|q| &mut q.desc), val),
            0x090 => set_lo(&mut self.selected_queue_mut().map(|q| &mut q.driver), val),
            0x094 => set_hi(&mut self.selected_queue_mut().map(|q| &mut q.driver), val),
            0x0A0 => set_lo(&mut self.selected_queue_mut().map(|q| &mut q.device), val),
            0x0A4 => set_hi(&mut self.selected_queue_mut().map(|q| &mut q.device), val),
            _ => {}
        }
        None
    }
    pub(super) fn snapshot(&self, base_gpa: u64) -> VirtioDevSnapshot {
        let mut queues = [VirtioQueueSnapshot::default(); 3];
        for (dst, q) in queues.iter_mut().zip(self.queues.iter()) {
            *dst = VirtioQueueSnapshot {
                num: q.num,
                ready: q.ready,
                desc: q.desc,
                driver: q.driver,
                device: q.device,
                last_avail: q.last_avail,
                used_idx: q.used_idx,
            };
        }
        VirtioDevSnapshot {
            base_gpa,
            device_id: self.device_id,
            feat_lo: self.feat_lo,
            queue_count: self.queue_count as u8,
            dev_feat_sel: self.dev_feat_sel,
            drv_feat_sel: self.drv_feat_sel,
            drv_feat: self.drv_feat,
            queue_sel: self.queue_sel,
            status: self.status,
            irq_status: self.irq_status,
            queues,
        }
    }

    pub(super) fn restore(&mut self, s: &VirtioDevSnapshot) {
        self.dev_feat_sel = s.dev_feat_sel;
        self.drv_feat_sel = s.drv_feat_sel;
        self.drv_feat = s.drv_feat;
        self.queue_sel = s.queue_sel;
        self.status = s.status;
        self.irq_status = s.irq_status;
        for (dst, src) in self.queues.iter_mut().zip(s.queues.iter()) {
            *dst = SplitQueue {
                num: src.num,
                ready: src.ready,
                desc: src.desc,
                driver: src.driver,
                device: src.device,
                last_avail: src.last_avail,
                used_idx: src.used_idx,
            };
        }
    }
}

/// The next request of a queue. It stays there while the guest has no own memory for the answer.
pub(super) unsafe fn next_request(
    q: &mut SplitQueue,
    mem: &GuestMemTable,
    ensure_ram: &mut impl FnMut(u64, usize) -> bool,
) -> Option<u16> {
    let head = unsafe { q.pop_avail(mem) }?;
    if !ensure_used_ring(q, ensure_ram) {
        q.give_back();
        return None;
    }
    Some(head)
}

#[inline]
pub(super) fn ensure_used_ring(
    q: &SplitQueue,
    ensure_ram: &mut impl FnMut(u64, usize) -> bool,
) -> bool {
    !q.ready || q.num == 0 || ensure_ram(q.device, 4 + (q.num as usize) * 8)
}

fn set_lo(dst: &mut Option<&mut u64>, val: u32) {
    if let Some(slot) = dst {
        **slot = (**slot & 0xFFFF_FFFF_0000_0000) | (val as u64);
    }
}

fn set_hi(dst: &mut Option<&mut u64>, val: u32) {
    if let Some(slot) = dst {
        **slot = (**slot & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
    }
}
