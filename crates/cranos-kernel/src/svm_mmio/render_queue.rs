//! Virtio GPU device 16. Two queues are required even without scanouts.
//! Only queue 0 has a defined use on this render-only device.
use super::{SplitQueue, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, VirtioMmioDev};
use alloc::vec::Vec;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::render::{Backend, Clear, Device, MAX_REQUEST, reference_clear};
use cranos_runtime::surface::Binding;

pub(super) struct Control {
    pub(super) dev: VirtioMmioDev,
    device: Device,
    clear: Clear,
    owner: Binding,
    backend: Backend,
    request_scratch: Vec<u8>,
}

impl Control {
    pub(super) fn new(owner: Binding, backend: Backend) -> Self {
        Self {
            dev: VirtioMmioDev::new(16, 1, 2), // VIRTIO_GPU_F_VIRGL
            device: Device::default(),
            owner,
            backend,
            clear: match backend {
                Backend::Reference | Backend::Venus | Backend::DirectGpu => reference_clear,
                Backend::Hardware => crate::nvgpu_3d::clear_guest_texture,
            },
            request_scratch: Vec::new(),
        }
    }

    pub(super) unsafe fn write(
        &mut self,
        offset: u32,
        value: u32,
        mem: &GuestMemTable,
        prepare: &mut impl FnMut(u64, usize) -> bool,
    ) {
        if offset == 0x70 && value == 0 {
            self.device = Device::default();
            self.request_scratch.clear();
        }
        let Some(index) = self.dev.write32(offset, value) else {
            return;
        };
        if self.dev.status & 4 == 0 || self.dev.drv_feat[0] & 1 == 0 {
            return;
        }
        let q = &self.dev.queues[index];
        let used_len = 4 + q.num as usize * 8;
        if !q.ready
            || q.num == 0
            || mem.layout().gpa_to_offset(q.device, used_len).is_none()
            || !prepare(q.device, used_len)
            || !mem.is_range_backed(q.device, used_len)
        {
            return;
        }

        // A malformed ring cannot keep control of a scheduler slice.
        let limit = self.dev.queues[index].num;
        for _ in 0..limit {
            let Some(head) = (unsafe { self.dev.queues[index].pop_avail(mem) }) else {
                break;
            };
            let written = if index == 0 {
                unsafe { self.service(head, mem, prepare) }.unwrap_or(0)
            } else {
                0
            };
            let q = &mut self.dev.queues[index];
            if unsafe { q.push_used(mem, head, written) } {
                self.dev.irq_status |= 1;
            }
        }
    }

    unsafe fn service(
        &mut self,
        head: u16,
        mem: &GuestMemTable,
        prepare: &mut impl FnMut(u64, usize) -> bool,
    ) -> Option<u32> {
        let out = unsafe { read_request_into(&self.dev.queues[0], head, mem, &mut self.request_scratch) }?;
        let written = unsafe {
            self.device
                .service_guest(&self.request_scratch, out, mem, self.clear, prepare)
        }?;
        crate::live_window::record_render(self.owner, self.backend, self.device.stats());
        Some(written)
    }
}

unsafe fn read_request_into(
    q: &SplitQueue,
    mut index: u16,
    mem: &GuestMemTable,
    request: &mut Vec<u8>,
) -> Option<u64> {
    request.clear();
    let layout = mem.layout();
    for _ in 0..q.num {
        let (addr, len, flags, next) = unsafe { q.read_desc(mem, index) }?;
        let len = len as usize;
        if len == 0 {
            return None;
        }
        layout.gpa_to_offset(addr, len)?;
        if flags == VRING_DESC_F_WRITE && len >= 24 && request.len() >= 24 {
            return Some(addr);
        }
        if flags != VRING_DESC_F_NEXT || request.len().checked_add(len)? > MAX_REQUEST {
            return None;
        }
        let start = request.len();
        request.resize(start + len, 0);
        if !unsafe { mem.read_bytes(addr, &mut request[start..]) } {
            return None;
        }
        index = next;
    }
    None
}
