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
        }
    }

    pub(super) unsafe fn write(&mut self, offset: u32, value: u32, mem: &GuestMemTable) {
        if offset == 0x70 && value == 0 {
            self.device = Device::default();
        }
        let Some(index) = self.dev.write32(offset, value) else {
            return;
        };
        if self.dev.status & 4 == 0 || self.dev.drv_feat[0] & 1 == 0 {
            return;
        }

        // A malformed ring cannot keep control of a scheduler slice.
        for _ in 0..self.dev.queues[index].num {
            let Some(head) = (unsafe { self.dev.queues[index].pop_avail(mem) }) else {
                break;
            };
            let written = if index == 0 {
                unsafe { self.service(head, mem) }.unwrap_or(0)
            } else {
                0
            };
            let q = &mut self.dev.queues[index];
            if unsafe { q.push_used(mem, head, written) } {
                self.dev.irq_status |= 1;
            }
        }
    }

    unsafe fn service(&mut self, head: u16, mem: &GuestMemTable) -> Option<u32> {
        let base = mem.linear_base()?;
        let size = mem.ram_bytes();
        let (bytes, out) = unsafe { read_request(&self.dev.queues[0], head, mem) }?;
        // This VM is stopped. The request and all device state live outside
        // its RAM, even when the response and the backing store overlap.
        let ram = unsafe { core::slice::from_raw_parts_mut(base as *mut u8, size) };
        let reply = self.device.execute(&bytes, ram, self.clear);
        crate::live_window::record_render(self.owner, self.backend, self.device.stats());
        ram[out..out + reply.len()].copy_from_slice(&reply);
        Some(reply.len() as u32)
    }
}

unsafe fn read_request(
    q: &SplitQueue,
    mut index: u16,
    mem: &GuestMemTable,
) -> Option<(Vec<u8>, usize)> {
    let mut request = Vec::new();
    let layout = mem.layout();
    for _ in 0..q.num {
        let (addr, len, flags, next) = unsafe { q.read_desc(mem, index) }?;
        let len = len as usize;
        if len == 0 {
            return None;
        }
        let off = layout.gpa_to_offset(addr, len)?;
        if flags == VRING_DESC_F_WRITE && len >= 24 && request.len() >= 24 {
            return Some((request, off));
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
