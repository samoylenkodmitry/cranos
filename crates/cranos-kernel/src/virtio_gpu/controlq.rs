use alloc::string::String;
use core::ptr::write_volatile;
use core::sync::atomic::{AtomicU64, Ordering, fence};

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    virtio_gpu_backing_size, virtio_gpu_encode_get_display_info,
    virtio_gpu_encode_resource_attach_backing, virtio_gpu_encode_resource_create_2d,
    virtio_gpu_encode_resource_flush, virtio_gpu_encode_resource_unref,
    virtio_gpu_encode_set_scanout, virtio_gpu_encode_transfer_to_host_2d,
    virtio_gpu_parse_display_info, write_virtio_gpu_cmd_failed_err_into,
};

use crate::cpu;
use crate::mem;

use super::pci_mmio::{CMD_TIMEOUT_NS, rd16, wr16};

const VRING_DESC_F_NEXT: u16 = 1;
const VRING_DESC_F_WRITE: u16 = 2;

const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;

#[repr(C)]
struct VirtqDesc {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

pub(super) struct VirtioGpuState {
    pub(super) bus: u8,
    pub(super) dev: u8,
    pub(super) func: u8,
    pub(super) notify_addr: u64,
    pub(super) qsize: u16,
    pub(super) desc_pa: u64,
    pub(super) avail_pa: u64,
    pub(super) used_pa: u64,
    pub(super) req_pa: u64,
    pub(super) resp_pa: u64,
    pub(super) avail_idx: u16,
    pub(super) last_used_idx: u16,
    pub(super) next_res_id: u32,
    pub(super) active_res_id: u32,
    pub(super) active_w: u32,
    pub(super) active_h: u32,
    pub(super) backing_pa: u64,
    pub(super) backing_cap: usize,
    pub(super) display_w: u32,
    pub(super) display_h: u32,
}

pub(super) static FLUSH_COUNT: AtomicU64 = AtomicU64::new(0);

impl VirtioGpuState {
    fn submit_cmd(&mut self, req: &[u8], resp: &mut [u8]) -> Result<u32, String> {
        if req.len() > 4096 || resp.len() < 24 || resp.len() > 4096 {
            return Err(String::from(
                "virtio-gpu controlq payload size out of bounds",
            ));
        }
        unsafe {
            core::ptr::copy_nonoverlapping(req.as_ptr(), self.req_pa as *mut u8, req.len());
            core::ptr::write_bytes(self.resp_pa as *mut u8, 0, resp.len());
            let d0 = self.desc_pa as *mut VirtqDesc;
            let d1 = d0.add(1);
            write_volatile(
                d0,
                VirtqDesc {
                    addr: self.req_pa,
                    len: req.len() as u32,
                    flags: VRING_DESC_F_NEXT,
                    next: 1,
                },
            );
            write_volatile(
                d1,
                VirtqDesc {
                    addr: self.resp_pa,
                    len: resp.len() as u32,
                    flags: VRING_DESC_F_WRITE,
                    next: 0,
                },
            );
            let ring_slot = (self.avail_idx % self.qsize) as u64;
            wr16(self.avail_pa + 4 + ring_slot * 2, 0);
            fence(Ordering::SeqCst);
            self.avail_idx = self.avail_idx.wrapping_add(1);
            wr16(self.avail_pa + 2, self.avail_idx);
            fence(Ordering::SeqCst);
            wr16(self.notify_addr, 0);
            let t0 = cpu::now_nanos();
            while rd16(self.used_pa + 2) == self.last_used_idx {
                if cpu::now_nanos().saturating_sub(t0) > CMD_TIMEOUT_NS {
                    return Err(String::from("virtio-gpu controlq timeout"));
                }
                core::hint::spin_loop();
            }
            fence(Ordering::SeqCst);
            self.last_used_idx = self.last_used_idx.wrapping_add(1);
            core::ptr::copy_nonoverlapping(
                self.resp_pa as *const u8,
                resp.as_mut_ptr(),
                resp.len(),
            );
        }
        Ok(u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]))
    }

    fn cmd_nodata(&mut self, req: &[u8], label: &str) -> Result<(), String> {
        let mut resp = [0u8; 24];
        let ty = self.submit_cmd(req, &mut resp)?;
        if ty != VIRTIO_GPU_RESP_OK_NODATA {
            let mut msg = String::with_capacity(48 + label.len());
            write_virtio_gpu_cmd_failed_err_into(&mut msg, label, ty);
            return Err(msg);
        }
        Ok(())
    }

    pub(super) fn query_display_info(&mut self) -> Result<(u32, u32), String> {
        let req = virtio_gpu_encode_get_display_info();
        let mut resp = [0u8; 24 + 16 * 24];
        let ty = self.submit_cmd(&req, &mut resp)?;
        if ty != VIRTIO_GPU_RESP_OK_DISPLAY_INFO {
            let mut msg = String::with_capacity(64);
            write_virtio_gpu_cmd_failed_err_into(&mut msg, "GET_DISPLAY_INFO", ty);
            return Err(msg);
        }
        let (w, h) = virtio_gpu_parse_display_info(&resp);
        if w > 0 && h > 0 {
            self.display_w = w;
            self.display_h = h;
        }
        Ok((w, h))
    }

    fn unref_resource(&mut self, res_id: u32) -> Result<(), String> {
        let req = virtio_gpu_encode_resource_unref(res_id);
        self.cmd_nodata(&req, "RESOURCE_UNREF")
    }

    fn ensure_resource(&mut self, w: u32, h: u32, bgra: bool) -> Result<u32, String> {
        let (need, alloc_sz) = virtio_gpu_backing_size(w, h)
            .ok_or_else(|| String::from("virtio-gpu empty resource size"))?;
        if self.active_res_id != 0 && self.active_w == w && self.active_h == h {
            return Ok(self.active_res_id);
        }
        if self.active_res_id != 0 {
            let old = self.active_res_id;
            self.active_res_id = 0;
            let _ = self.unref_resource(old);
        }
        if need > self.backing_cap {
            self.backing_pa = mem::alloc_dma_zeroed(alloc_sz, 4096)
                .ok_or_else(|| String::from("virtio-gpu backing DMA allocation failed"))?;
            self.backing_cap = alloc_sz;
        }
        let res_id = self.next_res_id;
        self.next_res_id = self.next_res_id.wrapping_add(1).max(1);
        let create = virtio_gpu_encode_resource_create_2d(res_id, w, h, bgra);
        self.cmd_nodata(&create, "RESOURCE_CREATE_2D")?;

        let attach =
            virtio_gpu_encode_resource_attach_backing(res_id, self.backing_pa, need as u32);
        self.cmd_nodata(&attach, "RESOURCE_ATTACH_BACKING")?;

        let scanout = virtio_gpu_encode_set_scanout(res_id, w, h);
        self.cmd_nodata(&scanout, "SET_SCANOUT")?;

        self.active_res_id = res_id;
        self.active_w = w;
        self.active_h = h;
        Ok(res_id)
    }

    pub(super) fn present(
        &mut self,
        w: u32,
        h: u32,
        pixels: &[u8],
        bgra: bool,
    ) -> Result<u64, String> {
        let (need, _) = virtio_gpu_backing_size(w, h)
            .ok_or_else(|| String::from("virtio-gpu empty resource size"))?;
        if pixels.len() < need {
            return Err(String::from("virtio-gpu pixel buffer truncated"));
        }
        let t0 = cpu::now_nanos();
        let res_id = self.ensure_resource(w, h, bgra)?;
        unsafe {
            core::ptr::copy_nonoverlapping(pixels.as_ptr(), self.backing_pa as *mut u8, need);
        }
        let xfer = virtio_gpu_encode_transfer_to_host_2d(res_id, w, h);
        self.cmd_nodata(&xfer, "TRANSFER_TO_HOST_2D")?;

        let flush = virtio_gpu_encode_resource_flush(res_id, w, h);
        self.cmd_nodata(&flush, "RESOURCE_FLUSH")?;

        FLUSH_COUNT.fetch_add(1, Ordering::Relaxed);
        Ok(cpu::now_nanos().saturating_sub(t0) / 1000)
    }
}
