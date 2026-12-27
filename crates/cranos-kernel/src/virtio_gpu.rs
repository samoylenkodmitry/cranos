//! Bare-metal VirtIO 1.0 modern PCI (`0x1AF4:0x1050`) 2D GPU `controlq` driver.
//!
//! Enables hardware-style 2D resource creation, backing attachment, scanout setup,
//! host transfer, and flush under QEMU/KVM when no NVIDIA Turing PCIe GPU is present.

use alloc::string::String;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

use cranos_runtime::fb_kvm_stream_hotpath::{VirtioGpuProbeView, write_virtio_gpu_probe_json};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    virtio_gpu_backing_size, virtio_gpu_encode_get_display_info,
    virtio_gpu_encode_resource_attach_backing, virtio_gpu_encode_resource_create_2d,
    virtio_gpu_encode_resource_flush, virtio_gpu_encode_resource_unref,
    virtio_gpu_encode_set_scanout, virtio_gpu_encode_transfer_to_host_2d, virtio_gpu_pack_bdf,
    virtio_gpu_parse_display_info, virtio_gpu_unpack_bdf, write_virtio_gpu_cmd_failed_err_into,
    write_virtio_gpu_controlq_small_err_into, write_virtio_gpu_reserved_bdf_err_into,
};

use crate::cpu;
use crate::gpu_hal;
use crate::mem;
use crate::ring0;
use crate::sync::SpinMutex;

const PCI_CAP_ID_VNDR: u8 = 0x09;
const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;

const STATUS_ACKNOWLEDGE: u8 = 1;
const STATUS_DRIVER: u8 = 2;
const STATUS_DRIVER_OK: u8 = 4;
const STATUS_FEATURES_OK: u8 = 8;

const VRING_DESC_F_NEXT: u16 = 1;
const VRING_DESC_F_WRITE: u16 = 2;

const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;

const CMD_TIMEOUT_NS: u64 = 1_000_000_000;

#[repr(C)]
struct VirtqDesc {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

struct VirtioGpuState {
    bus: u8,
    dev: u8,
    func: u8,
    notify_addr: u64,
    qsize: u16,
    desc_pa: u64,
    avail_pa: u64,
    used_pa: u64,
    req_pa: u64,
    resp_pa: u64,
    avail_idx: u16,
    last_used_idx: u16,
    next_res_id: u32,
    active_res_id: u32,
    active_w: u32,
    active_h: u32,
    backing_pa: u64,
    backing_cap: usize,
    display_w: u32,
    display_h: u32,
}

static FLUSH_COUNT: AtomicU64 = AtomicU64::new(0);
static CLAIMED_BDF: AtomicU32 = AtomicU32::new(0);
static STATE: SpinMutex<Option<VirtioGpuState>> = SpinMutex::new(None);

/// Returns the `(bus, dev, func)` of any `virtio-gpu-pci` device claimed by the kernel driver.
pub fn claimed_pci_bdf() -> Option<(u8, u8, u8)> {
    virtio_gpu_unpack_bdf(CLAIMED_BDF.load(Ordering::Acquire))
}

#[inline]
unsafe fn rd8(addr: u64) -> u8 {
    unsafe { read_volatile(addr as *const u8) }
}
#[inline]
unsafe fn wr8(addr: u64, v: u8) {
    unsafe { write_volatile(addr as *mut u8, v) }
}
#[inline]
unsafe fn rd16(addr: u64) -> u16 {
    unsafe { read_volatile(addr as *const u16) }
}
#[inline]
unsafe fn wr16(addr: u64, v: u16) {
    unsafe { write_volatile(addr as *mut u16, v) }
}
#[inline]
unsafe fn rd32(addr: u64) -> u32 {
    unsafe { read_volatile(addr as *const u32) }
}
#[inline]
unsafe fn wr32(addr: u64, v: u32) {
    unsafe { write_volatile(addr as *mut u32, v) }
}
#[inline]
unsafe fn wr64(addr: u64, v: u64) {
    unsafe {
        write_volatile(addr as *mut u32, v as u32);
        write_volatile((addr + 4) as *mut u32, (v >> 32) as u32);
    }
}

fn pci_read8(bus: u8, dev: u8, func: u8, off: u8) -> u8 {
    ((ring0::pci_read32(bus, dev, func, off & !3) >> ((off & 3) * 8)) & 0xFF) as u8
}

fn pci_read_bar(bus: u8, dev: u8, func: u8, bar: u8) -> Option<u64> {
    if bar >= 6 {
        return None;
    }
    let reg = 0x10 + bar * 4;
    let lo = ring0::pci_read32(bus, dev, func, reg);
    if lo == 0 || (lo & 1) != 0 {
        return None;
    }
    let is_64 = ((lo >> 1) & 0x3) == 2;
    let base_lo = (lo & !0xFu32) as u64;
    if is_64 && bar < 5 {
        let hi = ring0::pci_read32(bus, dev, func, reg + 4) as u64;
        Some(base_lo | (hi << 32))
    } else {
        Some(base_lo)
    }
}

fn find_modern_caps(bus: u8, dev: u8, func: u8) -> Result<(u64, u64, u64, u64, u32), String> {
    let status = (ring0::pci_read32(bus, dev, func, 0x04) >> 16) as u16;
    if (status & (1 << 4)) == 0 {
        return Err(String::from("virtio-gpu missing PCI capability list"));
    }
    let mut ptr = pci_read8(bus, dev, func, 0x34) & 0xFC;
    let mut common: Option<(u64, u64)> = None;
    let mut notify: Option<(u64, u64, u32)> = None;
    let mut hops = 0u32;
    while ptr >= 0x40 && hops < 64 {
        hops += 1;
        let cap_id = pci_read8(bus, dev, func, ptr);
        let next = pci_read8(bus, dev, func, ptr + 1) & 0xFC;
        if cap_id == PCI_CAP_ID_VNDR {
            let cfg_type = pci_read8(bus, dev, func, ptr + 3);
            let bar = pci_read8(bus, dev, func, ptr + 4);
            let off = ring0::pci_read32(bus, dev, func, ptr + 8) as u64;
            let len = ring0::pci_read32(bus, dev, func, ptr + 12) as u64;
            if let Some(bar_base) = pci_read_bar(bus, dev, func, bar) {
                match cfg_type {
                    VIRTIO_PCI_CAP_COMMON_CFG if common.is_none() => {
                        common = Some((bar_base + off, len.max(0x40)))
                    }
                    VIRTIO_PCI_CAP_NOTIFY_CFG if notify.is_none() => {
                        let mult = ring0::pci_read32(bus, dev, func, ptr + 16);
                        notify = Some((bar_base + off, len.max(4), mult));
                    }
                    _ => {}
                }
            }
        }
        ptr = next;
    }
    let (c_pa, c_len) = common.ok_or_else(|| String::from("virtio-gpu missing COMMON_CFG cap"))?;
    let (n_pa, n_len, n_mult) =
        notify.ok_or_else(|| String::from("virtio-gpu missing NOTIFY_CFG cap"))?;
    Ok((c_pa, c_len, n_pa, n_len, n_mult))
}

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

    fn query_display_info(&mut self) -> Result<(u32, u32), String> {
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

    fn present(&mut self, w: u32, h: u32, pixels: &[u8], bgra: bool) -> Result<u64, String> {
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

fn init_state() -> Result<VirtioGpuState, String> {
    let devs = gpu_hal::pci_probe_virtio_gpu();
    let &(bus, dev, func, _) = devs
        .iter()
        .find(|&&(b, d, f, _)| !crate::iommu::is_pci_function_reserved_or_quarantined(b, d, f))
        .ok_or_else(|| {
            String::from(
                "no available virtio-gpu-pci (0x1AF4:0x1050) device detected (none present or reserved by Ring-3 driver)",
            )
        })?;
    struct ClaimGuard(bool);
    impl Drop for ClaimGuard {
        fn drop(&mut self) {
            if self.0 {
                CLAIMED_BDF.store(0, Ordering::Release);
            }
        }
    }
    CLAIMED_BDF.store(virtio_gpu_pack_bdf(bus, dev, func), Ordering::Release);
    let mut claim_guard = ClaimGuard(true);
    if crate::iommu::is_pci_function_reserved_or_quarantined(bus, dev, func) {
        let mut msg = String::with_capacity(72);
        write_virtio_gpu_reserved_bdf_err_into(&mut msg, bus, dev, func);
        return Err(msg);
    }
    let cmd = ring0::pci_read32(bus, dev, func, 0x04);
    crate::pci::pci_write32(bus, dev, func, 0x04, cmd | 0x0406);
    let (c_pa, c_len, n_pa, n_len, n_mult) = find_modern_caps(bus, dev, func)?;
    ring0::map_mmio_uc(
        c_pa & !0xFFFu64,
        ((c_pa & 0xFFF) + c_len + 0xFFF) & !0xFFFu64,
    )
    .map_err(String::from)?;
    ring0::map_mmio_uc(
        n_pa & !0xFFFu64,
        ((n_pa & 0xFFF) + n_len + 0xFFF) & !0xFFFu64,
    )
    .map_err(String::from)?;

    let (qsize, notify_off) = unsafe {
        wr8(c_pa + 0x14, 0);
        let t0 = cpu::now_nanos();
        while rd8(c_pa + 0x14) != 0 {
            if cpu::now_nanos().saturating_sub(t0) > CMD_TIMEOUT_NS {
                return Err(String::from("virtio-gpu reset timeout"));
            }
        }
        wr8(c_pa + 0x14, STATUS_ACKNOWLEDGE);
        wr8(c_pa + 0x14, STATUS_ACKNOWLEDGE | STATUS_DRIVER);
        wr32(c_pa, 1);
        let hi_feat = rd32(c_pa + 0x04);
        if (hi_feat & 1) == 0 {
            return Err(String::from("virtio-gpu missing VIRTIO_F_VERSION_1"));
        }
        wr32(c_pa + 0x08, 0);
        wr32(c_pa + 0x0C, 0);
        wr32(c_pa + 0x08, 1);
        wr32(c_pa + 0x0C, 1);
        wr8(
            c_pa + 0x14,
            STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK,
        );
        if (rd8(c_pa + 0x14) & STATUS_FEATURES_OK) == 0 {
            return Err(String::from("virtio-gpu rejected VIRTIO_F_VERSION_1"));
        }
        wr16(c_pa + 0x16, 0);
        let max_q = rd16(c_pa + 0x18);
        if max_q < 4 {
            let mut msg = String::with_capacity(40);
            write_virtio_gpu_controlq_small_err_into(&mut msg, max_q);
            return Err(msg);
        }
        (max_q.min(16), rd16(c_pa + 0x1E))
    };

    let desc_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("virtio-gpu desc alloc failed")?;
    let avail_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("virtio-gpu avail alloc failed")?;
    let used_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("virtio-gpu used alloc failed")?;
    let req_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("virtio-gpu req alloc failed")?;
    let resp_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("virtio-gpu resp alloc failed")?;
    let notify_addr = n_pa + (notify_off as u64) * (n_mult as u64);
    ring0::map_mmio_uc(notify_addr & !0xFFFu64, 4096).map_err(String::from)?;

    unsafe {
        wr16(c_pa + 0x16, 0);
        wr16(c_pa + 0x18, qsize);
        wr64(c_pa + 0x20, desc_pa);
        wr64(c_pa + 0x28, avail_pa);
        wr64(c_pa + 0x30, used_pa);
        wr16(c_pa + 0x1C, 1);
        fence(Ordering::SeqCst);
        wr8(
            c_pa + 0x14,
            STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK | STATUS_DRIVER_OK,
        );
    }
    claim_guard.0 = false;
    let mut state = VirtioGpuState {
        bus,
        dev,
        func,
        notify_addr,
        qsize,
        desc_pa,
        avail_pa,
        used_pa,
        req_pa,
        resp_pa,
        avail_idx: 0,
        last_used_idx: 0,
        next_res_id: 1,
        active_res_id: 0,
        active_w: 0,
        active_h: 0,
        backing_pa: 0,
        backing_cap: 0,
        display_w: 0,
        display_h: 0,
    };
    let _ = state.query_display_info();
    Ok(state)
}

fn with_state<T>(f: impl FnOnce(&mut VirtioGpuState) -> Result<T, String>) -> Result<T, String> {
    let mut guard = STATE.lock();
    if let Some(st) = guard.as_mut() {
        return f(st);
    }
    let state = init_state()?;
    let st = guard.insert(state);
    f(st)
}

/// Presents a tightly packed 2D `RGBA8` or `BGRA8` buffer to `virtio-gpu` scanout 0.
#[cfg_attr(
    not(all(feature = "desktop-demo", feature = "wgpu-custom")),
    allow(dead_code)
)]
pub fn present_2d(width: u32, height: u32, pixels: &[u8], bgra: bool) -> Result<u64, String> {
    with_state(|st| st.present(width, height, pixels, bgra))
}

/// Exercises `virtio-gpu` 1.0 `controlq` discovery, `GET_DISPLAY_INFO`, `RESOURCE_CREATE_2D`,
/// `RESOURCE_ATTACH_BACKING`, `SET_SCANOUT`, `TRANSFER_TO_HOST_2D`, and `RESOURCE_FLUSH`.
pub fn run_probe() -> Result<String, String> {
    let view = with_state(|st| {
        let (dw, dh) = st.query_display_info()?;
        let mut px = alloc::vec![0u8; 64 * 64 * 4];
        for c in px.as_chunks_mut::<4>().0 {
            *c = [40, 180, 220, 255];
        }
        let elapsed_us = st.present(64, 64, &px, false)?;
        Ok(VirtioGpuProbeView {
            bus: st.bus,
            dev: st.dev,
            func: st.func,
            display_w: dw,
            display_h: dh,
            qsize: st.qsize,
            resource_id: st.active_res_id,
            present_us: elapsed_us,
            flushes: FLUSH_COUNT.load(Ordering::Relaxed),
        })
    })?;
    let mut out = String::with_capacity(256);
    write_virtio_gpu_probe_json(&mut out, &view);
    Ok(out)
}
