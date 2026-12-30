use alloc::string::String;
use core::sync::atomic::{AtomicU32, Ordering, fence};

use cranos_runtime::fb_kvm_stream_hotpath::{VirtioGpuProbeView, write_virtio_gpu_probe_json};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    virtio_gpu_pack_bdf, virtio_gpu_unpack_bdf, write_virtio_gpu_controlq_small_err_into,
    write_virtio_gpu_reserved_bdf_err_into,
};

use crate::cpu;
use crate::gpu_hal;
use crate::mem;
use crate::ring0;
use crate::sync::SpinMutex;

use super::controlq::{FLUSH_COUNT, VirtioGpuState};
use super::pci_mmio::{
    CMD_TIMEOUT_NS, STATUS_ACKNOWLEDGE, STATUS_DRIVER, STATUS_DRIVER_OK, STATUS_FEATURES_OK,
    find_modern_caps, rd8, rd16, rd32, wr8, wr16, wr32, wr64,
};

static CLAIMED_BDF: AtomicU32 = AtomicU32::new(0);
static STATE: SpinMutex<Option<VirtioGpuState>> = SpinMutex::new(None);

/// Returns the `(bus, dev, func)` of any `virtio-gpu-pci` device claimed by the kernel driver.
pub fn claimed_pci_bdf() -> Option<(u8, u8, u8)> {
    virtio_gpu_unpack_bdf(CLAIMED_BDF.load(Ordering::Acquire))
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
