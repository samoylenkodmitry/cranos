use alloc::alloc::{Layout, alloc, dealloc};
use alloc::string::String;

use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::dflash2_pick_drafter_index;

use crate::cpu;
use crate::ext4;
use crate::kprintln;
use crate::model_stream::DiskModelStreamer;

static mut CACHED_DRAFTER: Option<(&'static [u8], String)> = None;

pub(super) fn cached_drafter() -> Option<(&'static [u8], String)> {
    unsafe {
        (*core::ptr::addr_of!(CACHED_DRAFTER))
            .as_ref()
            .map(|(s, n)| (*s, n.clone()))
    }
}

pub(crate) struct DFlash2DiskLoader {
    streamer: Option<DiskModelStreamer>,
    ptr: *mut u8,
    layout: Layout,
    sz: usize,
    filename: String,
    t0: u64,
    cached: bool,
}

impl DFlash2DiskLoader {
    pub(crate) fn start_if_needed() -> Option<Self> {
        unsafe {
            if (*core::ptr::addr_of!(CACHED_DRAFTER)).is_some() {
                return None;
            }
        }
        let mut drafters = ext4::discovered_drafters();
        let idx = dflash2_pick_drafter_index(drafters.iter().map(|d| d.filename.as_str()))?;
        let picked = drafters.swap_remove(idx);
        let sz = picked.size_bytes as usize;
        if !(1024 * 1024..=(1024 << 20)).contains(&sz) {
            return None;
        }
        let aligned = (sz + 4095) & !4095;
        let layout = Layout::from_size_align(aligned, 4096).ok()?;
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            kprintln!(
                "[nvgpu-dflash2] skipped '{}': heap alloc {} MiB failed",
                picked.filename,
                sz >> 20
            );
            return None;
        }
        let filename = picked.filename.clone();
        let streamer = unsafe { DiskModelStreamer::start(picked, ptr as u64) };
        Some(Self {
            streamer: Some(streamer),
            ptr,
            layout,
            sz,
            filename,
            t0: cpu::now_nanos(),
            cached: false,
        })
    }

    pub(crate) fn poll(&mut self, budget_ns: u64) -> bool {
        let Some(streamer) = self.streamer.as_mut() else {
            return true;
        };
        let Some(res) = streamer.poll(budget_ns) else {
            return false;
        };
        // Drop streamer first so zero `spare_work` tasks touch `self.ptr`.
        self.streamer = None;
        match res {
            Ok(()) => {
                let ms = (cpu::now_nanos() - self.t0) / 1_000_000;
                let slice: &'static [u8] =
                    unsafe { core::slice::from_raw_parts(self.ptr, self.sz) };
                kprintln!(
                    "[nvgpu-dflash2] loaded '{}' ({} MiB) from NVMe in {}ms",
                    self.filename,
                    self.sz >> 20,
                    ms
                );
                unsafe {
                    CACHED_DRAFTER = Some((slice, self.filename.clone()));
                }
                self.cached = true;
            }
            Err(e) => {
                kprintln!(
                    "[nvgpu-dflash2] NVMe load '{}' failed: {}",
                    self.filename,
                    e
                );
            }
        }
        true
    }
}

impl Drop for DFlash2DiskLoader {
    fn drop(&mut self) {
        // Always drop `streamer` first so all in-flight copies finish before `dealloc`.
        self.streamer = None;
        if !self.cached && !self.ptr.is_null() {
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }
}
