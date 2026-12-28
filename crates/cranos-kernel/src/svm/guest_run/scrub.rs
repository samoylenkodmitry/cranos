use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct AsyncScrubShared {
    cancel: AtomicBool,
    remaining: AtomicUsize,
}

struct AsyncScrubSlice {
    phys_base: u64,
    len: usize,
    shared: Arc<AsyncScrubShared>,
}

struct AsyncScrubGuard {
    handles: Vec<crate::smp::ApHandle>,
    shared: Arc<AsyncScrubShared>,
    slices: Box<[AsyncScrubSlice]>,
}

impl AsyncScrubGuard {
    fn all_done(&self) -> bool {
        self.shared.remaining.load(Ordering::Acquire) == 0
            && self.handles.iter().all(|&h| crate::smp::is_ap_done(h))
    }
}

impl Drop for AsyncScrubGuard {
    fn drop(&mut self) {
        self.shared.cancel.store(true, Ordering::Release);
        for handle in self.handles.drain(..) {
            crate::smp::release_dedicated_ap_handle(handle);
        }
    }
}

extern "C" fn async_scrub_ap_entry(ctx: *mut ()) {
    let slice = unsafe { &*(ctx as *const AsyncScrubSlice) };
    let chunk = cranos_runtime::guest_memory::ASYNC_AP_SCRUB_CHUNK_BYTES;
    let mut off = 0usize;
    while off < slice.len {
        if slice.shared.cancel.load(Ordering::Relaxed) {
            break;
        }
        let n = chunk.min(slice.len - off);
        unsafe {
            crate::mem::zero_bytes_fast((slice.phys_base + off as u64) as *mut u8, n);
        }
        off += n;
    }
    if slice.shared.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
        crate::smp::wake_bsp();
    }
}

async fn scrub_contiguous_ram_on_dedicated_aps(
    phys_base: u64,
    total_bytes: usize,
    target_aps: usize,
) -> Option<usize> {
    let mut handles = Vec::with_capacity(target_aps);
    for _ in 0..target_aps {
        if let Some(h) = crate::smp::alloc_dedicated_ap() {
            handles.push(h);
        } else {
            break;
        }
    }
    if handles.len() < 2 {
        for h in handles {
            crate::smp::cancel_unstarted_ap(h);
        }
        return None;
    }
    let worker_count = handles.len();
    let shared = Arc::new(AsyncScrubShared {
        cancel: AtomicBool::new(false),
        remaining: AtomicUsize::new(worker_count),
    });
    let mut slices_vec = Vec::with_capacity(worker_count);
    for worker in 0..worker_count {
        let range =
            cranos_runtime::guest_memory::scrub_worker_slice(total_bytes, worker, worker_count);
        slices_vec.push(AsyncScrubSlice {
            phys_base: phys_base + range.start as u64,
            len: range.len(),
            shared: Arc::clone(&shared),
        });
    }
    let guard = AsyncScrubGuard {
        handles,
        shared,
        slices: slices_vec.into_boxed_slice(),
    };
    {
        let mut launch = Vec::with_capacity(worker_count);
        for (idx, &handle) in guard.handles.iter().enumerate() {
            let ptr = (&guard.slices[idx] as *const AsyncScrubSlice) as *mut ();
            launch.push((handle, async_scrub_ap_entry as extern "C" fn(*mut ()), ptr));
        }
        unsafe {
            crate::smp::start_dedicated_aps(&launch);
        }
    }
    while !guard.all_done() {
        cranos_runtime::checkpoint().await;
    }
    drop(guard);
    Some(worker_count)
}

pub(super) async fn scrub_contiguous_ram(
    phys_base: u64,
    initial_scrub_bytes: usize,
    cooperative: bool,
    gpu_service_ctrl: bool,
) -> (usize, bool) {
    let phys_cores = crate::smp::physical_cores();
    let mut scrub_workers = if phys_cores >= 2 {
        phys_cores.min(16)
    } else {
        1
    };
    let mut used_async_ap_scrub = false;
    let async_target = if cooperative {
        cranos_runtime::guest_memory::plan_async_ap_scrub_workers(phys_cores, initial_scrub_bytes)
    } else {
        0
    };
    if async_target >= 2
        && let Some(actual_aps) =
            scrub_contiguous_ram_on_dedicated_aps(phys_base, initial_scrub_bytes, async_target)
                .await
    {
        scrub_workers = actual_aps;
        used_async_ap_scrub = true;
    } else {
        let chunk: usize = if scrub_workers >= 2 {
            64 << 20
        } else {
            8 << 20
        };
        // Avoid yielding 48 times during multi-core GPU-service pre-warm scrub when dedicated
        // AP offload is unavailable, otherwise synchronous BSP boot probes delay launching
        // the GPU-service APs instead of overlapping nvidia.ko init with xHCI.
        let yield_during_scrub = cooperative && !(gpu_service_ctrl && scrub_workers >= 4);
        for offset in (0..initial_scrub_bytes).step_by(chunk) {
            let slab_len = chunk.min(initial_scrub_bytes - offset);
            let slab_base = phys_base + offset as u64;
            if scrub_workers >= 2 {
                crate::smp::parallel_run(scrub_workers, &|worker, total| {
                    let range =
                        cranos_runtime::guest_memory::scrub_worker_slice(slab_len, worker, total);
                    if !range.is_empty() {
                        unsafe {
                            crate::mem::zero_bytes_fast(
                                (slab_base + range.start as u64) as *mut u8,
                                range.len(),
                            );
                        }
                    }
                });
            } else {
                unsafe {
                    crate::mem::zero_bytes_fast(slab_base as *mut u8, slab_len);
                }
            }
            if yield_during_scrub {
                cranos_runtime::checkpoint().await;
            }
        }
    }
    (scrub_workers, used_async_ap_scrub)
}
