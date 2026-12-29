use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::InlineCopyBuf;
use cranos_runtime::vcpu_sched::MAX_POOL_APS;

use crate::mem;
use crate::smp::ApHandle;

use super::ap_loop::pool_ap_entry;
use super::state::{
    POOL_ACTIVE_WORKERS, POOL_DRAINING_WORKERS, POOL_REGISTERED_VCPUS, POOL_RUNNABLE,
    POOL_WORKER_APICS, POOL_WORKER_DRAINING, with_pool,
};

pub(crate) fn ensure_pool_workers_for_demand() -> Result<usize, String> {
    let _ = reap_drained_workers_inner(false);
    let avail = crate::smp::available_dedicated_aps();
    let (current_workers, add_count) = with_pool(|inner| {
        let current = inner.sched.active_worker_count();
        let add = inner
            .sched
            .pool_grow_count(inner.total_registered_vcpus(), avail);
        (current, add)
    });
    if add_count == 0 {
        return Ok(current_workers);
    }
    let mut new_handles = [None::<ApHandle>; MAX_POOL_APS];
    let mut new_count = 0usize;
    let target = add_count.min(MAX_POOL_APS);
    for _ in 0..target {
        if let Some(h) = crate::smp::alloc_dedicated_ap() {
            new_handles[new_count] = Some(h);
            new_count += 1;
        } else {
            break;
        }
    }
    let Some(seed_handle) = new_handles[0] else {
        return Ok(current_workers);
    };

    let mut dispatch =
        InlineCopyBuf::<(ApHandle, extern "C" fn(*mut ()), *mut ()), MAX_POOL_APS>::new((
            seed_handle,
            pool_ap_entry as extern "C" fn(*mut ()),
            core::ptr::null_mut(),
        ));
    let res: Result<(), String> = with_pool(|inner| {
        for handle in new_handles[..new_count].iter().flatten() {
            let Some(ap_idx) = inner.sched.add_worker(handle.apic_id) else {
                break;
            };
            if inner.worker_dma[ap_idx].is_none() {
                let Some(hsave_pa) = mem::alloc_dma_zeroed(4096, 4096) else {
                    inner.sched.remove_worker(ap_idx);
                    return Err(String::from("pool worker HSAVE page allocation failed"));
                };
                let Some(host_vmcb_pa) = mem::alloc_dma_zeroed(4096, 4096) else {
                    inner.sched.remove_worker(ap_idx);
                    return Err(String::from("pool worker host VMCB page allocation failed"));
                };
                inner.worker_dma[ap_idx] = Some((hsave_pa, host_vmcb_pa));
            }
            inner.workers[ap_idx] = Some(*handle);
            POOL_WORKER_DRAINING[ap_idx].store(false, Ordering::Release);
            POOL_WORKER_APICS[ap_idx].store(handle.apic_id, Ordering::Release);
            let _ = dispatch.try_push((*handle, pool_ap_entry, ap_idx as *mut ()));
        }
        inner.publish_workers();
        inner.publish_demand();
        Ok(())
    });

    for h in new_handles[dispatch.len()..new_count]
        .iter()
        .flatten()
        .copied()
    {
        crate::smp::cancel_unstarted_ap(h);
    }

    if let Err(err) = res {
        // Any handles already added to `dispatch` must be started or cancelled cleanly.
        if !dispatch.is_empty() {
            with_pool(|inner| {
                for &(h, _, idx_ptr) in dispatch.as_slice() {
                    let ap_idx = idx_ptr as usize;
                    inner.sched.remove_worker(ap_idx);
                    inner.workers[ap_idx] = None;
                    POOL_WORKER_APICS[ap_idx].store(u32::MAX, Ordering::Release);
                    crate::smp::cancel_unstarted_ap(h);
                }
                inner.publish_workers();
                inner.publish_demand();
            });
        }
        return Err(err);
    }

    if !dispatch.is_empty() {
        unsafe { crate::smp::start_dedicated_aps(dispatch.as_slice()) };
    }
    Ok(POOL_ACTIVE_WORKERS.load(Ordering::Acquire))
}

pub(crate) fn reap_drained_workers() -> usize {
    let reaped = reap_drained_workers_inner(true);
    if needs_more_workers() {
        let _ = ensure_pool_workers_for_demand();
    }
    reaped
}

#[inline]
pub(crate) fn reap_drained_workers_if_any() -> usize {
    if POOL_DRAINING_WORKERS.load(Ordering::Acquire) == 0 {
        return 0;
    }
    reap_drained_workers_inner(false)
}

pub(super) fn needs_more_workers() -> bool {
    POOL_RUNNABLE.load(Ordering::Relaxed) > 0
        && POOL_ACTIVE_WORKERS.load(Ordering::Acquire)
            < POOL_REGISTERED_VCPUS.load(Ordering::Acquire)
}

pub(super) fn reap_drained_workers_inner(allow_regrow: bool) -> usize {
    if POOL_DRAINING_WORKERS.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let (finished, finished_len) = with_pool(|inner| {
        let mut out = [None::<(usize, ApHandle)>; MAX_POOL_APS];
        let mut len = 0usize;
        for ap_idx in 0..MAX_POOL_APS {
            if POOL_WORKER_DRAINING[ap_idx].load(Ordering::Acquire)
                && let Some(handle) = inner.workers[ap_idx]
                && crate::smp::is_ap_done(handle)
            {
                out[len] = Some((ap_idx, handle));
                len += 1;
            }
        }
        (out, len)
    });
    if finished_len == 0 {
        return 0;
    }
    for &(_, h) in finished[..finished_len].iter().flatten() {
        crate::smp::release_dedicated_ap_handle(h);
    }
    let avail = crate::smp::available_dedicated_aps();
    let need_regrow = with_pool(|inner| {
        for &(ap_idx, _) in finished[..finished_len].iter().flatten() {
            POOL_WORKER_DRAINING[ap_idx].store(false, Ordering::Release);
            POOL_WORKER_APICS[ap_idx].store(u32::MAX, Ordering::Release);
            inner.workers[ap_idx] = None;
            inner.sched.remove_worker(ap_idx);
        }
        inner.publish_workers();
        inner.publish_demand();
        allow_regrow
            && inner
                .sched
                .pool_grow_count(inner.total_registered_vcpus(), avail)
                > 0
    });
    if need_regrow {
        let _ = ensure_pool_workers_for_demand();
    }
    finished_len
}

fn request_drain_workers_inner(count: usize, idle_only: bool) {
    let (wake_apics, alarm_wake) = with_pool(|inner| {
        let sched = &mut inner.sched;
        let drain_scratch = &mut inner.drain_scratch;
        if idle_only {
            sched.request_drain_idle_workers_into(count, drain_scratch);
        } else {
            sched.request_drain_workers_into(count, drain_scratch);
        }
        let mut apics = InlineCopyBuf::<u32, MAX_POOL_APS>::new(0);
        for &(ap_idx, apic_id) in drain_scratch.iter() {
            POOL_WORKER_DRAINING[ap_idx].store(true, Ordering::Release);
            let _ = apics.try_push(apic_id);
        }
        inner.publish_workers();
        inner.publish_demand();
        (apics, inner.sched.worker_to_wake())
    });
    for &apic_id in wake_apics.as_slice() {
        crate::smp::wake_ap(apic_id);
    }
    if let Some(apic_id) = alarm_wake
        && !wake_apics.as_slice().contains(&apic_id)
    {
        crate::smp::wake_ap(apic_id);
    }
    let _ = reap_drained_workers_inner(false);
}

pub(super) fn request_drain_workers_nonblocking(count: usize) {
    request_drain_workers_inner(count, false);
}

pub(super) fn request_drain_idle_workers_nonblocking(count: usize) {
    request_drain_workers_inner(count, true);
}

pub(super) fn wake_draining_workers() {
    for ap_idx in 0..MAX_POOL_APS {
        if POOL_WORKER_DRAINING[ap_idx].load(Ordering::Acquire) {
            let apic = POOL_WORKER_APICS[ap_idx].load(Ordering::Acquire);
            if apic != u32::MAX {
                crate::smp::wake_ap(apic);
            }
        }
    }
}

pub(super) fn wait_and_reap_all_draining_when_empty() {
    let mut spins = 0u32;
    while POOL_DRAINING_WORKERS.load(Ordering::Acquire) > 0 {
        crate::storage_bridge::serve_disks();
        let _ = reap_drained_workers_inner(false);
        if POOL_DRAINING_WORKERS.load(Ordering::Acquire) == 0 {
            break;
        }
        spins = spins.wrapping_add(1);
        if (spins & 0x3FFF) == 0 {
            wake_draining_workers();
        }
        core::hint::spin_loop();
    }
}
