use alloc::string::String;
use core::cell::UnsafeCell;
use core::marker::PhantomData;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    InlineCopyBuf, with_initial_vcpu_states,
};
use cranos_runtime::vcpu_sched::{InitialVcpuState, MAX_POOL_APS, MAX_POOL_SLOTS, PoolScheduler};

use crate::svm_smp::{SmpShared, VcpuExecContext};

use super::state::{POOL_ACTIVE_WORKERS, POOL_TOTAL_WORKERS, with_pool};
use super::turn::{PooledGuest, PooledVm, PooledVmEntry};
use super::workers::{
    ensure_pool_workers_for_demand, needs_more_workers, reap_drained_workers_inner,
    request_drain_workers_nonblocking, wait_and_reap_all_draining_when_empty,
};

pub(crate) struct Attached<'a> {
    slot_idx: usize,
    guest: PhantomData<&'a dyn PooledGuest>,
}

impl Drop for Attached<'_> {
    fn drop(&mut self) {
        stop_and_detach_pooled_vm(self.slot_idx);
    }
}

impl<'a> Attached<'a> {
    pub(crate) fn new(
        slot_idx: usize,
        states: &[InitialVcpuState],
        guest: &'a dyn PooledGuest,
    ) -> Result<Self, String> {
        // SAFETY: only the lifetime changes. The drop ends each use of the pointer.
        let pointer = unsafe {
            core::mem::transmute::<*const (dyn PooledGuest + 'a), *const (dyn PooledGuest + 'static)>(
                guest,
            )
        };
        attach_guest(slot_idx, states, PooledVm::Other(pointer))?;
        Ok(Self {
            slot_idx,
            guest: PhantomData,
        })
    }

    pub(crate) fn set_background(&self, background: bool) {
        set_background(self.slot_idx, background);
    }
}

pub(in crate::svm_smp) fn attach_pooled_vm(
    slot_idx: usize,
    vcpu_count: usize,
    shared: *const SmpShared<'static>,
    vcpus: *const [UnsafeCell<VcpuExecContext>],
) -> Result<(), String> {
    with_initial_vcpu_states(vcpu_count, |states| {
        attach_pooled_vm_with_states(slot_idx, states, shared, vcpus)
    })
}

pub(in crate::svm_smp) fn attach_pooled_vm_with_states(
    slot_idx: usize,
    vcpu_states: &[InitialVcpuState],
    shared: *const SmpShared<'static>,
    vcpus: *const [UnsafeCell<VcpuExecContext>],
) -> Result<(), String> {
    attach_guest(slot_idx, vcpu_states, PooledVm::Linux { shared, vcpus })
}

fn attach_guest(
    slot_idx: usize,
    vcpu_states: &[InitialVcpuState],
    guest: PooledVm,
) -> Result<(), String> {
    if slot_idx >= MAX_POOL_SLOTS {
        return Err(String::from("invalid pooled SMP app slot"));
    }
    let vcpu_count = vcpu_states.len();
    let wake_apics = with_pool(|inner| {
        if inner.vm(slot_idx).is_some() {
            return Err(String::from("pooled SMP app slot already registered"));
        }
        let Some(entry_slot) = inner.ensure_vm_slot(slot_idx) else {
            return Err(String::from("invalid pooled SMP app slot"));
        };
        *entry_slot = Some(PooledVmEntry { guest, vcpu_count });
        let sched = &mut inner.sched;
        let scratch = &mut inner.apic_scratch;
        let Some(_asid) = sched.register_vm_with_states_into(slot_idx, vcpu_states, scratch) else {
            if let Some(entry_slot) = inner.vm_slot_mut(slot_idx) {
                *entry_slot = None;
            }
            return Err(String::from("failed to register VM in vCPU pool scheduler"));
        };
        let mut wakes = InlineCopyBuf::<u32, MAX_POOL_APS>::new(0);
        wakes.extend_from_slice_capped(scratch);
        inner.publish_workers();
        inner.publish_demand();
        Ok(wakes)
    })?;

    if let Err(err) = ensure_pool_workers_for_demand() {
        stop_and_detach_pooled_vm(slot_idx);
        return Err(err);
    }
    if POOL_ACTIVE_WORKERS.load(Ordering::Acquire) == 0 {
        stop_and_detach_pooled_vm(slot_idx);
        return Err(String::from("no AP cores available for shared vCPU pool"));
    }
    for &apic_id in wake_apics.as_slice() {
        crate::smp::wake_ap(apic_id);
    }
    Ok(())
}

pub(in crate::svm_smp) fn freeze_pooled_vm(slot_idx: usize, mut pump_bsp: impl FnMut()) {
    if slot_idx >= MAX_POOL_SLOTS {
        return;
    }
    let running_apics = with_pool(|inner| {
        let sched = &mut inner.sched;
        let scratch = &mut inner.apic_scratch;
        sched.set_vm_frozen_into(slot_idx, true, scratch);
        let mut apics = InlineCopyBuf::<u32, MAX_POOL_APS>::new(0);
        apics.extend_from_slice_capped(scratch);
        inner.publish_demand();
        apics
    });
    for &apic_id in running_apics.as_slice() {
        crate::smp::wake_ap(apic_id);
    }
    let mut spins = 0u32;
    loop {
        pump_bsp();
        if with_pool(|inner| inner.sched.is_vm_quiesced(slot_idx)) {
            break;
        }
        spins = spins.wrapping_add(1);
        if (spins & 0x3FFF) == 0 {
            wake_running_vm_vcpus(slot_idx, None);
        }
        core::hint::spin_loop();
    }
}

pub(in crate::svm_smp) fn set_still(slot_idx: usize, still: bool) {
    if slot_idx >= MAX_POOL_SLOTS {
        return;
    }
    let apics = with_pool(|inner| {
        let sched = &mut inner.sched;
        let scratch = &mut inner.apic_scratch;
        sched.set_vm_frozen_into(slot_idx, still, scratch);
        let mut apics = InlineCopyBuf::<u32, MAX_POOL_APS>::new(0);
        apics.extend_from_slice_capped(scratch);
        inner.publish_demand();
        apics
    });
    for &apic_id in apics.as_slice() {
        crate::smp::wake_ap(apic_id);
    }
}

pub(in crate::svm_smp) fn works_now(slot_idx: usize) -> bool {
    if slot_idx >= MAX_POOL_SLOTS || POOL_TOTAL_WORKERS.load(Ordering::Acquire) == 0 {
        return false;
    }
    with_pool(|inner| !inner.sched.is_vm_quiesced(slot_idx))
}

pub(in crate::svm_smp) fn set_background(slot_idx: usize, background: bool) {
    with_pool(|inner| inner.sched.set_vm_background(slot_idx, background));
}

pub(in crate::svm_smp) fn unfreeze_pooled_vm(slot_idx: usize) {
    set_still(slot_idx, false);
}

pub(in crate::svm_smp) fn stop_and_detach_pooled_vm(slot_idx: usize) {
    if slot_idx >= MAX_POOL_SLOTS {
        return;
    }
    let guest = with_pool(|inner| inner.vm(slot_idx).map(|vm| vm.guest));
    if let Some(guest) = guest {
        // SAFETY: the owner of the guest keeps it until this function returns.
        unsafe { guest.stop() };
    }
    let running_apics = with_pool(|inner| {
        let sched = &mut inner.sched;
        let scratch = &mut inner.apic_scratch;
        sched.stop_vm_into(slot_idx, scratch);
        let mut apics = InlineCopyBuf::<u32, MAX_POOL_APS>::new(0);
        apics.extend_from_slice_capped(scratch);
        inner.publish_demand();
        apics
    });
    for &apic_id in running_apics.as_slice() {
        crate::smp::wake_ap(apic_id);
    }
    let mut spins = 0u32;
    loop {
        let quiesced = with_pool(|inner| inner.sched.is_vm_quiesced(slot_idx));
        if quiesced {
            break;
        }
        if matches!(guest, Some(PooledVm::Other(_))) {
            // The core of the guest can wait for this one.
            crate::own_core::serve_calls();
        }
        spins = spins.wrapping_add(1);
        if (spins & 0x3FFF) == 0 {
            wake_running_vm_vcpus(slot_idx, None);
        }
        core::hint::spin_loop();
    }
    let (drain_excess, no_vms_left) = with_pool(|inner| {
        let _ = inner.sched.unregister_vm(slot_idx);
        if let Some(entry_slot) = inner.vm_slot_mut(slot_idx) {
            *entry_slot = None;
        }
        inner.publish_workers();
        inner.publish_demand();
        let desired = inner.total_registered_vcpus().min(MAX_POOL_APS);
        (
            inner.sched.active_worker_count().saturating_sub(desired),
            inner.sched.active_vm_count() == 0,
        )
    });
    if drain_excess > 0 {
        request_drain_workers_nonblocking(drain_excess);
    }
    if no_vms_left {
        wait_and_reap_all_draining_when_empty();
    } else {
        let _ = reap_drained_workers_inner(false);
    }
}

pub(in crate::svm_smp) fn deliver_vm_sipi(slot_idx: usize, vcpu_id: usize) {
    let wake = with_pool(|inner| {
        let w = inner.sched.deliver_sipi(slot_idx, vcpu_id);
        inner.publish_demand();
        w
    });
    if let Some(apic_id) = wake {
        crate::smp::wake_ap(apic_id);
    }
}

pub(crate) fn wake_vm_vcpu(slot_idx: usize, vcpu_id: usize) -> bool {
    wake_with(slot_idx, vcpu_id, PoolScheduler::wake_vcpu_at)
}

pub(crate) fn wake_sleeper(slot_idx: usize, vcpu_id: usize) {
    wake_with(slot_idx, vcpu_id, PoolScheduler::wake_sleeper);
}

fn wake_with(
    slot_idx: usize,
    vcpu_id: usize,
    wake: impl FnOnce(&mut PoolScheduler, usize, usize, u64) -> Option<u32>,
) -> bool {
    if slot_idx >= MAX_POOL_SLOTS {
        return false;
    }
    let (in_pool, wake) = with_pool(|inner| {
        if inner.vm(slot_idx).is_none() {
            return (false, None);
        }
        let w = wake(&mut inner.sched, slot_idx, vcpu_id, unsafe {
            core::arch::x86_64::_rdtsc()
        });
        inner.publish_demand();
        (true, w)
    });
    if let Some(apic_id) = wake {
        crate::smp::wake_ap(apic_id);
    } else if needs_more_workers() && crate::smp::available_dedicated_aps() > 0 {
        // Only the desktop core gives a free core to the pool.
        crate::smp::wake_bsp();
    }
    in_pool
}

pub(in crate::svm_smp) fn wake_running_vm_vcpus(slot_idx: usize, except_vcpu: Option<u8>) {
    let apics = with_pool(|inner| {
        inner
            .sched
            .running_apics_for_vm_into(slot_idx, except_vcpu, &mut inner.apic_scratch);
        let mut apics = InlineCopyBuf::<u32, MAX_POOL_APS>::new(0);
        apics.extend_from_slice_capped(&inner.apic_scratch);
        apics
    });
    for &apic_id in apics.as_slice() {
        crate::smp::wake_ap(apic_id);
    }
}
