use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::InlineUefiVcpuStates;
use cranos_runtime::start_record::StartRecord;
use cranos_runtime::vcpu_sched::UEFI_SLOT;

use crate::kprintln;
use crate::start_reads::StartReads;
use crate::svm::SvmProbePages;
use crate::svm_smp::{self, Turn};
use crate::svm_uefi::api::{Role, Slice, SvmEferGuard, UEFI_IN_POOL};
use crate::svm_uefi::processors::PooledRun;

struct InPool;

impl InPool {
    fn new(session_id: u64) -> Self {
        UEFI_IN_POOL.store(session_id, Ordering::Release);
        Self
    }
}

impl Drop for InPool {
    fn drop(&mut self) {
        UEFI_IN_POOL.store(0, Ordering::Release);
    }
}

pub(super) async fn run_pooled_or_bsp(
    session_id: u64,
    role: Role,
    pages: &'static SvmProbePages,
    guest: PooledRun<'_>,
    start: &Arc<StartRecord>,
    start_reads: Option<Arc<StartReads>>,
) -> Result<String, String> {
    let in_pool = InPool::new(session_id);
    // The first processor starts the guest and wakes the other ones.
    let states = InlineUefiVcpuStates::<16>::new_first_runnable(guest.count());
    match svm_smp::Attached::new(UEFI_SLOT, states.as_slice(), &guest) {
        Ok(place) => {
            while !guest.ended.load(Ordering::Acquire) {
                let _ = svm_smp::reap_drained_workers();
                if let Some(sr) = &start_reads {
                    sr.step(start.picture());
                }
                // Nobody sees the work of a preparation, so the programs go first.
                place.set_background(
                    role == Role::Preparation && !crate::win_agent_host::is_waited_for(),
                );
                cranos_runtime::checkpoint().await;
            }
        }
        Err(why) => {
            drop(in_pool);
            kprintln!("[uefi] the desktop core runs the guest: {why}");
            let _efer_guard = unsafe { SvmEferGuard::enable(pages.hsave_pa) };
            let mut core = Turn {
                worker: None,
                apic_id: crate::smp::bsp_apic_id(),
                hsave_pa: pages.hsave_pa,
                host_vmcb_pa: pages.host_vmcb_pa,
                asid: 1,
                flush: true,
                policy_epoch: 0,
                host_timer: svm_smp::ApHostTimer::Periodic1ms,
                host_ticks_per_ms: 0,
            };
            // One core runs all processors in turns. They share the number of the address space.
            for id in (0..guest.count()).cycle() {
                core.flush |= guest.count() > 1;
                if let Some(sr) = &start_reads {
                    sr.step(start.picture());
                }
                if matches!(guest.step(id, &mut core), Slice::Ended) {
                    break;
                }
                if id + 1 == guest.count() {
                    cranos_runtime::checkpoint().await;
                }
            }
        }
    }
    let result = guest.into_result();
    if let Some(sr) = &start_reads
        && start.picture().is_some()
    {
        sr.finish().await;
    }
    result
}
