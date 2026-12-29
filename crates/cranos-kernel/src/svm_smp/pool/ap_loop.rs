use core::arch::asm;
use core::sync::atomic::Ordering;

use cranos_runtime::vcpu_sched::{MAX_POOL_APS, PickDecision, YieldOutcome};

use crate::svm::{
    EFER_SVME, MSR_EFER, MSR_VM_HSAVE_PA, XsaveState, probe_host_xsave_avx, rdmsr, wrmsr,
};
use crate::svm_smp::{ApHostContext, ApHostTimer, VcpuSliceResult, run_vcpu_slice};

use super::state::{GUEST_TICKS, LOOK_TICKS, POOL_WORKER_APICS, count_ticks, with_pool};
use super::turn::{PooledVm, Turn, wanted_clock};

const MAX_SLEEP_MS: u32 = 100;

pub(super) extern "C" fn pool_ap_entry(ctx: *mut ()) {
    let ap_idx = ctx as usize;
    if ap_idx >= MAX_POOL_APS {
        return;
    }

    // Reload host CR3 so this AP sees UC MMIO/DMA mappings installed on BSP.
    unsafe {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack));
    }

    let (host_apic_id, hsave_pa, host_vmcb_pa) = with_pool(|inner| {
        let apic = POOL_WORKER_APICS[ap_idx].load(Ordering::Acquire);
        let (hsave, host_vmcb) = inner.worker_dma[ap_idx].unwrap_or((0, 0));
        (apic, hsave, host_vmcb)
    });
    if hsave_pa == 0 || host_vmcb_pa == 0 {
        return;
    }

    unsafe {
        core::ptr::write_bytes(hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(host_vmcb_pa as *mut u8, 0, 4096);
    }

    let svm_caps = crate::svm::probe();
    let mut ap = ApHostContext {
        host_apic_id,
        hsave_pa,
        host_vmcb_pa,
        host_fx: XsaveState::reset_default(),
        host_xsave: probe_host_xsave_avx(),
        host_ticks_per_ms: crate::smp::ap_lapic_ticks_per_ms(),
        host_timer: ApHostTimer::Periodic1ms,
        last_vmcb_pa: 0,
        vmcb_clean_supported: svm_caps.vmcb_clean,
        flush_by_asid: svm_caps.flush_by_asid,
        policy_epoch: 0,
    };
    let tsc_hz = crate::cpu::tsc_hz();
    let tsc_mhz = (tsc_hz / 1_000_000).max(1);

    unsafe {
        let orig_efer = rdmsr(MSR_EFER);
        let orig_hsave = rdmsr(MSR_VM_HSAVE_PA);
        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
        wrmsr(MSR_VM_HSAVE_PA, ap.hsave_pa);

        let mut awake_since = core::arch::x86_64::_rdtsc();
        loop {
            crate::power::sync_current_core_policy(&mut ap.policy_epoch);
            let now = core::arch::x86_64::_rdtsc();
            let (pick, extra_wake): ((PickDecision, Option<PooledVm>), Option<u32>) =
                with_pool(|inner| {
                    let dec = inner.sched.pick_next(ap_idx, now);
                    inner.publish_demand();
                    let guest = match dec {
                        PickDecision::Run { key, .. } => {
                            inner.vm(key.slot as usize).map(|vm| vm.guest)
                        }
                        PickDecision::Sleep { .. } | PickDecision::ExitWorker => None,
                    };
                    let extra = match dec {
                        PickDecision::Sleep { .. } => None,
                        _ => inner.sched.worker_to_wake(),
                    };
                    ((dec, guest), extra)
                });
            if let Some(other_apic) = extra_wake {
                crate::smp::wake_ap(other_apic);
            }

            match pick {
                (PickDecision::ExitWorker, _) => break,
                (PickDecision::Sleep { alarm }, _) => {
                    let rem = alarm.map_or(u64::MAX, |alarm| alarm.saturating_sub(now));
                    if let Some(ticks) = cranos_runtime::vlapic::oneshot_host_lapic_ticks(
                        rem,
                        tsc_hz,
                        ap.host_ticks_per_ms,
                        MAX_SLEEP_MS,
                    ) {
                        crate::smp::arm_ap_oneshot_timer_ticks(ticks);
                        ap.host_timer = ApHostTimer::Oneshot {
                            deadline_tsc: alarm,
                            horizon_ms: MAX_SLEEP_MS,
                            expired_possible: true,
                        };
                    }
                    count_ticks(&LOOK_TICKS, awake_since);
                    crate::smp::enter_deep_idle_sti();
                    awake_since = core::arch::x86_64::_rdtsc();
                }
                (
                    PickDecision::Run {
                        key,
                        asid,
                        force_tlb_flush,
                    },
                    Some(guest),
                ) => {
                    awake_since = count_ticks(&LOOK_TICKS, awake_since);
                    let mut cycles = None;
                    let outcome = match guest {
                        PooledVm::Linux { shared, vcpus } => {
                            let start = &(*shared).start;
                            start.wants(wanted_clock);
                            cycles = start.cycles(crate::cpu::cycles);
                            let vc = &mut *(&*vcpus)[key.vcpu_id as usize].get();
                            vc.asid = asid;
                            if force_tlb_flush {
                                vc.force_tlb_flush = true;
                            }
                            match run_vcpu_slice(vc, &*shared, &mut ap, Some(ap_idx)) {
                                VcpuSliceResult::Preempted => YieldOutcome::Preempted,
                                VcpuSliceResult::Halted { deadline_tsc } => {
                                    YieldOutcome::Halted { deadline_tsc }
                                }
                                VcpuSliceResult::Exited => YieldOutcome::Exited,
                            }
                        }
                        PooledVm::Other(guest) => {
                            // The next Linux processor on this core must load its whole control block.
                            ap.last_vmcb_pa = 0;
                            let mut turn = Turn {
                                worker: Some(ap_idx),
                                apic_id: ap.host_apic_id,
                                hsave_pa: ap.hsave_pa,
                                host_vmcb_pa: ap.host_vmcb_pa,
                                asid,
                                flush: force_tlb_flush,
                                policy_epoch: ap.policy_epoch,
                                host_timer: ap.host_timer,
                                host_ticks_per_ms: ap.host_ticks_per_ms,
                            };
                            let outcome = (*guest).run(key.vcpu_id as usize, &mut turn);
                            ap.policy_epoch = turn.policy_epoch;
                            ap.host_timer = turn.host_timer;
                            outcome
                        }
                    };
                    let began = awake_since;
                    awake_since = count_ticks(&GUEST_TICKS, began);
                    if let PooledVm::Linux { shared, .. } = guest {
                        let ns = awake_since.saturating_sub(began).saturating_mul(1000) / tsc_mhz;
                        (*shared).start.ran(ns, crate::cpu::cycles_since(cycles));
                    }
                    let (wake_other, wake_bsp_quiesced) = with_pool(|inner| {
                        let w = inner.sched.yield_vcpu_at(ap_idx, key, outcome, awake_since);
                        inner.publish_demand();
                        let frozen = match guest {
                            PooledVm::Linux { shared, .. } => (*shared).is_snapshot_frozen(),
                            PooledVm::Other(_) => false,
                        };
                        (w, frozen && inner.sched.is_vm_quiesced(key.slot as usize))
                    });
                    if wake_bsp_quiesced {
                        crate::smp::wake_bsp();
                    }
                    if let Some(other_apic) = wake_other {
                        crate::smp::wake_ap(other_apic);
                    }
                }
                (PickDecision::Run { key, .. }, None) => {
                    with_pool(|inner| {
                        let _ = inner.sched.yield_vcpu(ap_idx, key, YieldOutcome::Exited);
                        inner.publish_demand();
                    });
                }
            }
        }

        wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
        wrmsr(MSR_EFER, orig_efer);
    }
}
