use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::vtx_ept::VmxCapabilities;
use cranos_runtime::vtx_smp::VtxSmpCoordinator;
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;

use crate::cpu;
use crate::sync::SpinMutex;
use crate::vtx::smp_vm::ParallelSmpCoreVcpu;
use crate::vtx::vmx_ops::{
    current_lapic_id, ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx,
};

use super::super::smp_vcpu::Phase20WorkerOut;
use super::prepare::PreparedZygoteBase;

pub(super) struct BootRunOutcomes {
    pub(super) both_boot_vcpus_in_vmx: bool,
    pub(super) boot_us: u64,
    pub(super) outcomes: [Option<Phase20WorkerOut>; 2],
}

pub(super) fn run_boot_workers(
    caps: VmxCapabilities,
    mp_plan: VtxParallelPlan,
    base: &PreparedZygoteBase,
) -> BootRunOutcomes {
    let shared_eptp = base.shared_ept.eptp();
    let in_vmx_barrier = AtomicU32::new(0);
    let both_in_vmx = AtomicBool::new(false);
    let checkpoint_hit = AtomicBool::new(false);
    let abort_boot = AtomicBool::new(false);
    let outcomes: [SpinMutex<Option<Phase20WorkerOut>>; 2] =
        [SpinMutex::new(None), SpinMutex::new(None)];

    let boot_t0 = cpu::now_nanos();
    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        let vcpu_idx = if worker_id == mp_plan.worker_a {
            0usize
        } else if base.real_linux_present && worker_id == mp_plan.worker_b {
            1usize
        } else {
            return;
        };
        let host_apic_id = current_lapic_id();
        let fail = |msg: String| {
            abort_boot.store(true, Ordering::Release);
            *outcomes[vcpu_idx].lock() = Some(Phase20WorkerOut {
                host_apic_id,
                exits: 0,
                vcpu_snap: None,
                ckpt: None,
                error: Some(msg),
            });
        };
        if let Err(e) = ensure_current_core_tss_for_vmx() {
            fail(e);
            return;
        }
        if let Err(e) = ensure_ap_vmx_feature_control() {
            fail(e);
            return;
        }
        let mut core_vcpu = match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, 0) {
            Ok(v) => v,
            Err(e) => {
                fail(format!("Phase 20 vCPU {vcpu_idx} VMXON failed: {e}"));
                return;
            }
        };
        if base.real_linux_present {
            in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
            let bt0 = cpu::now_nanos();
            while in_vmx_barrier.load(Ordering::Acquire) < 2 {
                if abort_boot.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(bt0) > 3_000_000_000
                {
                    drop(core_vcpu);
                    fail(format!("Phase 20 vCPU {vcpu_idx} VMX barrier timeout"));
                    return;
                }
                core::hint::spin_loop();
            }
            both_in_vmx.store(true, Ordering::Release);
        }

        if vcpu_idx == 0 {
            if let Err(e) = core_vcpu.load_guest(base.bsp_guest_state) {
                drop(core_vcpu);
                fail(e);
                return;
            }
            if base.real_linux_present {
                core_vcpu.regs.rsi = base.boot_params_gpa;
            }
        } else {
            let sipi_t0 = cpu::now_nanos();
            let sipi_vec = loop {
                if let Some(vec) = base.smp_guest.lock().take_sipi_startup(1) {
                    break vec;
                }
                if checkpoint_hit.load(Ordering::Acquire) {
                    drop(core_vcpu);
                    *outcomes[1].lock() = Some(Phase20WorkerOut {
                        host_apic_id,
                        exits: 0,
                        vcpu_snap: None,
                        ckpt: None,
                        error: Some(String::from(
                            "Linux reached checkpoint without waking CPU 1",
                        )),
                    });
                    return;
                }
                if abort_boot.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(sipi_t0) > 8_000_000_000
                {
                    drop(core_vcpu);
                    fail(String::from("Phase 20 vCPU 1 timed out waiting for SIPI"));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&caps, sipi_vec) {
                Ok(s) => s,
                Err(e) => {
                    drop(core_vcpu);
                    fail(format!("Phase 20 AP SIPI state failed: {e:?}"));
                    return;
                }
            };
            if let Err(e) = core_vcpu.load_guest(ap_state) {
                drop(core_vcpu);
                fail(e);
                return;
            }
        }

        let res = core_vcpu.run_linux_zygote_vcpu(
            vcpu_idx as u8,
            base.vcpu_count,
            &base.sparse,
            &base.smp_guest,
            &base.shared_devs,
            &checkpoint_hit,
            &abort_boot,
        );
        drop(core_vcpu);
        match res {
            Ok((exits, snap, ckpt)) => {
                *outcomes[vcpu_idx].lock() = Some(Phase20WorkerOut {
                    host_apic_id,
                    exits,
                    vcpu_snap: snap,
                    ckpt,
                    error: None,
                });
            }
            Err(e) => fail(e),
        }
    });
    let boot_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    let out0 = outcomes[0].lock().take();
    let out1 = outcomes[1].lock().take();

    BootRunOutcomes {
        both_boot_vcpus_in_vmx: both_in_vmx.load(Ordering::Acquire),
        boot_us,
        outcomes: [out0, out1],
    }
}
