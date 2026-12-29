use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::vtx_ept::{VmcsGuestState, VmxCapabilities};
use cranos_runtime::vtx_pci_smp_linux::VTX_PSB_BANNER;
use cranos_runtime::vtx_smp::VtxSmpCoordinator;
use cranos_runtime::vtx_smp_huge::VtxSmpGuest;
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;

use crate::cpu;
use crate::sync::SpinMutex;
use crate::vtx::ept::SparseVmFramesGuard;
use crate::vtx::smp_vm::core_vcpu::ParallelSmpCoreVcpu;
use crate::vtx::smp_vm::linux_vcpu::{LinuxSmpWorkerOutcome, SmpLinuxSharedDevices};
use crate::vtx::vmx_ops::{
    current_lapic_id, ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx,
};

pub(super) struct SmpBootContext<'a> {
    pub(super) caps: VmxCapabilities,
    pub(super) mp_plan: VtxParallelPlan,
    pub(super) shared_eptp: u64,
    pub(super) bsp_guest_state: VmcsGuestState,
    pub(super) boot_params_gpa: u64,
    pub(super) sparse: &'a SparseVmFramesGuard,
    pub(super) smp_guest: &'a SpinMutex<VtxSmpGuest>,
    pub(super) shared_devs: &'a SpinMutex<SmpLinuxSharedDevices>,
}

pub(super) struct SmpBootResult {
    pub(super) linux_smp_boot_us: u64,
    pub(super) vcpu0_host_apic: u32,
    pub(super) vcpu1_host_apic: u32,
    pub(super) vcpu0_vpid: u16,
    pub(super) vcpu1_vpid: u16,
    pub(super) vcpu0_exits: u32,
    pub(super) vcpu1_exits: u32,
    pub(super) both_in_vmx_simultaneously: bool,
    pub(super) online_cpus_text: String,
    pub(super) observed_cpu0: u16,
    pub(super) observed_cpu1: u16,
    pub(super) observed_cpu_back: u16,
    pub(super) smp_banner_seen: bool,
    pub(super) linux_brought_up_2cpus: bool,
}

pub(super) fn run_linux_smp_stage(ctx: &SmpBootContext<'_>) -> Result<SmpBootResult, String> {
    let in_vmx_barrier = AtomicU32::new(0);
    let both_in_vmx = AtomicBool::new(false);
    let smp_done = AtomicBool::new(false);
    let abort_smp = AtomicBool::new(false);
    let outcomes: [SpinMutex<Option<LinuxSmpWorkerOutcome>>; 2] =
        [SpinMutex::new(None), SpinMutex::new(None)];

    let smp_t0 = cpu::now_nanos();
    crate::smp::parallel_run(ctx.mp_plan.parallel_workers, &|worker_id, _total| {
        let vcpu_idx = if worker_id == ctx.mp_plan.worker_a {
            0usize
        } else if worker_id == ctx.mp_plan.worker_b {
            1usize
        } else {
            return;
        };
        let host_apic_id = current_lapic_id();
        let fail = |msg: String| {
            abort_smp.store(true, Ordering::Release);
            *outcomes[vcpu_idx].lock() = Some(LinuxSmpWorkerOutcome {
                host_apic_id,
                vpid: 0,
                exits: 0,
                done_args: None,
                online_cpus: String::new(),
                error: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            fail(err);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            fail(err);
            return;
        }

        let mut core_vcpu = match ParallelSmpCoreVcpu::enter_root(ctx.caps, ctx.shared_eptp, 0, 0) {
            Ok(v) => v,
            Err(err) => {
                fail(format!("Linux SMP vCPU {vcpu_idx} VMXON failed: {err}"));
                return;
            }
        };

        in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let b_t0 = cpu::now_nanos();
        while in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if abort_smp.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(b_t0) > 3_000_000_000
            {
                drop(core_vcpu);
                fail(format!("Linux SMP vCPU {vcpu_idx} VMX barrier timed out"));
                return;
            }
            core::hint::spin_loop();
        }
        both_in_vmx.store(true, Ordering::Release);

        if vcpu_idx == 0 {
            if let Err(err) = core_vcpu.load_guest(ctx.bsp_guest_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
            core_vcpu.regs.rsi = ctx.boot_params_gpa;
        } else {
            // Wait for Linux CPU 0 to wake CPU 1 via real INIT + SIPI!
            let sipi_t0 = cpu::now_nanos();
            let sipi_vec = loop {
                if let Some(vec) = ctx.smp_guest.lock().take_sipi_startup(1) {
                    break vec;
                }
                if smp_done.load(Ordering::Acquire) {
                    let vpid = core_vcpu.vpid;
                    drop(core_vcpu);
                    *outcomes[1].lock() = Some(LinuxSmpWorkerOutcome {
                        host_apic_id,
                        vpid,
                        exits: 0,
                        done_args: None,
                        online_cpus: String::new(),
                        error: Some(String::from("Linux finished without sending SIPI to CPU 1")),
                    });
                    return;
                }
                if abort_smp.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(sipi_t0) > 8_000_000_000
                {
                    drop(core_vcpu);
                    fail(String::from("Linux SMP vCPU 1 timed out waiting for SIPI"));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&ctx.caps, sipi_vec) {
                Ok(s) => s,
                Err(err) => {
                    drop(core_vcpu);
                    fail(format!("Linux AP SIPI state failed: {err:?}"));
                    return;
                }
            };
            if let Err(err) = core_vcpu.load_guest(ap_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        }

        let vpid = core_vcpu.vpid;
        let res = core_vcpu.run_linux_smp_vcpu(
            vcpu_idx as u8,
            2,
            ctx.sparse,
            ctx.smp_guest,
            ctx.shared_devs,
            &smp_done,
            &abort_smp,
        );
        drop(core_vcpu);
        match res {
            Ok((exits, args, online_cpus)) => {
                *outcomes[vcpu_idx].lock() = Some(LinuxSmpWorkerOutcome {
                    host_apic_id,
                    vpid,
                    exits,
                    done_args: args,
                    online_cpus,
                    error: None,
                });
            }
            Err(err) => fail(err),
        }
    });
    let linux_smp_boot_us = cpu::now_nanos().saturating_sub(smp_t0) / 1_000;

    let serial_log = {
        let d = ctx.shared_devs.lock();
        String::from_utf8_lossy(d.bus.serial_bytes()).into_owned()
    };
    let res0 = outcomes[0]
        .lock()
        .take()
        .ok_or_else(|| String::from("Linux SMP vCPU 0 produced no outcome"))?;
    let res1 = outcomes[1]
        .lock()
        .take()
        .ok_or_else(|| String::from("Linux SMP vCPU 1 produced no outcome"))?;
    if let Some(err) = res0.error {
        return Err(format!(
            "vCPU 0 failed: {err}; serial_tail={:?}",
            &serial_log[serial_log.len().saturating_sub(400)..]
        ));
    }
    if let Some(err) = res1.error {
        return Err(format!(
            "vCPU 1 failed: {err}; serial_tail={:?}",
            &serial_log[serial_log.len().saturating_sub(400)..]
        ));
    }

    let (done_args, online_cpus_text) = if let Some(a) = res0.done_args {
        (a, res0.online_cpus)
    } else if let Some(a) = res1.done_args {
        (a, res1.online_cpus)
    } else {
        return Err(String::from("missing Linux SMP DONE VMCALL"));
    };

    Ok(SmpBootResult {
        linux_smp_boot_us,
        vcpu0_host_apic: res0.host_apic_id,
        vcpu1_host_apic: res1.host_apic_id,
        vcpu0_vpid: res0.vpid,
        vcpu1_vpid: res1.vpid,
        vcpu0_exits: res0.exits,
        vcpu1_exits: res1.exits,
        both_in_vmx_simultaneously: both_in_vmx.load(Ordering::Acquire),
        online_cpus_text,
        observed_cpu0: (done_args.arg1 & 0xFFFF) as u16,
        observed_cpu1: ((done_args.arg1 >> 16) & 0xFFFF) as u16,
        observed_cpu_back: ((done_args.arg1 >> 32) & 0xFFFF) as u16,
        smp_banner_seen: serial_log.contains(VTX_PSB_BANNER.trim_end()),
        linux_brought_up_2cpus: serial_log.contains("Brought up 1 node, 2 CPUs"),
    })
}
