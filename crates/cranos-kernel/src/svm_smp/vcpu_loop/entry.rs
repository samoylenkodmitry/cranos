use core::arch::asm;
use core::sync::atomic::Ordering;

use super::super::shared::VcpuRunner;
use super::super::slots::{SMP_SVC_DONE, SmpSlot};
use super::super::vcpu::{ApHostContext, ApHostTimer, VcpuExecContext};
use super::run_vcpu_slice;
use crate::svm::{
    EFER_SVME, MSR_EFER, MSR_VM_HSAVE_PA, XsaveState, probe_host_xsave_avx, rdmsr, wrmsr,
};

pub(in super::super) extern "C" fn smp_vcpu_entry(ctx: *mut ()) {
    let runner = unsafe { &*(ctx as *const VcpuRunner) };
    let shared = unsafe { &*runner.shared };

    // Reload host CR3 so this AP sees UC ECAM/MSI-X/DMA mappings added on BSP.
    unsafe {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack));
    }

    let vcpu_id = runner.vcpu_id;
    let notify = &shared.notify[vcpu_id as usize];
    unsafe {
        core::ptr::write_bytes(runner.pages.hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(runner.pages.host_vmcb_pa as *mut u8, 0, 4096);
    }

    if vcpu_id != 0 {
        // Wait in C1 HLT until guest vCPU 0 sends SIPI (or the VM stops).
        loop {
            if shared.stop.load(Ordering::Acquire) {
                if shared.live_vcpus.fetch_sub(1, Ordering::AcqRel) == 1
                    && shared.slot == SmpSlot::GpuService
                {
                    SMP_SVC_DONE.store(true, Ordering::Release);
                    crate::smp::wake_bsp();
                }
                return;
            }
            if notify.sipi_vector.load(Ordering::Acquire) != u32::MAX {
                break;
            }
            unsafe { asm!("sti; hlt; cli", options(nomem, nostack)) };
        }
    }

    let svm_caps = crate::svm::probe();
    let mut ap = ApHostContext {
        host_apic_id: runner.host_apic_id,
        hsave_pa: runner.pages.hsave_pa,
        host_vmcb_pa: runner.pages.host_vmcb_pa,
        host_fx: XsaveState::reset_default(),
        host_xsave: probe_host_xsave_avx(),
        host_ticks_per_ms: crate::smp::ap_lapic_ticks_per_ms(),
        host_timer: ApHostTimer::Periodic1ms,
        last_vmcb_pa: 0,
        vmcb_clean_supported: svm_caps.vmcb_clean,
        flush_by_asid: svm_caps.flush_by_asid,
        policy_epoch: 0,
    };
    crate::power::sync_current_core_policy(&mut ap.policy_epoch);
    let mut vc = VcpuExecContext::new(
        vcpu_id,
        runner.pages.vmcb_pa,
        1,
        runner.entry_gpa,
        runner.initial_rsi,
        runner.initial_rsp,
        shared.tsc_hz,
    );

    unsafe {
        let orig_efer = rdmsr(MSR_EFER);
        let orig_hsave = rdmsr(MSR_VM_HSAVE_PA);
        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
        wrmsr(MSR_VM_HSAVE_PA, ap.hsave_pa);

        let _ = run_vcpu_slice(&mut vc, shared, &mut ap, None);

        wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
        wrmsr(MSR_EFER, orig_efer);
        if shared.live_vcpus.fetch_sub(1, Ordering::AcqRel) == 1
            && shared.slot == SmpSlot::GpuService
        {
            SMP_SVC_DONE.store(true, Ordering::Release);
            crate::smp::wake_bsp();
        }
    }
}
