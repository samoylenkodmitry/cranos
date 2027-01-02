use alloc::format;
use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_runtime::vtx_ept::VmcsField;
use cranos_runtime::vtx_uefi_ovmf::uefi_reset_vector_guest_state;

use crate::cpu;

use super::super::super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::super::super::vmx_ops::{
    ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx, vmwrite,
};
use super::super::types::{BaseBootCtx, BspOut};

pub(super) fn publish_bsp_err(ctx: &BaseBootCtx<'_>, host_apic: u32, msg: String) {
    ctx.coord.abort_barrier.store(true, Ordering::Release);
    ctx.coord.stop_ap.store(true, Ordering::Release);
    *ctx.bsp_res.lock() = Some(BspOut {
        host_apic,
        exits: 0,
        boot_us: 0,
        agent_handshake_ok: false,
        agent_gen: 0,
        work_buf_gpa: 0,
        vcpu_snap: None,
        lapic_saved: None,
        err: Some(msg),
    });
}

pub(super) fn init_bsp_vcpu(
    ctx: &BaseBootCtx<'_>,
    wait_sibling: bool,
) -> Result<ParallelSmpCoreVcpu, String> {
    ensure_current_core_tss_for_vmx()?;
    ensure_ap_vmx_feature_control()?;
    let mut vcpu =
        ParallelSmpCoreVcpu::enter_root(ctx.caps, ctx.shared_eptp, 0, ctx.ram_bytes as usize)?;
    let reset_guest = uefi_reset_vector_guest_state(&ctx.caps)
        .map_err(|err| format!("Phase 18 BSP reset VMCS failed: {err:?}"))?;
    vcpu.load_guest(reset_guest)?;
    unsafe {
        let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
        let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
        // Relax BSP preemption timer to ~2 ms so 2-vCPU OVMF boots at full speed.
        if vcpu.preempt_ticks != 0 {
            let relaxed = vcpu.preempt_ticks.saturating_mul(40).min(0x0FFF_FFFF);
            vcpu.preempt_ticks = relaxed;
            let _ = vmwrite(VmcsField::VmxPreemptionTimerValue, relaxed);
        }
    }

    if wait_sibling {
        ctx.coord.in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let t0 = cpu::now_nanos();
        while ctx.coord.in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if ctx.coord.abort_barrier.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(t0) > 3_000_000_000
            {
                return Err(String::from("Phase 18 BSP VMX barrier timeout"));
            }
            core::hint::spin_loop();
        }
        ctx.coord.both_in_vmx.store(true, Ordering::Release);
    }

    Ok(vcpu)
}
