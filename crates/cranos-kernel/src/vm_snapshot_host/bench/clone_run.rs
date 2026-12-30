use alloc::string::String;
use cranos_runtime::npt_plan::PAGE_2M;

use crate::mem;
use crate::svm::{
    EFER_SVME, GuestRegs, MSR_EFER, MSR_VM_HSAVE_PA, SAVE_RAX, SvmProbePages, VMCB_EXITCODE,
    VMCB_EXITINFO1, VMCB_EXITINFO2, VMCB_GUEST_ASID, VMCB_INTERCEPT_EXCEPTIONS,
    VMCB_INTERCEPT_MISC1, VMCB_INTERCEPT_MISC2, VMCB_N_CR3, VMCB_NP_ENABLE, VMCB_TLB_CONTROL,
    VMEXIT_INTR, VMEXIT_NMI, VMEXIT_NPF, VMEXIT_VMMCALL, XsaveState, execute_vmrun_regs, rd_u64,
    rdmsr, wr_u8, wr_u32, wr_u64, wrmsr,
};
use crate::vm_snapshot_host::snapshot::LiveVmSnapshot;
use crate::vm_snapshot_host::vmcb::restore_vcpu_to_vmcb;

use super::fixture::{SparseGuard, expected_checksum, pattern_word, tsc_to_us};

pub(super) struct CloneRunReport {
    pub(super) fork_us: u64,
    pub(super) run_us: u64,
    pub(super) exit_code: u64,
    pub(super) guest_eax: u32,
    pub(super) expected_eax: u32,
    pub(super) cow_faults: u64,
    pub(super) demand_faults: u64,
    pub(super) mutated_word: u32,
    pub(super) snapshot_word_intact: bool,
    pub(super) ok: bool,
}

pub(super) struct CloneRunCtx<'a> {
    pub(super) snap: &'a LiveVmSnapshot,
    pub(super) pages: &'static SvmProbePages,
    pub(super) nasid: u32,
    pub(super) flush_by_asid: bool,
    pub(super) tsc_hz: u64,
}

pub(super) fn run_clone(
    ctx: &CloneRunCtx<'_>,
    asid: u32,
    target_chunk: Option<usize>,
    write_val: u32,
) -> Result<CloneRunReport, String> {
    let t_fork0 = unsafe { core::arch::x86_64::_rdtsc() };
    let (mut npt, clone_vm_id) = ctx.snap.fork_cow_npt()?;
    let _clone_guard = SparseGuard(clone_vm_id);
    let fork_us = tsc_to_us(
        unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_fork0),
        ctx.tsc_hz,
    );

    let target_gpa = target_chunk.map_or(0u64, |c| (c as u64) * PAGE_2M);
    let orig_snap_word = target_chunk.map(|c| pattern_word(c, 0, 0)).unwrap_or(0);
    let mut regs = GuestRegs::default();
    let v = ctx.pages.vmcb_pa;

    let t_run0 = unsafe { core::arch::x86_64::_rdtsc() };
    unsafe {
        core::ptr::write_bytes(ctx.pages.hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(v as *mut u8, 0, 4096);
        wr_u32(
            v,
            VMCB_INTERCEPT_EXCEPTIONS,
            (1 << 8) | (1 << 13) | (1 << 14),
        );
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC1,
            (1 << 0) | (1 << 1) | (1 << 24) | (1 << 31),
        );
        wr_u32(v, VMCB_INTERCEPT_MISC2, (1 << 0) | (1 << 1));
        let safe_asid = asid.min(ctx.nasid.saturating_sub(1)).max(1);
        wr_u32(v, VMCB_GUEST_ASID, safe_asid);
        wr_u8(v, VMCB_TLB_CONTROL, 1);
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, npt.root_pa());
        restore_vcpu_to_vmcb(v, &ctx.snap.manifest.vcpus[0], &mut regs);
        regs.rdi = target_gpa;
        regs.rdx = write_val as u64;
    }

    let mut host_fx = XsaveState::reset_default();
    let mut guest_fx = XsaveState::reset_default();
    let orig_efer = unsafe { rdmsr(MSR_EFER) };
    unsafe {
        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
        wrmsr(MSR_VM_HSAVE_PA, ctx.pages.hsave_pa);
    }

    let mut exit_code = 0u64;
    for _ in 0..128u32 {
        unsafe {
            execute_vmrun_regs(
                v,
                ctx.pages.host_vmcb_pa,
                &mut regs,
                &mut host_fx,
                &mut guest_fx,
            );
            wr_u8(v, VMCB_TLB_CONTROL, 0);
        }
        exit_code = unsafe { rd_u64(v, VMCB_EXITCODE) };
        let exit_info1 = unsafe { rd_u64(v, VMCB_EXITINFO1) };
        let exit_info2 = unsafe { rd_u64(v, VMCB_EXITINFO2) };
        match exit_code {
            VMEXIT_INTR | VMEXIT_NMI => continue,
            VMEXIT_NPF => {
                if (exit_info1 & 0x03) == 0x03 && npt.is_cow_gpa(exit_info2) {
                    let flush_ctrl = if ctx.flush_by_asid { 3u8 } else { 1u8 };
                    let handled = npt.fault_cow_write_with(
                        exit_info2,
                        || mem::alloc_sparse_guest_frame(clone_vm_id),
                        || unsafe { wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl) },
                    )?;
                    if handled {
                        continue;
                    }
                }
                break;
            }
            _ => break,
        }
    }

    unsafe {
        wrmsr(MSR_VM_HSAVE_PA, 0);
        wrmsr(MSR_EFER, orig_efer);
    }
    let run_us = tsc_to_us(
        unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_run0),
        ctx.tsc_hz,
    );
    let guest_eax = unsafe { rd_u64(v, SAVE_RAX) } as u32;
    let cow_faults = npt.cow_fault_count();
    let demand_faults = npt.demand_fault_count();
    ctx.snap.record_cow_faults(cow_faults);

    let expected_eax = expected_checksum(target_chunk, write_val);
    let mutated_word = if let Some(c) = target_chunk {
        let mut b = [0u8; 4];
        let _ = unsafe { npt.mem_table().read_bytes((c as u64) * PAGE_2M, &mut b) };
        u32::from_le_bytes(b)
    } else {
        0
    };
    let snapshot_word_intact = if let Some(c) = target_chunk {
        ctx.snap
            .chunk_frames
            .iter()
            .find(|&&(idx, _)| idx == c)
            .is_some_and(|&(_, ro_hpa)| {
                let w = unsafe { *(ro_hpa as *const u32) };
                w == orig_snap_word
            })
    } else {
        true
    };
    let expected_cow = if target_chunk.is_some() { 1 } else { 0 };
    let ok = exit_code == VMEXIT_VMMCALL
        && guest_eax == expected_eax
        && cow_faults == expected_cow
        && demand_faults == 0
        && snapshot_word_intact
        && (target_chunk.is_none() || mutated_word == write_val);

    Ok(CloneRunReport {
        fork_us,
        run_us,
        exit_code,
        guest_eax,
        expected_eax,
        cow_faults,
        demand_faults,
        mutated_word,
        snapshot_word_intact,
        ok,
    })
}
