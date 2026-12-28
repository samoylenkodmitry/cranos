use alloc::string::String;

use crate::mem;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_candidate_failure_reason;

use super::super::hw::{GuestRunResult, require_svm_caps};
use super::super::vm_exec::GuestLaunch;
use super::lifecycle::{run_guest_64_ex, run_guest_sliced};

/// Structured result of booting a candidate CranOS higher-half kernel ELF inside an isolated
/// disposable AMD SVM test guest before physical Slot B staging.
#[derive(Clone, Debug)]
pub struct CandidateKernelGuestReport {
    pub passed: bool,
    pub marker_seen: bool,
    pub exit_code: u64,
    pub guest_rax: u64,
    pub guest_rip: u64,
    pub total_exits: u32,
    pub elapsed_ms: u64,
    pub mem_mib: usize,
    pub arena_reclaimed: bool,
    pub serial: String,
    pub failure_reason: Option<String>,
}

/// Executes a validated candidate CranOS kernel ELF (`x86_64-cranos` higher-half ABI) inside a
/// disposable AMD SVM test guest with synthetic `BootInfo`, guarded 1 MiB stack, emulated COM1,
/// cooperative yielding, hard timeout, and guaranteed 100% guest RAM reclaim.
pub async fn run_candidate_kernel_guest(
    elf: &[u8],
    timeout_ms: u64,
    max_exits: u32,
) -> Result<CandidateKernelGuestReport, String> {
    let plan = cranos_runtime::kernel_guest::plan_candidate_kernel(elf).map_err(String::from)?;
    let _caps = require_svm_caps()?;
    let baseline = mem::vm_arena_used_bytes();
    let t0_ns = crate::cpu::now_nanos();
    let deadline_ns = t0_ns.saturating_add(timeout_ms.clamp(100, 30_000).saturating_mul(1_000_000));
    let mut setup_err: Option<&'static str> = None;

    let plan_ref = &plan;
    let setup_err_ref = &mut setup_err;
    let run_res = unsafe {
        run_guest_sliced(
            GuestLaunch {
                mem_mib: plan.mem_mib,
                load_gpa: 0x8000,
                entry_gpa: plan.entry_va,
                initial_rdi: plan.boot_info_gpa,
                initial_rsi: 0,
                initial_rsp: plan.stack_top_va,
                linux_gdt: false,
                image: &[],
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: max_exits.clamp(64, 500_000),
                deadline_ns: Some(deadline_ns),
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            move |gbase, ram_bytes| {
                let ram = core::slice::from_raw_parts_mut(gbase as *mut u8, ram_bytes);
                if let Err(err) =
                    cranos_runtime::kernel_guest::populate_guest_memory(plan_ref, elf, ram)
                {
                    *setup_err_ref = Some(err);
                }
            },
            |_, _| {},
            true,
            None,
        )
        .await
    };
    let elapsed_ms = crate::cpu::now_nanos().saturating_sub(t0_ns) / 1_000_000;
    let arena_reclaimed = mem::vm_arena_used_bytes() == baseline;

    if let Some(err) = setup_err {
        return Err(String::from(err));
    }
    let r = run_res?;
    let serial = String::from_utf8_lossy(&r.serial_out).into_owned();
    let hit_limit = r.timed_out || r.total_exits >= max_exits.clamp(64, 500_000);
    let verdict = cranos_runtime::kernel_guest::evaluate_candidate_exit(
        r.exit_code,
        r.guest_rax,
        &serial,
        hit_limit,
        arena_reclaimed,
    );
    let (passed, marker_seen, failure_reason) = match verdict {
        cranos_runtime::kernel_guest::CandidateGuestVerdict::Passed { marker_seen } => {
            (true, marker_seen, None)
        }
        cranos_runtime::kernel_guest::CandidateGuestVerdict::Failed { reason } => (
            false,
            serial.contains("[CANDIDATE_GUEST_OK]"),
            Some(format_candidate_failure_reason(
                reason,
                r.timed_out,
                elapsed_ms,
                r.exit_code,
                r.guest_rax,
                r.guest_rip,
            )),
        ),
    };
    Ok(CandidateKernelGuestReport {
        passed,
        marker_seen,
        exit_code: r.exit_code,
        guest_rax: r.guest_rax,
        guest_rip: r.guest_rip,
        total_exits: r.total_exits,
        elapsed_ms,
        mem_mib: plan.mem_mib,
        arena_reclaimed,
        serial,
        failure_reason,
    })
}

/// Direct-boots a 64-bit long-mode guest binary inside a disposable upper-arena RAM slice
/// with 4-level identity guest paging, 4-level AMD `NPT`, and full `IOPM`/`MSRPM` isolation.
/// All guest RAM is automatically reclaimed before returning.
pub fn run_guest_64(
    mem_mib: usize,
    load_gpa: u64,
    entry_gpa: u64,
    initial_rsi: u64,
    image: &[u8],
    max_exits: u32,
) -> Result<GuestRunResult, String> {
    unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib,
                load_gpa,
                entry_gpa,
                initial_rdi: 0,
                initial_rsi,
                initial_rsp: 0x000F_F000,
                linux_gdt: false,
                image,
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |_, _| {},
            |_, _| {},
        )
    }
}
