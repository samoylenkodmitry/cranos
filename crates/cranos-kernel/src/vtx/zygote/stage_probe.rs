use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, VTX_LINUX_MAX_RAM_BYTES,
    VTX_LINUX_MIN_RAM_BYTES, VmcsField, VmxCapabilities, VtxLinuxBootPlan,
};
use cranos_runtime::vtx_virtio::{VTX_VIRTIO_GSI, VtxVirtioBlk, build_vtx_virtio_probe_disk};
use cranos_runtime::vtx_zygote::{
    VTX_ZYGOTE_BUF_VA, VTX_ZYGOTE_CHECKPOINT_BANNER, VTX_ZYGOTE_CLONE_A_ID, VTX_ZYGOTE_CLONE_B_ID,
    VTX_ZYGOTE_SENTINEL, VTX_ZYGOTE_VMCALL_DONE, VTX_ZYGOTE_VMCALL_READY, VtxZygoteCloneOutcome,
    VtxZygoteDecodedParts, VtxZygoteIsolationVerdict, VtxZygoteSnapshot,
    build_vtx_zygote_initramfs,
};

use super::super::ept::{EptTable, GuestRamBacking, VmArenaGuard};
use super::super::vcpu::VtxVcpu;
use super::super::vmx_ops::{
    DEFAULT_VTX_LINUX_CMDLINE, EMBEDDED_LINUX_KERNEL, GuestSyscallMsrGuard, ShadowMsrMap,
    VTX_LINUX_VIRTIO_MMIO_GPA, VTX_PROBE_LOCK, ZygoteStageConfig, format_vtx_probe_err_fields,
    probe, vmread,
};

use super::stage_vcpu::read_arena_u64;

fn run_zygote_clone(
    caps: VmxCapabilities,
    snap: &VtxZygoteSnapshot,
    parts: &VtxZygoteDecodedParts,
    base_ram_hpa: u64,
    base_ram_bytes: usize,
    clone_id: u32,
) -> Result<VtxZygoteCloneOutcome, String> {
    let t0 = cpu::now_nanos();
    let mut clone_vcpu =
        VtxVcpu::from_snapshot_cow(caps, &parts.vcpu, base_ram_hpa, base_ram_bytes)?;
    clone_vcpu.enable_linux_preemption_timer()?;
    clone_vcpu.regs.rax = u64::from(clone_id);

    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    bus.restore_snapshot(&parts.device_bus)
        .map_err(|err| format!("clone {clone_id:#x} device bus restore failed: {err:?}"))?;
    bus.restore_pic_uart_extended_state(snap.pic_uart_ext);

    let mut virtio_blk = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    virtio_blk
        .restore_snapshot(&parts.virtio_blk)
        .map_err(|err| format!("clone {clone_id:#x} virtio restore failed: {err:?}"))?;

    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    syscall_msrs.import_guest(snap.syscall_msrs);
    let mut shadow_msrs = ShadowMsrMap::from_slice(&snap.shadow_msrs);

    let stage = clone_vcpu.run_linux_zygote_stage(
        &mut bus,
        &mut virtio_blk,
        &mut syscall_msrs,
        &mut shadow_msrs,
        ZygoteStageConfig {
            stop_vmcall: VTX_ZYGOTE_VMCALL_DONE,
            allow_cow: true,
            max_exits: 50_000,
        },
    );
    let resume_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
    let vpid = clone_vcpu.vpid();
    let cow_pages = clone_vcpu.cow_pages.len();
    let serial_out = String::from_utf8_lossy(bus.serial_bytes()).into_owned();
    drop(clone_vcpu);

    if let Some(err) = stage.error {
        return Err(format!(
            "clone {clone_id:#x} failed ({err}); serial={serial_out:?}"
        ));
    }
    if !stage.stopped_at_vmcall {
        return Err(format!(
            "clone {clone_id:#x} did not reach DONE VMCALL in {} exits; serial={serial_out:?}",
            stage.exits
        ));
    }
    let args = stage
        .vmcall_args
        .ok_or_else(|| format!("clone {clone_id:#x} missing DONE VMCALL args"))?;

    Ok(VtxZygoteCloneOutcome {
        clone_id,
        vpid,
        done_cpl: stage.vmcall_cpl,
        reported_clone_id: args.arg0,
        reported_mutated: args.arg1,
        observed_before: args.arg2,
        resume_us,
        exits: stage.exits,
        cow_pages,
        serial_out,
    })
}

/// Runs the live Ring-3 Linux 6.18.65 zygote checkpoint -> `CRNVTXZ1` snapshot -> dual-clone
/// EPT CoW warm-resume isolation proof (`POST /vm/vtx_zygote_probe`).
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_zygote_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_zygote_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_zygote_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_zygote_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }

    let initrd = build_vtx_zygote_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return (
                    "422 Unprocessable Entity",
                    format_zygote_probe_err(true, err),
                );
            }
        };
    let requested_bytes = (128usize * 1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        requested_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_zygote_probe_err(true, format!("invalid zygote Linux boot plan: {err:?}")),
            );
        }
    };

    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_zygote_probe_err(true, err),
            );
        }
    };
    if let Err(err) = plan.write_into_guest_ram(
        arena.as_mut_slice(),
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
    ) {
        drop(arena);
        return (
            "422 Unprocessable Entity",
            format_zygote_probe_err(true, format!("populate zygote Linux RAM failed: {err:?}")),
        );
    }

    let base_ram_hpa = arena.phys_addr();
    let base_ram_bytes = plan.ram_bytes;
    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: base_ram_hpa,
            size: base_ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, format!("build zygote EPT plan failed: {err:?}")),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };

    // Stage 1: Cold-boot Linux 6.18.65 once to Ring-3 `/init` zygote checkpoint `VMCALL`.
    let boot_t0 = cpu::now_nanos();
    let mut base_vcpu = match VtxVcpu::new_linux_with_backing(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        &plan,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };
    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    let mut virtio_blk = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut shadow_msrs = ShadowMsrMap::new();

    let boot_stage = base_vcpu.run_linux_zygote_stage(
        &mut bus,
        &mut virtio_blk,
        &mut syscall_msrs,
        &mut shadow_msrs,
        ZygoteStageConfig {
            stop_vmcall: VTX_ZYGOTE_VMCALL_READY,
            allow_cow: false,
            max_exits: 200_000,
        },
    );
    let boot_to_checkpoint_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    let boot_serial = String::from_utf8_lossy(bus.serial_bytes()).into_owned();

    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_zygote_probe_err(
                true,
                format!(
                    "base zygote boot failed ({err}); serial_tail={:?}",
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    if !boot_stage.stopped_at_vmcall {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_zygote_probe_err(
                true,
                format!(
                    "base zygote did not reach READY VMCALL in {} exits; serial_tail={:?}",
                    boot_stage.exits,
                    &boot_serial[boot_serial.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    let Some(ready_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_zygote_probe_err(true, String::from("missing READY VMCALL args")),
        );
    };
    let checkpoint_cpl = boot_stage.vmcall_cpl;
    let checkpoint_buf_va = ready_args.arg0;
    let checkpoint_sentinel = ready_args.arg1;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(checkpoint_buf_gpa) =
        base_vcpu.translate_guest_gva_to_gpa(guest_cr3, checkpoint_buf_va)
    else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_zygote_probe_err(
                true,
                format!(
                    "failed to translate Ring-3 buf VA {checkpoint_buf_va:#x} under CR3 {guest_cr3:#x}"
                ),
            ),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };
    // Exit VMX cleanly on base vCPU before launching CoW clones on Core 0.
    drop(base_vcpu);

    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: vcpu_snap.encode(),
        device_bus_blob: bus.capture_snapshot().encode(),
        pic_uart_ext: bus.pic_uart_extended_state(),
        virtio_blk_blob: virtio_blk.capture_snapshot().encode(),
        syscall_msrs: syscall_msrs.export_guest(),
        shadow_msrs: shadow_msrs.into_vec(),
        checkpoint_buf_va,
        checkpoint_buf_gpa,
        checkpoint_sentinel,
        checkpoint_cpl,
    };
    let encoded_snap = zygote_snap.encode();
    let decoded_snap = match VtxZygoteSnapshot::decode(&encoded_snap) {
        Ok(s) => s,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, format!("CRNVTXZ1 decode failed: {err:?}")),
            );
        }
    };
    let decoded_parts = match decoded_snap.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, format!("CRNVTXZ1 sub-blob verify failed: {err:?}")),
            );
        }
    };
    let snapshot_crc_ok = decoded_snap == zygote_snap;
    let base_sentinel_initial = read_arena_u64(&arena, checkpoint_buf_gpa).unwrap_or(0);

    // Stage 2: Fork & resume Clone A directly in Ring-3 Linux userspace over read-only CoW EPT.
    let clone_a = match run_zygote_clone(
        caps,
        &decoded_snap,
        &decoded_parts,
        base_ram_hpa,
        base_ram_bytes,
        VTX_ZYGOTE_CLONE_A_ID,
    ) {
        Ok(o) => o,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };
    let base_sentinel_after_a = read_arena_u64(&arena, checkpoint_buf_gpa).unwrap_or(0);

    // Stage 3: Fork & resume Clone B from the exact same untouched base snapshot & RAM.
    let clone_b = match run_zygote_clone(
        caps,
        &decoded_snap,
        &decoded_parts,
        base_ram_hpa,
        base_ram_bytes,
        VTX_ZYGOTE_CLONE_B_ID,
    ) {
        Ok(o) => o,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_zygote_probe_err(true, err),
            );
        }
    };
    let base_sentinel_after_b = read_arena_u64(&arena, checkpoint_buf_gpa).unwrap_or(0);

    // Release 128 MiB VM arena completely before reporting `arena_bytes_after`.
    drop(arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let verdict = VtxZygoteIsolationVerdict::evaluate(
        VTX_ZYGOTE_SENTINEL,
        base_vpid,
        base_sentinel_after_a,
        base_sentinel_after_b,
        &clone_a,
        &clone_b,
    );
    let checkpoint_banner_seen = boot_serial.contains(VTX_ZYGOTE_CHECKPOINT_BANNER.trim_end());
    let ok = snapshot_crc_ok
        && checkpoint_cpl == 3
        && checkpoint_buf_va == VTX_ZYGOTE_BUF_VA
        && checkpoint_sentinel == VTX_ZYGOTE_SENTINEL
        && base_sentinel_initial == VTX_ZYGOTE_SENTINEL
        && checkpoint_banner_seen
        && verdict.all_passed
        && arena_bytes_after == 0;
    let error = if ok {
        None
    } else {
        Some(format!(
            "zygote isolation assertion failed: crc={snapshot_crc_ok} cpl={checkpoint_cpl} banner={checkpoint_banner_seen} verdict={verdict:?} arena_after={arena_bytes_after}"
        ))
    };

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "boot_exits": boot_stage.exits,
        "boot_to_checkpoint_us": boot_to_checkpoint_us,
        "checkpoint_cpl": checkpoint_cpl,
        "checkpoint_buf_va": checkpoint_buf_va,
        "checkpoint_buf_gpa": checkpoint_buf_gpa,
        "checkpoint_sentinel": checkpoint_sentinel,
        "checkpoint_banner_seen": checkpoint_banner_seen,
        "base_vpid": base_vpid,
        "snapshot_bytes": encoded_snap.len(),
        "snapshot_crc_ok": snapshot_crc_ok,
        "clone_a_vpid": clone_a.vpid,
        "clone_a_cpl": clone_a.done_cpl,
        "clone_a_resume_us": clone_a.resume_us,
        "clone_a_exits": clone_a.exits,
        "clone_a_cow_pages": clone_a.cow_pages,
        "clone_a_mutated": clone_a.reported_mutated,
        "clone_a_serial": clone_a.serial_out,
        "clone_b_vpid": clone_b.vpid,
        "clone_b_cpl": clone_b.done_cpl,
        "clone_b_resume_us": clone_b.resume_us,
        "clone_b_exits": clone_b.exits,
        "clone_b_cow_pages": clone_b.cow_pages,
        "clone_b_observed_before": clone_b.observed_before,
        "clone_b_mutated": clone_b.reported_mutated,
        "clone_b_serial": clone_b.serial_out,
        "base_sentinel_preserved": verdict.base_sentinel_preserved,
        "clone_b_observed_base_sentinel": verdict.clone_b_observed_base_sentinel,
        "clone_a_isolated_from_b": verdict.clone_a_isolated_from_b,
        "distinct_vpids": verdict.distinct_vpids,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
    })
    .to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_zygote_probe_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "snapshot_crc_ok",
            "base_sentinel_preserved",
            "clone_b_observed_base_sentinel",
            "clone_a_isolated_from_b",
        ],
        &error,
    )
}
