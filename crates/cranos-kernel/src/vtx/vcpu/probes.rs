use crate::mem;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, HardwareVirtBackend,
    VTX_FAULT_PROBE_EXPECTED_IO, VTX_FAULT_PROBE_UNMAPPED_GPA, VTX_LINUX_MAX_RAM_BYTES,
    VTX_LINUX_MIN_RAM_BYTES, VtxLinuxBootPlan,
};
use cranos_runtime::vtx_smp::build_vtx_linux_probe_initramfs;

use super::super::ept::{EptTable, VmArenaGuard};
use super::super::vmx_ops::{
    DEFAULT_VTX_LINUX_CMDLINE, EMBEDDED_LINUX_KERNEL, VTX_LINUX_MAX_BZIMAGE_BYTES,
    VTX_LINUX_MAX_INITRD_BYTES, VTX_PROBE_LOCK, VTX_PROBE_MAX_EXITS, VtxProbeReport, probe,
};

use super::lifecycle::{VtxLinuxBootReport, VtxVcpu};

/// Runs the 64-bit Intel VT-x/EPT guest probe, returning `(http_status, json_body)`.
///
/// On AMD or non-VMX CPUs, returns HTTP `501 Not Implemented` with structured JSON without
/// executing any VMX instruction or raising `#GP`.
pub fn run_vtx_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let report = VtxProbeReport {
            supported: false,
            ok: false,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_out: String::new(),
            vmcall_arg: None,
            halted: false,
            vm_error: None,
            error: Some(format!("Intel VT-x unavailable: {reason}")),
        };
        return ("501 Not Implemented", format_probe_report_json(&report));
    }

    let Some(caps) = probe_info.caps else {
        let report = VtxProbeReport {
            supported: false,
            ok: false,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_out: String::new(),
            vmcall_arg: None,
            halted: false,
            vm_error: None,
            error: Some(String::from(
                "Intel VT-x unavailable: capability snapshot missing",
            )),
        };
        return ("501 Not Implemented", format_probe_report_json(&report));
    };

    let report = match VtxVcpu::new_probe(caps) {
        Ok(mut vcpu) => vcpu.run_probe_loop(VTX_PROBE_MAX_EXITS),
        Err(err) => VtxProbeReport {
            supported: true,
            ok: false,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_out: String::new(),
            vmcall_arg: None,
            halted: false,
            vm_error: None,
            error: Some(err),
        },
    };
    let status = if report.ok {
        "200 OK"
    } else {
        "500 Internal Server Error"
    };
    (status, format_probe_report_json(&report))
}

/// Runs two consecutive on-demand 64-bit Intel VT-x/EPT guests followed by an intentional
/// unmapped-GPA hardware EPT violation fault-containment guest, proving repeatable launch,
/// hardware fault isolation, and 0-byte arena/EPT/VMCS leakage (`POST /vm/vtx_ondemand_guest`).
pub fn run_vtx_ondemand_guest_cycle() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let mut out = serde_json::json!({
            "supported": false,
            "ok": false,
            "error": format!("Intel VT-x unavailable: {reason}"),
            "arena_bytes_after": mem::vm_arena_used_bytes(),
        })
        .to_string();
        out.push('\n');
        return ("501 Not Implemented", out);
    }
    let Some(caps) = probe_info.caps else {
        let mut out = serde_json::json!({
            "supported": false,
            "ok": false,
            "error": "Intel VT-x unavailable: capability snapshot missing",
            "arena_bytes_after": mem::vm_arena_used_bytes(),
        })
        .to_string();
        out.push('\n');
        return ("501 Not Implemented", out);
    };

    let arena_before = mem::vm_arena_used_bytes();
    let (run1, vpid1) = match VtxVcpu::new_probe(caps) {
        Ok(mut vcpu) => {
            let vpid = vcpu.vpid();
            let rep = vcpu.run_probe_loop(VTX_PROBE_MAX_EXITS);
            drop(vcpu);
            (rep, vpid)
        }
        Err(err) => {
            let mut out = serde_json::json!({
                "supported": true,
                "ok": false,
                "error": format!("run1 setup failed: {err}"),
                "arena_bytes_after": mem::vm_arena_used_bytes(),
            })
            .to_string();
            out.push('\n');
            return ("500 Internal Server Error", out);
        }
    };
    let arena_after_run1 = mem::vm_arena_used_bytes();

    let (run2, vpid2) = match VtxVcpu::new_probe(caps) {
        Ok(mut vcpu) => {
            let vpid = vcpu.vpid();
            let rep = vcpu.run_probe_loop(VTX_PROBE_MAX_EXITS);
            drop(vcpu);
            (rep, vpid)
        }
        Err(err) => {
            let mut out = serde_json::json!({
                "supported": true,
                "ok": false,
                "error": format!("run2 setup failed: {err}"),
                "arena_bytes_after": mem::vm_arena_used_bytes(),
            })
            .to_string();
            out.push('\n');
            return ("500 Internal Server Error", out);
        }
    };
    let arena_after_run2 = mem::vm_arena_used_bytes();

    let (fault_rep, vpid_fault) = match VtxVcpu::new_ept_fault_probe(caps) {
        Ok(mut vcpu) => {
            let vpid = vcpu.vpid();
            let rep = vcpu.run_probe_loop(VTX_PROBE_MAX_EXITS);
            drop(vcpu);
            (rep, vpid)
        }
        Err(err) => {
            let mut out = serde_json::json!({
                "supported": true,
                "ok": false,
                "error": format!("fault probe setup failed: {err}"),
                "arena_bytes_after": mem::vm_arena_used_bytes(),
            })
            .to_string();
            out.push('\n');
            return ("500 Internal Server Error", out);
        }
    };
    let arena_after_fault = mem::vm_arena_used_bytes();

    let fault_err = fault_rep.error.as_deref().unwrap_or("");
    let expected_gpa_tag = format!("GPA {:#x}", VTX_FAULT_PROBE_UNMAPPED_GPA);
    let fault_trapped = !fault_rep.ok
        && fault_err.contains("EPT violation")
        && fault_err.contains(&expected_gpa_tag)
        && fault_err.contains("w=true")
        && fault_err.contains("not_present=true")
        && fault_rep.io_out == VTX_FAULT_PROBE_EXPECTED_IO;
    let leaked_bytes = arena_after_fault.saturating_sub(arena_before);
    let ok = run1.ok
        && run2.ok
        && fault_trapped
        && arena_after_run1 == arena_before
        && arena_after_run2 == arena_before
        && leaked_bytes == 0;

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "backend": HardwareVirtBackend::IntelVtxEpt.as_str(),
        "run1_ok": run1.ok,
        "run1_exits": run1.exits,
        "run1_io_out": run1.io_out,
        "run1_vmcall_arg": run1.vmcall_arg,
        "run1_vpid": vpid1,
        "run2_ok": run2.ok,
        "run2_exits": run2.exits,
        "run2_io_out": run2.io_out,
        "run2_vmcall_arg": run2.vmcall_arg,
        "run2_vpid": vpid2,
        "fault_trapped": fault_trapped,
        "fault_gpa": VTX_FAULT_PROBE_UNMAPPED_GPA,
        "fault_io_out": fault_rep.io_out,
        "fault_vpid": vpid_fault,
        "fault_detail": fault_rep.error,
        "arena_bytes_before": arena_before,
        "arena_bytes_after_run1": arena_after_run1,
        "arena_bytes_after_run2": arena_after_run2,
        "arena_bytes_after_fault": arena_after_fault,
        "leaked_bytes": leaked_bytes,
    })
    .to_string();
    out.push('\n');
    let status = if ok {
        "200 OK"
    } else {
        "500 Internal Server Error"
    };
    (status, out)
}

fn format_probe_report_json(report: &VtxProbeReport) -> String {
    let mut out = serde_json::json!({
        "supported": report.supported,
        "ok": report.ok,
        "exits": report.exits,
        "intr_exits": report.intr_exits,
        "cpuid_exits": report.cpuid_exits,
        "io_out": report.io_out,
        "vmcall_arg": report.vmcall_arg,
        "halted": report.halted,
        "vm_error": report.vm_error,
        "error": report.error,
    })
    .to_string();
    out.push('\n');
    out
}

pub(in crate::vtx) fn read_vtx_boot_file(path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    if let Some(esp_rel) = path
        .strip_prefix("esp:")
        .or_else(|| path.strip_prefix("esp0:"))
    {
        crate::fat32::read_file(esp_rel, max_bytes).map_err(|e| format!("fat32 read {path}: {e}"))
    } else if path.contains(':') {
        crate::ext4::read_file_all(path, max_bytes)
    } else {
        crate::fat32::read_file(path, max_bytes).map_err(|e| format!("fat32 read {path}: {e}"))
    }
}

/// Boots a 64-bit Linux `bzImage` guest directly under Intel VT-x + EPT (`POST /vm/vtx_boot_linux`).
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without allocating guest
/// RAM or executing any VMX instruction.
pub fn boot_linux_bzimage_vtx(
    path: &str,
    initrd_path: Option<&str>,
    mem_mib: usize,
    max_exits: u32,
    cmdline: Option<&str>,
) -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let report = VtxLinuxBootReport {
            supported: false,
            ok: false,
            path: String::from(path),
            vpid: 0,
            ept_ad_enabled: false,
            dirty_4k_pages: 0,
            dirty_2m_pages: 0,
            dirty_bytes: 0,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            initrd_bytes: 0,
            virtio_requests_ok: 0,
            virtio_blk_detected: false,
            userspace_reached: false,
            halted: false,
            serial: String::new(),
            vm_error: None,
            error: Some(format!("Intel VT-x unavailable: {reason}")),
            arena_bytes_after: mem::vm_arena_used_bytes(),
        };
        return ("501 Not Implemented", format_linux_report_json(&report));
    }
    let Some(caps) = probe_info.caps else {
        let report = VtxLinuxBootReport {
            supported: false,
            ok: false,
            path: String::from(path),
            vpid: 0,
            ept_ad_enabled: false,
            dirty_4k_pages: 0,
            dirty_2m_pages: 0,
            dirty_bytes: 0,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            initrd_bytes: 0,
            virtio_requests_ok: 0,
            virtio_blk_detected: false,
            userspace_reached: false,
            halted: false,
            serial: String::new(),
            vm_error: None,
            error: Some(String::from(
                "Intel VT-x unavailable: capability snapshot missing",
            )),
            arena_bytes_after: mem::vm_arena_used_bytes(),
        };
        return ("501 Not Implemented", format_linux_report_json(&report));
    };

    let err_reply = |http: &'static str, msg: String| {
        let report = VtxLinuxBootReport {
            supported: true,
            ok: false,
            path: String::from(path),
            vpid: 0,
            ept_ad_enabled: false,
            dirty_4k_pages: 0,
            dirty_2m_pages: 0,
            dirty_bytes: 0,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            initrd_bytes: 0,
            virtio_requests_ok: 0,
            virtio_blk_detected: false,
            userspace_reached: false,
            halted: false,
            serial: String::new(),
            vm_error: None,
            error: Some(msg),
            arena_bytes_after: mem::vm_arena_used_bytes(),
        };
        (http, format_linux_report_json(&report))
    };

    let owned_bzimage: Vec<u8>;
    let bzimage: &[u8] = if path == guest_kernel::OWN {
        if EMBEDDED_LINUX_KERNEL.is_empty() {
            return err_reply(
                "422 Unprocessable Entity",
                String::from(guest_kernel::MISSING),
            );
        }
        EMBEDDED_LINUX_KERNEL
    } else {
        owned_bzimage = match read_vtx_boot_file(path, VTX_LINUX_MAX_BZIMAGE_BYTES) {
            Ok(bytes) => bytes,
            Err(err) => return err_reply("422 Unprocessable Entity", err),
        };
        &owned_bzimage
    };

    let initrd = match initrd_path {
        Some("none") => Vec::new(),
        Some("builtin" | "") | None => build_vtx_linux_probe_initramfs(),
        Some(p) => match read_vtx_boot_file(p, VTX_LINUX_MAX_INITRD_BYTES) {
            Ok(bytes) => bytes,
            Err(err) => return err_reply("422 Unprocessable Entity", err),
        },
    };

    let cmdline_text =
        match guest_kernel::command_line(path, cmdline.unwrap_or(DEFAULT_VTX_LINUX_CMDLINE)) {
            Ok(line) => line,
            Err(err) => return err_reply("422 Unprocessable Entity", err),
        };

    let requested_bytes = mem_mib
        .saturating_mul(1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(bzimage, initrd.len(), &cmdline_text, requested_bytes) {
        Ok(p) => p,
        Err(err) => {
            return err_reply(
                "422 Unprocessable Entity",
                format!("invalid Linux bzImage boot plan: {err:?}"),
            );
        }
    };

    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => return err_reply("503 Service Unavailable", err),
    };
    if let Err(err) =
        plan.write_into_guest_ram(arena.as_mut_slice(), bzimage, &initrd, &cmdline_text)
    {
        return err_reply(
            "422 Unprocessable Entity",
            format!("failed to populate VT-x Linux guest RAM: {err:?}"),
        );
    }

    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: arena.phys_addr(),
            size: plan.ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return err_reply(
                "500 Internal Server Error",
                format!("failed to build VT-x Linux EPT plan: {err:?}"),
            );
        }
    };
    let ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => return err_reply("500 Internal Server Error", err),
    };

    let clamped_exits = max_exits.clamp(64, 4_000_000);
    let mut report = match VtxVcpu::new_linux(caps, ept, arena, &plan) {
        Ok(mut vcpu) => vcpu.run_linux_loop(path, initrd.len(), clamped_exits),
        Err(err) => return err_reply("500 Internal Server Error", err),
    };
    // `vcpu` (and its `VmArenaGuard`) has already dropped before this line.
    report.arena_bytes_after = mem::vm_arena_used_bytes();
    let status = if report.ok {
        "200 OK"
    } else {
        "500 Internal Server Error"
    };
    (status, format_linux_report_json(&report))
}

fn format_linux_report_json(report: &VtxLinuxBootReport) -> String {
    let mut out = serde_json::json!({
        "supported": report.supported,
        "ok": report.ok,
        "path": report.path,
        "vpid": report.vpid,
        "ept_ad_enabled": report.ept_ad_enabled,
        "dirty_4k_pages": report.dirty_4k_pages,
        "dirty_2m_pages": report.dirty_2m_pages,
        "dirty_bytes": report.dirty_bytes,
        "exits": report.exits,
        "intr_exits": report.intr_exits,
        "cpuid_exits": report.cpuid_exits,
        "io_exits": report.io_exits,
        "msr_exits": report.msr_exits,
        "initrd_bytes": report.initrd_bytes,
        "virtio_requests_ok": report.virtio_requests_ok,
        "virtio_blk_detected": report.virtio_blk_detected,
        "userspace_reached": report.userspace_reached,
        "halted": report.halted,
        "serial_len": report.serial.len(),
        "serial": report.serial,
        "vm_error": report.vm_error,
        "error": report.error,
        "arena_bytes_after": report.arena_bytes_after,
    })
    .to_string();
    out.push('\n');
    out
}
