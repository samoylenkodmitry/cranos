use alloc::string::String;
use alloc::vec::Vec;

use crate::mem;
use cranos_runtime::guest::Window;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_workspace_decode_err;

use super::super::hw::{GuestRunResult, VmExecOutput};
use super::workspace_exec::workspace_job_with_blk_and_volumes;

#[allow(clippy::too_many_arguments)]
pub async fn workspace_job_with_volumes(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
    builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
) -> Result<VmExecOutput, String> {
    workspace_job_with_blk_and_volumes(
        kernel_path,
        initrd_path,
        blk_ro_path,
        None,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        window,
        None,
        None,
        1,
        None,
        None,
        None,
        None,
        builder_cache,
        builder_toolchain,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn workspace_job(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
) -> Result<VmExecOutput, String> {
    workspace_job_ex(
        kernel_path,
        initrd_path,
        blk_ro_path,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        window,
        None,
        None,
        1,
        None,
        None,
        None,
        None,
    )
    .await
}

pub(in crate::svm) fn workspace_files(
    ws_disk: &[u8],
    res: &GuestRunResult,
    label: Option<&str>,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    if res.captured_snapshot_us > 0 && res.shutdown == Some(0) {
        return Ok(alloc::vec![(
            String::from(".vm_status.txt"),
            b"0\n".to_vec()
        )]);
    }
    match res.exhausted {
        Some(stop) => Err(stop.reason(label, crate::cpu::tsc_hz())),
        None if label.is_some() => cranos_runtime::builder::decode_application(ws_disk, res.shutdown),
        None => cranos_runtime::builder::decode_output(ws_disk, res.shutdown),
    }
    .map_err(|e| {
        let serial_s = res.serial_out.len().saturating_sub(512);
        let serial_tail = alloc::string::String::from_utf8_lossy(&res.serial_out[serial_s..]);
        let trimmed_serial = serial_tail.trim();
        crate::kprintln!(
            "[guest-vm] decode_output err='{e}' exit={:#x} info1={:#x} info2={:#x} rip={:#x} exits={} serial_tail='{}'",
            res.exit_code,
            res.exit_info1,
            res.exit_info2,
            res.guest_rip,
            res.total_exits,
            serial_tail.trim_end(),
        );
        // The desktop shows the first line to the user of an application.
        if label.is_some() {
            return e;
        }
        let arena_after = mem::vm_arena_used_bytes();
        format_workspace_decode_err(e, arena_after, trimmed_serial)
    })
}

#[allow(clippy::too_many_arguments)]
pub(in crate::svm) async fn workspace_job_ex(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
    venus_lease: Option<crate::gpu_bridge::VenusClientLease>,
    direct_gpu_hw: Option<(crate::iommu::IommuInfo, Vec<crate::iommu::PciFuncInfo>)>,
    requested_vcpus: u8,
    linux_affinity: Option<u8>,
    smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    capture_command: Option<&str>,
    label: Option<&str>,
) -> Result<VmExecOutput, String> {
    workspace_job_with_blk(
        kernel_path,
        initrd_path,
        blk_ro_path,
        None,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        window,
        venus_lease,
        direct_gpu_hw,
        requested_vcpus,
        linux_affinity,
        smp_snapshot_capture,
        capture_command,
        label,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(in crate::svm) async fn workspace_job_with_blk(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    preopened_blk_ro: Option<crate::svm_mmio::GuestDiskFile>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    window: Option<Window>,
    venus_lease: Option<crate::gpu_bridge::VenusClientLease>,
    direct_gpu_hw: Option<(crate::iommu::IommuInfo, Vec<crate::iommu::PciFuncInfo>)>,
    requested_vcpus: u8,
    linux_affinity: Option<u8>,
    smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    capture_command: Option<&str>,
    label: Option<&str>,
) -> Result<VmExecOutput, String> {
    workspace_job_with_blk_and_volumes(
        kernel_path,
        initrd_path,
        blk_ro_path,
        preopened_blk_ro,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        window,
        venus_lease,
        direct_gpu_hw,
        requested_vcpus,
        linux_affinity,
        smp_snapshot_capture,
        capture_command,
        label,
        None,
        None,
    )
    .await
}
