use alloc::string::String;
use alloc::vec::Vec;

use super::super::hw::VmExecOutput;
use super::super::services::workspace_job;
#[cfg(feature = "wgpu-custom")]
use super::super::services::workspace_job_with_volumes;

pub(in crate::svm) fn pack_crws_disk(
    files: &[(&str, &[u8])],
    disk: &mut [u8],
) -> Result<(), String> {
    cranos_runtime::builder::pack_workspace_into(files, disk)
        .map(|_| ())
        .map_err(String::from)
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "wgpu-custom")]
pub fn exec_workspace_in_linux_vm_with_volumes(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
) -> Result<VmExecOutput, String> {
    crate::input::clear_live_cancel();
    cranos_runtime::drive(
        workspace_job_with_volumes(
            kernel_path,
            initrd_path,
            blk_ro_path,
            mem_mib,
            disk_mib,
            max_exits,
            files,
            None,
            builder_cache,
            builder_toolchain,
        ),
        || {
            crate::fb::pump_live_without_net();
            crate::input::poll_serial();
            if crate::input::take_live_cancel() {
                Err(Err(String::from("workspace cancelled")))
            } else {
                Ok(())
            }
        },
    )
}

/// Boots a disposable AMD `SVM` Linux micro-VM with a read-write `CRWS0001` workspace block disk
/// at `0xD000_2000` (IRQ 6), passes `files` into `/work`, executes `/work/.cmd.sh`, collects
/// files written to `/work/out`, and reclaims 100% of guest RAM on return.
#[expect(dead_code)]
pub fn exec_workspace_in_linux_vm(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
) -> Result<VmExecOutput, String> {
    crate::input::clear_live_cancel();
    cranos_runtime::drive(
        workspace_job(
            kernel_path,
            initrd_path,
            blk_ro_path,
            mem_mib,
            disk_mib,
            max_exits,
            files,
            None,
        ),
        || {
            crate::fb::pump_live_without_net();
            crate::input::poll_serial();
            if crate::input::take_live_cancel() {
                Err(Err(String::from("workspace cancelled")))
            } else {
                Ok(())
            }
        },
    )
}

pub(super) fn application_result(
    target: &cranos_runtime::linux_app::Entry,
    out_files: &[(String, Vec<u8>)],
    exit_code: u64,
    total_exits: u32,
    serial_out: &[u8],
) -> Result<(), String> {
    let status = out_files.iter().find(|(path, _)| path == ".vm_status.txt");
    let ok_status = status.is_some_and(|(_, bytes)| bytes.trim_ascii() == b"0");
    if !ok_status {
        let status_txt = status
            .map(|(_, b)| String::from_utf8_lossy(b.trim_ascii()).into_owned())
            .unwrap_or_else(|| String::from("missing"));
        let vm_log = cranos_runtime::builder::log_tail(out_files).unwrap_or_default();
        let serial_s = serial_out.len().saturating_sub(512);
        let serial_tail = String::from_utf8_lossy(&serial_out[serial_s..]);
        crate::kprintln!(
            "[guest-app] label='{}' status={} exits={} exit={:#x} vm_log='{}' serial_tail='{}'",
            target.label,
            status_txt,
            total_exits,
            exit_code,
            vm_log.trim_end(),
            serial_tail.trim_end(),
        );
        if let Some(reason) = cranos_runtime::builder::application_failure(&target.label, out_files)
        {
            return Err(reason);
        }
        if target.has_persistent_home() {
            return Err("Linux session stopped. Check the home volume and guest image.".into());
        }
    }
    Ok(())
}
