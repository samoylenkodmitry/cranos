use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::guest::Window;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    build_guest_launch_scripts, with_app_snap_key,
};

use super::super::services::workspace_job_with_blk;
use super::installed_leases::OpenHandoff;
use super::workspace::application_result;

pub(super) struct ColdLaunchArgs<'a, L> {
    pub(super) target: &'a cranos_runtime::linux_app::Entry,
    pub(super) id: cranos_runtime::surface::Binding,
    pub(super) handoff: Option<&'a OpenHandoff>,
    pub(super) open_path_arg: Option<&'a str>,
    pub(super) ephemeral: bool,
    pub(super) app_key: String,
    pub(super) allow_app_snap: bool,
    pub(super) is_zygote: bool,
    pub(super) is_group: bool,
    pub(super) saves: bool,
    pub(super) common: bool,
    pub(super) is_gpu_heavy: bool,
    pub(super) guest_kernel: &'a str,
    pub(super) guest_mem_mib: usize,
    pub(super) disk_mib: usize,
    pub(super) requested_vcpus: u8,
    pub(super) prior_vcpus: u8,
    pub(super) clone_mem: Option<cranos_runtime::linux_base::CloneMemoryLimit>,
    pub(super) snapshot_image: Option<cranos_runtime::vm_snapshot::SnapshotImage>,
    pub(super) opened_blk_ro: Option<crate::svm_mmio::GuestDiskFile>,
    pub(super) venus_lease: Option<crate::gpu_bridge::VenusClientLease>,
    pub(super) direct_gpu_hw: Option<(crate::iommu::IommuInfo, Vec<crate::iommu::PciFuncInfo>)>,
    pub(super) direct_gpu_lease: Option<L>,
}

pub(super) async fn launch_installed_cold<L>(args: ColdLaunchArgs<'_, L>) -> Result<(), String> {
    let ColdLaunchArgs {
        target,
        id,
        handoff,
        open_path_arg,
        ephemeral,
        app_key,
        allow_app_snap,
        is_zygote,
        is_group,
        saves,
        common,
        is_gpu_heavy,
        guest_kernel,
        guest_mem_mib,
        disk_mib,
        requested_vcpus,
        prior_vcpus,
        clone_mem,
        snapshot_image,
        opened_blk_ro,
        venus_lease,
        direct_gpu_hw,
        direct_gpu_lease,
    } = args;

    if !ephemeral && (target.has_persistent_home() || (!allow_app_snap && !is_zygote)) {
        with_app_snap_key(&app_key, |k| {
            let _ = crate::vm_snapshot_host::delete_snapshot(k);
        });
        let _ = crate::vm_snapshot_store::forget(&app_key).await;
    }
    let mut raw_script =
        crate::local_time::zone().guest_script(target.script_with_open_file(open_path_arg));
    if let Some(limit) = clone_mem {
        raw_script = cranos_runtime::linux_base::prepend_memory_limit_script(raw_script, limit);
        match limit {
            cranos_runtime::linux_base::CloneMemoryLimit::Capped {
                limit_mib,
                common_mem_mib,
            } => {
                crate::kprintln!(
                    "[linux-base] '{}' memory limit {} MiB (common={} MiB)",
                    target.label,
                    limit_mib,
                    common_mem_mib,
                );
            }
            cranos_runtime::linux_base::CloneMemoryLimit::ClampedToCommon {
                requested_mib,
                common_mem_mib,
            } => {
                crate::kprintln!(
                    "[linux-base] '{}' requested {} MiB clamped to common Linux ceiling {} MiB",
                    target.label,
                    requested_mib,
                    common_mem_mib,
                );
            }
            cranos_runtime::linux_base::CloneMemoryLimit::Automatic { .. } => {}
        }
    }
    let needs_live_snap = direct_gpu_hw.is_none()
        && target.program() != "zygote"
        && target.program() != "pkgbuilder"
        && target.render != Some(cranos_runtime::render::Backend::DirectGpu)
        && !target.vrbus;
    let ctl_apps = if needs_live_snap {
        crate::app_registry::programs_for_image(target.image()).await
    } else {
        Vec::new()
    };
    let (script, live_snap_script, capture_command) = build_guest_launch_scripts(
        &raw_script,
        common,
        needs_live_snap,
        needs_live_snap.then(|| ctl_apps.iter().map(|(p, _)| p.as_str())),
        is_group,
    );
    let mut ws_files: Vec<(&str, &[u8])> = Vec::with_capacity(2);
    ws_files.push((
        ".cmd.sh",
        live_snap_script.as_deref().unwrap_or(&script).as_bytes(),
    ));
    if let Some(OpenHandoff::CopiedFile(rel, bytes)) = handoff {
        ws_files.push((rel, bytes));
    }
    let smp_snap_cfg = snapshot_image
        .filter(|_| saves && !target.vrbus && target.program() != "pkgbuilder")
        .map(|image| crate::svm_smp::SmpSnapshotCaptureCfg {
            app_key,
            image,
            copies: allow_app_snap,
        });
    let res = workspace_job_with_blk(
        guest_kernel,
        "/EFI/cranos/CRANOSBL.CPO",
        Some(&target.disk()),
        opened_blk_ro,
        guest_mem_mib,
        disk_mib,
        if is_gpu_heavy { 20_000_000 } else { 6_000_000 },
        &ws_files,
        Some(Window::Application(id, target.render, target.home)),
        venus_lease,
        direct_gpu_hw,
        requested_vcpus,
        common.then_some(prior_vcpus),
        smp_snap_cfg,
        capture_command.as_deref(),
        Some(&target.label),
    )
    .await;
    drop(direct_gpu_lease);
    let result = res?;
    application_result(
        target,
        &result.out_files,
        result.exit_code,
        result.total_exits,
        &result.serial_out,
    )
}
