use alloc::string::String;

use cranos_runtime::builder::{BuildBackend, BuildExecution, NativeBuildSpec};

use crate::svm;

#[cfg(feature = "wgpu-custom")]
use super::super::registry::native_unavailable_error;
use super::super::registry::{ActiveLinuxBuilderGuard, WorkspaceRequest, from_linux_vm};
use super::compile::compile_native_units;
use super::link::link_native_build;
use super::prepare::prepare_native_build;

async fn run_native_workspace(
    files: &[(&str, &[u8])],
    spec: NativeBuildSpec,
) -> Result<BuildExecution, String> {
    let prepared = prepare_native_build(files, &spec).await?;
    let compiled = compile_native_units(prepared, &spec).await?;
    link_native_build(compiled, &spec).await
}

pub async fn run_workspace(req: WorkspaceRequest<'_>) -> Result<BuildExecution, String> {
    req.backend
        .validate_mode(req.surface.is_some())
        .map_err(String::from)?;
    match req.backend {
        BuildBackend::LinuxGuest => {
            let _guard = ActiveLinuxBuilderGuard::enter();
            let (cache_disk, toolchain_disk) = if req.surface.is_none() {
                let att = crate::builder_volumes::open_attachments_async(
                    req.linux.cache_blk,
                    req.linux.toolchain_blk,
                )
                .await?;
                (att.cache, att.toolchain)
            } else {
                (None, None)
            };
            if svm::is_supported() {
                svm::workspace_job_with_volumes(
                    req.linux.kernel,
                    req.linux.initrd,
                    req.linux.blk,
                    req.linux.mem_mib,
                    req.linux.disk_mib,
                    req.linux.max_exits,
                    req.files,
                    req.surface,
                    cache_disk,
                    toolchain_disk,
                )
                .await
                .map(from_linux_vm)
            } else if crate::vtx::is_supported() && req.surface.is_none() {
                crate::vtx::exec_workspace_in_linux_vm_with_volumes(
                    req.linux.kernel,
                    req.linux.initrd,
                    req.linux.blk,
                    req.linux.mem_mib,
                    req.linux.disk_mib,
                    req.linux.max_exits,
                    req.files,
                    cache_disk,
                    toolchain_disk,
                )
                .map(from_linux_vm)
            } else {
                Err(String::from("no hardware virtualization backend available"))
            }
        }
        BuildBackend::NativeProcess => run_native_workspace(req.files, req.native).await,
    }
}

#[cfg(feature = "wgpu-custom")]
pub fn run_workspace_sync(req: WorkspaceRequest<'_>) -> Result<BuildExecution, String> {
    req.backend
        .validate_mode(req.surface.is_some())
        .map_err(String::from)?;
    match req.backend {
        BuildBackend::LinuxGuest => {
            let _guard = ActiveLinuxBuilderGuard::enter();
            let (cache_disk, toolchain_disk) = if req.surface.is_none() {
                let att = crate::builder_volumes::open_attachments_sync(
                    req.linux.cache_blk,
                    req.linux.toolchain_blk,
                )?;
                (att.cache, att.toolchain)
            } else {
                (None, None)
            };
            if svm::is_supported() {
                svm::exec_workspace_in_linux_vm_with_volumes(
                    req.linux.kernel,
                    req.linux.initrd,
                    req.linux.blk,
                    req.linux.mem_mib,
                    req.linux.disk_mib,
                    req.linux.max_exits,
                    req.files,
                    cache_disk,
                    toolchain_disk,
                )
                .map(from_linux_vm)
            } else if crate::vtx::is_supported() {
                crate::vtx::exec_workspace_in_linux_vm_with_volumes(
                    req.linux.kernel,
                    req.linux.initrd,
                    req.linux.blk,
                    req.linux.mem_mib,
                    req.linux.disk_mib,
                    req.linux.max_exits,
                    req.files,
                    cache_disk,
                    toolchain_disk,
                )
                .map(from_linux_vm)
            } else {
                Err(String::from("no hardware virtualization backend available"))
            }
        }
        BuildBackend::NativeProcess => Err(native_unavailable_error()),
    }
}
