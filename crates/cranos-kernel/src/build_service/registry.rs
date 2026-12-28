use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use cranos_runtime::builder::{
    BackendStatus, BuildBackend, BuildExecution, Builds, NativeBuildSpec, NativeToolRole,
    format_backends_report,
};
use cranos_runtime::builder_volumes::{BuilderStatusView, write_builder_status_json_into};
use cranos_runtime::guest::Window;
use cranos_runtime::kernel_driver_build_intents_hotpath::format_native_unavailable_err;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::write_linux_vm_metrics_into;
use cranos_runtime::kernel_zim_config_hotpath::{
    format_linux_serial_into, write_pinned_builds_report,
};

use crate::mem;
use crate::svm::{self, VmExecOutput};
use crate::toolchain;

pub const DEFAULT_LINUX_KERNEL: &str = cranos_runtime::guest_kernel::OWN;
pub const DEFAULT_LINUX_INITRD: &str = "/EFI/cranos/CRANOSBL.CPO";
pub const DEFAULT_LINUX_BLK: &str = "vol0:/cranos/slotb_builder.img";
pub const DEFAULT_LINUX_MEM_MIB: usize = 768;
pub const DEFAULT_LINUX_DISK_MIB: usize = 8;
pub const DEFAULT_LINUX_MAX_EXITS: u32 = 6_000_000;

static BUILDS: Mutex<Builds> = Mutex::new(Builds::new());
static ACTIVE_LINUX_BUILDERS: AtomicUsize = AtomicUsize::new(0);
static LINUX_GUEST_BOOTS: AtomicU64 = AtomicU64::new(0);

pub(super) struct ActiveLinuxBuilderGuard;

impl ActiveLinuxBuilderGuard {
    pub(super) fn enter() -> Self {
        ACTIVE_LINUX_BUILDERS.fetch_add(1, Ordering::AcqRel);
        LINUX_GUEST_BOOTS.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for ActiveLinuxBuilderGuard {
    fn drop(&mut self) {
        ACTIVE_LINUX_BUILDERS.fetch_sub(1, Ordering::AcqRel);
    }
}

// Returns the number of ephemeral Linux builder guests currently executing.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn active_linux_builders() -> usize {
    ACTIVE_LINUX_BUILDERS.load(Ordering::Acquire)
}

// Returns the cumulative number of ephemeral Linux builder guest VMs booted since power-on.
pub fn linux_guest_boots() -> u64 {
    LINUX_GUEST_BOOTS.load(Ordering::Acquire)
}

// Returns the active hardware virtualization backend name for ephemeral Linux builder guests.
pub fn active_linux_guest_backend() -> Option<&'static str> {
    if svm::is_supported() {
        Some("svm")
    } else if crate::vtx::is_supported() {
        Some("vtx")
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LinuxGuestConfig<'a> {
    pub kernel: &'a str,
    pub initrd: &'a str,
    pub blk: Option<&'a str>,
    pub cache_blk: Option<&'a str>,
    pub toolchain_blk: Option<&'a str>,
    pub mem_mib: usize,
    pub disk_mib: usize,
    pub max_exits: u32,
}

impl Default for LinuxGuestConfig<'static> {
    fn default() -> Self {
        Self {
            kernel: DEFAULT_LINUX_KERNEL,
            initrd: DEFAULT_LINUX_INITRD,
            blk: Some(DEFAULT_LINUX_BLK),
            cache_blk: None,
            toolchain_blk: None,
            mem_mib: DEFAULT_LINUX_MEM_MIB,
            disk_mib: DEFAULT_LINUX_DISK_MIB,
            max_exits: DEFAULT_LINUX_MAX_EXITS,
        }
    }
}

pub fn status_json() -> String {
    let cache = crate::builder_volumes::probe_scratch_cache_status();
    let toolchain = crate::builder_volumes::probe_offline_toolchain_status();
    let mut out = String::with_capacity(640);
    write_builder_status_json_into(
        &mut out,
        &BuilderStatusView {
            default_backend: default_backend().as_str(),
            hardware_virt_backend: active_linux_guest_backend().unwrap_or("none"),
            base_iso_independent: true,
            active_builders: active_linux_builders(),
            linux_guest_boots: linux_guest_boots(),
            vm_arena_used_bytes: mem::vm_arena_used_bytes(),
            scratch_cache: cache.as_view(),
            offline_toolchain: toolchain.as_view(),
        },
    );
    out
}

pub struct WorkspaceRequest<'a> {
    pub backend: BuildBackend,
    pub files: &'a [(&'a str, &'a [u8])],
    pub surface: Option<Window>,
    pub linux: LinuxGuestConfig<'a>,
    pub native: NativeBuildSpec,
}

impl<'a> WorkspaceRequest<'a> {
    #[cfg(feature = "wgpu-custom")]
    pub fn with_defaults(backend: BuildBackend, files: &'a [(&'a str, &'a [u8])]) -> Self {
        Self {
            backend,
            files,
            surface: None,
            linux: LinuxGuestConfig::default(),
            native: NativeBuildSpec::default(),
        }
    }

    pub fn sandbox_app(backend: BuildBackend, files: &'a [(&'a str, &'a [u8])]) -> Self {
        Self {
            backend,
            files,
            surface: None,
            linux: LinuxGuestConfig::default(),
            native: NativeBuildSpec::sandbox(),
        }
    }
}

pub const fn default_backend() -> BuildBackend {
    BuildBackend::LinuxGuest
}

pub fn backend_status(backend: BuildBackend) -> BackendStatus {
    match backend {
        BuildBackend::LinuxGuest => {
            if active_linux_guest_backend().is_some() {
                BackendStatus::Available
            } else {
                BackendStatus::Unsupported
            }
        }
        BuildBackend::NativeProcess => {
            if toolchain::native_compiler_ready() {
                BackendStatus::Available
            } else {
                BackendStatus::NotInstalled
            }
        }
    }
}

pub fn backends_report() -> String {
    format_backends_report(
        default_backend(),
        backend_status(BuildBackend::LinuxGuest),
        backend_status(BuildBackend::NativeProcess),
    )
}

pub fn reserve_build_ids(id: u64) {
    BUILDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .reserve_through(id);
}

pub fn begin_build() -> u64 {
    BUILDS.lock().unwrap_or_else(|e| e.into_inner()).begin()
}

pub fn publish_build(
    id: u64,
    backend: BuildBackend,
    files: Vec<(String, Vec<u8>)>,
    kernel: Option<String>,
) -> Result<(), &'static str> {
    BUILDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .publish_with_backend(id, backend, files, kernel)
}

pub fn build_output(
    id: Option<u64>,
    name: Option<&str>,
    kernel: bool,
) -> Result<(String, Vec<u8>), String> {
    let builds = BUILDS.lock().unwrap_or_else(|e| e.into_inner());
    builds
        .select(id, name, kernel)
        .cloned()
        .map_err(String::from)
}

pub(super) fn check_pinned_native_tool(id: u64, role: NativeToolRole) -> Result<(), String> {
    let builds = BUILDS.lock().unwrap_or_else(|e| e.into_inner());
    builds
        .select_pinned_native(id, "app.elf", role)
        .map(|_| ())
        .map_err(String::from)
}

pub(super) fn pinned_native_tool_elf(
    id: u64,
    role: NativeToolRole,
) -> Result<(Vec<u8>, [u8; 32]), String> {
    let builds = BUILDS.lock().unwrap_or_else(|e| e.into_inner());
    let (_, bytes) = builds
        .select_pinned_native(id, "app.elf", role)
        .map_err(String::from)?;
    let digest = cranos_boot_info::digest::sha256(bytes);
    Ok((bytes.clone(), digest))
}

pub fn pin_build(id: u64) -> Result<usize, String> {
    BUILDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pin(id)
        .map_err(String::from)
}

pub fn unpin_build(id: u64) -> Result<(), String> {
    BUILDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .unpin(id)
        .map_err(String::from)
}

pub fn pinned_builds_report() -> String {
    let builds = BUILDS.lock().unwrap_or_else(|e| e.into_inner());
    let list = builds.pinned_summary();
    let mut out = String::with_capacity(64 + list.len().saturating_mul(96));
    write_pinned_builds_report(
        &mut out,
        list.iter().map(|(id, items)| {
            (
                *id,
                items
                    .iter()
                    .map(|(name, bytes, is_kernel)| (*name, *bytes, *is_kernel)),
            )
        }),
    );
    out
}

fn format_linux_serial(raw: &[u8]) -> String {
    let mut out = String::with_capacity(raw.len());
    format_linux_serial_into(raw, &mut out);
    out
}

pub(super) fn from_linux_vm(res: VmExecOutput) -> BuildExecution {
    let mut metrics = String::with_capacity(96);
    write_linux_vm_metrics_into(
        res.exit_code,
        u64::from(res.total_exits),
        u64::from(res.blk_reads),
        res.arena_bytes_after,
        &mut metrics,
    );
    BuildExecution {
        backend: BuildBackend::LinuxGuest,
        fallback_log: format_linux_serial(&res.serial_out),
        metrics,
        arena_bytes_after: res.arena_bytes_after,
        out_files: res.out_files,
    }
}

pub(super) fn native_unavailable_error() -> String {
    format_native_unavailable_err(
        BuildBackend::NativeProcess.unavailable_error(),
        mem::vm_arena_used_bytes(),
    )
}
