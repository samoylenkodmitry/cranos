//! Backend-independent build orchestration and artifact registry (Track F Stage 0a).
//!
//! Decouples build ID allocation, artifact pinning, workspace scoping, and build dispatch from
//! AMD SVM Linux virtualization. The Linux guest remains the default reference backend while
//! unavailable native backends fail explicitly without silent fallback or guest allocation.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::builder::{
    BackendStatus, BuildBackend, BuildExecution, Builds, format_backends_report,
};
use cranos_runtime::guest::Window;

use crate::mem;
use crate::svm::{self, VmExecOutput};

pub const DEFAULT_LINUX_KERNEL: &str = "vol0:/boot/vmlinuz-linux-lts";
pub const DEFAULT_LINUX_INITRD: &str = "/EFI/cranos/CRANOSBL.CPO";
pub const DEFAULT_LINUX_BLK: &str = "vol0:/cranos/slotb_builder.img";
pub const DEFAULT_LINUX_MEM_MIB: usize = 768;
pub const DEFAULT_LINUX_DISK_MIB: usize = 8;
pub const DEFAULT_LINUX_MAX_EXITS: u32 = 6_000_000;

static BUILDS: Mutex<Builds> = Mutex::new(Builds::new());

#[derive(Clone, Copy, Debug)]
pub struct LinuxGuestConfig<'a> {
    pub kernel: &'a str,
    pub initrd: &'a str,
    pub blk: Option<&'a str>,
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
            mem_mib: DEFAULT_LINUX_MEM_MIB,
            disk_mib: DEFAULT_LINUX_DISK_MIB,
            max_exits: DEFAULT_LINUX_MAX_EXITS,
        }
    }
}

pub struct WorkspaceRequest<'a> {
    pub backend: BuildBackend,
    pub files: &'a [(&'a str, &'a [u8])],
    pub surface: Option<Window>,
    pub linux: LinuxGuestConfig<'a>,
}

impl<'a> WorkspaceRequest<'a> {
    pub fn with_defaults(backend: BuildBackend, files: &'a [(&'a str, &'a [u8])]) -> Self {
        Self {
            backend,
            files,
            surface: None,
            linux: LinuxGuestConfig::default(),
        }
    }
}

pub const fn default_backend() -> BuildBackend {
    BuildBackend::LinuxGuest
}

pub fn backend_status(backend: BuildBackend) -> BackendStatus {
    match backend {
        BuildBackend::LinuxGuest => {
            if svm::is_supported() {
                BackendStatus::Available
            } else {
                BackendStatus::Unsupported
            }
        }
        BuildBackend::NativeProcess => BackendStatus::NotInstalled,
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
    builds.select(id, name, kernel).cloned().map_err(String::from)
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
    if list.is_empty() {
        return String::from("pinned_builds=0");
    }
    let mut out = format!("pinned_builds={}", list.len());
    for (id, items) in list {
        out.push_str(&format!("\n  build_id={id}:"));
        for (name, bytes, is_kernel) in items {
            let kind = if is_kernel { "kernel" } else { "elf" };
            out.push_str(&format!(" {name}({bytes}B,kind={kind})"));
        }
    }
    out
}

fn format_linux_serial(raw: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw);
    let body = text
        .find("CRANOS_BUILDER_INIT")
        .map_or(text.as_ref(), |i| &text[i..]);
    let mut lines = Vec::new();
    for line in body.lines() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            continue;
        }
        let cleaned = if trimmed.starts_with('[')
            && let Some(pos) = trimmed.find("] ")
            && pos <= 15
        {
            &trimmed[pos + 2..]
        } else {
            trimmed
        };
        lines.push(cleaned);
    }
    let joined = lines.join("\n");
    if joined.len() > 3200 {
        let mut start = joined.len() - 3200;
        while !joined.is_char_boundary(start) {
            start += 1;
        }
        format!("...{}", &joined[start..])
    } else {
        joined
    }
}

fn from_linux_vm(res: VmExecOutput) -> BuildExecution {
    BuildExecution {
        backend: BuildBackend::LinuxGuest,
        fallback_log: format_linux_serial(&res.serial_out),
        metrics: format!(
            "vm_exit={:#x} exits={} blk_reads={} arena_bytes_after={}",
            res.exit_code, res.total_exits, res.blk_reads, res.arena_bytes_after
        ),
        arena_bytes_after: res.arena_bytes_after,
        out_files: res.out_files,
    }
}

fn native_unavailable_error() -> String {
    format!(
        "{} arena_bytes_after={}",
        BuildBackend::NativeProcess.unavailable_error(),
        mem::vm_arena_used_bytes()
    )
}

pub async fn run_workspace(req: WorkspaceRequest<'_>) -> Result<BuildExecution, String> {
    req.backend
        .validate_mode(req.surface.is_some())
        .map_err(String::from)?;
    match req.backend {
        BuildBackend::LinuxGuest => svm::workspace_job(
            req.linux.kernel,
            req.linux.initrd,
            req.linux.blk,
            req.linux.mem_mib,
            req.linux.disk_mib,
            req.linux.max_exits,
            req.files,
            req.surface,
        )
        .await
        .map(from_linux_vm),
        BuildBackend::NativeProcess => Err(native_unavailable_error()),
    }
}

#[cfg(feature = "wgpu-custom")]
pub fn run_workspace_sync(req: WorkspaceRequest<'_>) -> Result<BuildExecution, String> {
    req.backend
        .validate_mode(req.surface.is_some())
        .map_err(String::from)?;
    match req.backend {
        BuildBackend::LinuxGuest => svm::exec_workspace_in_linux_vm(
            req.linux.kernel,
            req.linux.initrd,
            req.linux.blk,
            req.linux.mem_mib,
            req.linux.disk_mib,
            req.linux.max_exits,
            req.files,
        )
        .map(from_linux_vm),
        BuildBackend::NativeProcess => Err(native_unavailable_error()),
    }
}
