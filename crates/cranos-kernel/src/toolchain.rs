//! Explicit, cancellable scans of a pinned offline build volume. The desktop
//! polls one read at a time. Neither the ESP nor a Linux guest is involved.
use crate::{build_job::Slot, cpu, mem, nvme};
use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::parse_toolchain_selection_json;
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::parse_toolchain_scan_request_fast;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    NativeSysrootGrantKind, estimate_toolchain_scan_json_len, format_toolchain_target_spec_name,
    plan_native_sysroot_paths,
};
use cranos_runtime::kernel_zim_config_hotpath::{
    ToolchainScanView, VerifiedToolchainCatalog, write_toolchain_scan_status_json,
};
use cranos_runtime::native_llvm_shader_provenance::ToolchainBackendCapabilities;
use cranos_runtime::source_store::frozen::{ClosureReport, LoadedFrozen, Plan, Volume};
use cranos_runtime::toolchain::{Catalog, Id, Source, TARGET, digest};
use cranos_runtime::worker::{
    DEFAULT_SYSROOT_BYTES, DEFAULT_WORKSPACE_FILES, WORKER_IMAGE_LIMIT, Workspace,
};
use std::sync::Mutex;

type Result<T> = core::result::Result<T, &'static str>;

struct Disk {
    disk: nvme::OpenDisk,
    bytes: usize,
}

impl Source for Disk {
    fn size(&self) -> usize {
        self.bytes
    }
    async fn read(&mut self, at: usize, data: &mut [u8]) -> Result<()> {
        nvme::background::transfer(&self.disk, at, data, false).await
    }
}

fn disks() -> impl Iterator<Item = Result<Disk>> {
    (0..nvme::disk_count()).filter_map(|index| {
        let (Some(info), Ok(disk)) = (nvme::disk_info(index), nvme::OpenDisk::new(index)) else {
            return Some(Err("namespace unavailable"));
        };
        if !matches!(info.sector_size, 512 | 4096) {
            return None;
        }
        Some(
            (info.total_sectors as usize)
                .checked_mul(info.sector_size)
                .map(|bytes| Disk { disk, bytes })
                .ok_or("namespace too large"),
        )
    })
}

async fn open(pin: Id) -> Result<(Disk, Catalog)> {
    let mut found = None;
    for disk in disks() {
        let mut disk = disk?;
        if let Some(catalog) = Catalog::open(&mut disk, pin).await? {
            if found.is_some() {
                return Err("ambiguous build volume");
            }
            found = Some((disk, catalog));
        }
    }
    found.ok_or("pinned build volume not found")
}

pub struct FrozenInputs {
    disk: Disk,
    volume: Volume,
}

impl FrozenInputs {
    pub fn index(&self) -> &cranos_runtime::source_store::Index {
        self.volume.index()
    }

    pub async fn verify_closure(&mut self, plan: &Plan) -> Result<ClosureReport> {
        self.volume.verify_closure(&mut self.disk, plan).await
    }

    pub async fn grant(&mut self, plan: &Plan, i: usize, ws: Workspace) -> Result<Workspace> {
        self.volume.grant_unit(&mut self.disk, plan, i, ws).await
    }

    pub async fn load_build_script(&mut self, path: &str) -> Result<Vec<u8>> {
        self.volume.load_build_script(&mut self.disk, path).await
    }

    pub async fn load_macro_worker(&mut self, path: &str) -> Result<Vec<u8>> {
        self.volume.load_macro_worker(&mut self.disk, path).await
    }

    pub async fn grant_build_script_workspace(
        &mut self,
        plan: &Plan,
        i: usize,
    ) -> Result<Workspace> {
        self.volume
            .grant_build_script_workspace(&mut self.disk, plan, i)
            .await
    }
}

pub async fn open_frozen_volume(pin: Id, compiler: Id) -> Result<(LoadedFrozen, FrozenInputs)> {
    let (loaded, inputs) = load_frozen(pin, compiler).await?;
    let inputs = inputs.ok_or("stage3 verification requires a scoped v5 frozen source volume")?;
    Ok((loaded, inputs))
}

pub async fn load_frozen(pin: Id, compiler: Id) -> Result<(LoadedFrozen, Option<FrozenInputs>)> {
    let mut found = None;
    for disk in disks() {
        let mut disk = disk?;
        if let Some(volume) = Volume::open(&mut disk, pin).await? {
            if found.is_some() {
                return Err("ambiguous frozen source volume");
            }
            found = Some((disk, volume));
        }
    }
    let (mut disk, volume) = found.ok_or("pinned frozen source volume not found")?;
    let loaded = volume.load(&mut disk, compiler).await?;
    let inputs = volume.is_scoped().then_some(FrozenInputs { disk, volume });
    Ok((loaded, inputs))
}

pub struct Selection {
    pin: Id,
    commit: String,
    files: Vec<String>,
}

impl Selection {
    pub fn parse_json(raw: &str) -> Result<Self> {
        let parsed = parse_toolchain_selection_json(raw)?;
        Ok(Self {
            pin: parsed.pin,
            commit: parsed.commit,
            files: parsed.files,
        })
    }

    pub async fn grant_with_executable(
        self,
        workspace: Workspace,
        executable: Option<&str>,
    ) -> Result<(Workspace, Option<Vec<u8>>)> {
        let (mut disk, catalog) = open(self.pin).await?;
        if self.commit != catalog.commit {
            return Err("incompatible rustc commit");
        }
        catalog
            .grant_with_executable(&mut disk, workspace, &self.files, executable)
            .await
    }
}

#[derive(Clone)]
struct ActivePin {
    pin: Id,
    commit: String,
}

struct VerifiedVolumeCache {
    pin: Id,
    commit: String,
    entries: Vec<Option<(Id, Arc<[u8]>)>>,
}

const CACHE_MIN_FREE_HEAP_BYTES: usize = 512 << 20;

static ACTIVE_READY: AtomicBool = AtomicBool::new(false);
static ACTIVE: Mutex<Option<ActivePin>> = Mutex::new(None);
static ACTIVE_CAPS: Mutex<ToolchainBackendCapabilities> =
    Mutex::new(ToolchainBackendCapabilities {
        cranelift_present: false,
        llvm_present: false,
        cranos_ld_present: false,
        lld_present: false,
        kernel_linker_script_present: false,
        kernel_target_spec_present: false,
        nak_compiler_present: false,
    });
static VERIFIED_CACHE: Mutex<Option<VerifiedVolumeCache>> = Mutex::new(None);

fn cache_lookup(pin: Id, commit: &str, idx: usize, expected_hash: Id) -> Option<Arc<[u8]>> {
    let guard = VERIFIED_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let cache = guard.as_ref()?;
    if cache.pin != pin || cache.commit != commit {
        return None;
    }
    let (hash, bytes) = cache.entries.get(idx)?.as_ref()?;
    if *hash == expected_hash {
        Some(Arc::clone(bytes))
    } else {
        None
    }
}

fn cache_store(pin: Id, commit: &str, entry_count: usize, idx: usize, hash: Id, bytes: Arc<[u8]>) {
    if mem::heap_free_bytes() < CACHE_MIN_FREE_HEAP_BYTES {
        return;
    }
    let mut guard = VERIFIED_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let reset = guard
        .as_ref()
        .is_none_or(|c| c.pin != pin || c.commit != commit || c.entries.len() != entry_count);
    if reset {
        *guard = Some(VerifiedVolumeCache {
            pin,
            commit: String::from(commit),
            entries: vec![None; entry_count],
        });
    }
    if let Some(cache) = guard.as_mut()
        && let Some(slot) = cache.entries.get_mut(idx)
    {
        *slot = Some((hash, bytes));
    }
}

fn cache_clear_for_pin(pin: Id) {
    let mut guard = VERIFIED_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_some_and(|c| c.pin == pin) {
        *guard = None;
    }
}

fn cache_invalidate_other_pin(pin: Id, commit: &str) {
    let mut guard = VERIFIED_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if guard
        .as_ref()
        .is_some_and(|c| c.pin != pin || c.commit != commit)
    {
        *guard = None;
    }
}

pub fn native_compiler_ready() -> bool {
    ACTIVE_READY.load(Ordering::Acquire)
}

pub fn active_pin() -> Option<(Id, String)> {
    ACTIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|a| (a.pin, a.commit.clone()))
}

pub fn active_backend_capabilities() -> ToolchainBackendCapabilities {
    *ACTIVE_CAPS.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn record_active_backend_capabilities(caps: ToolchainBackendCapabilities) {
    *ACTIVE_CAPS.lock().unwrap_or_else(|e| e.into_inner()) = caps;
}

pub struct OpenCatalog {
    disk: Disk,
    catalog: Catalog,
}

impl OpenCatalog {
    pub fn capabilities(&self) -> ToolchainBackendCapabilities {
        self.catalog.backend_capabilities()
    }

    pub fn commit(&self) -> &str {
        &self.catalog.commit
    }

    pub fn release(&self) -> &str {
        &self.catalog.release
    }

    pub async fn load_verified_file(
        &mut self,
        path: &str,
        max_bytes: usize,
    ) -> Result<(Vec<u8>, Id)> {
        let entry = self.catalog.find(path).ok_or("missing toolchain tool")?;
        let hash = entry.hash;
        let data = entry.load(&mut self.disk, max_bytes).await?;
        Ok((data, hash))
    }
}

pub async fn open_catalog(pin: Id) -> Result<OpenCatalog> {
    let (disk, catalog) = open(pin).await?;
    Ok(OpenCatalog { disk, catalog })
}

pub struct NativeSysroot {
    pub core_rlib: String,
    pub builtins_rlib: String,
}

/// Which `CRANBLD1` target sysroot files are mounted into a native worker workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysrootGrant {
    /// Load only the requested executable (`bin/ld`) with no sysroot files.
    ExecutableOnly,
    /// Mount only `x86_64-unknown-cranos.json` (zero prebuilt `.rlib`/`.rmeta` archives)
    /// for builds that compile their own `core` and `compiler_builtins` from source.
    TargetSpecOnly,
    /// Mount `x86_64-unknown-cranos.json` plus `libcore` and `libcompiler_builtins`.
    SandboxOnly,
    /// Mount Rust stdlib from `CRANBLD1` while omitting `libcranos_hosted` and
    /// `libcranos_runtime` so self-hosted platform runtime builds cannot fall back.
    WithoutHostedRuntime,
    /// Mount the full verified `CRANBLD1` target sysroot.
    Full,
}

/// Re-opens and re-verifies the pinned `CRANBLD1` volume for one native build step,
/// loading `executable` (`bin/rustc` or `bin/ld`) outside the workspace quota and
/// mounting the requested verified target sysroot subset into `workspace`.
pub async fn load_native_step(
    pin: Id,
    commit: &str,
    executable: &str,
    workspace: Workspace,
    grant: SysrootGrant,
) -> Result<(Workspace, Arc<[u8]>, NativeSysroot)> {
    let (ws, exec, sysroot) =
        load_native_assets(pin, commit, Some(executable), workspace, grant).await?;
    let exec = exec.ok_or("missing toolchain executable grant")?;
    Ok((ws, exec, sysroot))
}

/// Re-opens and re-verifies the pinned `CRANBLD1` volume to mount only the requested
/// target sysroot subset into `workspace` (used when `--compiler-build ID` supplies
/// the compiler executable from a deliberately pinned native build).
pub async fn load_native_sysroot(
    pin: Id,
    commit: &str,
    workspace: Workspace,
    grant: SysrootGrant,
) -> Result<(Workspace, NativeSysroot)> {
    if grant == SysrootGrant::ExecutableOnly {
        return Err("invalid sysroot grant");
    }
    let (ws, _, sysroot) = load_native_assets(pin, commit, None, workspace, grant).await?;
    Ok((ws, sysroot))
}

async fn load_verified_entry(
    disk: &mut Disk,
    catalog: &Catalog,
    pin: Id,
    commit: &str,
    idx: usize,
    budget: usize,
) -> Result<Arc<[u8]>> {
    let entry = &catalog.files[idx];
    if entry.size > budget {
        return Err("toolchain input exceeds memory budget");
    }
    if let Some(cached) = cache_lookup(pin, commit, idx, entry.hash) {
        return Ok(cached);
    }
    let bytes = entry.load(disk, budget).await?;
    let shared: Arc<[u8]> = Arc::from(bytes);
    cache_store(
        pin,
        commit,
        catalog.files.len(),
        idx,
        entry.hash,
        Arc::clone(&shared),
    );
    Ok(shared)
}

async fn load_native_assets(
    pin: Id,
    commit: &str,
    executable: Option<&str>,
    workspace: Workspace,
    grant: SysrootGrant,
) -> Result<(Workspace, Option<Arc<[u8]>>, NativeSysroot)> {
    let (mut disk, catalog) = open(pin).await?;
    if catalog.commit != commit {
        return Err("incompatible rustc commit");
    }
    let grant_kind = match grant {
        SysrootGrant::ExecutableOnly => NativeSysrootGrantKind::ExecutableOnly,
        SysrootGrant::TargetSpecOnly => NativeSysrootGrantKind::TargetSpecOnly,
        SysrootGrant::SandboxOnly => NativeSysrootGrantKind::SandboxOnly,
        SysrootGrant::WithoutHostedRuntime => NativeSysrootGrantKind::WithoutHostedRuntime,
        SysrootGrant::Full => NativeSysrootGrantKind::Full,
    };
    let plan = plan_native_sysroot_paths(
        catalog.files.iter().map(|e| e.path.as_str()),
        TARGET,
        grant_kind,
    )?;
    let core_rlib = catalog.files[plan.core_rlib_idx].path.clone();
    let builtins_rlib = catalog.files[plan.builtins_rlib_idx].path.clone();

    let exec_idx = match executable {
        Some(exec_path) => {
            let idx = catalog
                .files
                .binary_search_by_key(&exec_path, |e| e.path.as_str())
                .map_err(|_| "unknown toolchain input")?;
            if catalog.files[idx].size > WORKER_IMAGE_LIMIT {
                return Err("toolchain executable exceeds worker image limit");
            }
            Some(idx)
        }
        None => None,
    };

    let mount_sysroot = grant != SysrootGrant::ExecutableOnly;
    let mut sysroot_indices = Vec::new();
    if mount_sysroot {
        let spec_name = format_toolchain_target_spec_name(TARGET);
        let spec_idx = catalog
            .files
            .binary_search_by_key(&spec_name.as_str(), |e| e.path.as_str())
            .map_err(|_| "unknown toolchain input")?;
        sysroot_indices.reserve(1 + plan.selected_indices.len());
        sysroot_indices.push(spec_idx);
        sysroot_indices.extend_from_slice(&plan.selected_indices);
        sysroot_indices.sort_unstable();
        sysroot_indices.dedup();
    }

    // Check combined sysroot byte quota upfront before reading or loading any file bytes.
    let mut libraries = if mount_sysroot {
        let libs = Workspace::new(DEFAULT_WORKSPACE_FILES, DEFAULT_SYSROOT_BYTES);
        let mut remaining = libs.remaining_bytes();
        for &idx in &sysroot_indices {
            remaining = remaining
                .checked_sub(catalog.files[idx].size)
                .ok_or("toolchain inputs exceed workspace quota")?;
        }
        Some(libs)
    } else {
        None
    };

    let exec = match exec_idx {
        Some(idx) => Some(
            load_verified_entry(&mut disk, &catalog, pin, commit, idx, WORKER_IMAGE_LIMIT).await?,
        ),
        None => None,
    };

    let ws = if let Some(mut libs) = libraries.take() {
        for idx in sysroot_indices {
            let budget = libs.remaining_bytes();
            let data = load_verified_entry(&mut disk, &catalog, pin, commit, idx, budget).await?;
            libs.insert_shared_input(&catalog.files[idx].path, data)
                .map_err(|_| "toolchain input grant failed")?;
        }
        workspace
            .mount_inputs(libs)
            .map_err(|_| "native sysroot conflicts with workspace or exceeds quota")?
    } else {
        workspace
    };
    Ok((
        ws,
        exec,
        NativeSysroot {
            core_rlib,
            builtins_rlib,
        },
    ))
}

async fn verify(pin: Id, expected: Option<String>) -> Result<VerifiedToolchainCatalog> {
    let res = async {
        let (mut disk, catalog) = open(pin).await?;
        if expected.is_some_and(|revision| revision != catalog.commit) {
            return Err("incompatible rustc commit");
        }
        let mut bytes = 0;
        for entry in &catalog.files {
            entry.verify(&mut disk).await?;
            bytes += entry.size;
        }
        let caps = catalog.backend_capabilities();
        let compiler_present = caps.cranelift_present || caps.llvm_present;
        let linker_present = caps.cranos_ld_present || caps.lld_present;
        *ACTIVE_CAPS.lock().unwrap_or_else(|e| e.into_inner()) = caps;
        if compiler_present && linker_present {
            cache_invalidate_other_pin(pin, &catalog.commit);
            let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            *active = Some(ActivePin {
                pin,
                commit: catalog.commit.clone(),
            });
            ACTIVE_READY.store(true, Ordering::Release);
        }
        Ok(VerifiedToolchainCatalog {
            release: catalog.release,
            commit: catalog.commit,
            verified_bytes: bytes,
            files: catalog.files.len(),
            compiler_present,
            linker_present,
        })
    }
    .await;
    if res.is_err() {
        cache_clear_for_pin(pin);
        let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if active.as_ref().is_some_and(|a| a.pin == pin) {
            *active = None;
            *ACTIVE_CAPS.lock().unwrap_or_else(|e| e.into_inner()) =
                ToolchainBackendCapabilities::default();
            ACTIVE_READY.store(false, Ordering::Release);
        }
    }
    res
}

struct Scan {
    last: u64,
    slot: Slot<Result<VerifiedToolchainCatalog>>,
}

static SCAN_ACTIVE: AtomicBool = AtomicBool::new(false);
static SCAN: Mutex<Scan> = Mutex::new(Scan {
    last: 0,
    slot: Slot::new(),
});

pub fn poll() {
    if !SCAN_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut scan = SCAN.lock().unwrap_or_else(|e| e.into_inner());
    scan.slot.tick(cpu::now_nanos);
    SCAN_ACTIVE.store(scan.slot.busy(), Ordering::Release);
}

pub fn terminal(args: &str) -> Result<String> {
    let mut fields = args.split_ascii_whitespace();
    let (id, state, body) = match (fields.next(), fields.next(), fields.next(), fields.next()) {
        (Some("verify"), Some(pin), commit, None) => {
            start_scan(digest(pin)?, commit.map(String::from))?
        }
        (Some(op @ ("status" | "cancel")), Some(id), None, None) => {
            scan_status(id.parse().map_err(|_| "invalid scan ID")?, op == "cancel")?
        }
        _ => return Err("toolchain verify <sha256> [commit] | toolchain status/cancel <id>"),
    };
    crate::kprintln!("[terminal] toolchain {} {}", id, state);
    Ok(body)
}

pub fn start(body: &str) -> Result<String> {
    let parsed = parse_toolchain_scan_request_fast(body)?;
    let (_, _, reply) = start_scan(parsed.pin, parsed.commit)?;
    Ok(reply)
}

fn start_scan(pin: Id, commit: Option<String>) -> Result<(u64, &'static str, String)> {
    let mut scan = SCAN.lock().unwrap_or_else(|e| e.into_inner());
    let id = scan.last.checked_add(1).ok_or("scan IDs exhausted")?;
    scan.slot
        .start(|| (id, verify(pin, commit)))
        .map_err(|_| "toolchain scan busy")?;
    SCAN_ACTIVE.store(true, Ordering::Release);
    scan.last = id;
    let view = ToolchainScanView::Running;
    let mut out = String::with_capacity(36);
    write_toolchain_scan_status_json(&mut out, id, TARGET, view);
    Ok((id, view.state_str(), out))
}

pub fn status(id: u64, cancel: bool) -> Result<String> {
    let (_, _, reply) = scan_status(id, cancel)?;
    Ok(reply)
}

fn scan_status(id: u64, cancel: bool) -> Result<(u64, &'static str, String)> {
    let mut scan = SCAN.lock().unwrap_or_else(|e| e.into_inner());
    if cancel {
        scan.slot.cancel(id, || Err("cancelled"));
        SCAN_ACTIVE.store(scan.slot.busy(), Ordering::Release);
    }
    let ticket = scan.slot.lookup(id).ok_or("unknown toolchain scan")?;
    let view = match ticket.result() {
        None => ToolchainScanView::Running,
        Some(Ok(result)) => ToolchainScanView::Verified(result),
        Some(Err("cancelled")) => ToolchainScanView::Cancelled,
        Some(Err(reason)) => ToolchainScanView::Failed(reason),
    };
    let mut out = String::with_capacity(estimate_toolchain_scan_json_len(view, TARGET));
    write_toolchain_scan_status_json(&mut out, id, TARGET, view);
    Ok((id, view.state_str(), out))
}
