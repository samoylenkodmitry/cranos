//! Explicit, cancellable scans of a pinned offline build volume. The desktop
//! polls one read at a time. Neither the ESP nor a Linux guest is involved.
use crate::{build_job::Slot, cpu, nvme};
use cranos_runtime::kernel_zim_config_hotpath::{
    SysrootLibKind, ToolchainScanView, VerifiedToolchainCatalog, classify_sysroot_lib_path,
    parse_toolchain_scan_request_into, write_toolchain_scan_status_json,
};
use cranos_runtime::source_store::frozen::{ClosureReport, LoadedFrozen, Plan, Volume};
use cranos_runtime::toolchain::{Catalog, Id, Source, TARGET, digest};
use cranos_runtime::worker::Workspace;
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
    pub async fn verify_closure(&mut self, plan: &Plan) -> Result<ClosureReport> {
        self.volume.verify_closure(&mut self.disk, plan).await
    }

    pub async fn grant(&mut self, plan: &Plan, i: usize, ws: Workspace) -> Result<Workspace> {
        self.volume.grant_unit(&mut self.disk, plan, i, ws).await
    }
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

fn manifest_id(body: &serde_json::Value) -> Result<Id> {
    digest(body["sha256"].as_str().ok_or("missing manifest SHA-256")?)
}

impl Selection {
    pub fn parse(body: &serde_json::Value) -> Result<Self> {
        let pin = manifest_id(body)?;
        let commit = body["commit"]
            .as_str()
            .filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or("invalid rustc commit")?
            .to_owned();
        let files = body["files"]
            .as_array()
            .filter(|a| !a.is_empty() && a.len() <= 1024)
            .ok_or("invalid toolchain selection")?
            .iter()
            .map(|name| {
                name.as_str()
                    .map(String::from)
                    .ok_or("invalid toolchain path")
            })
            .collect::<Result<_>>()?;
        Ok(Self { pin, commit, files })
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

static ACTIVE: Mutex<Option<ActivePin>> = Mutex::new(None);

pub fn native_compiler_ready() -> bool {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

pub fn active_pin() -> Option<(Id, String)> {
    ACTIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|a| (a.pin, a.commit.clone()))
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
) -> Result<(Workspace, Vec<u8>, NativeSysroot)> {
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

async fn load_native_assets(
    pin: Id,
    commit: &str,
    executable: Option<&str>,
    workspace: Workspace,
    grant: SysrootGrant,
) -> Result<(Workspace, Option<Vec<u8>>, NativeSysroot)> {
    let (mut disk, catalog) = open(pin).await?;
    if catalog.commit != commit {
        return Err("incompatible rustc commit");
    }
    if catalog.find("bin/rustc").is_none() || catalog.find("bin/ld").is_none() {
        return Err("native compiler or linker missing from toolchain volume");
    }
    let core_rlib = catalog
        .files
        .iter()
        .find(|f| {
            matches!(
                classify_sysroot_lib_path(&f.path, TARGET),
                Some(SysrootLibKind::Core { is_rlib: true })
            )
        })
        .map(|f| f.path.clone())
        .ok_or("missing libcore archive")?;
    let builtins_rlib = catalog
        .files
        .iter()
        .find(|f| {
            matches!(
                classify_sysroot_lib_path(&f.path, TARGET),
                Some(SysrootLibKind::CompilerBuiltins { is_rlib: true })
            )
        })
        .map(|f| f.path.clone())
        .ok_or("missing libcompiler_builtins archive")?;

    let mount_sysroot = grant != SysrootGrant::ExecutableOnly;
    let est_selected = usize::from(executable.is_some())
        + if !mount_sysroot {
            0
        } else if grant == SysrootGrant::TargetSpecOnly {
            1
        } else {
            1 + catalog.files.len()
        };
    let mut selected = Vec::with_capacity(est_selected);
    if let Some(exec_path) = executable {
        selected.push(String::from(exec_path));
    }
    if mount_sysroot {
        let mut spec_name = String::with_capacity(TARGET.len() + 5);
        spec_name.push_str(TARGET);
        spec_name.push_str(".json");
        selected.push(spec_name);
        if grant != SysrootGrant::TargetSpecOnly {
            for entry in &catalog.files {
                let Some(kind) = classify_sysroot_lib_path(&entry.path, TARGET) else {
                    continue;
                };
                match grant {
                    SysrootGrant::SandboxOnly
                        if !matches!(
                            kind,
                            SysrootLibKind::Core { .. }
                                | SysrootLibKind::CompilerBuiltins { .. }
                        ) =>
                    {
                        continue;
                    }
                    SysrootGrant::WithoutHostedRuntime
                        if matches!(
                            kind,
                            SysrootLibKind::CranosHosted | SysrootLibKind::CranosRuntime
                        ) =>
                    {
                        continue;
                    }
                    _ => {}
                }
                selected.push(entry.path.clone());
            }
        }
    }
    // The target libraries stay read-only across rustc invocations and ld.
    // Their own grant must fit before any compiler scratch space is available.
    let (ws, exec) = if mount_sysroot {
        let (libraries, exec) = catalog
            .grant_with_executable(&mut disk, Workspace::default(), &selected, executable)
            .await?;
        let ws = workspace
            .mount_inputs(libraries)
            .map_err(|_| "native sysroot conflicts with workspace or exceeds quota")?;
        (ws, exec)
    } else {
        catalog
            .grant_with_executable(&mut disk, workspace, &selected, executable)
            .await?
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
        let compiler_present = catalog.find("bin/rustc").is_some();
        let linker_present = catalog.find("bin/ld").is_some();
        if compiler_present && linker_present {
            *ACTIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some(ActivePin {
                pin,
                commit: catalog.commit.clone(),
            });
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
        let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if active.as_ref().is_some_and(|a| a.pin == pin) {
            *active = None;
        }
    }
    res
}

struct Scan {
    last: u64,
    slot: Slot<Result<VerifiedToolchainCatalog>>,
}

static SCAN: Mutex<Scan> = Mutex::new(Scan {
    last: 0,
    slot: Slot::new(),
});

pub fn poll() {
    let mut scan = SCAN.lock().unwrap_or_else(|e| e.into_inner());
    scan.slot.tick(cpu::now_nanos);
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
    let mut sha = String::with_capacity(64);
    let mut commit_buf = String::new();
    let has_commit = parse_toolchain_scan_request_into(body, &mut sha, &mut commit_buf)?;
    let pin = digest(&sha)?;
    let (_, _, reply) = start_scan(pin, has_commit.then_some(commit_buf))?;
    Ok(reply)
}

fn start_scan(pin: Id, commit: Option<String>) -> Result<(u64, &'static str, String)> {
    let mut scan = SCAN.lock().unwrap_or_else(|e| e.into_inner());
    let id = scan.last.checked_add(1).ok_or("scan IDs exhausted")?;
    scan.slot
        .start(|| (id, verify(pin, commit)))
        .map_err(|_| "toolchain scan busy")?;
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
    }
    let ticket = scan.slot.lookup(id).ok_or("unknown toolchain scan")?;
    let view = match ticket.result() {
        None => ToolchainScanView::Running,
        Some(Ok(result)) => ToolchainScanView::Verified(result),
        Some(Err("cancelled")) => ToolchainScanView::Cancelled,
        Some(Err(reason)) => ToolchainScanView::Failed(reason),
    };
    let mut out = String::new();
    write_toolchain_scan_status_json(&mut out, id, TARGET, view);
    Ok((id, view.state_str(), out))
}
