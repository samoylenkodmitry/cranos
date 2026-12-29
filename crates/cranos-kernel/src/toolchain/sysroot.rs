use alloc::sync::Arc;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    NativeSysrootGrantKind, format_toolchain_target_spec_name, plan_native_sysroot_paths,
};
use cranos_runtime::toolchain::{Catalog, Id, TARGET};
use cranos_runtime::worker::{
    DEFAULT_SYSROOT_BYTES, DEFAULT_WORKSPACE_FILES, WORKER_IMAGE_LIMIT, Workspace,
};

use super::cache::{cache_lookup, cache_store};
use super::disk::{Disk, Result, open};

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
