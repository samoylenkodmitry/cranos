//! Backend-independent build orchestration and artifact registry (Track F Stage 0a).
//!
//! Decouples build ID allocation, artifact pinning, workspace scoping, and build dispatch from
//! AMD SVM Linux virtualization. The Linux guest remains the default reference backend while
//! unavailable native backends fail explicitly without silent fallback or guest allocation.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    MacroWorkerExecErrView, NativeLinkerOutputErrKind, NativeRustcUnitErrView,
    append_archive_budget_provenance_into, format_errno_err, format_macro_worker_err,
    format_native_linker_fault_err, format_native_linker_output_err, format_native_rustc_crash_err,
    format_native_rustc_unit_err, format_native_unavailable_err, format_native_unit_step_err,
    format_path_errno_err, format_prefixed_display,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    build_is_expected_elf_output, build_plan_native_resources, build_probe_bin_text_stub,
    build_probe_lib_text_stub, build_select_native_entry_path, build_validate_out_rel_path,
};
use cranos_runtime::kernel_pass3_build_drv_vr_dock_audio_hotpath::{
    finalize_combined_build_log_in_place, probe_elf64_rel_capacity,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    append_capped_compiler_log_into, build_probe_elf64_rel_into, write_linux_vm_metrics_into,
    write_native_build_metrics_into,
};
use cranos_runtime::kernel_zim_config_hotpath::{
    CargoPipelineProbeView, FrozenProvenance, append_tool_provenance, format_linux_serial_into,
    write_cargo_pipeline_probe_json, write_frozen_provenance, write_pinned_builds_report,
};
use std::sync::Mutex;

use cranos_runtime::builder::{
    BackendStatus, BuildBackend, BuildExecution, Builds, NativeBuildSpec, NativeLayout,
    NativeToolRole, format_backends_report,
};
use cranos_runtime::builder_volumes::{BuilderStatusView, write_builder_status_json_into};
use cranos_runtime::guest::Window;
use cranos_runtime::source_store::frozen::{
    BuildScriptKind, Plan, StageBudgetTracker, TargetSpec, decode_macro_reply,
    harvest_build_script_outputs, parse_build_script_stdout,
};

use crate::mem;
use crate::process;
use crate::svm::{self, VmExecOutput};
use crate::toolchain;
use crate::worker::{self, HeadlessProcess, WorkerConfig};
use cranos_runtime::worker::Workspace;

pub const DEFAULT_LINUX_KERNEL: &str = cranos_runtime::guest_kernel::OWN;
pub const DEFAULT_LINUX_INITRD: &str = "/EFI/cranos/CRANOSBL.CPO";
pub const DEFAULT_LINUX_BLK: &str = "vol0:/cranos/slotb_builder.img";
pub const DEFAULT_LINUX_MEM_MIB: usize = 768;
pub const DEFAULT_LINUX_DISK_MIB: usize = 8;
pub const DEFAULT_LINUX_MAX_EXITS: u32 = 6_000_000;

static BUILDS: Mutex<Builds> = Mutex::new(Builds::new());
static ACTIVE_LINUX_BUILDERS: AtomicUsize = AtomicUsize::new(0);
static LINUX_GUEST_BOOTS: AtomicU64 = AtomicU64::new(0);

struct ActiveLinuxBuilderGuard;

impl ActiveLinuxBuilderGuard {
    fn enter() -> Self {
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

fn check_pinned_native_tool(id: u64, role: NativeToolRole) -> Result<(), String> {
    let builds = BUILDS.lock().unwrap_or_else(|e| e.into_inner());
    builds
        .select_pinned_native(id, "app.elf", role)
        .map(|_| ())
        .map_err(String::from)
}

fn pinned_native_tool_elf(id: u64, role: NativeToolRole) -> Result<(Vec<u8>, [u8; 32]), String> {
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

fn from_linux_vm(res: VmExecOutput) -> BuildExecution {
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

fn native_unavailable_error() -> String {
    format_native_unavailable_err(
        BuildBackend::NativeProcess.unavailable_error(),
        mem::vm_arena_used_bytes(),
    )
}

async fn run_native_workspace(
    files: &[(&str, &[u8])],
    spec: NativeBuildSpec,
) -> Result<BuildExecution, String> {
    let Some((pin, commit)) = toolchain::active_pin() else {
        return Err(native_unavailable_error());
    };
    if let Some(cc_build_id) = spec.compiler_build {
        check_pinned_native_tool(cc_build_id, NativeToolRole::Compiler)
            .map_err(|e| join2("self-hosted compiler load failed: ", &e))?;
    }
    if let Some(ld_build_id) = spec.linker_build {
        check_pinned_native_tool(ld_build_id, NativeToolRole::Linker)
            .map_err(|e| join2("self-hosted linker load failed: ", &e))?;
    }
    let is_sandbox = spec.layout == NativeLayout::Sandbox;
    let exec_after = spec.exec && spec.layout == NativeLayout::Standalone;
    let (mut ws, plan, mut macro_workers, mut provenance, mut inputs) = if let Some(source) =
        spec.frozen
    {
        if !files.is_empty() || is_sandbox {
            return Err(
                "frozen build requires standalone or kernel layout and no RAM inputs".into(),
            );
        }
        let (loaded, mut inputs) = toolchain::load_frozen(source, pin)
            .await
            .map_err(String::from)?;
        let macro_count = loaded.plan.macro_count();
        let inline_count = loaded.plan.inline_macro_workers().len();
        let (generated_files, peak_live_macro_bytes) = if let Some(ref mut scoped_inputs) = inputs {
            let closure = scoped_inputs
                .verify_closure(&loaded.plan)
                .await
                .map_err(|e| join2("frozen build closure verification failed: ", e))?;
            (closure.generated_files, closure.peak_live_macro_bytes)
        } else {
            (0, 0)
        };
        let mut info = String::with_capacity(192);
        write_frozen_provenance(
            &mut info,
            &FrozenProvenance {
                source: &source,
                snapshot: &loaded.plan.snapshot,
                pin: &pin,
                units: loaded.plan.invocations(spec.layout).len(),
                macro_count,
                inline_macro_count: inline_count,
                generated_files,
                peak_live_macro_bytes,
            },
        );
        (
            loaded.workspace,
            loaded.plan,
            Some(loaded.macro_workers),
            info,
            inputs,
        )
    } else {
        let entry_path =
            build_select_native_entry_path(spec.layout, files).map_err(String::from)?;

        let mut ws = Workspace::default();
        for (path, data) in files {
            if NativeBuildSpec::is_reserved_input_path(path) {
                return Err(join3(
                    "native workspace rejects reserved input path '",
                    path,
                    "'",
                ));
            }
            ws.insert_input(path, data.to_vec()).map_err(|e| {
                format_path_errno_err("native workspace input '", path, "' failed", e)
            })?;
        }

        (ws, Plan::single(entry_path), None, String::new(), None)
    };

    // Step 0: expand any v3 isolated proc-macro workers before loading rustc so
    // macro worker binaries and processes never overlap peak compiler memory.
    for (unit_idx, expansion) in plan.macro_expansions() {
        let worker_elf = macro_workers
            .as_ref()
            .and_then(|workers| workers.get(&expansion.worker))
            .ok_or_else(|| join3("missing verified macro worker '", &expansion.worker, "'"))?;
        let req_bytes = ws
            .get(&expansion.request)
            .ok_or_else(|| join3("missing macro request '", &expansion.request, "'"))?
            .to_vec();
        let mut macro_ws = Workspace::default();
        macro_ws
            .insert_input("request", req_bytes)
            .map_err(|e| format_errno_err("macro worker input failed", e))?;
        let macro_cfg = WorkerConfig {
            args: alloc::vec![String::from("macro")],
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: 128 << 20,
            stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
            time_budget_ns: 60_000_000_000,
            depth: 0,
        };
        let macro_proc = HeadlessProcess::load(worker_elf, macro_cfg)?;
        let (expanded, _macro_ws) = worker::run_loaded_worker(macro_proc, macro_ws).await?;
        if expanded.fault_vector.is_some() || expanded.exit_code != 0 || !expanded.stderr.is_empty()
        {
            let err_text = String::from_utf8_lossy(&expanded.stderr);
            let detail = err_text.trim();
            let exit_code = if expanded.exit_code != 0 {
                expanded.exit_code
            } else {
                1
            };
            return Err(format_macro_worker_err(&MacroWorkerExecErrView {
                exit_code,
                unit_idx,
                macro_worker: &expansion.worker,
                fault_vector: expanded.fault_vector,
                include_fault: true,
                worker_allocated_after: process::allocated(),
                arena_bytes_after: mem::vm_arena_used_bytes(),
                detail: if detail.is_empty() {
                    "macro worker failed"
                } else {
                    detail
                },
            }));
        }
        let body = decode_macro_reply(&expanded.stdout).map_err(|e| {
            let reply_err = join2("invalid macro reply: ", e);
            format_macro_worker_err(&MacroWorkerExecErrView {
                exit_code: 1,
                unit_idx,
                macro_worker: &expansion.worker,
                fault_vector: None,
                include_fault: false,
                worker_allocated_after: process::allocated(),
                arena_bytes_after: mem::vm_arena_used_bytes(),
                detail: &reply_err,
            })
        })?;
        ws.insert_input(&expansion.output, body.as_bytes().to_vec())
            .map_err(|e| {
                format_path_errno_err("macro output '", &expansion.output, "' failed", e)
            })?;
    }
    if inputs.is_none() {
        for worker_path in plan.inline_macro_workers() {
            let elf = macro_workers
                .as_mut()
                .and_then(|workers| workers.remove(worker_path))
                .ok_or_else(|| join3("missing verified inline macro worker '", worker_path, "'"))?;
            ws.insert_input(worker_path, elf).map_err(|e| {
                format_path_errno_err("inline macro worker '", worker_path, "' grant failed", e)
            })?;
        }
    }
    drop(macro_workers);

    // Step 1: compile Rust source natively via verified bin/rustc (loaded outside workspace quota).
    let self_hosted_core = plan.self_hosted_core_archives();
    let self_hosted_runtime = plan.has_self_hosted_runtime();
    if is_sandbox && self_hosted_runtime {
        return Err("sandbox builds cannot self-host cranos_hosted".into());
    }
    let target_spec = plan.target_spec();
    if is_sandbox && target_spec != TargetSpec::Hosted {
        return Err("sandbox builds require the hosted target specification".into());
    }
    let unit_count = plan.invocations(spec.layout).len();
    let large_build = self_hosted_core.is_some() || unit_count > 16;
    let res_plan = build_plan_native_resources(
        large_build,
        mem::heap_free_bytes(),
        cranos_runtime::worker::WORKER_STACK_LEN,
        cranos_runtime::worker::WORKER_STACK_MAX_LEN,
    );
    if res_plan.ws_limit_bytes > 0 {
        // Multi-crate and self-hosted sysroot builds stage intermediate `.rlib` archives and
        // `lib.rmeta` inside `/tmp` before link-time pruning reclaims them.
        ws.raise_limits(2048, res_plan.ws_limit_bytes);
    }
    let sysroot_grant = if self_hosted_core.is_some() {
        provenance.push_str(" sysroot=self-hosted");
        if target_spec == TargetSpec::CompilerHost {
            provenance.push_str(" target=x86_64-cranos-none-elf");
        }
        // `cranos_rustc` always loads its own host target specification
        // (`x86_64-unknown-cranos.json`) even when cross-targeting
        // `x86_64-cranos-none-elf.json`, while receiving zero prebuilt `.rlib`s.
        toolchain::SysrootGrant::TargetSpecOnly
    } else if self_hosted_runtime {
        toolchain::SysrootGrant::WithoutHostedRuntime
    } else if is_sandbox {
        toolchain::SysrootGrant::SandboxOnly
    } else {
        toolchain::SysrootGrant::Full
    };
    if self_hosted_runtime {
        provenance.push_str(" runtime=self-hosted");
    }
    if let Some(builtin_json) = target_spec.builtin_json() {
        ws.insert_input(
            target_spec.spec_filename(),
            builtin_json.as_bytes().to_vec(),
        )
        .map_err(|e| format_errno_err("built-in target specification grant failed", e))?;
    }
    let (mut ws, rustc_elf, sysroot) = if let Some(cc_build_id) = spec.compiler_build {
        let (elf, sha) = pinned_native_tool_elf(cc_build_id, NativeToolRole::Compiler)
            .map_err(|e| join2("self-hosted compiler load failed: ", &e))?;
        append_tool_provenance(&mut provenance, "compiler", cc_build_id, &sha);
        let (ws, sysroot) = toolchain::load_native_sysroot(pin, &commit, ws, sysroot_grant)
            .await
            .map_err(|e| join2("native sysroot load failed: ", e))?;
        (ws, Arc::<[u8]>::from(elf), sysroot)
    } else {
        toolchain::load_native_step(pin, &commit, "bin/rustc", ws, sysroot_grant)
            .await
            .map_err(|e| join2("native toolchain load failed: ", e))?
    };
    let mut budget = StageBudgetTracker::new(
        inputs.is_some(),
        plan.live_macro_worker_limit(),
        ws.writable_budget_bytes(),
        match spec.layout {
            NativeLayout::Standalone => cranos_runtime::worker::WORKER_IMAGE_LIMIT,
            NativeLayout::Kernel => cranos_boot_info::slots::MAX_IMAGE,
            NativeLayout::Sandbox => 128 * 1024,
        },
    );
    let mut rustc_slices = 0u64;
    let mut rustc_peak = 0usize;
    let mut compiler_log = String::with_capacity(if large_build { 65536 } else { 4096 });
    let rustc_memory_limit = res_plan.rustc_memory_limit;
    let rustc_stack_len = res_plan.rustc_stack_len;
    let rustc_time_budget_ns = res_plan.rustc_time_budget_ns;
    for (i, mut step) in plan.invocations(spec.layout).enumerate() {
        let mut pending_script_ws: Option<(Workspace, String)> = None;
        if let Some(bs_spec) = plan.unit_build_script(i).cloned() {
            let source = inputs
                .as_mut()
                .ok_or_else(|| String::from("sandboxed build script requires scoped v5 source"))?;
            let script_elf: Vec<u8> = match &bs_spec.kind {
                BuildScriptKind::Elf(script_path) => {
                    source.load_build_script(script_path).await.map_err(|err| {
                        format_native_unit_step_err(
                            "build script load for unit ",
                            i,
                            " failed: ",
                            err,
                        )
                    })?
                }
                BuildScriptKind::Source { .. } => {
                    let bs_inv = plan.build_script_compile_invocation(i).map_err(|err| {
                        format_native_unit_step_err(
                            "build script compile plan for unit ",
                            i,
                            " failed: ",
                            err,
                        )
                    })?;
                    let bs_src_ws = source
                        .grant_build_script_workspace(&plan, i)
                        .await
                        .map_err(|err| {
                            format_native_unit_step_err(
                                "build script source grant for unit ",
                                i,
                                " failed: ",
                                err,
                            )
                        })?;
                    let (bs_ws, bs_sysroot) = toolchain::load_native_sysroot(
                        pin,
                        &commit,
                        bs_src_ws,
                        toolchain::SysrootGrant::Full,
                    )
                    .await
                    .map_err(|e| join2("build script sysroot load failed: ", e))?;
                    let bs_cc_cfg = WorkerConfig {
                        args: bs_inv.args,
                        env: bs_inv.env,
                        stdin: Vec::new(),
                        memory_limit: rustc_memory_limit,
                        stack_len: rustc_stack_len,
                        time_budget_ns: rustc_time_budget_ns,
                        depth: 0,
                    };
                    let bs_cc_proc = HeadlessProcess::load(&rustc_elf, bs_cc_cfg)?;
                    let (bs_cc_out, bs_ws) = worker::run_loaded_worker(bs_cc_proc, bs_ws).await?;
                    if bs_cc_out.fault_vector.is_some() || bs_cc_out.exit_code != 0 {
                        return Err(join2(
                            "native build.rs compilation failed: ",
                            String::from_utf8_lossy(&bs_cc_out.stderr).trim(),
                        ));
                    }
                    let mut bs_ws = bs_ws
                        .seal_output(&bs_inv.output)
                        .map_err(|_| String::from("native build.rs did not produce staticlib"))?;
                    let (bs_ws_loaded, bs_ld_elf, _) = toolchain::load_native_step(
                        pin,
                        &commit,
                        "bin/ld",
                        bs_ws,
                        toolchain::SysrootGrant::ExecutableOnly,
                    )
                    .await
                    .map_err(|e| join2("build script linker load failed: ", e))?;
                    bs_ws = bs_ws_loaded;
                    let _ = bs_ws.prune_for_link(&[
                        &bs_inv.output,
                        &bs_sysroot.core_rlib,
                        &bs_sysroot.builtins_rlib,
                    ]);
                    let bs_ld_cfg = WorkerConfig {
                        args: alloc::vec![
                            String::from("cranos-ld"),
                            String::from("--layout"),
                            String::from("standalone"),
                            String::from("--entry"),
                            String::from("_start"),
                            String::from("-o"),
                            String::from("out/build_script.elf"),
                            bs_inv.output,
                            bs_sysroot.core_rlib,
                            bs_sysroot.builtins_rlib,
                        ],
                        env: Vec::new(),
                        stdin: Vec::new(),
                        memory_limit: res_plan.ld_memory_limit,
                        stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
                        time_budget_ns: res_plan.ld_time_budget_ns,
                        depth: 0,
                    };
                    let bs_ld_proc = HeadlessProcess::load(&bs_ld_elf, bs_ld_cfg)?;
                    drop(bs_ld_elf);
                    let (bs_ld_out, bs_ws) = worker::run_loaded_worker(bs_ld_proc, bs_ws).await?;
                    if bs_ld_out.fault_vector.is_some() || bs_ld_out.exit_code != 0 {
                        return Err(join2(
                            "native build.rs link failed: ",
                            String::from_utf8_lossy(&bs_ld_out.stderr).trim(),
                        ));
                    }
                    bs_ws
                        .get("out/build_script.elf")
                        .map(|b| b.to_vec())
                        .ok_or_else(|| String::from("native build.rs link produced no ELF"))?
                }
            };
            let script_ws = source
                .grant_build_script_workspace(&plan, i)
                .await
                .map_err(|err| {
                    format_native_unit_step_err(
                        "build script workspace for unit ",
                        i,
                        " failed: ",
                        err,
                    )
                })?;
            let script_env = plan.build_script_env(i, "/out").map_err(|err| {
                format_native_unit_step_err("build script env for unit ", i, " failed: ", err)
            })?;
            let script_cfg = WorkerConfig {
                args: alloc::vec![String::from("build-script-build")],
                env: script_env,
                stdin: Vec::new(),
                memory_limit: 64 << 20,
                stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
                time_budget_ns: 30_000_000_000,
                depth: 0,
            };
            let script_proc = HeadlessProcess::load(&script_elf, script_cfg)?;
            drop(script_elf);
            let (script_out, script_ws_after) =
                worker::run_loaded_worker(script_proc, script_ws).await?;
            if script_out.fault_vector.is_some() || script_out.exit_code != 0 {
                return Err(format_native_unit_step_err(
                    "sandboxed build script for unit ",
                    i,
                    " failed: ",
                    if script_out.fault_vector.is_some() {
                        "hardware fault"
                    } else {
                        "non-zero exit status"
                    },
                ));
            }
            let manifest_dir = plan.unit_manifest_dir(i).unwrap_or("/");
            let delta = parse_build_script_stdout(
                &script_out.stdout,
                bs_spec.expected_stdout_sha256,
                manifest_dir,
                source.index(),
                true,
            )
            .map_err(|err| {
                format_native_unit_step_err(
                    "sandboxed build script stdout for unit ",
                    i,
                    " rejected: ",
                    err,
                )
            })?;
            let out_dir_virt = plan
                .unit_out_dir_path(i)
                .unwrap_or_else(|| String::from("/out"));
            let has_out_files = script_ws_after.iter().any(|(p, _)| p.starts_with("out/"));
            Plan::apply_build_script_delta_to_invocation(
                &mut step,
                &delta,
                has_out_files.then_some(out_dir_virt.as_str()),
            )
            .map_err(|err| {
                format_native_unit_step_err(
                    "sandboxed build script settings for unit ",
                    i,
                    " rejected: ",
                    err,
                )
            })?;
            if has_out_files {
                pending_script_ws = Some((script_ws_after, out_dir_virt));
            }
        }
        let output = step.output;
        let mut env = step.env;
        env.push((String::from("RUSTC_BOOTSTRAP"), String::from("1")));
        let rustc_cfg = WorkerConfig {
            args: step.args,
            env,
            stdin: Vec::new(),
            memory_limit: rustc_memory_limit,
            stack_len: rustc_stack_len,
            time_budget_ns: rustc_time_budget_ns,
            depth: 0,
        };
        if let Some(source) = &mut inputs {
            ws = source.grant(&plan, i, ws).await.map_err(|err| {
                format_native_unit_step_err("native source grant for unit ", i, " failed: ", err)
            })?;
        }
        if let Some((script_ws_after, out_dir_virt)) = pending_script_ws {
            let _ = harvest_build_script_outputs(
                &script_ws_after,
                out_dir_virt.trim_start_matches('/'),
                Some(&mut ws),
            )
            .map_err(|err| {
                format_native_unit_step_err(
                    "sandboxed build script output harvest for unit ",
                    i,
                    " failed: ",
                    err,
                )
            })?;
        }
        budget.begin_stage(&ws).map_err(|err| {
            format_native_unit_step_err("native build stage ", i, " budget failed: ", err)
        })?;
        let unit_start = crate::cpu::now_nanos();
        let rustc_proc = HeadlessProcess::load(&rustc_elf, rustc_cfg)?;
        let (comp, next) = worker::run_loaded_worker(rustc_proc, ws).await?;
        let unit_ms = crate::cpu::now_nanos().saturating_sub(unit_start) / 1_000_000;
        if large_build && (unit_ms >= 2000 || i % 32 == 0 || i + 1 == unit_count) {
            crate::kprintln!(
                "[native-build] unit={i}/{unit_count} out={output} ms={unit_ms} slices={} peak_mib={}",
                comp.slices,
                comp.peak_bytes >> 20
            );
        }
        if comp.fault_vector.is_some() || comp.exit_code != 0 {
            let comp_err = String::from_utf8_lossy(&comp.stderr);
            let detail = if comp_err.trim().is_empty() {
                format_native_rustc_crash_err(comp.exit_code, comp.fault_vector, comp.fault_rip)
            } else {
                String::from(comp_err.trim())
            };
            let exit_code = if comp.fault_vector.is_some() && comp.exit_code == 0 {
                1
            } else {
                comp.exit_code
            };
            return Err(format_native_rustc_unit_err(&NativeRustcUnitErrView {
                exit_code,
                unit_idx: i,
                rustc_slices: comp.slices,
                rustc_peak_bytes: comp.peak_bytes,
                worker_allocated_after: process::allocated(),
                arena_bytes_after: mem::vm_arena_used_bytes(),
                provenance: &provenance,
                detail: &detail,
            }));
        }

        rustc_slices = rustc_slices.saturating_add(comp.slices);
        rustc_peak = rustc_peak.max(comp.peak_bytes);
        ws = next
            .seal_output(&output)
            .map_err(|_| join2("native compiler did not produce ", &output))?;
        budget.finish_stage(&ws).map_err(|err| {
            format_native_unit_step_err("native build stage ", i, " seal budget failed: ", err)
        })?;
        const MAX_COMPILER_LOG_BYTES: usize = 256 * 1024;
        append_capped_compiler_log_into(&mut compiler_log, &comp.stdout, MAX_COMPILER_LOG_BYTES);
        append_capped_compiler_log_into(&mut compiler_log, &comp.stderr, MAX_COMPILER_LOG_BYTES);
    }
    drop(rustc_elf);

    drop(inputs);
    // Step 2: link natively via verified bin/ld or an explicitly selected pinned native linker
    // build (for self-hosting bootstrap without mutating the immutable CRANBLD1 volume).
    let (ws, ld_elf) = if let Some(ld_build_id) = spec.linker_build {
        let (elf, sha) = pinned_native_tool_elf(ld_build_id, NativeToolRole::Linker)
            .map_err(|e| join2("self-hosted linker load failed: ", &e))?;
        append_tool_provenance(&mut provenance, "linker", ld_build_id, &sha);
        (ws, Arc::<[u8]>::from(elf))
    } else {
        let (ws, ld_elf, _) = toolchain::load_native_step(
            pin,
            &commit,
            "bin/ld",
            ws,
            toolchain::SysrootGrant::ExecutableOnly,
        )
        .await
        .map_err(|e| join2("native linker load failed: ", e))?;
        (ws, ld_elf)
    };
    let (link_core, link_builtins) =
        self_hosted_core.unwrap_or((sysroot.core_rlib, sysroot.builtins_rlib));
    let mut ws = ws;
    let _reclaimed = ws.prune_for_link(&[Plan::output(spec.layout), &link_core, &link_builtins]);
    budget.record_link_prune(&ws);
    if spec.frozen.is_some() {
        let s = budget.summary();
        append_archive_budget_provenance_into(
            &mut provenance,
            s.peak_archive_bytes,
            s.reclaimed_archive_bytes,
        );
    }
    let mut ld_args = Vec::with_capacity(if exec_after { 11 } else { 10 });
    ld_args.push(String::from("cranos-ld"));
    ld_args.push(String::from("--layout"));
    ld_args.push(String::from(spec.layout.as_str()));
    ld_args.push(String::from("--entry"));
    ld_args.push(String::from("_start"));
    if exec_after {
        ld_args.push(String::from("--exec"));
    }
    ld_args.push(String::from("-o"));
    ld_args.push(join2("out/", spec.layout.output_name()));
    ld_args.push(String::from(Plan::output(spec.layout)));
    ld_args.push(link_core);
    ld_args.push(link_builtins);

    let ld_plan = build_plan_native_resources(
        large_build,
        mem::heap_free_bytes(),
        cranos_runtime::worker::WORKER_STACK_LEN,
        cranos_runtime::worker::WORKER_STACK_MAX_LEN,
    );
    let ld_cfg = WorkerConfig {
        args: ld_args,
        env: Vec::new(),
        stdin: Vec::new(),
        memory_limit: ld_plan.ld_memory_limit,
        stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
        time_budget_ns: ld_plan.ld_time_budget_ns,
        depth: 0,
    };
    let ld_proc = HeadlessProcess::load(&ld_elf, ld_cfg)?;
    drop(ld_elf);
    let (linked, ws) = worker::run_loaded_worker(ld_proc, ws).await?;
    let combined_log =
        finalize_combined_build_log_in_place(compiler_log, &linked.stdout, &linked.stderr);
    let arena_after = mem::vm_arena_used_bytes();
    let mut metrics = String::with_capacity(192 + provenance.len());
    write_native_build_metrics_into(
        spec.layout.as_str(),
        rustc_slices,
        rustc_peak,
        linked.slices,
        linked.peak_bytes,
        process::allocated(),
        arena_after,
        &provenance,
        &mut metrics,
    );
    if linked.fault_vector.is_some() || linked.exit_code != 0 {
        let exit_code = if linked.fault_vector.is_some() && linked.exit_code == 0 {
            1
        } else {
            linked.exit_code
        };
        return Err(format_native_linker_fault_err(
            exit_code,
            &metrics,
            linked.fault_vector,
            combined_log.trim(),
        ));
    }

    let expected_name = spec.layout.output_name();
    let mut out_files: Vec<(String, Vec<u8>)> = Vec::with_capacity(4);
    let mut produced_valid_elf = false;
    for (path, data) in ws.into_files() {
        if let Some(rel) = build_validate_out_rel_path(&path) {
            if build_is_expected_elf_output(rel, expected_name, &data) {
                budget.check_link_output(data.len()).map_err(|e| {
                    format_native_linker_output_err(
                        NativeLinkerOutputErrKind::Rejected,
                        &metrics,
                        expected_name,
                        e,
                    )
                })?;
                if spec.layout == NativeLayout::Kernel {
                    cranos_runtime::kernel_guest::plan_candidate_kernel(&data).map_err(|e| {
                        format_native_linker_output_err(
                            NativeLinkerOutputErrKind::InvalidKernel,
                            &metrics,
                            expected_name,
                            e,
                        )
                    })?;
                }
                produced_valid_elf = true;
            }
            out_files.push((String::from(rel), data));
        }
    }
    if !produced_valid_elf {
        return Err(format_native_linker_output_err(
            NativeLinkerOutputErrKind::Missing,
            &metrics,
            expected_name,
            combined_log.trim(),
        ));
    }
    out_files.push((String::from(".vm_status.txt"), b"0".to_vec()));
    out_files.push((
        String::from(".vm_log.txt"),
        combined_log.as_bytes().to_vec(),
    ));
    Ok(BuildExecution {
        backend: BuildBackend::NativeProcess,
        fallback_log: combined_log,
        metrics,
        arena_bytes_after: arena_after,
        out_files,
    })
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

fn build_probe_elf64_rel(
    text: &[u8],
    rodata: &[u8],
    sym_defs: &[(&str, u8, u16, u64, u64)],
    relas: &[(u64, u32, u32, i64)],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(probe_elf64_rel_capacity(
        text.len(),
        rodata.len(),
        sym_defs.len(),
        relas.len(),
    ));
    build_probe_elf64_rel_into(text, rodata, sym_defs, relas, &mut out);
    out
}

struct KernelNativeProbeBackend;

impl cranos_runtime::cargo_pipeline::UnitCompilerBackend for KernelNativeProbeBackend {
    fn compile_unit(
        &mut self,
        req: &cranos_runtime::cargo_pipeline::UnitCompileRequest<'_>,
    ) -> Result<cranos_runtime::cargo_pipeline::CompiledUnitOutput, String> {
        use cranos_runtime::cargo_graph::UnitKind;
        use cranos_runtime::cargo_pipeline::{ArtifactKind, CompiledUnitOutput};
        use cranos_runtime::elf_archive::{ArchiveWriteMember, write_gnu_archive};
        use cranos_runtime::proc_macro_sandbox::ResourceUsageSample;

        match req.unit.kind {
            UnitKind::BuildScript => {
                let stdout = "cargo::rustc-cfg=cranos_pipe_ring3\n\
                              cargo::rustc-env=BUILD_TAG=v1\n\
                              cargo::rerun-if-changed=build.rs\n";
                Ok(CompiledUnitOutput {
                    kind: ArtifactKind::BuildScriptOutput,
                    bytes: stdout.as_bytes().to_vec(),
                    build_script_stdout: Some(String::from(stdout)),
                    sandbox_usage: Some(ResourceUsageSample {
                        elapsed_wall_ms: 4,
                        peak_memory_mib: 16,
                        output_bytes: stdout.len() as u64,
                    }),
                })
            }
            UnitKind::Lib => {
                let msg = b"CRANOS_CARGO_PIPE_RING3_OK";
                let text = build_probe_lib_text_stub(msg.len() as u32);

                let obj = build_probe_elf64_rel(
                    &text,
                    msg,
                    &[
                        ("cranos_pipe_emit", 0x12, 3, 0, text.len() as u64),
                        ("CRANOS_PIPE_MSG", 0x11, 4, 0, msg.len() as u64),
                    ],
                    &[(13, 2, 2, -4)], // R_X86_64_PC32 -> CRANOS_PIPE_MSG
                );
                let rlib = write_gnu_archive(&[
                    ArchiveWriteMember {
                        name: "lib.rmeta",
                        data: b"cranos-rmeta:banner_lib",
                        defined_symbols: &[],
                    },
                    ArchiveWriteMember {
                        name: "banner_lib.0.rcgu.o",
                        data: &obj,
                        defined_symbols: &["cranos_pipe_emit", "CRANOS_PIPE_MSG"],
                    },
                ])
                .map_err(|e| format_prefixed_display("write_gnu_archive: ", e))?;
                Ok(CompiledUnitOutput {
                    kind: ArtifactKind::RlibArchive,
                    bytes: rlib,
                    build_script_stdout: None,
                    sandbox_usage: None,
                })
            }
            UnitKind::Bin => {
                let has_cfg = req
                    .invocation
                    .args
                    .windows(2)
                    .any(|w| w[0] == "--cfg" && w[1] == "cranos_pipe_ring3");
                if !has_cfg {
                    return Err(String::from(
                        "missing validated build.rs --cfg cranos_pipe_ring3",
                    ));
                }
                let tag = req
                    .extra_env
                    .iter()
                    .find(|(k, _)| k == "BUILD_TAG")
                    .map(|(_, v)| v.as_str())
                    .ok_or_else(|| String::from("missing validated build.rs BUILD_TAG env"))?;
                let suffix = join3(" tag=", tag, "\n");
                let text = build_probe_bin_text_stub(suffix.len() as u32);

                let obj = build_probe_elf64_rel(
                    &text,
                    suffix.as_bytes(),
                    &[
                        ("_start", 0x12, 3, 0, text.len() as u64),
                        ("CRANOS_TAG_SUFFIX", 0x11, 4, 0, suffix.len() as u64),
                        ("cranos_pipe_emit", 0x10, 0, 0, 0),
                    ],
                    &[
                        (5, 3, 4, -4),  // R_X86_64_PLT32 -> cranos_pipe_emit (from libbanner_lib.rlib)
                        (26, 2, 2, -4), // R_X86_64_PC32  -> CRANOS_TAG_SUFFIX
                    ],
                );
                Ok(CompiledUnitOutput {
                    kind: ArtifactKind::Object,
                    bytes: obj,
                    build_script_stdout: None,
                    sandbox_usage: None,
                })
            }
            UnitKind::ProcMacro => Err(String::from("unexpected proc-macro unit in probe")),
        }
    }
}

pub fn run_native_cargo_pipeline_probe_json() -> Result<String, String> {
    use cranos_runtime::cargo_graph::{
        BuildGraph, BuildPlanConfig, Lockfile, Manifest, PackageSourceInput,
        parse_workspace_defaults,
    };
    use cranos_runtime::cargo_pipeline::{
        ArtifactStore, CargoPipeline, MemoryArtifactStore, NeverCancel, PipelineConfig,
    };
    use cranos_runtime::elf_link::{LinkConfig, LinkLayout};

    let linux_guest_launches = 0u64;
    let defaults =
        parse_workspace_defaults("[workspace.package]\nedition = \"2024\"\nversion = \"0.1.0\"\n")
            .map_err(|e| format_prefixed_display("workspace defaults: ", e))?;
    let lock = Lockfile::parse(
        "version = 4\n\n\
         [[package]]\nname = \"banner-lib\"\nversion = \"0.1.0\"\n\n\
         [[package]]\nname = \"pipe-app\"\nversion = \"0.1.0\"\n\
         dependencies = [\n \"banner-lib 0.1.0\",\n]\n",
    )
    .map_err(|e| format_prefixed_display("lockfile: ", e))?;

    let banner_man = Manifest::parse(
        "[package]\nname = \"banner-lib\"\nversion.workspace = true\nedition.workspace = true\n",
        Some(&defaults),
    )
    .map_err(|e| format_prefixed_display("banner manifest: ", e))?;
    let app_man = Manifest::parse(
        "[package]\nname = \"pipe-app\"\nversion.workspace = true\nedition.workspace = true\n\
         build = \"build.rs\"\n\n\
         [[bin]]\nname = \"pipe-app\"\npath = \"src/main.rs\"\n\n\
         [dependencies]\nbanner-lib = \"0.1.0\"\n",
        Some(&defaults),
    )
    .map_err(|e| format_prefixed_display("app manifest: ", e))?;

    let packages = alloc::vec![
        PackageSourceInput {
            manifest: banner_man,
            source_tree_sha256: cranos_boot_info::digest::sha256(b"banner-lib-v1"),
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: app_man,
            source_tree_sha256: cranos_boot_info::digest::sha256(b"pipe-app-v1"),
            has_default_build_rs: true,
        },
    ];
    let mut plan_cfg = BuildPlanConfig::cranos_default(
        "pipe-app",
        cranos_boot_info::digest::sha256(b"cranos-native-kernel-probe"),
    );
    plan_cfg.root_bin = Some(String::from("pipe-app"));
    let graph = BuildGraph::plan(&lock, &packages, &plan_cfg)
        .map_err(|e| format_prefixed_display("graph plan: ", e))?;

    let pipe_cfg = PipelineConfig {
        link_config: LinkConfig {
            layout: LinkLayout::Standalone,
            entry: String::from("_start"),
            gc_sections: true,
        },
        ..PipelineConfig::default()
    };

    // Run 1: cold compile + native elf_link + elf_loader_policy validation.
    let mut store = MemoryArtifactStore::new();
    let mut backend = KernelNativeProbeBackend;
    let run1 = CargoPipeline::execute(
        &graph,
        &pipe_cfg,
        &mut store,
        &mut backend,
        &[],
        &NeverCancel,
    )
    .map_err(|e| format_prefixed_display("pipeline run 1: ", e))?;
    let bin1 = run1
        .linked_bins
        .first()
        .ok_or_else(|| String::from("pipeline produced no linked binary"))?;
    // Execute the freshly linked static ELF64 binary directly inside a real Ring-3 HeadlessProcess
    // without cloning the ELF vector.
    let worker_cfg = WorkerConfig {
        args: alloc::vec![String::from("pipe-app")],
        env: Vec::new(),
        stdin: Vec::new(),
        memory_limit: 16 << 20,
        stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
        time_budget_ns: 5_000_000_000,
        depth: 0,
    };
    let proc = {
        let elf_entry = store
            .get_verified(&bin1.cache_key)
            .map_err(|_| String::from("linked ELF integrity check failed"))?
            .ok_or_else(|| String::from("linked ELF missing from artifact store"))?;
        HeadlessProcess::load(&elf_entry.bytes, worker_cfg)
            .map_err(|e| join2("Ring-3 load failed: ", &e))?
    };
    #[expect(clippy::result_large_err)]
    let (outcome, _ws) = cranos_runtime::drive(
        worker::run_loaded_worker(proc, Workspace::default()),
        || {
            core::hint::spin_loop();
            Ok(())
        },
    )
    .map_err(|e| join2("Ring-3 execution failed: ", &e))?;
    let ring3_stdout = String::from_utf8_lossy(&outcome.stdout);
    let allocated_after = process::allocated();

    // Persist cache to CRNART01, prove 1-bit tamper rejection in place (0 blob clone), reload,
    // and prove 100% cache hit.
    let mut crnart01_blob = store
        .encode_crnart01()
        .map_err(|e| format_prefixed_display("CRNART01 encode failed: ", e))?;
    if let Some(last) = crnart01_blob.last_mut() {
        *last ^= 0x01;
    }
    let crnart01_tamper_rejected = MemoryArtifactStore::decode_crnart01(&crnart01_blob).is_err();
    if let Some(last) = crnart01_blob.last_mut() {
        *last ^= 0x01;
    }

    let mut reloaded = MemoryArtifactStore::decode_crnart01(&crnart01_blob)
        .map_err(|e| format_prefixed_display("CRNART01 decode failed: ", e))?;
    let run2 = CargoPipeline::execute(
        &graph,
        &pipe_cfg,
        &mut reloaded,
        &mut backend,
        &[],
        &NeverCancel,
    )
    .map_err(|e| format_prefixed_display("pipeline run 2: ", e))?;
    let bin2 = run2
        .linked_bins
        .first()
        .ok_or_else(|| String::from("cached run produced no linked binary"))?;
    let elf_sha256_deterministic =
        bin1.elf_sha256 == bin2.elf_sha256 && run1.reproducible_sha256 == run2.reproducible_sha256;

    let archive_members_loaded = bin1
        .link_stats
        .as_ref()
        .map_or(0, |s| s.archive_members_loaded);

    let mut out = String::with_capacity(640 + ring3_stdout.len());
    write_cargo_pipeline_probe_json(
        &mut out,
        &CargoPipelineProbeView {
            linux_guest_launches,
            total_units: run1.total_units,
            total_waves: run1.total_waves,
            first_run_compiled_units: run1.compiled_units,
            first_run_cached_units: run1.cached_units,
            second_run_compiled_units: run2.compiled_units,
            second_run_cached_units: run2.cached_units,
            archive_members_loaded,
            elf_bytes: bin1.elf_bytes,
            elf_sha256: &bin1.elf_sha256,
            elf_sha256_deterministic,
            loader_regions: bin1.loader_plan.region_count,
            crnart01_bytes: crnart01_blob.len(),
            crnart01_entries: reloaded.entry_count(),
            crnart01_tamper_rejected,
            ring3_exit_code: outcome.exit_code,
            ring3_fault_vector: outcome.fault_vector,
            ring3_syscalls: outcome.syscalls,
            allocated_bytes: allocated_after,
            ring3_stdout: ring3_stdout.as_ref(),
        },
    );
    Ok(out)
}

pub fn run_stage3_frozen_verify_json(body: &str) -> Result<String, String> {
    let val: serde_json::Value = serde_json::from_str(body)
        .map_err(|_| String::from("invalid stage3 verify JSON payload"))?;
    let pin_str = val
        .get("pin")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| String::from("missing frozen volume pin"))?;
    let compiler_str = val
        .get("compiler_pin")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| String::from("missing compiler_pin"))?;
    let pin = cranos_runtime::toolchain::digest(pin_str).map_err(String::from)?;
    let compiler_pin = cranos_runtime::toolchain::digest(compiler_str).map_err(String::from)?;
    let macro_request = val
        .get("macro_request")
        .and_then(serde_json::Value::as_str)
        .map(String::from);
    let target_macro = val
        .get("macro_worker")
        .and_then(serde_json::Value::as_str)
        .map(String::from);

    fn poll_nvme<T>() -> Result<(), T> {
        crate::nvme::background::poll();
        core::hint::spin_loop();
        Ok(())
    }
    let (loaded, mut inputs) =
        cranos_runtime::drive(toolchain::open_frozen_volume(pin, compiler_pin), poll_nvme)
            .map_err(String::from)?;
    let closure = cranos_runtime::drive(inputs.verify_closure(&loaded.plan), poll_nvme)
        .map_err(String::from)?;

    let mut build_scripts_executed = 0usize;
    let mut build_script_directives = 0usize;
    let mut build_script_generated_files = 0usize;
    let mut build_script_generated_bytes = 0usize;
    let mut last_generated_sha = String::new();

    for i in 0..loaded.plan.unit_count() {
        let Some(bs_spec) = loaded.plan.unit_build_script(i).cloned() else {
            continue;
        };
        let BuildScriptKind::Elf(script_path) = &bs_spec.kind else {
            continue;
        };
        let script_elf = cranos_runtime::drive(inputs.load_build_script(script_path), poll_nvme)
            .map_err(String::from)?;
        let script_ws = cranos_runtime::drive(
            inputs.grant_build_script_workspace(&loaded.plan, i),
            poll_nvme,
        )
        .map_err(String::from)?;
        let script_env = loaded
            .plan
            .build_script_env(i, "/out")
            .map_err(String::from)?;
        let script_cfg = WorkerConfig {
            args: alloc::vec![String::from("build-script-build")],
            env: script_env,
            stdin: Vec::new(),
            memory_limit: 64 << 20,
            stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
            time_budget_ns: 30_000_000_000,
            depth: 0,
        };
        let script_proc = HeadlessProcess::load(&script_elf, script_cfg)?;
        drop(script_elf);
        let (script_out, script_ws_after) =
            cranos_runtime::drive(worker::run_loaded_worker(script_proc, script_ws), poll_nvme)?;
        if script_out.fault_vector.is_some() || script_out.exit_code != 0 {
            return Err(join2(
                "sandboxed build script failed: ",
                String::from_utf8_lossy(&script_out.stderr).trim(),
            ));
        }
        let manifest_dir = loaded.plan.unit_manifest_dir(i).unwrap_or("/");
        let delta = parse_build_script_stdout(
            &script_out.stdout,
            bs_spec.expected_stdout_sha256,
            manifest_dir,
            inputs.index(),
            true,
        )
        .map_err(String::from)?;
        let out_dir_virt = loaded
            .plan
            .unit_out_dir_path(i)
            .unwrap_or_else(|| String::from("/out"));
        let harvested = harvest_build_script_outputs(
            &script_ws_after,
            out_dir_virt.trim_start_matches('/'),
            None,
        )
        .map_err(String::from)?;
        drop(script_ws_after);
        if process::allocated() != 0 {
            return Err(String::from("build script leaked worker memory"));
        }
        build_scripts_executed += 1;
        build_script_directives += delta.directives_applied;
        for h in &harvested {
            build_script_generated_files += 1;
            build_script_generated_bytes += h.bytes;
            last_generated_sha.clear();
            for b in h.sha256 {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                last_generated_sha.push(HEX[(b >> 4) as usize] as char);
                last_generated_sha.push(HEX[(b & 0x0f) as usize] as char);
            }
        }
    }

    let mut macro_workers_executed = 0usize;
    let mut macro_reply_preview = String::new();
    for worker_path in loaded.plan.referenced_macro_workers() {
        let worker_elf = cranos_runtime::drive(inputs.load_macro_worker(worker_path), poll_nvme)
            .map_err(String::from)?;
        let use_custom = macro_request.is_some()
            && target_macro
                .as_deref()
                .is_none_or(|wanted| wanted == worker_path);
        let req_str = if use_custom {
            macro_request.as_deref().unwrap_or("")
        } else {
            "CRNMAC1\n__stage3_probe__\n0\n"
        };
        let mut macro_ws = Workspace::default();
        macro_ws
            .insert_input("request", req_str.as_bytes().to_vec())
            .map_err(|_| String::from("macro probe workspace setup failed"))?;
        let macro_cfg = WorkerConfig {
            args: alloc::vec![String::from("macro")],
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: 64 << 20,
            stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
            time_budget_ns: 15_000_000_000,
            depth: 0,
        };
        let macro_proc = HeadlessProcess::load(&worker_elf, macro_cfg)?;
        drop(worker_elf);
        let (outcome, _ws_after) =
            cranos_runtime::drive(worker::run_loaded_worker(macro_proc, macro_ws), poll_nvme)?;
        if outcome.fault_vector.is_some() {
            return Err(join2("isolated proc-macro worker faulted: ", worker_path));
        }
        if use_custom {
            if outcome.exit_code != 0 {
                return Err(join2(
                    "isolated proc-macro worker rejected request: ",
                    String::from_utf8_lossy(&outcome.stderr).trim(),
                ));
            }
            let body = decode_macro_reply(&outcome.stdout).map_err(String::from)?;
            if macro_reply_preview.is_empty() {
                macro_reply_preview.push_str(body);
            }
        } else if outcome.exit_code != 2 || outcome.stderr.as_slice() != b"unknown macro" {
            return Err(join2(
                "isolated proc-macro worker protocol check failed: ",
                worker_path,
            ));
        }
        if process::allocated() != 0 {
            return Err(String::from("proc-macro worker leaked worker memory"));
        }
        macro_workers_executed += 1;
    }

    let worker_allocated_after = process::allocated();
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let payload = serde_json::json!({
        "ok": true,
        "linux_guest_launches": 0u64,
        "units": closure.units,
        "total_source_files": closure.total_source_files,
        "total_source_bytes": closure.total_source_bytes,
        "max_unit_files": closure.max_unit_files,
        "max_unit_source_bytes": closure.max_unit_source_bytes,
        "generated_files": closure.generated_files,
        "generated_bytes": closure.generated_bytes,
        "build_scripts": closure.build_scripts,
        "build_script_elf_bytes": closure.build_script_elf_bytes,
        "build_scripts_executed": build_scripts_executed,
        "build_script_directives": build_script_directives,
        "build_script_generated_files": build_script_generated_files,
        "build_script_generated_bytes": build_script_generated_bytes,
        "last_generated_sha256": last_generated_sha,
        "distinct_macro_workers": closure.distinct_macro_workers,
        "total_macro_worker_bytes": closure.total_macro_worker_bytes,
        "peak_live_macro_workers": closure.peak_live_macro_workers,
        "peak_live_macro_bytes": closure.peak_live_macro_bytes,
        "live_macro_budget_bytes": closure.live_macro_budget_bytes,
        "macro_workers_executed": macro_workers_executed,
        "macro_reply": macro_reply_preview,
        "worker_allocated_after": worker_allocated_after,
        "arena_bytes_after": arena_bytes_after,
    });
    Ok(payload.to_string())
}

pub fn backend_capabilities_json() -> String {
    let caps = toolchain::active_backend_capabilities();
    let payload = serde_json::json!({
        "ok": true,
        "cranelift_present": caps.cranelift_present,
        "llvm_present": caps.llvm_present,
        "cranos_ld_present": caps.cranos_ld_present,
        "lld_present": caps.lld_present,
        "kernel_linker_script_present": caps.kernel_linker_script_present,
        "kernel_target_spec_present": caps.kernel_target_spec_present,
        "nak_compiler_present": caps.nak_compiler_present,
        "pinned_nak_compiler_id": cranos_runtime::native_llvm_shader_provenance::PINNED_NAK_COMPILER_ID,
        "naga_provenance_version": cranos_runtime::native_llvm_shader_provenance::NAGA_PROVENANCE_VERSION,
        "linux_guest_boots": linux_guest_boots(),
    });
    payload.to_string()
}

pub fn run_llvm_lld_shader_provenance_verify_json(body: &str) -> Result<String, String> {
    use cranos_runtime::native_llvm_shader_provenance::{
        BackendSelectionError, CodegenBackend, KERNEL_LINKER_SCRIPT_PATH, KERNEL_TARGET_SPEC_PATH,
        NAGA_PROVENANCE_VERSION, NativeLinker, PINNED_NAK_COMPILER_ID, ShaderBuildArtifact,
        ShaderCompilerOrigin, ShaderProvenanceError, SimdFeatureSet, TOOL_LLD, TOOL_NAK_COMPILE,
        decode_and_verify_shader_provenance_manifest, encode_shader_provenance_manifest,
        plan_codegen_args, plan_linker_args, verify_shader_artifact_provenance,
    };
    use cranos_runtime::ring3_shader_compiler::{
        RING3_NAK_INPUT_PATH, RING3_NAK_NO_SPAWN_DEPTH, RING3_NAK_OUTPUT_PATH,
    };
    use cranos_runtime::shader_handles::{CrnpStageKey, encode_crnp_v2_pack, fnv1a64};
    use cranos_runtime::wgsl_pipeline::ShaderStage;
    use cranos_runtime::worker::WORKER_IMAGE_LIMIT;

    fn poll_nvme<T>() -> Result<(), T> {
        crate::nvme::background::poll();
        core::hint::spin_loop();
        Ok(())
    }

    fn hex_sha(id: [u8; 32]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for b in id {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }

    let val: serde_json::Value = serde_json::from_str(body)
        .map_err(|_| String::from("invalid llvm_lld_shader verify JSON payload"))?;
    let pin_str = val
        .get("pin")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| String::from("missing CRANBLD1 volume pin"))?;
    let req_backend_str = val
        .get("backend")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("cranelift");
    let req_linker_str = val
        .get("linker")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("cranos-ld");
    let req_simd_str = val
        .get("simd")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let run_shader_probe = val
        .get("run_shader_probe")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let run_lld_probe = val
        .get("run_lld_probe")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);

    let pin = cranos_runtime::toolchain::digest(pin_str).map_err(String::from)?;
    let backend = CodegenBackend::parse(req_backend_str).map_err(|e| String::from(e.as_str()))?;
    let linker = NativeLinker::parse(req_linker_str).map_err(|e| String::from(e.as_str()))?;
    let simd = SimdFeatureSet::parse_csv(req_simd_str).map_err(|e| String::from(e.as_str()))?;

    let boots_before = linux_guest_boots();
    let mut cat =
        cranos_runtime::drive(toolchain::open_catalog(pin), poll_nvme).map_err(String::from)?;
    let caps = cat.capabilities();
    caps.validate_selection(backend, linker, NativeLayout::Kernel, &simd)
        .map_err(|e| String::from(e.as_str()))?;
    toolchain::record_active_backend_capabilities(caps);

    // Validate canonical SIMD/LLVM & LLD invocation plans.
    let llvm_simd =
        SimdFeatureSet::parse_csv("avx2,fma,f16c").map_err(|e| String::from(e.as_str()))?;
    let llvm_plan = plan_codegen_args(
        CodegenBackend::Llvm,
        NativeLayout::Kernel,
        &llvm_simd,
        "cranos_kernel",
        "2024",
        "tmp/libkernel.a",
        "cranos/src/lib.rs",
    )
    .map_err(|e| String::from(e.as_str()))?;
    let lld_kernel_plan = plan_linker_args(
        NativeLinker::Lld,
        NativeLayout::Kernel,
        "out/kernel.elf",
        &["tmp/libkernel.a"],
        false,
    )
    .map_err(|e| String::from(e.as_str()))?;

    let mut lld_probe_stdout = String::new();
    if run_lld_probe && caps.lld_present {
        let (lld_elf, _) = cranos_runtime::drive(
            cat.load_verified_file(TOOL_LLD, WORKER_IMAGE_LIMIT),
            poll_nvme,
        )
        .map_err(String::from)?;
        let (kernel_ld_bytes, _) = cranos_runtime::drive(
            cat.load_verified_file(KERNEL_LINKER_SCRIPT_PATH, 64 * 1024),
            poll_nvme,
        )
        .map_err(String::from)?;
        let mut lld_ws = Workspace::default();
        lld_ws
            .insert_input(KERNEL_LINKER_SCRIPT_PATH, kernel_ld_bytes)
            .map_err(|_| String::from("failed to stage link/kernel.ld for lld probe"))?;
        let lld_cfg = WorkerConfig {
            args: lld_kernel_plan.clone(),
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: 64 << 20,
            stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
            time_budget_ns: 15_000_000_000,
            depth: 0,
        };
        let lld_proc = HeadlessProcess::load(&lld_elf, lld_cfg)?;
        drop(lld_elf);
        let (lld_out, _lld_ws_after) =
            cranos_runtime::drive(worker::run_loaded_worker(lld_proc, lld_ws), poll_nvme)?;
        if lld_out.fault_vector.is_some() || lld_out.exit_code != 0 {
            return Err(join2(
                "Ring-3 bin/lld probe failed: ",
                String::from_utf8_lossy(&lld_out.stderr).trim(),
            ));
        }
        lld_probe_stdout.push_str(String::from_utf8_lossy(&lld_out.stdout).trim());
        if process::allocated() != 0 {
            return Err(String::from("Ring-3 bin/lld probe leaked worker pages"));
        }
    }

    let mut nak_elf_sha_hex = String::new();
    let mut crnv_sha_hex = String::new();
    let mut crnp_sha_hex = String::new();
    let mut manifest_sha_hex = String::new();
    let mut adversarial_denials = 0u32;

    if run_shader_probe && caps.nak_compiler_present {
        let (nak_elf, nak_sha) = cranos_runtime::drive(
            cat.load_verified_file(TOOL_NAK_COMPILE, WORKER_IMAGE_LIMIT),
            poll_nvme,
        )
        .map_err(String::from)?;
        nak_elf_sha_hex = hex_sha(nak_sha);

        let wgsl = b"@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.25, 0.5, 0.75, 1.0); }\n";
        // Valid SPIR-V 1.3 module (bound=2) with OpEntryPoint Fragment %1 "fs_main".
        let spirv_words: [u32; 10] = [
            0x0723_0203,
            0x0001_0300,
            0,
            2,
            0,
            0x0005_000F,
            4,
            1,
            0x6D5F_7366,
            0x006E_6961,
        ];
        let mut spirv = Vec::with_capacity(40);
        for w in spirv_words {
            spirv.extend_from_slice(&w.to_le_bytes());
        }

        let mut nak_ws = Workspace::new(8, 16 << 20);
        nak_ws
            .insert_input(RING3_NAK_INPUT_PATH, spirv.clone())
            .map_err(|_| String::from("failed to stage SPIR-V input for Ring-3 NAK"))?;
        let nak_cfg = WorkerConfig {
            args: alloc::vec![
                String::from("cranos-nak-compile"),
                String::from("--sm"),
                String::from("75"),
                String::from("--stage"),
                String::from("fragment"),
                String::from("--entry"),
                String::from("fs_main"),
                String::from("--crnv"),
                String::from("-o"),
                String::from("/stage.crnv"),
                String::from("/stage.spv"),
            ],
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: 128 << 20,
            stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
            time_budget_ns: 15_000_000_000,
            depth: RING3_NAK_NO_SPAWN_DEPTH,
        };
        let nak_proc = HeadlessProcess::load(&nak_elf, nak_cfg)?;
        drop(nak_elf);
        let (nak_out, nak_ws_after) =
            cranos_runtime::drive(worker::run_loaded_worker(nak_proc, nak_ws), poll_nvme)?;
        if nak_out.fault_vector.is_some() || nak_out.exit_code != 0 {
            return Err(join2(
                "Ring-3 bin/nak-compile failed: ",
                String::from_utf8_lossy(&nak_out.stderr).trim(),
            ));
        }
        let crnv = nak_ws_after
            .get(RING3_NAK_OUTPUT_PATH)
            .ok_or_else(|| String::from("Ring-3 bin/nak-compile produced no stage.crnv"))?
            .to_vec();
        drop(nak_ws_after);
        if process::allocated() != 0 {
            return Err(String::from("Ring-3 bin/nak-compile leaked worker pages"));
        }

        let stage_key = CrnpStageKey {
            source_hash: fnv1a64(wgsl),
            overrides_hash: 0,
            entry_hash: fnv1a64(b"fs_main"),
        };
        let crnp = encode_crnp_v2_pack(75, PINNED_NAK_COMPILER_ID, &[(stage_key, crnv.as_slice())]);
        let boots_delta = linux_guest_boots().saturating_sub(boots_before);

        let wgsl_sha = cranos_boot_info::digest::sha256(wgsl);
        let spirv_sha = cranos_boot_info::digest::sha256(&spirv);
        let crnv_sha = cranos_boot_info::digest::sha256(&crnv);
        let crnp_sha = cranos_boot_info::digest::sha256(&crnp);

        let artifact = ShaderBuildArtifact {
            wgsl_sha256: wgsl_sha,
            naga_version: String::from(NAGA_PROVENANCE_VERSION),
            spirv_sha256: spirv_sha,
            nak_elf_sha256: nak_sha,
            compiler_id: PINNED_NAK_COMPILER_ID,
            target_sm: 75,
            stage: ShaderStage::Fragment,
            entry_point: String::from("fs_main"),
            stage_key,
            crnv_sha256: crnv_sha,
            crnp_sha256: crnp_sha,
            origin: ShaderCompilerOrigin::Ring3Nak,
            linux_guest_boots: boots_delta,
        };
        verify_shader_artifact_provenance(&artifact, wgsl, &spirv, &crnv, &crnp, nak_sha)
            .map_err(|e| String::from(e.as_str()))?;
        let (manifest_bytes, manifest_pin) =
            encode_shader_provenance_manifest(core::slice::from_ref(&artifact))
                .map_err(|e| String::from(e.as_str()))?;
        let decoded = decode_and_verify_shader_provenance_manifest(&manifest_bytes, manifest_pin)
            .map_err(|e| String::from(e.as_str()))?;
        if decoded.len() != 1 || decoded[0] != artifact {
            return Err(String::from("CRNSHP01 manifest round-trip mismatch"));
        }

        // Prove 4 real fail-closed adversarial rejections inside Ring 0:
        // (1) Tampered CRNP payload byte rejected.
        let mut bad_crnp = crnp.clone();
        if let Some(last) = bad_crnp.last_mut() {
            *last ^= 0xFF;
        }
        let mut tampered_art = artifact.clone();
        tampered_art.crnp_sha256 = cranos_boot_info::digest::sha256(&bad_crnp);
        if verify_shader_artifact_provenance(&tampered_art, wgsl, &spirv, &crnv, &bad_crnp, nak_sha)
            == Err(ShaderProvenanceError::CrnpStageMissingOrTampered)
        {
            adversarial_denials += 1;
        }
        // (2) Wrong NAK compiler ID rejected.
        let mut wrong_cid = artifact.clone();
        wrong_cid.compiler_id = 0xDEAD_BEEF;
        if verify_shader_artifact_provenance(&wrong_cid, wgsl, &spirv, &crnv, &crnp, nak_sha)
            == Err(ShaderProvenanceError::CompilerIdMismatch)
        {
            adversarial_denials += 1;
        }
        // (3) Linux-guest-tainted provenance rejected.
        let mut linux_tainted = artifact.clone();
        linux_tainted.origin = ShaderCompilerOrigin::LinuxGuestDisallowed;
        linux_tainted.linux_guest_boots = 1;
        if verify_shader_artifact_provenance(&linux_tainted, wgsl, &spirv, &crnv, &crnp, nak_sha)
            == Err(ShaderProvenanceError::HiddenLinuxDependency)
        {
            adversarial_denials += 1;
        }
        // (4) Explicit AVX2/FMA SIMD requested on Cranelift backend rejected.
        if plan_codegen_args(
            CodegenBackend::Cranelift,
            NativeLayout::Standalone,
            &llvm_simd,
            "simd_test",
            "2024",
            "tmp/libsimd.a",
            "cranos/src/lib.rs",
        ) == Err(BackendSelectionError::LlvmRequiredForSimd)
        {
            adversarial_denials += 1;
        }

        crnv_sha_hex = hex_sha(crnv_sha);
        crnp_sha_hex = hex_sha(crnp_sha);
        manifest_sha_hex = hex_sha(manifest_pin);
    }

    let boots_after = linux_guest_boots();
    let payload = serde_json::json!({
        "ok": true,
        "commit": cat.commit(),
        "release": cat.release(),
        "cranelift_present": caps.cranelift_present,
        "llvm_present": caps.llvm_present,
        "cranos_ld_present": caps.cranos_ld_present,
        "lld_present": caps.lld_present,
        "kernel_linker_script_present": caps.kernel_linker_script_present,
        "kernel_target_spec_present": caps.kernel_target_spec_present,
        "kernel_target_spec_path": KERNEL_TARGET_SPEC_PATH,
        "nak_compiler_present": caps.nak_compiler_present,
        "llvm_plan_len": llvm_plan.len(),
        "lld_kernel_plan_len": lld_kernel_plan.len(),
        "lld_probe_stdout": lld_probe_stdout,
        "nak_elf_sha256": nak_elf_sha_hex,
        "crnv_sha256": crnv_sha_hex,
        "crnp_sha256": crnp_sha_hex,
        "crnshp01_sha256": manifest_sha_hex,
        "adversarial_denials": adversarial_denials,
        "linux_guest_boots": boots_after.saturating_sub(boots_before),
        "worker_allocated_after": process::allocated(),
        "arena_bytes_after": mem::vm_arena_used_bytes(),
    });
    Ok(payload.to_string())
}
