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
    BackendStatus, BuildBackend, BuildExecution, Builds, NativeBuildSpec, NativeLayout,
    NativeToolRole, format_backends_report,
};
use cranos_runtime::guest::Window;
use cranos_runtime::source_store::frozen::{
    Plan, StageBudgetTracker, TargetSpec, decode_macro_reply,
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
            if svm::is_supported() {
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

async fn run_native_workspace(
    files: &[(&str, &[u8])],
    spec: NativeBuildSpec,
) -> Result<BuildExecution, String> {
    let Some((pin, commit)) = toolchain::active_pin() else {
        return Err(native_unavailable_error());
    };
    if let Some(cc_build_id) = spec.compiler_build {
        check_pinned_native_tool(cc_build_id, NativeToolRole::Compiler)
            .map_err(|e| format!("self-hosted compiler load failed: {e}"))?;
    }
    if let Some(ld_build_id) = spec.linker_build {
        check_pinned_native_tool(ld_build_id, NativeToolRole::Linker)
            .map_err(|e| format!("self-hosted linker load failed: {e}"))?;
    }
    let is_sandbox = spec.layout == NativeLayout::Sandbox;
    let exec_after = spec.exec && spec.layout == NativeLayout::Standalone;
    let (mut ws, plan, mut macro_workers, mut provenance, mut inputs) = if let Some(source) = spec.frozen {
        if !files.is_empty() || is_sandbox {
            return Err("frozen build requires standalone or kernel layout and no RAM inputs".into());
        }
        let (loaded, mut inputs) = toolchain::load_frozen(source, pin)
            .await
            .map_err(String::from)?;
        let hex = |id: [u8; 32]| id.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let macro_count = loaded.plan.macro_count();
        let inline_count = loaded.plan.inline_macro_workers().len();
        let mut macro_tag = String::new();
        if macro_count > 0 {
            macro_tag.push_str(&format!(" macros={macro_count}"));
        }
        if inline_count > 0 {
            macro_tag.push_str(&format!(" proc_macros={inline_count}"));
        }
        if let Some(ref mut scoped_inputs) = inputs {
            let closure = scoped_inputs
                .verify_closure(&loaded.plan)
                .await
                .map_err(|e| format!("frozen build closure verification failed: {e}"))?;
            if closure.generated_files > 0 {
                macro_tag.push_str(&format!(" gen_files={}", closure.generated_files));
            }
            if closure.peak_live_macro_bytes > 0 {
                macro_tag.push_str(&format!(
                    " macro_peak_kib={}",
                    closure.peak_live_macro_bytes.div_ceil(1024)
                ));
            }
        }
        let info = format!(
            " frozen={} snapshot={} toolchain={} units={}{macro_tag}",
            hex(source),
            hex(loaded.plan.snapshot),
            hex(pin),
            loaded.plan.invocations(spec.layout).len()
        );
        (loaded.workspace, loaded.plan, loaded.macro_workers, info, inputs)
    } else {
        let entry_path = match spec.layout {
            NativeLayout::Sandbox => files
                .iter()
                .find(|(p, _)| *p == "app.rs")
                .map(|(p, _)| *p)
                .ok_or_else(|| String::from("native sandbox build requires app.rs in workspace"))?,
            NativeLayout::Kernel => [
                "src/main.rs",
                "src/kernel.rs",
                "main.rs",
                "kernel.rs",
                "src/app.rs",
                "app.rs",
            ]
            .into_iter()
            .find(|cand| files.iter().any(|(p, _)| p == cand))
            .ok_or_else(|| {
                String::from(
                    "native kernel build requires src/main.rs, src/kernel.rs, main.rs, kernel.rs, src/app.rs, or app.rs in workspace",
                )
            })?,
            NativeLayout::Standalone => ["src/main.rs", "src/app.rs", "main.rs", "app.rs"]
                .into_iter()
                .find(|cand| files.iter().any(|(p, _)| p == cand))
                .ok_or_else(|| {
                    String::from(
                        "native build requires src/main.rs, src/app.rs, main.rs, or app.rs in workspace",
                    )
                })?,
        };

        let mut ws = Workspace::default();
        for (path, data) in files {
            if NativeBuildSpec::is_reserved_input_path(path) {
                return Err(format!(
                    "native workspace rejects reserved input path '{path}'"
                ));
            }
            ws.insert_input(path, data.to_vec())
                .map_err(|e| format!("native workspace input '{path}' failed (errno={e})"))?;
        }

        (ws, Plan::single(entry_path), alloc::collections::BTreeMap::new(), String::new(), None)
    };

    // Step 0: expand any v3 isolated proc-macro workers before loading rustc so
    // macro worker binaries and processes never overlap peak compiler memory.
    for (unit_idx, expansion) in plan.macro_expansions() {
        let worker_elf = macro_workers
            .get(&expansion.worker)
            .ok_or_else(|| format!("missing verified macro worker '{}'", expansion.worker))?;
        let req_bytes = ws
            .get(&expansion.request)
            .ok_or_else(|| format!("missing macro request '{}'", expansion.request))?
            .to_vec();
        let mut macro_ws = Workspace::default();
        macro_ws
            .insert_input("request", req_bytes)
            .map_err(|e| format!("macro worker input failed (errno={e})"))?;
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
        if expanded.fault_vector.is_some()
            || expanded.exit_code != 0
            || !expanded.stderr.is_empty()
        {
            let err_text = String::from_utf8_lossy(&expanded.stderr);
            let detail = err_text.trim();
            let exit_code = if expanded.exit_code != 0 {
                expanded.exit_code
            } else {
                1
            };
            return Err(format!(
                "exit_status={exit_code} backend=native unit={unit_idx} macro={} fault={:?} worker_allocated_after={} arena_bytes_after={}\n{}",
                expansion.worker,
                expanded.fault_vector,
                process::allocated(),
                mem::vm_arena_used_bytes(),
                if detail.is_empty() {
                    "macro worker failed"
                } else {
                    detail
                }
            ));
        }
        let body = decode_macro_reply(&expanded.stdout).map_err(|e| {
            format!(
                "exit_status=1 backend=native unit={unit_idx} macro={} worker_allocated_after={} arena_bytes_after={}\ninvalid macro reply: {e}",
                expansion.worker,
                process::allocated(),
                mem::vm_arena_used_bytes()
            )
        })?;
        ws.insert_input(&expansion.output, body.as_bytes().to_vec())
            .map_err(|e| {
                format!(
                    "macro output '{}' failed (errno={e})",
                    expansion.output
                )
            })?;
    }
    if inputs.is_none() {
        for worker_path in plan.inline_macro_workers() {
            let elf = macro_workers
                .remove(worker_path)
                .ok_or_else(|| format!("missing verified inline macro worker '{worker_path}'"))?;
            ws.insert_input(worker_path, elf)
                .map_err(|e| format!("inline macro worker '{worker_path}' grant failed (errno={e})"))?;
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
    let free_heap = mem::heap_free_bytes();
    if large_build {
        // Multi-crate and self-hosted sysroot builds stage intermediate `.rlib` archives and
        // `lib.rmeta` inside `/tmp` before link-time pruning reclaims them.
        let ws_limit = free_heap
            .saturating_div(3)
            .clamp(384 << 20, 3072 << 20);
        ws.raise_limits(2048, ws_limit);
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
        ws.insert_input(target_spec.spec_filename(), builtin_json.as_bytes().to_vec())
            .map_err(|e| format!("built-in target specification grant failed (errno={e})"))?;
    }
    let (mut ws, rustc_elf, sysroot) = if let Some(cc_build_id) = spec.compiler_build {
        let (elf, sha) = pinned_native_tool_elf(cc_build_id, NativeToolRole::Compiler)
            .map_err(|e| format!("self-hosted compiler load failed: {e}"))?;
        let sha_hex: String = sha.iter().map(|b| format!("{b:02x}")).collect();
        provenance.push_str(&format!(
            " compiler_build={cc_build_id} compiler_sha256={sha_hex}"
        ));
        let (ws, sysroot) = toolchain::load_native_sysroot(pin, &commit, ws, sysroot_grant)
            .await
            .map_err(|e| format!("native sysroot load failed: {e}"))?;
        (ws, elf, sysroot)
    } else {
        toolchain::load_native_step(pin, &commit, "bin/rustc", ws, sysroot_grant)
            .await
            .map_err(|e| format!("native toolchain load failed: {e}"))?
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
    let mut compiler_log = String::new();
    let rustc_memory_limit = if large_build {
        free_heap
            .saturating_sub(512 << 20)
            .clamp(768 << 20, 6144 << 20)
    } else {
        768 << 20
    };
    let rustc_stack_len = if large_build {
        cranos_runtime::worker::WORKER_STACK_MAX_LEN
    } else {
        cranos_runtime::worker::WORKER_STACK_LEN
    };
    let rustc_time_budget_ns = if large_build {
        1_800_000_000_000
    } else {
        120_000_000_000
    };
    for (i, step) in plan.invocations(spec.layout).enumerate() {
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
            ws = source.grant(&plan, i, ws).await
                .map_err(|err| format!("native source grant for unit {i} failed: {err}"))?;
        }
        budget
            .begin_stage(&ws)
            .map_err(|err| format!("native build stage {i} budget failed: {err}"))?;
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
        let comp_err = String::from_utf8_lossy(&comp.stderr).into_owned();
        let comp_out = String::from_utf8_lossy(&comp.stdout).into_owned();
        if comp.fault_vector.is_some() || comp.exit_code != 0 {
            let detail = if comp_err.trim().is_empty() {
                format!(
                    "native rustc failed exit={} fault={:?} rip={:#x}",
                    comp.exit_code, comp.fault_vector, comp.fault_rip
                )
            } else {
                comp_err.trim().into()
            };
            let exit_code = if comp.fault_vector.is_some() && comp.exit_code == 0 {
                1
            } else {
                comp.exit_code
            };
            return Err(format!(
                "exit_status={exit_code} backend=native unit={i} rustc_slices={} rustc_peak_mib={} worker_allocated_after={} arena_bytes_after={}{provenance}\n{detail}",
                comp.slices,
                comp.peak_bytes >> 20,
                process::allocated(),
                mem::vm_arena_used_bytes()
            ));
        }

        rustc_slices = rustc_slices.saturating_add(comp.slices);
        rustc_peak = rustc_peak.max(comp.peak_bytes);
        ws = next
            .seal_output(&output)
            .map_err(|_| format!("native compiler did not produce {output}"))?;
        budget
            .finish_stage(&ws)
            .map_err(|err| format!("native build stage {i} seal budget failed: {err}"))?;
        const MAX_COMPILER_LOG_BYTES: usize = 256 * 1024;
        for chunk in [comp_out, comp_err] {
            let text = chunk.trim_end();
            let remaining = MAX_COMPILER_LOG_BYTES.saturating_sub(compiler_log.len());
            if !text.is_empty() && remaining > 1 {
                let end = text.floor_char_boundary(remaining - 1);
                compiler_log.push_str(&text[..end]);
                compiler_log.push('\n');
            }
        }
    }
    drop(rustc_elf);

    drop(inputs);
    // Step 2: link natively via verified bin/ld or an explicitly selected pinned native linker
    // build (for self-hosting bootstrap without mutating the immutable CRANBLD1 volume).
    let (ws, ld_elf) = if let Some(ld_build_id) = spec.linker_build {
        let (elf, sha) = pinned_native_tool_elf(ld_build_id, NativeToolRole::Linker)
            .map_err(|e| format!("self-hosted linker load failed: {e}"))?;
        let sha_hex: String = sha.iter().map(|b| format!("{b:02x}")).collect();
        provenance.push_str(&format!(" linker_build={ld_build_id} linker_sha256={sha_hex}"));
        (ws, elf)
    } else {
        let (ws, ld_elf, _) = toolchain::load_native_step(
            pin,
            &commit,
            "bin/ld",
            ws,
            toolchain::SysrootGrant::ExecutableOnly,
        )
        .await
        .map_err(|e| format!("native linker load failed: {e}"))?;
        (ws, ld_elf)
    };
    let (link_core, link_builtins) = self_hosted_core.unwrap_or((sysroot.core_rlib, sysroot.builtins_rlib));
    let mut ws = ws;
    let _reclaimed = ws.prune_for_link(&[Plan::output(spec.layout), &link_core, &link_builtins]);
    budget.record_link_prune(&ws);
    if spec.frozen.is_some() {
        let s = budget.summary();
        provenance.push_str(&format!(
            " archive_peak_kib={} archive_reclaimed_kib={}",
            s.peak_archive_bytes.div_ceil(1024),
            s.reclaimed_archive_bytes.div_ceil(1024)
        ));
    }
    let mut ld_args = alloc::vec![
        String::from("cranos-ld"),
        String::from("--layout"),
        String::from(spec.layout.as_str()),
        String::from("--entry"),
        String::from("_start"),
    ];
    if exec_after {
        ld_args.push(String::from("--exec"));
    }
    ld_args.push(String::from("-o"));
    ld_args.push(format!("out/{}", spec.layout.output_name()));
    ld_args.push(String::from(Plan::output(spec.layout)));
    ld_args.push(link_core);
    ld_args.push(link_builtins);

    let ld_memory_limit = if large_build {
        let ld_free = mem::heap_free_bytes();
        ld_free
            .saturating_sub(512 << 20)
            .clamp(512 << 20, 4096 << 20)
    } else {
        512 << 20
    };
    let ld_time_budget_ns = if large_build {
        300_000_000_000
    } else {
        60_000_000_000
    };
    let ld_cfg = WorkerConfig {
        args: ld_args,
        env: Vec::new(),
        stdin: Vec::new(),
        memory_limit: ld_memory_limit,
        stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
        time_budget_ns: ld_time_budget_ns,
        depth: 0,
    };
    let ld_proc = HeadlessProcess::load(&ld_elf, ld_cfg)?;
    drop(ld_elf);
    let (linked, ws) = worker::run_loaded_worker(ld_proc, ws).await?;
    let ld_out = String::from_utf8_lossy(&linked.stdout).into_owned();
    let ld_err = String::from_utf8_lossy(&linked.stderr).into_owned();
    let mut combined_log = String::new();
    for chunk in [&compiler_log, &ld_out, &ld_err] {
        if !chunk.trim().is_empty() {
            if !combined_log.is_empty() {
                combined_log.push('\n');
            }
            combined_log.push_str(chunk.trim_end());
        }
    }
    let arena_after = mem::vm_arena_used_bytes();
    let metrics = format!(
        "backend=native layout={} rustc_slices={} rustc_peak_mib={} ld_slices={} ld_peak_mib={} worker_allocated_after={} arena_bytes_after={}{provenance}",
        spec.layout.as_str(),
        rustc_slices,
        rustc_peak >> 20,
        linked.slices,
        linked.peak_bytes >> 20,
        process::allocated(),
        arena_after
    );
    if linked.fault_vector.is_some() || linked.exit_code != 0 {
        let exit_code = if linked.fault_vector.is_some() && linked.exit_code == 0 {
            1
        } else {
            linked.exit_code
        };
        return Err(format!(
            "exit_status={exit_code} {metrics}\nnative linker failed (fault={:?}): {}",
            linked.fault_vector,
            combined_log.trim()
        ));
    }

    let expected_name = spec.layout.output_name();
    let mut out_files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut produced_valid_elf = false;
    for (path, data) in ws.into_files() {
        if let Some(rel) = path.strip_prefix("out/")
            && !rel.is_empty()
            && !rel.contains('/')
        {
            if rel == expected_name && data.starts_with(b"\x7fELF") {
                budget.check_link_output(data.len()).map_err(|e| {
                    format!(
                        "exit_status=1 {metrics}\nnative linker output out/{expected_name} rejected: {e}"
                    )
                })?;
                if spec.layout == NativeLayout::Kernel {
                    cranos_runtime::kernel_guest::plan_candidate_kernel(&data).map_err(|e| {
                        format!(
                            "exit_status=1 {metrics}\nnative linker produced invalid kernel ELF out/{expected_name}: {e}"
                        )
                    })?;
                }
                produced_valid_elf = true;
            }
            out_files.push((String::from(rel), data));
        }
    }
    if !produced_valid_elf {
        return Err(format!(
            "exit_status=1 {metrics}\nnative linker did not produce valid ELF out/{expected_name}: {}",
            combined_log.trim()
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
        BuildBackend::NativeProcess => run_native_workspace(req.files, req.native).await,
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

fn build_probe_elf64_rel(
    text: &[u8],
    rodata: &[u8],
    sym_defs: &[(&str, u8, u16, u64, u64)],
    relas: &[(u64, u32, u32, i64)],
) -> Vec<u8> {
    let mut shstrtab = alloc::vec![0u8];
    let add_str = |tab: &mut Vec<u8>, s: &str| -> u32 {
        let off = tab.len() as u32;
        tab.extend_from_slice(s.as_bytes());
        tab.push(0);
        off
    };
    let n_shstr = add_str(&mut shstrtab, ".shstrtab");
    let n_str = add_str(&mut shstrtab, ".strtab");
    let n_text = add_str(&mut shstrtab, ".text");
    let n_rodata = add_str(&mut shstrtab, ".rodata");
    let n_sym = add_str(&mut shstrtab, ".symtab");
    let n_rela = add_str(&mut shstrtab, ".rela.text");

    let mut strtab = alloc::vec![0u8];
    let mut symtab = alloc::vec![0u8; 24]; // STN_UNDEF
    for &(name, info, shndx, value, size) in sym_defs {
        let name_off = add_str(&mut strtab, name);
        let mut ent = [0u8; 24];
        ent[0..4].copy_from_slice(&name_off.to_le_bytes());
        ent[4] = info;
        ent[6..8].copy_from_slice(&shndx.to_le_bytes());
        ent[8..16].copy_from_slice(&value.to_le_bytes());
        ent[16..24].copy_from_slice(&size.to_le_bytes());
        symtab.extend_from_slice(&ent);
    }

    let mut rela_bytes = Vec::with_capacity(relas.len() * 24);
    for &(r_offset, sym_idx, r_type, r_addend) in relas {
        let r_info = ((sym_idx as u64) << 32) | (r_type as u64);
        rela_bytes.extend_from_slice(&r_offset.to_le_bytes());
        rela_bytes.extend_from_slice(&r_info.to_le_bytes());
        rela_bytes.extend_from_slice(&r_addend.to_le_bytes());
    }

    let mut out = alloc::vec![0u8; 64];
    let append_sec = |buf: &mut Vec<u8>, data: &[u8], align: usize| -> u64 {
        while !buf.len().is_multiple_of(align) {
            buf.push(0);
        }
        let off = buf.len() as u64;
        buf.extend_from_slice(data);
        off
    };
    let off_shstr = append_sec(&mut out, &shstrtab, 1);
    let off_str = append_sec(&mut out, &strtab, 1);
    let off_text = append_sec(&mut out, text, 16);
    let off_rodata = append_sec(&mut out, rodata, 8);
    let off_sym = append_sec(&mut out, &symtab, 8);
    let off_rela = append_sec(&mut out, &rela_bytes, 8);
    while !out.len().is_multiple_of(8) {
        out.push(0);
    }
    let shoff = out.len() as u64;

    let push_shdr = |buf: &mut Vec<u8>,
                     sh_name: u32,
                     sh_type: u32,
                     sh_flags: u64,
                     sh_offset: u64,
                     sh_size: u64,
                     sh_link: u32,
                     sh_info: u32,
                     sh_addralign: u64,
                     sh_entsize: u64| {
        let mut sh = [0u8; 64];
        sh[0..4].copy_from_slice(&sh_name.to_le_bytes());
        sh[4..8].copy_from_slice(&sh_type.to_le_bytes());
        sh[8..16].copy_from_slice(&sh_flags.to_le_bytes());
        sh[24..32].copy_from_slice(&sh_offset.to_le_bytes());
        sh[32..40].copy_from_slice(&sh_size.to_le_bytes());
        sh[40..44].copy_from_slice(&sh_link.to_le_bytes());
        sh[44..48].copy_from_slice(&sh_info.to_le_bytes());
        sh[48..56].copy_from_slice(&sh_addralign.to_le_bytes());
        sh[56..64].copy_from_slice(&sh_entsize.to_le_bytes());
        buf.extend_from_slice(&sh);
    };

    push_shdr(&mut out, 0, 0, 0, 0, 0, 0, 0, 0, 0); // [0] NULL
    push_shdr(&mut out, n_shstr, 3, 0, off_shstr, shstrtab.len() as u64, 0, 0, 1, 0); // [1] .shstrtab
    push_shdr(&mut out, n_str, 3, 0, off_str, strtab.len() as u64, 0, 0, 1, 0); // [2] .strtab
    push_shdr(&mut out, n_text, 1, 0x6, off_text, text.len() as u64, 0, 0, 16, 0); // [3] .text
    push_shdr(&mut out, n_rodata, 1, 0x2, off_rodata, rodata.len() as u64, 0, 0, 8, 0); // [4] .rodata
    push_shdr(&mut out, n_sym, 2, 0, off_sym, symtab.len() as u64, 2, 1, 8, 24); // [5] .symtab
    push_shdr(&mut out, n_rela, 4, 0, off_rela, rela_bytes.len() as u64, 5, 3, 8, 24); // [6] .rela.text

    out[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    out[4] = 2; // ELFCLASS64
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    out[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    out[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    out[40..48].copy_from_slice(&shoff.to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    out[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    out[60..62].copy_from_slice(&7u16.to_le_bytes()); // e_shnum
    out[62..64].copy_from_slice(&1u16.to_le_bytes()); // e_shstrndx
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
                let len_le = (msg.len() as u32).to_le_bytes();
                let mut text = Vec::with_capacity(25);
                text.extend_from_slice(&[0xB8, 0x02, 0x00, 0x00, 0x00]); // mov eax, SYS_WRITE (2)
                text.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, FD_STDOUT (1)
                text.extend_from_slice(&[0x48, 0x8D, 0x35, 0x00, 0x00, 0x00, 0x00]); // lea rsi, [rip + disp32]
                text.push(0xBA);
                text.extend_from_slice(&len_le); // mov edx, msg.len()
                text.extend_from_slice(&[0xCD, 0x81, 0xC3]); // int 0x81; ret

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
                .map_err(|e| format!("write_gnu_archive: {e}"))?;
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
                    return Err(String::from("missing validated build.rs --cfg cranos_pipe_ring3"));
                }
                let tag = req
                    .extra_env
                    .iter()
                    .find(|(k, _)| k == "BUILD_TAG")
                    .map(|(_, v)| v.as_str())
                    .ok_or_else(|| String::from("missing validated build.rs BUILD_TAG env"))?;
                let suffix = format!(" tag={tag}\n");
                let slen_le = (suffix.len() as u32).to_le_bytes();

                let mut text = Vec::with_capacity(48);
                text.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8
                text.extend_from_slice(&[0xE8, 0x00, 0x00, 0x00, 0x00]); // call cranos_pipe_emit
                text.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]); // add rsp, 8
                text.extend_from_slice(&[0xB8, 0x02, 0x00, 0x00, 0x00]); // mov eax, SYS_WRITE (2)
                text.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, FD_STDOUT (1)
                text.extend_from_slice(&[0x48, 0x8D, 0x35, 0x00, 0x00, 0x00, 0x00]); // lea rsi, [rip + disp32]
                text.push(0xBA);
                text.extend_from_slice(&slen_le); // mov edx, suffix.len()
                text.extend_from_slice(&[0xCD, 0x81]); // int 0x81
                text.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, SYS_EXIT (1)
                text.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi
                text.extend_from_slice(&[0xCD, 0x81, 0x0F, 0x0B]); // int 0x81; ud2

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
    use cranos_runtime::wgsl_pipeline::json_escape;

    let linux_guest_launches = 0u64;
    let defaults = parse_workspace_defaults(
        "[workspace.package]\nedition = \"2024\"\nversion = \"0.1.0\"\n",
    )
    .map_err(|e| format!("workspace defaults: {e}"))?;
    let lock = Lockfile::parse(
        "version = 4\n\n\
         [[package]]\nname = \"banner-lib\"\nversion = \"0.1.0\"\n\n\
         [[package]]\nname = \"pipe-app\"\nversion = \"0.1.0\"\n\
         dependencies = [\n \"banner-lib 0.1.0\",\n]\n",
    )
    .map_err(|e| format!("lockfile: {e}"))?;

    let banner_man = Manifest::parse(
        "[package]\nname = \"banner-lib\"\nversion.workspace = true\nedition.workspace = true\n",
        Some(&defaults),
    )
    .map_err(|e| format!("banner manifest: {e}"))?;
    let app_man = Manifest::parse(
        "[package]\nname = \"pipe-app\"\nversion.workspace = true\nedition.workspace = true\n\
         build = \"build.rs\"\n\n\
         [[bin]]\nname = \"pipe-app\"\npath = \"src/main.rs\"\n\n\
         [dependencies]\nbanner-lib = \"0.1.0\"\n",
        Some(&defaults),
    )
    .map_err(|e| format!("app manifest: {e}"))?;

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
        .map_err(|e| format!("graph plan: {e}"))?;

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
    let run1 = CargoPipeline::execute(&graph, &pipe_cfg, &mut store, &mut backend, &[], &NeverCancel)
        .map_err(|e| format!("pipeline run 1: {e}"))?;
    let bin1 = run1
        .linked_bins
        .first()
        .ok_or_else(|| String::from("pipeline produced no linked binary"))?;
    let elf_bytes = store
        .get_verified(&bin1.cache_key)
        .map_err(|_| String::from("linked ELF integrity check failed"))?
        .ok_or_else(|| String::from("linked ELF missing from artifact store"))?
        .bytes
        .clone();

    // Execute the freshly linked static ELF64 binary directly inside a real Ring-3 HeadlessProcess.
    let worker_cfg = WorkerConfig {
        args: alloc::vec![String::from("pipe-app")],
        env: Vec::new(),
        stdin: Vec::new(),
        memory_limit: 16 << 20,
        stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
        time_budget_ns: 5_000_000_000,
        depth: 0,
    };
    let proc = HeadlessProcess::load(&elf_bytes, worker_cfg)
        .map_err(|e| format!("Ring-3 load failed: {e}"))?;
    let (outcome, _ws) = cranos_runtime::drive(
        worker::run_loaded_worker(proc, Workspace::default()),
        || {
            core::hint::spin_loop();
            Ok(())
        },
    )
    .map_err(|e| format!("Ring-3 execution failed: {e}"))?;
    let ring3_stdout = String::from_utf8_lossy(&outcome.stdout).into_owned();
    let allocated_after = process::allocated();

    // Persist cache to CRNART01, prove 1-bit tamper rejection, reload, and prove 100% cache hit.
    let crnart01_blob = store
        .encode_crnart01()
        .map_err(|e| format!("CRNART01 encode failed: {e}"))?;
    let mut tampered = crnart01_blob.clone();
    if let Some(last) = tampered.last_mut() {
        *last ^= 0x01;
    }
    let crnart01_tamper_rejected = MemoryArtifactStore::decode_crnart01(&tampered).is_err();

    let mut reloaded = MemoryArtifactStore::decode_crnart01(&crnart01_blob)
        .map_err(|e| format!("CRNART01 decode failed: {e}"))?;
    let run2 =
        CargoPipeline::execute(&graph, &pipe_cfg, &mut reloaded, &mut backend, &[], &NeverCancel)
            .map_err(|e| format!("pipeline run 2: {e}"))?;
    let bin2 = run2
        .linked_bins
        .first()
        .ok_or_else(|| String::from("cached run produced no linked binary"))?;
    let elf_sha256_deterministic = bin1.elf_sha256 == bin2.elf_sha256
        && run1.reproducible_sha256 == run2.reproducible_sha256;

    let mut elf_sha_hex = String::with_capacity(64);
    for b in bin1.elf_sha256 {
        elf_sha_hex.push_str(&format!("{b:02x}"));
    }
    let fault_json = match outcome.fault_vector {
        Some(v) => format!("{v}"),
        None => String::from("null"),
    };
    let archive_members_loaded = bin1
        .link_stats
        .as_ref()
        .map_or(0, |s| s.archive_members_loaded);

    Ok(format!(
        "{{\"ok\":true,\"linux_guest_launches\":{linux_guest_launches},\"total_units\":{},\"total_waves\":{},\"first_run_compiled_units\":{},\"first_run_cached_units\":{},\"second_run_compiled_units\":{},\"second_run_cached_units\":{},\"archive_members_loaded\":{archive_members_loaded},\"elf_bytes\":{},\"elf_sha256\":\"{elf_sha_hex}\",\"elf_sha256_deterministic\":{elf_sha256_deterministic},\"loader_regions\":{},\"crnart01_bytes\":{},\"crnart01_entries\":{},\"crnart01_tamper_rejected\":{crnart01_tamper_rejected},\"ring3_exit_code\":{},\"ring3_fault_vector\":{fault_json},\"ring3_syscalls\":{},\"allocated_bytes\":{allocated_after},\"ring3_stdout\":\"{}\"}}\n",
        run1.total_units,
        run1.total_waves,
        run1.compiled_units,
        run1.cached_units,
        run2.compiled_units,
        run2.cached_units,
        bin1.elf_bytes,
        bin1.loader_plan.region_count,
        crnart01_blob.len(),
        reloaded.entry_count(),
        outcome.exit_code,
        outcome.syscalls,
        json_escape(&ring3_stdout),
    ))
}
