use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::builder::{NativeBuildSpec, NativeLayout, NativeToolRole};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    MacroWorkerExecErrView, format_errno_err, format_macro_worker_err, format_path_errno_err,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    BuildResourcePlan, build_plan_native_resources, build_select_native_entry_path,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_zim_config_hotpath::{
    FrozenProvenance, append_tool_provenance, write_frozen_provenance,
};
use cranos_runtime::source_store::frozen::{
    Plan, StageBudgetTracker, TargetSpec, decode_macro_reply,
};
use cranos_runtime::toolchain::Id;
use cranos_runtime::worker::Workspace;

use crate::mem;
use crate::process;
use crate::toolchain::{self, FrozenInputs, NativeSysroot};
use crate::worker::{self, HeadlessProcess, WorkerConfig};

use super::super::registry::{
    check_pinned_native_tool, native_unavailable_error, pinned_native_tool_elf,
};

pub(super) struct PreparedNativeBuild {
    pub(super) pin: Id,
    pub(super) commit: String,
    pub(super) ws: Workspace,
    pub(super) plan: Plan,
    pub(super) inputs: Option<FrozenInputs>,
    pub(super) rustc_elf: Arc<[u8]>,
    pub(super) sysroot: NativeSysroot,
    pub(super) provenance: String,
    pub(super) res_plan: BuildResourcePlan,
    pub(super) large_build: bool,
    pub(super) unit_count: usize,
    pub(super) self_hosted_core: Option<(String, String)>,
    pub(super) budget: StageBudgetTracker,
}

async fn expand_macro_workers(
    plan: &Plan,
    ws: &mut Workspace,
    mut macro_workers: Option<BTreeMap<String, Vec<u8>>>,
    has_scoped_inputs: bool,
) -> Result<(), String> {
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
    if !has_scoped_inputs {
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
    Ok(())
}

pub(super) async fn prepare_native_build(
    files: &[(&str, &[u8])],
    spec: &NativeBuildSpec,
) -> Result<PreparedNativeBuild, String> {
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
    let (mut ws, plan, macro_workers, mut provenance, inputs) = if let Some(source) = spec.frozen {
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

    expand_macro_workers(&plan, &mut ws, macro_workers, inputs.is_some()).await?;

    // Step 1 setup: prepare sysroot and load verified bin/rustc outside workspace quota.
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
    let (ws, rustc_elf, sysroot) = if let Some(cc_build_id) = spec.compiler_build {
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
    let budget = StageBudgetTracker::new(
        inputs.is_some(),
        plan.live_macro_worker_limit(),
        ws.writable_budget_bytes(),
        match spec.layout {
            NativeLayout::Standalone => cranos_runtime::worker::WORKER_IMAGE_LIMIT,
            NativeLayout::Kernel => cranos_boot_info::slots::MAX_IMAGE,
            NativeLayout::Sandbox => 128 * 1024,
        },
    );
    Ok(PreparedNativeBuild {
        pin,
        commit,
        ws,
        plan,
        inputs,
        rustc_elf,
        sysroot,
        provenance,
        res_plan,
        large_build,
        unit_count,
        self_hosted_core,
        budget,
    })
}
