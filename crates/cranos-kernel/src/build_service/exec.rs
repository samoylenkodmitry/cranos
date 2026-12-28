use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::builder::{
    BuildBackend, BuildExecution, NativeBuildSpec, NativeLayout, NativeToolRole,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    MacroWorkerExecErrView, NativeLinkerOutputErrKind, NativeRustcUnitErrView,
    append_archive_budget_provenance_into, format_errno_err, format_macro_worker_err,
    format_native_linker_fault_err, format_native_linker_output_err, format_native_rustc_crash_err,
    format_native_rustc_unit_err, format_native_unit_step_err, format_path_errno_err,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    build_is_expected_elf_output, build_plan_native_resources, build_select_native_entry_path,
    build_validate_out_rel_path,
};
use cranos_runtime::kernel_pass3_build_drv_vr_dock_audio_hotpath::finalize_combined_build_log_in_place;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    append_capped_compiler_log_into, write_native_build_metrics_into,
};
use cranos_runtime::kernel_zim_config_hotpath::{
    FrozenProvenance, append_tool_provenance, write_frozen_provenance,
};
use cranos_runtime::source_store::frozen::{
    BuildScriptKind, Plan, StageBudgetTracker, TargetSpec, decode_macro_reply,
    harvest_build_script_outputs, parse_build_script_stdout,
};
use cranos_runtime::worker::Workspace;

use crate::mem;
use crate::process;
use crate::svm;
use crate::toolchain;
use crate::worker::{self, HeadlessProcess, WorkerConfig};

use super::registry::{
    ActiveLinuxBuilderGuard, WorkspaceRequest, check_pinned_native_tool, from_linux_vm,
    native_unavailable_error, pinned_native_tool_elf,
};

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
