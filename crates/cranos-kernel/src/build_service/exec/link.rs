use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::builder::{
    BuildBackend, BuildExecution, NativeBuildSpec, NativeLayout, NativeToolRole,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    NativeLinkerOutputErrKind, append_archive_budget_provenance_into,
    format_native_linker_fault_err, format_native_linker_output_err,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    build_is_expected_elf_output, build_plan_native_resources, build_validate_out_rel_path,
};
use cranos_runtime::kernel_pass3_build_drv_vr_dock_audio_hotpath::finalize_combined_build_log_in_place;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::write_native_build_metrics_into;
use cranos_runtime::kernel_zim_config_hotpath::append_tool_provenance;
use cranos_runtime::source_store::frozen::Plan;

use crate::mem;
use crate::process;
use crate::toolchain;
use crate::worker::{self, HeadlessProcess, WorkerConfig};

use super::super::registry::pinned_native_tool_elf;
use super::compile::CompiledNativeBuild;

pub(super) async fn link_native_build(
    compiled: CompiledNativeBuild,
    spec: &NativeBuildSpec,
) -> Result<BuildExecution, String> {
    let CompiledNativeBuild {
        pin,
        commit,
        ws,
        sysroot,
        mut provenance,
        large_build,
        self_hosted_core,
        mut budget,
        rustc_slices,
        rustc_peak,
        compiler_log,
    } = compiled;

    let exec_after = spec.exec && spec.layout == NativeLayout::Standalone;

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
