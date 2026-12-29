use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::builder::NativeBuildSpec;
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    NativeRustcUnitErrView, format_native_rustc_crash_err, format_native_rustc_unit_err,
    format_native_unit_step_err,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::append_capped_compiler_log_into;
use cranos_runtime::source_store::frozen::{StageBudgetTracker, harvest_build_script_outputs};
use cranos_runtime::toolchain::Id;
use cranos_runtime::worker::Workspace;

use crate::mem;
use crate::process;
use crate::toolchain::NativeSysroot;
use crate::worker::{self, HeadlessProcess, WorkerConfig};

use super::build_script::{BuildScriptCtx, run_unit_build_script};
use super::prepare::PreparedNativeBuild;

pub(super) struct CompiledNativeBuild {
    pub(super) pin: Id,
    pub(super) commit: String,
    pub(super) ws: Workspace,
    pub(super) sysroot: NativeSysroot,
    pub(super) provenance: String,
    pub(super) large_build: bool,
    pub(super) self_hosted_core: Option<(String, String)>,
    pub(super) budget: StageBudgetTracker,
    pub(super) rustc_slices: u64,
    pub(super) rustc_peak: usize,
    pub(super) compiler_log: String,
}

pub(super) async fn compile_native_units(
    prepared: PreparedNativeBuild,
    spec: &NativeBuildSpec,
) -> Result<CompiledNativeBuild, String> {
    let PreparedNativeBuild {
        pin,
        commit,
        mut ws,
        plan,
        mut inputs,
        rustc_elf,
        sysroot,
        provenance,
        res_plan,
        large_build,
        unit_count,
        self_hosted_core,
        mut budget,
    } = prepared;

    let mut rustc_slices = 0u64;
    let mut rustc_peak = 0usize;
    let mut compiler_log = String::with_capacity(if large_build { 65536 } else { 4096 });
    let rustc_memory_limit = res_plan.rustc_memory_limit;
    let rustc_stack_len = res_plan.rustc_stack_len;
    let rustc_time_budget_ns = res_plan.rustc_time_budget_ns;

    let bs_ctx = BuildScriptCtx {
        pin,
        commit: &commit,
        plan: &plan,
        rustc_elf: &rustc_elf,
        res_plan: &res_plan,
    };

    for (i, mut step) in plan.invocations(spec.layout).enumerate() {
        let pending_script_ws = if let Some(bs_spec) = plan.unit_build_script(i) {
            run_unit_build_script(&bs_ctx, &mut inputs, i, bs_spec, &mut step).await?
        } else {
            None
        };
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
    drop(plan);

    Ok(CompiledNativeBuild {
        pin,
        commit,
        ws,
        sysroot,
        provenance,
        large_build,
        self_hosted_core,
        budget,
        rustc_slices,
        rustc_peak,
        compiler_log,
    })
}
