use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_driver_build_intents_hotpath::format_native_unit_step_err;
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::BuildResourcePlan;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::source_store::frozen::{
    BuildScriptKind, BuildScriptSpec, Invocation, Plan, parse_build_script_stdout,
};
use cranos_runtime::toolchain::Id;
use cranos_runtime::worker::Workspace;

use crate::toolchain::{self, FrozenInputs};
use crate::worker::{self, HeadlessProcess, WorkerConfig};

pub(super) struct BuildScriptCtx<'a> {
    pub(super) pin: Id,
    pub(super) commit: &'a str,
    pub(super) plan: &'a Plan,
    pub(super) rustc_elf: &'a [u8],
    pub(super) res_plan: &'a BuildResourcePlan,
}

async fn compile_build_script_source(
    ctx: &BuildScriptCtx<'_>,
    source: &mut FrozenInputs,
    unit_idx: usize,
) -> Result<Vec<u8>, String> {
    let bs_inv = ctx
        .plan
        .build_script_compile_invocation(unit_idx)
        .map_err(|err| {
            format_native_unit_step_err(
                "build script compile plan for unit ",
                unit_idx,
                " failed: ",
                err,
            )
        })?;
    let bs_src_ws = source
        .grant_build_script_workspace(ctx.plan, unit_idx)
        .await
        .map_err(|err| {
            format_native_unit_step_err(
                "build script source grant for unit ",
                unit_idx,
                " failed: ",
                err,
            )
        })?;
    let (bs_ws, bs_sysroot) = toolchain::load_native_sysroot(
        ctx.pin,
        ctx.commit,
        bs_src_ws,
        toolchain::SysrootGrant::Full,
    )
    .await
    .map_err(|e| join2("build script sysroot load failed: ", e))?;
    let bs_cc_cfg = WorkerConfig {
        args: bs_inv.args,
        env: bs_inv.env,
        stdin: Vec::new(),
        memory_limit: ctx.res_plan.rustc_memory_limit,
        stack_len: ctx.res_plan.rustc_stack_len,
        time_budget_ns: ctx.res_plan.rustc_time_budget_ns,
        depth: 0,
    };
    let bs_cc_proc = HeadlessProcess::load(ctx.rustc_elf, bs_cc_cfg)?;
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
        ctx.pin,
        ctx.commit,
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
        memory_limit: ctx.res_plan.ld_memory_limit,
        stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
        time_budget_ns: ctx.res_plan.ld_time_budget_ns,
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
        .ok_or_else(|| String::from("native build.rs link produced no ELF"))
}

pub(super) async fn run_unit_build_script(
    ctx: &BuildScriptCtx<'_>,
    inputs: &mut Option<FrozenInputs>,
    unit_idx: usize,
    bs_spec: &BuildScriptSpec,
    step: &mut Invocation,
) -> Result<Option<(Workspace, String)>, String> {
    let source = inputs
        .as_mut()
        .ok_or_else(|| String::from("sandboxed build script requires scoped v5 source"))?;
    let script_elf: Vec<u8> = match &bs_spec.kind {
        BuildScriptKind::Elf(script_path) => {
            source.load_build_script(script_path).await.map_err(|err| {
                format_native_unit_step_err(
                    "build script load for unit ",
                    unit_idx,
                    " failed: ",
                    err,
                )
            })?
        }
        BuildScriptKind::Source { .. } => {
            compile_build_script_source(ctx, source, unit_idx).await?
        }
    };
    let script_ws = source
        .grant_build_script_workspace(ctx.plan, unit_idx)
        .await
        .map_err(|err| {
            format_native_unit_step_err(
                "build script workspace for unit ",
                unit_idx,
                " failed: ",
                err,
            )
        })?;
    let script_env = ctx.plan.build_script_env(unit_idx, "/out").map_err(|err| {
        format_native_unit_step_err("build script env for unit ", unit_idx, " failed: ", err)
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
    let (script_out, script_ws_after) = worker::run_loaded_worker(script_proc, script_ws).await?;
    if script_out.fault_vector.is_some() || script_out.exit_code != 0 {
        return Err(format_native_unit_step_err(
            "sandboxed build script for unit ",
            unit_idx,
            " failed: ",
            if script_out.fault_vector.is_some() {
                "hardware fault"
            } else {
                "non-zero exit status"
            },
        ));
    }
    let manifest_dir = ctx.plan.unit_manifest_dir(unit_idx).unwrap_or("/");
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
            unit_idx,
            " rejected: ",
            err,
        )
    })?;
    let out_dir_virt = ctx
        .plan
        .unit_out_dir_path(unit_idx)
        .unwrap_or_else(|| String::from("/out"));
    let has_out_files = script_ws_after.iter().any(|(p, _)| p.starts_with("out/"));
    Plan::apply_build_script_delta_to_invocation(
        step,
        &delta,
        has_out_files.then_some(out_dir_virt.as_str()),
    )
    .map_err(|err| {
        format_native_unit_step_err(
            "sandboxed build script settings for unit ",
            unit_idx,
            " rejected: ",
            err,
        )
    })?;
    Ok(has_out_files.then_some((script_ws_after, out_dir_virt)))
}
