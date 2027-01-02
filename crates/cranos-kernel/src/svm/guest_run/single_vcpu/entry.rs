use alloc::string::String;

use super::super::smp_exec::GuestExecOutcome;
use super::args::SingleVcpuArgs;
use super::{bsp_loop, dedicated_ap, state};

pub(in crate::svm::guest_run) async fn run_single_vcpu<'a>(
    mut args: SingleVcpuArgs<'a>,
) -> Result<GuestExecOutcome<'a>, String> {
    let pages = args.pages;
    let sparse_vm_id = args.sparse_vm_id;
    let surface = args.surface;
    let deadline_ns = args.deadline_ns;
    let dedicated_ap_cfg = args.dedicated_ap.take();
    let single_snap_guard =
        state::open_single_snap_guard(args.window, args.smp_snapshot_capture.as_ref());
    let mut exec_state = state::build_exec_state(args);

    let timed_out = if let Some((_ap_apic_id, bsp_blk_file)) = dedicated_ap_cfg {
        dedicated_ap::run_dedicated_ap(&mut exec_state, bsp_blk_file).await?;
        false
    } else {
        bsp_loop::run_bsp_loop(&mut exec_state, surface, sparse_vm_id, deadline_ns).await
    };

    Ok(state::finish_outcome(
        exec_state,
        pages,
        timed_out,
        single_snap_guard,
    ))
}
