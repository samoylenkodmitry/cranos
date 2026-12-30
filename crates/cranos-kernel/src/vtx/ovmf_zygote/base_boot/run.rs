use crate::cpu;
use crate::sync::SpinMutex;
use alloc::string::String;
use cranos_runtime::vtx_ept::VmxCapabilities;
use cranos_runtime::vtx_ovmf_zygote::VtxAgentBridge;
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::win_platform::RtcUtc;

use super::super::ap_worker::{ApOut, run_ap_worker};
use super::super::bsp_worker::{BaseBootCtx, BspOut, run_bsp_worker};
use super::super::smp_mem::OvmfSmpCoord;
use super::memory::{GuestMemory, plan_boot_layout, prepare_guest_memory};
use super::persist::encode_and_assemble_result;
use super::setup::build_devices;
use super::types::{WorkersOutcome, ZygoteBaseBootResult};

pub(in crate::vtx) fn boot_and_persist_ovmf_zygote(
    caps: VmxCapabilities,
    utc: RtcUtc,
    agent_bridge: &mut VtxAgentBridge,
) -> Result<ZygoteBaseBootResult, String> {
    let layout = plan_boot_layout();
    let GuestMemory {
        frames,
        shared_ept,
        shared_eptp,
        fb_frames,
    } = prepare_guest_memory(&caps, &layout)?;

    let vcpu_count: u8 = if layout.ovmf_present { 2 } else { 1 };
    let tsc_hz = cpu::tsc_hz().max(1_000_000_000);
    let dev_box = build_devices(layout.ram_bytes, vcpu_count, tsc_hz, fb_frames, utc);

    let coord = OvmfSmpCoord::new();
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let mp_plan = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores);
    let run_dual_core = layout.ovmf_present && mp_plan.is_some();

    let bsp_res: SpinMutex<Option<BspOut>> = SpinMutex::new(None);
    let ap_res: SpinMutex<Option<ApOut>> = SpinMutex::new(None);
    let agent_mutex = SpinMutex::new(agent_bridge);
    let ctx = BaseBootCtx {
        caps,
        fw_chunks: layout.fw_chunks,
        flash_gpa: layout.flash_gpa,
        ram_chunks: layout.ram_chunks,
        fb_chunks: layout.fb_chunks,
        ram_bytes: layout.ram_bytes,
        fb_bytes: layout.fb_bytes,
        fb_start: layout.fb_start,
        fw_start: layout.fw_start,
        frames: &frames,
        shared_ept: &shared_ept,
        shared_eptp,
        vcpu_count,
        tsc_hz,
        dev_box: &dev_box,
        coord: &coord,
        bsp_res: &bsp_res,
        ap_res: &ap_res,
        agent_mutex: &agent_mutex,
    };

    if run_dual_core && let Some(plan_mp) = mp_plan {
        crate::smp::parallel_run(plan_mp.parallel_workers, &|worker_id, _total| {
            if worker_id == plan_mp.worker_a {
                run_bsp_worker(&ctx, true);
            } else if worker_id == plan_mp.worker_b {
                run_ap_worker(&ctx);
            }
        });
    } else {
        run_bsp_worker(&ctx, false);
    }

    let mut bsp = bsp_res
        .lock()
        .take()
        .ok_or_else(|| String::from("Phase 18 BSP worker produced no outcome"))?;
    if let Some(err) = bsp.err.take() {
        return Err(err);
    }
    let bsp_snap = bsp
        .vcpu_snap
        .take()
        .ok_or_else(|| String::from("Phase 18 missing BSP CRNVTXS1 snapshot"))?;
    let bsp_lapic = bsp
        .lapic_saved
        .take()
        .ok_or_else(|| String::from("Phase 18 missing BSP LAPIC state"))?;

    let ap = ap_res.lock().take();
    if let Some(ref a) = ap
        && let Some(ref e) = a.err
    {
        return Err(e.clone());
    }

    let dev = dev_box.into_inner();
    let out = encode_and_assemble_result(
        layout,
        &dev,
        &frames,
        &coord,
        WorkersOutcome {
            bsp,
            bsp_snap,
            bsp_lapic,
            ap,
        },
    )?;

    // Explicitly destroy EVERY resource from Step 1 so caller verifies `arena_bytes_mid == 0`!
    drop(dev);
    drop(shared_ept);
    drop(frames);
    Ok(out)
}
