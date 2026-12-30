use alloc::string::String;
use cranos_runtime::vtx_ept::VmxCapabilities;
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;

use super::persist::{Phase20BaseResult, persist_zygote_base};
use super::prepare::prepare_zygote_base;
use super::workers::run_boot_workers;

pub(in crate::vtx) fn boot_and_persist_linux_zygote(
    caps: VmxCapabilities,
    mp_plan: VtxParallelPlan,
) -> Result<Phase20BaseResult, String> {
    let base = prepare_zygote_base(&caps)?;
    let run = run_boot_workers(caps, mp_plan, &base);
    persist_zygote_base(base, run)
}
