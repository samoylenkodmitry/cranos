use alloc::string::String;

use cranos_runtime::ring3_shader_compiler::RING3_NAK_SLICE_MS;
use cranos_runtime::worker::Workspace;

use crate::cpu;
use crate::worker::{HeadlessProcess, WorkerConfig, WorkerOutcome};

pub(super) fn run_isolated_ring3(
    elf: &[u8],
    cfg: WorkerConfig,
    workspace: &mut Workspace,
    wall_timeout_ns: u64,
) -> Result<WorkerOutcome, String> {
    let mut proc = HeadlessProcess::load(elf, cfg)?;
    let wall_start = cpu::now_nanos();
    let (exit_code, fault_vector, fault_rip) = loop {
        match proc.step(workspace, RING3_NAK_SLICE_MS)? {
            Some(done) => break done,
            None => {
                if cpu::now_nanos().saturating_sub(wall_start) >= wall_timeout_ns {
                    break (-1, Some(0x40), 0);
                }
            }
        }
    };
    Ok(proc
        .finish_driver_service(exit_code, fault_vector, fault_rip)
        .worker)
}
