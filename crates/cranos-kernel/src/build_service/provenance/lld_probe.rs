use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::native_llvm_shader_provenance::KERNEL_LINKER_SCRIPT_PATH;
use cranos_runtime::worker::{WORKER_STACK_LEN, Workspace};

use crate::process;
use crate::worker::{self, HeadlessProcess, WorkerConfig};

use super::verify::poll_nvme;

pub(super) fn run_lld_probe(
    lld_elf: Vec<u8>,
    kernel_ld_bytes: Vec<u8>,
    lld_kernel_plan: Vec<String>,
) -> Result<String, String> {
    let mut lld_ws = Workspace::default();
    lld_ws
        .insert_input(KERNEL_LINKER_SCRIPT_PATH, kernel_ld_bytes)
        .map_err(|_| String::from("failed to stage link/kernel.ld for lld probe"))?;
    let lld_cfg = WorkerConfig {
        args: lld_kernel_plan,
        env: Vec::new(),
        stdin: Vec::new(),
        memory_limit: 64 << 20,
        stack_len: WORKER_STACK_LEN,
        time_budget_ns: 15_000_000_000,
        depth: 0,
    };
    let lld_proc = HeadlessProcess::load(&lld_elf, lld_cfg)?;
    drop(lld_elf);
    let (lld_out, _lld_ws_after) =
        cranos_runtime::drive(worker::run_loaded_worker(lld_proc, lld_ws), poll_nvme)?;
    if lld_out.fault_vector.is_some() || lld_out.exit_code != 0 {
        return Err(join2(
            "Ring-3 bin/lld probe failed: ",
            String::from_utf8_lossy(&lld_out.stderr).trim(),
        ));
    }
    let stdout = String::from(String::from_utf8_lossy(&lld_out.stdout).trim());
    if process::allocated() != 0 {
        return Err(String::from("Ring-3 bin/lld probe leaked worker pages"));
    }
    Ok(stdout)
}
