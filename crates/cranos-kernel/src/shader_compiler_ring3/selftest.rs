use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::ring3_shader_compiler::{
    RING3_NAK_INPUT_PATH, RING3_NAK_MIN_TIMEOUT_NS, RING3_NAK_NO_SPAWN_DEPTH, Ring3CompilerPolicy,
    Ring3CompilerSelftestView, Ring3FaultProbeKind, build_ring3_fault_elf,
    write_ring3_selftest_json_into,
};
use cranos_runtime::worker::Workspace;

use crate::worker::WorkerConfig;
use crate::{build_service, process};

use super::runner::run_isolated_ring3;

// Exercises all six standalone Ring-3 fault, timeout, and capability-denial containment probes
// inside isolated `HeadlessProcess` instances, proving zero leaked pages and zero guest boots.
pub fn run_fault_recovery_selftest_json() -> (bool, String) {
    let policy = Ring3CompilerPolicy::default();
    let allocated_before = process::allocated();
    let boots_before = build_service::linux_guest_boots();

    let mut probes_passed = 0u32;
    let mut ud2_vector = 0u64;
    let mut pf_vector = 0u64;
    let mut timeout_vector = 0u64;
    let mut path_escape_denied = false;
    let mut drv_op_denied = false;
    let mut spawn_denied = false;

    for kind in Ring3FaultProbeKind::ALL {
        let elf = build_ring3_fault_elf(kind);
        let timeout_ns = if kind == Ring3FaultProbeKind::InfiniteLoop {
            RING3_NAK_MIN_TIMEOUT_NS
        } else {
            1_000_000_000
        };
        let cfg = WorkerConfig {
            args: Vec::new(),
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: policy.memory_limit,
            stack_len: policy.stack_len,
            time_budget_ns: timeout_ns,
            depth: RING3_NAK_NO_SPAWN_DEPTH,
        };
        let mut ws = Workspace::new(policy.max_ws_files, policy.max_ws_bytes);
        let _ = ws.insert_input(RING3_NAK_INPUT_PATH, Vec::from(&b"spv"[..]));
        let before_one = process::allocated();
        let res = run_isolated_ring3(&elf, cfg, &mut ws, timeout_ns);
        let after_one = process::allocated();
        let no_leak = before_one == after_one;

        if let Ok(out) = res {
            match kind {
                Ring3FaultProbeKind::Ud2 => {
                    ud2_vector = out.fault_vector.unwrap_or(0);
                    if no_leak && ud2_vector == 6 {
                        probes_passed += 1;
                    }
                }
                Ring3FaultProbeKind::NullDeref => {
                    pf_vector = out.fault_vector.unwrap_or(0);
                    if no_leak && pf_vector == 14 {
                        probes_passed += 1;
                    }
                }
                Ring3FaultProbeKind::InfiniteLoop => {
                    timeout_vector = out.fault_vector.unwrap_or(0);
                    if no_leak && timeout_vector == 0x40 {
                        probes_passed += 1;
                    }
                }
                Ring3FaultProbeKind::PathEscapeOpen => {
                    path_escape_denied =
                        no_leak && out.fault_vector.is_none() && out.exit_code == 0;
                    if path_escape_denied {
                        probes_passed += 1;
                    }
                }
                Ring3FaultProbeKind::ForbiddenDrvOp => {
                    drv_op_denied = no_leak && out.fault_vector.is_none() && out.exit_code == 0;
                    if drv_op_denied {
                        probes_passed += 1;
                    }
                }
                Ring3FaultProbeKind::ForbiddenSpawn => {
                    spawn_denied = no_leak && out.fault_vector.is_none() && out.exit_code == 0;
                    if spawn_denied {
                        probes_passed += 1;
                    }
                }
            }
        }
    }

    let allocated_after = process::allocated();
    let boots_after = build_service::linux_guest_boots();
    let total = Ring3FaultProbeKind::ALL.len() as u32;
    let ok = probes_passed == total
        && allocated_after == allocated_before
        && boots_after == boots_before;

    let mut out = String::with_capacity(320);
    write_ring3_selftest_json_into(
        &mut out,
        &Ring3CompilerSelftestView {
            ok,
            probes_passed,
            probes_total: total,
            ud2_vector,
            pf_vector,
            timeout_vector,
            path_escape_denied,
            drv_op_denied,
            spawn_denied,
            allocated_before,
            allocated_after,
            linux_guest_boots_before: boots_before,
            linux_guest_boots_after: boots_after,
        },
    );
    (ok, out)
}
