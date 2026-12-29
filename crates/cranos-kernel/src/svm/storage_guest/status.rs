use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_svm_smp_uefi_hotpath::{SvmStatusView, write_svm_status_json_into};

use super::super::hw::{
    LAST_EXIT_CODE, LAST_GUEST_RAX, LAST_WINDOW_H, LAST_WINDOW_PRESENTS, LAST_WINDOW_W, PROBE_RUNS,
    probe, service_exit_stats_snap,
};
use crate::mem;

pub fn status_json() -> String {
    let c = probe();
    let vendor = core::str::from_utf8(&c.vendor).unwrap_or("unknown");
    let smp_exits = crate::svm_smp::exit_stats_snap();
    let service_exits = service_exit_stats_snap();
    let page_waits = crate::svm_smp::page_waits_snap();
    let vcpu_pool = crate::svm_smp::vcpu_pool_stats_json();
    let storage_service = crate::storage_bridge::status_json();
    let zygote = crate::zygote_bridge::status_json();
    let snapshots = crate::vm_snapshot_host::status_json();
    let cap = 768 + vcpu_pool.len() + storage_service.len() + zygote.len() + snapshots.len();
    let mut out = String::with_capacity(cap);
    write_svm_status_json_into(
        &mut out,
        &SvmStatusView {
            vendor,
            is_amd: c.is_amd,
            svm_supported: c.svm_supported,
            svmdis: c.svmdis,
            svm_lock: c.svm_lock,
            rev: c.rev,
            nasid: c.nasid,
            npt: c.npt,
            lbr_virt: c.lbr_virt,
            nrips: c.nrips,
            vmcb_clean: c.vmcb_clean,
            flush_by_asid: c.flush_by_asid,
            decode_assists: c.decode_assists,
            ready_for_vmrun: c.svm_supported && !c.svmdis && c.npt && c.nasid >= 2,
            vm_arena_used_bytes: mem::vm_arena_used_bytes(),
            sparse_guest_ram_bytes: mem::sparse_guest_ram_bytes(),
            probe_runs: PROBE_RUNS.load(Ordering::Relaxed),
            last_exit_code: LAST_EXIT_CODE.load(Ordering::Relaxed),
            last_guest_rax: LAST_GUEST_RAX.load(Ordering::Relaxed),
            last_window_w: LAST_WINDOW_W.load(Ordering::Relaxed),
            last_window_h: LAST_WINDOW_H.load(Ordering::Relaxed),
            last_window_presents: LAST_WINDOW_PRESENTS.load(Ordering::Relaxed),
            smp_exits,
            service_exits,
            page_waits,
            vcpu_pool_json: &vcpu_pool,
            storage_service_json: &storage_service,
            zygote_json: &zygote,
            vm_snapshots_json: &snapshots,
        },
    );
    out
}
