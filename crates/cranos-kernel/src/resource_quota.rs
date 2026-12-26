//! Kernel endpoints exposing live host-proportional RAM/vCPU budgets and OOM-containment
//! selftest verification (`GET /system/quotas` and `POST /system/quotas/selftest`, Issue #2).

use alloc::string::String;

use cranos_runtime::kernel_policy_endpoints_hotpath::{
    write_resource_quota_selftest_json_into, write_resource_quota_status_json_into,
};
use cranos_runtime::resource_quota::{
    HostCapacity, QuotaSelftestSummary, ResourceArbiter, WorkloadClass, WorkloadId, WorkloadSpec,
    run_kernel_selftest,
};

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Default)]
struct QuotaSelftestReport {
    runs: u64,
    last: Option<QuotaSelftestSummary>,
}

static QUOTA_SELFTEST: SpinMutex<QuotaSelftestReport> = SpinMutex::new(QuotaSelftestReport {
    runs: 0,
    last: None,
});

// Returns live dynamic host capacity, pressure level, per-class budgets, and observed host/guest
// workload allocations for `GET /system/quotas`.
pub(crate) fn status_json() -> String {
    let mst = crate::mem::stats();
    let total_ram_mib = ((mst.total_bytes / (1024 * 1024)).max(1)) as u64;
    let physical_cores = crate::smp::physical_cores();
    let cap = HostCapacity::from_hardware(total_ram_mib, physical_cores);
    let mut arb = ResourceArbiter::new(cap);

    let desktop_used_mib =
        ((mst.allocated_bytes / (1024 * 1024)) as u64).max(cap.host_desktop_reserve_mib);
    let _ = arb.register(
        WorkloadSpec::from_host(WorkloadId(1), "desktop", WorkloadClass::ProtectedHost, &cap)
            .with_resident_mib(desktop_used_mib),
    );
    let _ = arb.register(WorkloadSpec::from_host(
        WorkloadId(2),
        "core_services",
        WorkloadClass::CoreService,
        &cap,
    ));

    let (guest_used_bytes, _, _) = crate::mem::guest_memory_usage();
    let guest_used_mib = (guest_used_bytes / (1024 * 1024)) as u64;
    if guest_used_mib > 0 {
        let _ = arb.register(
            WorkloadSpec::from_host(
                WorkloadId(3),
                "active_guests",
                WorkloadClass::ActiveBackground,
                &cap,
            )
            .with_resident_mib(guest_used_mib),
        );
    }

    let llm_used_mib = (mst.model_arena_used / (1024 * 1024)) as u64;
    if llm_used_mib > 0 {
        let _ = arb.register(
            WorkloadSpec::from_host(WorkloadId(4), "loaded_llm", WorkloadClass::LlmModel, &cap)
                .with_resident_mib(llm_used_mib),
        );
    }

    let live = arb.rebalance_in_place();
    let (runs, last) = {
        let guard = QUOTA_SELFTEST.lock();
        (guard.runs, guard.last)
    };
    let mut out = String::with_capacity(1536);
    write_resource_quota_status_json_into(&mut out, live, &cap, runs, last);
    out
}

// Runs `cranos_runtime::resource_quota::run_kernel_selftest` inside kernel space and returns
// structured JSON for `POST /system/quotas/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_kernel_selftest()?;
    let runs = {
        let mut guard = QUOTA_SELFTEST.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last = Some(summary);
        guard.runs
    };
    let mut out = String::with_capacity(256);
    write_resource_quota_selftest_json_into(&mut out, runs, summary);
    Ok(out)
}
