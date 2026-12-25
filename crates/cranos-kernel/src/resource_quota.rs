//! Kernel endpoints exposing live host-proportional RAM/vCPU budgets and OOM-containment
//! selftest verification (`GET /system/quotas` and `POST /system/quotas/selftest`, Issue #2).

use alloc::{format, string::String};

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

/// Returns live dynamic host capacity, pressure level, per-class budgets, and observed host/guest
/// workload allocations for `GET /system/quotas`.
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

    let live = arb.rebalance();
    let mut budgets_json = String::new();
    for (idx, cls) in WorkloadClass::ALL.iter().enumerate() {
        if idx > 0 {
            budgets_json.push(',');
        }
        let b = cap.default_budget(*cls);
        budgets_json.push_str(&format!(
            "{{\"class\":\"{}\",\"min_floor_mib\":{},\"soft_cap_mib\":{},\"hard_cap_mib\":{},\"max_vcpus\":{},\"cpu_weight\":{}}}",
            b.class.as_str(),
            b.min_floor_mib,
            b.soft_cap_mib,
            b.hard_cap_mib,
            b.max_vcpus,
            b.cpu_weight
        ));
    }

    let guard = QUOTA_SELFTEST.lock();
    let selftest_json = match guard.last {
        Some(s) => format!(
            "{{\"runs\":{},\"hosts_verified\":{},\"balloon_rebalances\":{},\"oom_evictions\":{},\"protected_survivals\":{},\"leaked_ram_mib\":{},\"leaked_vcpu_shares\":{}}}",
            guard.runs,
            s.hosts_verified,
            s.balloon_rebalances,
            s.oom_evictions,
            s.protected_survivals,
            s.leaked_ram_mib,
            s.leaked_vcpu_shares
        ),
        None => format!("{{\"runs\":{},\"last\":null}}", guard.runs),
    };

    let live_trimmed = live.to_json();
    let live_body = live_trimmed.trim_end();
    if let Some(prefix) = live_body.strip_suffix('}') {
        format!("{prefix},\"class_budgets\":[{budgets_json}],\"selftest\":{selftest_json}}}\n")
    } else {
        format!("{{\"ok\":true,\"class_budgets\":[{budgets_json}],\"selftest\":{selftest_json}}}\n")
    }
}

/// Runs [`cranos_runtime::resource_quota::run_kernel_selftest`] inside kernel space and returns
/// structured JSON for `POST /system/quotas/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_kernel_selftest()?;
    let runs = {
        let mut guard = QUOTA_SELFTEST.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last = Some(summary);
        guard.runs
    };
    Ok(format!(
        "{{\"ok\":true,\"runs\":{},\"hosts_verified\":{},\"balloon_rebalances\":{},\"oom_evictions\":{},\"protected_survivals\":{},\"leaked_ram_mib\":{},\"leaked_vcpu_shares\":{}}}\n",
        runs,
        summary.hosts_verified,
        summary.balloon_rebalances,
        summary.oom_evictions,
        summary.protected_survivals,
        summary.leaked_ram_mib,
        summary.leaked_vcpu_shares
    ))
}
