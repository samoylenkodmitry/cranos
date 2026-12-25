//! Kernel status and self-test endpoints for the multi-interface MAC-bound network routing policy
//! (`GET /net/routes/policy`, `POST /net/routes/policy/selftest`).

use alloc::format;
use alloc::string::String;

use cranos_runtime::net_route_policy::{
    METRIC_LOOPBACK, METRIC_PHYSICAL_ETHERNET, METRIC_USB_EXPLICIT_UPLINK,
    METRIC_USB_PERIPHERAL_DIRECT, METRIC_WIFI_STATION, NET_ROUTE_POLICY_ABI_VERSION,
    NetRouteSelftestReport, run_selftest,
};

use crate::sync::SpinMutex;

struct NetRoutePolicyState {
    selftest_runs: u64,
    last_selftest: Option<NetRouteSelftestReport>,
}

impl NetRoutePolicyState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_selftest: None,
        }
    }
}

static STATE: SpinMutex<NetRoutePolicyState> = SpinMutex::new(NetRoutePolicyState::new());

fn format_selftest_report(report: &NetRouteSelftestReport) -> String {
    format!(
        "{{\"passed\":{},\"usb_before_ethernet_verified\":{},\"failover_failback_verified\":{},\"multi_peer_routing_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_hijacks\":{},\"hotplug_churn_cycles\":{},\"persistence_roundtrip_verified\":{},\"secret_redaction_verified\":{}}}",
        report.passed,
        report.usb_before_ethernet_verified,
        report.failover_failback_verified,
        report.multi_peer_routing_verified,
        report.adversarial_probes_tested,
        report.adversarial_probes_denied,
        report.unauthorized_hijacks,
        report.hotplug_churn_cycles,
        report.persistence_roundtrip_verified,
        report.secret_redaction_verified,
    )
}

/// JSON policy status payload for `GET /net/routes/policy`.
pub fn status_json() -> String {
    let net_ready = crate::net::is_ready();
    let airgap_mode = crate::net::is_airgap();
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let last_json = match last_selftest {
        Some(ref report) => format_selftest_report(report),
        None => String::from("null"),
    };

    format!(
        "{{\"ok\":true,\"abi_version\":\"{NET_ROUTE_POLICY_ABI_VERSION:#018x}\",\"profile_store_magic\":\"CRNNET01\",\"mac_binding_strict\":true,\"usb_peripheral_never_default\":true,\"primary_lan_collision_guard\":true,\"passphrases_redacted\":true,\"net_ready\":{net_ready},\"airgap_mode\":{airgap_mode},\"metrics\":{{\"loopback\":{METRIC_LOOPBACK},\"physical_ethernet\":{METRIC_PHYSICAL_ETHERNET},\"wifi_station\":{METRIC_WIFI_STATION},\"usb_explicit_uplink\":{METRIC_USB_EXPLICIT_UPLINK},\"usb_peripheral_direct\":{METRIC_USB_PERIPHERAL_DIRECT}}},\"selftest_runs\":{selftest_runs},\"last_selftest\":{last_json}}}\n"
    )
}

/// Run the deterministic multi-interface routing policy self-test for
/// `POST /net/routes/policy/selftest`.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let selftest_runs = {
        let mut guard = STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_selftest = Some(report);
        guard.selftest_runs
    };
    let net_ready = crate::net::is_ready();
    let airgap_mode = crate::net::is_airgap();
    let report_json = format_selftest_report(&report);

    format!(
        "{{\"ok\":{},\"selftest_runs\":{selftest_runs},\"net_ready\":{net_ready},\"airgap_mode\":{airgap_mode},\"report\":{report_json}}}\n",
        report.passed
    )
}
