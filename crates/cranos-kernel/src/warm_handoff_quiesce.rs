//! Kernel host wrapper for [`cranos_runtime::warm_handoff_quiesce`]: read-only bare-metal
//! readiness snapshots (SMP cores, IOMMU, hardware watchdog, PCI bus-master inventory) and
//! deterministic HTTP diagnostics (`/boot/warm-handoff/quiesce` and `.../selftest`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::warm_handoff_quiesce::{
    QuiescePhase, WarmHandoffLedger, WarmQuiesceSelftestReport, run_selftest,
};
use cranos_runtime::wgsl_pipeline::json_escape;

use crate::sync::SpinMutex;
use crate::{hw_watchdog, iommu, pci, smp, warm_handoff};

struct WarmQuiesceState {
    ledger: WarmHandoffLedger,
    last_selftest: Option<WarmQuiesceSelftestReport>,
    queries: u64,
}

impl WarmQuiesceState {
    const fn new() -> Self {
        Self {
            ledger: WarmHandoffLedger::new(),
            last_selftest: None,
            queries: 0,
        }
    }
}

static STATE: SpinMutex<WarmQuiesceState> = SpinMutex::new(WarmQuiesceState::new());

struct PciMasterSnapshot {
    bdf: String,
    class_name: &'static str,
    bus_master: bool,
    int_disabled: bool,
}

fn is_dma_capable_class(class: u8, subclass: u8, prog_if: u8) -> bool {
    matches!(
        (class, subclass, prog_if),
        (0x01, 0x08, 0x02)
            | (0x01, 0x06, _)
            | (0x02, 0x00, _)
            | (0x02, 0x80, _)
            | (0x03, 0x00, _)
            | (0x03, 0x02, _)
            | (0x04, 0x03, _)
            | (0x0C, 0x03, 0x30)
    )
}

fn read_only_pci_dma_snapshot() -> Vec<PciMasterSnapshot> {
    let mut out = Vec::new();
    for dev in pci::devices() {
        if !is_dma_capable_class(dev.class, dev.subclass, dev.prog_if) {
            continue;
        }
        let cmd = pci::pci_read16(dev.bus, dev.dev, dev.func, 0x04);
        out.push(PciMasterSnapshot {
            bdf: format!("{:02x}:{:02x}.{}", dev.bus, dev.dev, dev.func),
            class_name: dev.class_name(),
            bus_master: (cmd & 0x0004) != 0,
            int_disabled: (cmd & 0x0400) != 0,
        });
    }
    out
}

/// Returns compact JSON describing live bare-metal warm-handoff quiesce readiness, phase
/// sequence, AP parking targets, IOMMU/watchdog gate state, and `CRNWRM01` receipt ledger.
pub fn readiness_json() -> String {
    let online_cores = smp::online_cores();
    let physical_cores = smp::physical_cores();
    let expected_aps_to_park = online_cores.saturating_sub(1);
    let dedicated_aps_busy = smp::has_reserved_dedicated_aps();
    let iommu_hw_present = iommu::hw_present();
    let iommu_busy = iommu::is_busy();
    let iommu_quarantined = iommu::is_quarantined();
    let (msi_active, msi_quarantined) = iommu::driver_msi_slot_counts();
    let wdt = hw_watchdog::status();
    let handoff_pending = warm_handoff::has_pending();
    let pci_dma = read_only_pci_dma_snapshot();
    let active_bus_masters = pci_dma.iter().filter(|d| d.bus_master).count();

    let (queries, ledger_json, last_selftest_json) = {
        let mut st = STATE.lock();
        st.queries = st.queries.saturating_add(1);
        let q = st.queries;
        let l = st.ledger.to_status_json();
        let s = st
            .last_selftest
            .as_ref()
            .map_or_else(|| String::from("null"), WarmQuiesceSelftestReport::to_json);
        (q, l, s)
    };

    let ready = !iommu_busy && !iommu_quarantined && !dedicated_aps_busy && !handoff_pending;
    let wdt_bdf = wdt.bdf.map_or_else(
        || String::from("null"),
        |(b, d, f)| format!("\"{b:02x}:{d:02x}.{f}\""),
    );
    let phases: Vec<String> = QuiescePhase::ALL
        .iter()
        .map(|p| format!("\"{}\"", p.as_str()))
        .collect();
    let devs_json: Vec<String> = pci_dma
        .iter()
        .map(|d| {
            format!(
                "{{\"bdf\":\"{}\",\"class\":\"{}\",\"bus_master\":{},\"int_disabled\":{}}}",
                json_escape(&d.bdf),
                json_escape(d.class_name),
                d.bus_master,
                d.int_disabled
            )
        })
        .collect();

    format!(
        concat!(
            "{{\"ok\":true,\"ready_for_quiesce\":{},\"queries\":{},",
            "\"online_cores\":{},\"physical_cores\":{},\"expected_aps_to_park\":{},",
            "\"dedicated_aps_busy\":{},\"handoff_pending\":{},",
            "\"iommu\":{{\"hw_present\":{},\"busy\":{},\"quarantined\":{},",
            "\"msi_active_slots\":{},\"msi_quarantined_slots\":{}}},",
            "\"watchdog\":{{\"present\":{},\"kind\":\"{}\",\"bdf\":{},\"armed\":{},",
            "\"fired_prev\":{},\"active_timeout_secs\":{}}},",
            "\"pci_dma_devices_total\":{},\"pci_bus_masters_active\":{},\"pci_dma_devices\":[{}],",
            "\"quiesce_order\":[{}],\"ledger\":{},\"last_selftest\":{}}}\n"
        ),
        ready,
        queries,
        online_cores,
        physical_cores,
        expected_aps_to_park,
        dedicated_aps_busy,
        handoff_pending,
        iommu_hw_present,
        iommu_busy,
        iommu_quarantined,
        msi_active,
        msi_quarantined,
        wdt.kind != "none",
        json_escape(wdt.kind),
        wdt_bdf,
        wdt.armed,
        wdt.fired_prev,
        wdt.active_timeout_secs,
        pci_dma.len(),
        active_bus_masters,
        devs_json.join(","),
        phases.join(","),
        ledger_json,
        last_selftest_json,
    )
}

/// Runs the built-in 32-core DMA quiesce / AP park / `CRNWRM01` / rollback self-test and stores
/// the latest result for subsequent readiness inspection.
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let body = format!("{}\n", report.to_json());
    {
        let mut st = STATE.lock();
        st.last_selftest = Some(report.clone());
    }
    if report.passed { Ok(body) } else { Err(body) }
}
