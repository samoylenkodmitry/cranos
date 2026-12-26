//! Kernel host wrapper for [`cranos_runtime::warm_handoff_quiesce`]: read-only bare-metal
//! readiness snapshots (SMP cores, IOMMU, hardware watchdog, PCI bus-master inventory) and
//! deterministic HTTP diagnostics (`/boot/warm-handoff/quiesce` and `.../selftest`).

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_iommu_s3_handoff_hotpath::is_dma_capable_pci_class;
use cranos_runtime::kernel_policy_tail_hotpath::{
    PciMasterEntry, WarmQuiesceReadinessView, write_warm_handoff_quiesce_readiness_json,
    write_warm_handoff_quiesce_selftest_json,
};
use cranos_runtime::warm_handoff_quiesce::{
    WarmHandoffLedger, WarmQuiesceSelftestReport, run_selftest,
};

use crate::sync::SpinMutex;
use crate::{hw_watchdog, iommu, pci, smp, warm_handoff};

struct WarmQuiesceState {
    ledger: WarmHandoffLedger,
    last_selftest: Option<WarmQuiesceSelftestReport>,
    pci_dma_scratch: Vec<PciMasterEntry>,
    queries: u64,
}

impl WarmQuiesceState {
    const fn new() -> Self {
        Self {
            ledger: WarmHandoffLedger::new(),
            last_selftest: None,
            pci_dma_scratch: Vec::new(),
            queries: 0,
        }
    }
}

static STATE: SpinMutex<WarmQuiesceState> = SpinMutex::new(WarmQuiesceState::new());

fn fill_pci_dma_snapshot(out: &mut Vec<PciMasterEntry>) {
    out.clear();
    for dev in pci::devices() {
        if !is_dma_capable_pci_class(dev.class, dev.subclass, dev.prog_if) {
            continue;
        }
        let cmd = pci::pci_read16(dev.bus, dev.dev, dev.func, 0x04);
        out.push(PciMasterEntry {
            bus: dev.bus,
            dev: dev.dev,
            func: dev.func,
            class_name: dev.class_name(),
            bus_master: (cmd & 0x0004) != 0,
            int_disabled: (cmd & 0x0400) != 0,
        });
    }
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
    let ready = !iommu_busy && !iommu_quarantined && !dedicated_aps_busy && !handoff_pending;

    let mut out = String::with_capacity(2048);
    {
        let mut st = STATE.lock();
        fill_pci_dma_snapshot(&mut st.pci_dma_scratch);
        let active_bus_masters = st.pci_dma_scratch.iter().filter(|d| d.bus_master).count();
        st.queries = st.queries.saturating_add(1);
        let WarmQuiesceState {
            ledger,
            last_selftest,
            pci_dma_scratch,
            queries,
        } = &*st;
        write_warm_handoff_quiesce_readiness_json(
            &mut out,
            &WarmQuiesceReadinessView {
                ready,
                queries: *queries,
                online_cores,
                physical_cores,
                expected_aps_to_park,
                dedicated_aps_busy,
                handoff_pending,
                iommu_hw_present,
                iommu_busy,
                iommu_quarantined,
                msi_active_slots: msi_active,
                msi_quarantined_slots: msi_quarantined,
                watchdog_kind: wdt.kind,
                watchdog_bdf: wdt.bdf,
                watchdog_armed: wdt.armed,
                watchdog_fired_prev: wdt.fired_prev,
                watchdog_timeout_secs: u64::from(wdt.active_timeout_secs),
                pci_dma_devices: pci_dma_scratch,
                active_bus_masters,
                ledger,
                last_selftest: last_selftest.as_ref(),
            },
        );
    }
    out
}

/// Runs the built-in 32-core DMA quiesce / AP park / `CRNWRM01` / rollback self-test and stores
/// the latest result for subsequent readiness inspection.
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let mut body = String::with_capacity(1024);
    write_warm_handoff_quiesce_selftest_json(&mut body, &report);
    {
        let mut st = STATE.lock();
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
