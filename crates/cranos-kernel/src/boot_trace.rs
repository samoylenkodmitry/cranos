//! BSP-only and monotonic system boot measurements. Collect raw invariant-TSC ticks even
//! before calibration. Serial output comes after initialization and first dispatch; `/boot/trace`
//! keeps the full milestone breakdown accessible over HTTP across the session.
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::sync::SpinMutex;
use crate::{cpu, kprintln};
use cranos_boot_info::slots::{FirmwareExit, LoaderTiming};
use cranos_boot_info::timing::{Handoff, stamp};
use cranos_runtime::boot_profile::{ColdBootTrace, RawBootTrace};
use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::{
    compute_boot_input_us, should_accept_loader_timing, write_boot_us_report_into,
};

const MAX_PHASE_MARKS: usize = 48;

struct PhaseLog {
    entries: [(&'static str, u64); MAX_PHASE_MARKS],
    len: usize,
}

static HAS_EFI_HANDOFF: AtomicBool = AtomicBool::new(false);
static BASE_TSC: AtomicU64 = AtomicU64::new(0);
static KERNEL_ENTRY_TSC: AtomicU64 = AtomicU64::new(0);
static UEFI_TIMING: SpinMutex<Option<LoaderTiming>> = SpinMutex::new(None);
// Pre-heap boot marks (`trace.mark("cpu")`) run before `mem::init()`, so keep this in BSS.
static PHASE_SNAPSHOT: SpinMutex<PhaseLog> = SpinMutex::new(PhaseLog {
    entries: [("", 0); MAX_PHASE_MARKS],
    len: 0,
});

static NIC_LINK_TSC: AtomicU64 = AtomicU64::new(0);
static IPV4_READY_TSC: AtomicU64 = AtomicU64::new(0);
static DHCP_READY_TSC: AtomicU64 = AtomicU64::new(0);
static DNS_CONFIGURED_TSC: AtomicU64 = AtomicU64::new(0);
static DNS_RESOLVED_TSC: AtomicU64 = AtomicU64::new(0);
static SNAPSHOT_STORE_READY_TSC: AtomicU64 = AtomicU64::new(0);
static SNAPSHOT_READY_TSC: AtomicU64 = AtomicU64::new(0);
static SNAPSHOT_LABEL: SpinMutex<Option<String>> = SpinMutex::new(None);
static ZYGOTE_READY_TSC: AtomicU64 = AtomicU64::new(0);
static FIRST_APP_PIXEL_TSC: AtomicU64 = AtomicU64::new(0);

#[inline]
fn record_once(slot: &AtomicU64) -> bool {
    if slot.load(Ordering::Relaxed) != 0 {
        return false;
    }
    let ts = stamp().max(1);
    slot.compare_exchange(0, ts, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
}

#[inline]
fn load_opt(slot: &AtomicU64) -> Option<u64> {
    let v = slot.load(Ordering::Acquire);
    (v != 0).then_some(v)
}

pub(crate) fn record_nic_link() {
    let _ = record_once(&NIC_LINK_TSC);
}

pub(crate) fn record_ipv4_ready() {
    let _ = record_once(&IPV4_READY_TSC);
}

pub(crate) fn record_dhcp_ready() {
    let _ = record_once(&DHCP_READY_TSC);
}

pub(crate) fn record_dns_configured() {
    let _ = record_once(&DNS_CONFIGURED_TSC);
}

pub(crate) fn record_dns_resolved() {
    let _ = record_once(&DNS_RESOLVED_TSC);
}

#[inline]
pub(crate) fn snapshot_store_recorded() -> bool {
    SNAPSHOT_STORE_READY_TSC.load(Ordering::Relaxed) != 0
}

pub(crate) fn record_snapshot_store_ready() {
    let _ = record_once(&SNAPSHOT_STORE_READY_TSC);
}

pub(crate) fn record_snapshot_ready(name: &str) {
    if record_once(&SNAPSHOT_READY_TSC) {
        *SNAPSHOT_LABEL.lock() = Some(String::from(name));
    }
}

pub(crate) fn record_zygote_ready() {
    let _ = record_once(&ZYGOTE_READY_TSC);
}

#[inline]
pub(crate) fn record_first_app_pixel() {
    let _ = record_once(&FIRST_APP_PIXEL_TSC);
}

#[inline]
pub(crate) fn maybe_record_first_app_pixel(surface: u64) {
    if FIRST_APP_PIXEL_TSC.load(Ordering::Relaxed) == 0 && !crate::live_window::is_hidden(surface) {
        let _ = record_once(&FIRST_APP_PIXEL_TSC);
    }
}

/// Builds the full `/boot/trace` JSON document from captured UEFI and kernel timestamps.
pub fn trace_json() -> String {
    let base_tsc = BASE_TSC.load(Ordering::Acquire);
    let kernel_entry_tsc = KERNEL_ENTRY_TSC.load(Ordering::Acquire).max(base_tsc);
    let phases = {
        let log = PHASE_SNAPSHOT.lock();
        log.entries[..log.len].to_vec()
    };
    let uefi_timing = *UEFI_TIMING.lock();
    let snapshot_label = SNAPSHOT_LABEL.lock().clone();
    let raw = RawBootTrace {
        clock_source: String::from(cpu::clock_source_name()),
        tsc_hz: cpu::tsc_hz(),
        has_efi_handoff: HAS_EFI_HANDOFF.load(Ordering::Acquire),
        base_tsc,
        kernel_entry_tsc,
        uefi_timing,
        phases,
        nic_link_tsc: load_opt(&NIC_LINK_TSC),
        ipv4_ready_tsc: load_opt(&IPV4_READY_TSC),
        dhcp_ready_tsc: load_opt(&DHCP_READY_TSC),
        dns_configured_tsc: load_opt(&DNS_CONFIGURED_TSC),
        dns_resolved_tsc: load_opt(&DNS_RESOLVED_TSC),
        snapshot_store_ready_tsc: load_opt(&SNAPSHOT_STORE_READY_TSC),
        snapshot_ready_tsc: load_opt(&SNAPSHOT_READY_TSC),
        snapshot_label,
        zygote_ready_tsc: load_opt(&ZYGOTE_READY_TSC),
        first_app_pixel_tsc: load_opt(&FIRST_APP_PIXEL_TSC),
    };
    ColdBootTrace::from_raw(&raw).to_json()
}

pub struct Trace {
    handoff: Option<Handoff>,
    /// The kernel after an update without a restart has no firmware before it.
    pub firmware_exit: Option<FirmwareExit>,
    entry: u64,
    marks: [(&'static str, u64); 32],
    len: usize,
    last_dispatch: u64,
    max_gap: u64,
    responded: bool,
}

impl Trace {
    pub fn new(tag: u64, loader: u64, exit: u64) -> Self {
        let entry = stamp();
        let handoff = Handoff::decode(tag, loader, exit, entry);
        let base = handoff.map_or(entry, |h| h.loader);
        HAS_EFI_HANDOFF.store(handoff.is_some(), Ordering::Release);
        BASE_TSC.store(base, Ordering::Release);
        KERNEL_ENTRY_TSC.store(entry, Ordering::Release);
        PHASE_SNAPSHOT.lock().len = 0;
        Self {
            handoff,
            firmware_exit: None,
            entry,
            marks: [("", 0); 32],
            len: 0,
            last_dispatch: 0,
            max_gap: 0,
            responded: false,
        }
    }

    pub fn set_loader_timing(&self, timing: Option<LoaderTiming>) {
        if let Some(timing) = timing
            && should_accept_loader_timing(
                self.handoff.map(|h| (h.loader, h.exit)),
                timing.entry,
                timing.exit,
            )
        {
            *UEFI_TIMING.lock() = Some(timing);
        }
    }

    pub fn mark(&mut self, name: &'static str) {
        let ts = stamp();
        if let Some(slot) = self.marks.get_mut(self.len) {
            *slot = (name, ts);
            self.len += 1;
        }
        let mut log = PHASE_SNAPSHOT.lock();
        let idx = log.len;
        if let Some(slot) = log.entries.get_mut(idx) {
            *slot = (name, ts);
            log.len = idx + 1;
        }
    }

    // Called immediately before draining input in the regular desktop loop.
    pub fn dispatch(&mut self) {
        if self.responded {
            return;
        }
        let now = stamp();
        if self.last_dispatch == 0 {
            self.mark("dispatch");
        } else {
            self.max_gap = self.max_gap.max(now.saturating_sub(self.last_dispatch));
        }
        self.last_dispatch = now;
    }

    pub fn report(&mut self, hz: u64, source: &str, pci_buses: usize) {
        if self.len == 0 {
            return;
        }
        let mut line = String::with_capacity(256);
        write_boot_us_report_into(
            &mut line,
            source,
            hz,
            self.handoff.map(|h| (h.loader, h.exit)),
            self.entry,
            &self.marks[..self.len],
            pci_buses,
        );
        kprintln!("{line}");
        if let Some(exit) = self.firmware_exit {
            line.clear();
            line.push_str("[firmware-exit] ");
            let _ = exit.write(&mut line, hz);
            kprintln!("{line}");
            // Only a power-on has a record of the loader. The times after a warm start belong to the start before it.
            if let Some(times) = crate::acpi::firmware_boot_times() {
                kprintln!(
                    "[firmware-load] before_us={} load_us={}",
                    times.load / 1000,
                    (times.start - times.load) / 1000
                );
            }
        }
        self.len = 0;
    }

    // Only the same input batch can claim a completed framebuffer update.
    // The caller excludes idle paints, cursor motion and the demo surface.
    pub fn presented(&mut self, started: Option<u64>, hz: u64) {
        let Some(started) = started else { return };
        if self.responded {
            return;
        }
        let end = stamp();
        self.responded = true;
        if let Some((elapsed, max_gap)) =
            compute_boot_input_us(started, end, self.last_dispatch, self.max_gap, hz)
        {
            kprintln!(
                "[BOOT_INPUT_US] dispatch_to_frame={} max_dispatch_gap={}",
                elapsed,
                max_gap
            );
        }
    }
}
