use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_boot_info::MemoryKind;
use cranos_runtime::acpi_sleep::{PowerPorts, SleepType, select_trampoline_page};
use cranos_runtime::kernel_boot_s3_search_hotpath::{InlineLowRegions, S3BlockerList};
use cranos_runtime::xapian_hwid_hotpath::{
    S3StatusJsonView, write_s3_blocker_reason_into, write_s3_blockers_json, write_s3_status_json,
};

use super::state::{
    METRICS, NEEDS_RESUME_REPAINT, PML4_PHYS, RSDP_PHYS, S3_SUPPORTED, SLEEP_IN_PROGRESS,
};
use crate::acpi::{self, S3Plan};
use crate::{forensics, iommu, kprintln, nvgpu, smp, svm, svm_smp, svm_uefi};

/// Result of probing platform ACPI S3 capability and runtime readiness.
pub struct S3Probe {
    pub supported: bool,
    pub ready: bool,
    pub reason: Option<String>,
    pub ports: Option<PowerPorts>,
    pub sleep: Option<SleepType>,
    pub facs_phys: Option<u64>,
    pub facs_version: Option<u8>,
    pub trampoline_phys: Option<u32>,
    pub pml4_phys: u64,
    pub active_blockers: Vec<&'static str>,
}

/// Validated pre-flight parameters required to enter ACPI S3 safely.
pub struct S3Preflight {
    pub plan: S3Plan,
    pub trampoline_phys: u32,
    pub pml4_phys: u64,
}

/// Structured rejection explaining why S3 was refused without modifying hardware state.
pub struct S3Reject {
    pub supported: bool,
    pub reason: String,
    pub active_blockers: Vec<&'static str>,
}

/// Formats a slice of blocker identifiers as a JSON string array.
pub fn blockers_json(blockers: &[&str]) -> String {
    let cap: usize = 2 + blockers.iter().map(|b| b.len() + 3).sum::<usize>();
    let mut out = String::with_capacity(cap);
    write_s3_blockers_json(&mut out, blockers);
    out
}

/// Records the boot PML4 and RSDP physical addresses and logs ACPI S3 readiness.
pub fn init(pml4_phys: u64, rsdp_phys: u64) {
    PML4_PHYS.store(pml4_phys, Ordering::Release);
    RSDP_PHYS.store(rsdp_phys, Ordering::Release);
    let p = probe();
    S3_SUPPORTED.store(p.supported, Ordering::Release);
    if p.supported {
        let ports = p.ports.unwrap();
        let st = p.sleep.unwrap();
        kprintln!(
            "[s3] Ready: PM1a={:#x} PM1b={:?} _S3_=({},{}) FACS={:#x} (v{}) trampoline={:#x}",
            ports.control_a,
            ports.control_b,
            st.a,
            st.b,
            p.facs_phys.unwrap_or(0),
            p.facs_version.unwrap_or(0),
            p.trampoline_phys.unwrap_or(0),
        );
    } else {
        kprintln!(
            "[s3] Unavailable: {}",
            p.reason.as_deref().unwrap_or("unsupported")
        );
    }
}

/// Returns `true` when boot-time ACPI probing confirmed S3 hardware support (lock-free).
#[inline]
pub fn is_supported() -> bool {
    S3_SUPPORTED.load(Ordering::Acquire)
}

/// Returns `true` once after an S3 resume so the desktop main loop triggers a full repaint.
pub fn take_resume_repaint() -> bool {
    NEEDS_RESUME_REPAINT.swap(false, Ordering::AcqRel)
}

fn find_low_trampoline_page(facs_phys: Option<u64>) -> Option<u32> {
    let map = forensics::memory_map_snapshot();
    let mut regions = InlineLowRegions::new();
    // Avoid page 0 (IVT/BDA) and SMP startup pages (0x7000 mailbox, 0x8000 AP trampoline).
    let mut forbidden = [0x0000u64, 0x7000, 0x8000, 0, 0];
    let mut forbidden_len = 3usize;
    let rsdp = RSDP_PHYS.load(Ordering::Acquire);
    if rsdp != 0 && rsdp < 0x10_0000 {
        forbidden[forbidden_len] = rsdp & !0xFFF;
        forbidden_len += 1;
    }
    if let Some(facs) = facs_phys
        && facs < 0x10_0000
    {
        forbidden[forbidden_len] = facs & !0xFFF;
        forbidden_len += 1;
    }
    for (start, len, kind) in map {
        if start >= 0x10_0000 {
            continue;
        }
        if kind == MemoryKind::Usable as u32 {
            regions.push((start, len, true));
        } else if kind == MemoryKind::BootReclaimable as u32 {
            regions.push((start, len, false));
        }
    }
    select_trampoline_page(regions.as_slice(), &forbidden[..forbidden_len])
}

fn collect_active_blockers_inline() -> S3BlockerList {
    let mut blockers = S3BlockerList::new();
    if SLEEP_IN_PROGRESS.load(Ordering::Acquire) {
        blockers.push("sleep_in_progress");
    }
    if iommu::is_busy() {
        blockers.push("iommu_busy");
    }
    if svm_smp::is_smp_service_active() {
        blockers.push("gpu_service_active");
    }
    if svm_smp::active_app_surface().is_some() || svm_smp::guests_run() {
        blockers.push("smp_guest_active");
    }
    if svm_uefi::is_running() {
        blockers.push("uefi_vm_active");
    }
    if svm::has_active_vr_guest() {
        blockers.push("vr_guest_active");
    }
    if nvgpu::is_initializing() {
        blockers.push("nvgpu_initializing");
    }
    if smp::has_reserved_dedicated_aps() {
        blockers.push("dedicated_ap_reserved");
    }
    blockers
}

struct S3ProbeInline {
    supported: bool,
    ready: bool,
    hw_err: Option<&'static str>,
    ports: Option<PowerPorts>,
    sleep: Option<SleepType>,
    facs_phys: Option<u64>,
    facs_version: Option<u8>,
    trampoline_phys: Option<u32>,
    pml4_phys: u64,
    active_blockers: S3BlockerList,
}

fn probe_inline() -> S3ProbeInline {
    let pml4_phys = PML4_PHYS.load(Ordering::Acquire);
    let ports = acpi::power_ports();
    let facs_res = acpi::read_facs_header().ok();
    let facs_phys = facs_res.map(|(phys, _)| phys);
    let facs_version = facs_res.map(|(_, hdr)| hdr.version);
    let trampoline_phys = find_low_trampoline_page(facs_phys);
    let plan_res = acpi::s3_sleep_plan();
    let sleep = plan_res.as_ref().ok().map(|p| p.sleep);
    let active_blockers = collect_active_blockers_inline();

    let hw_err: Option<&'static str> = if pml4_phys == 0 || pml4_phys >= 0x1_0000_0000 {
        Some("kernel PML4 is outside 32-bit physical range for S3 real-mode wake")
    } else if let Err(why) = plan_res {
        Some(why)
    } else if trampoline_phys.is_none() {
        Some("no free < 1 MiB conventional page for S3 waking trampoline")
    } else {
        None
    };

    let supported = hw_err.is_none();
    let ready = supported && active_blockers.is_empty();
    S3ProbeInline {
        supported,
        ready,
        hw_err,
        ports,
        sleep,
        facs_phys,
        facs_version,
        trampoline_phys,
        pml4_phys,
        active_blockers,
    }
}

/// Probes full ACPI S3 hardware capability and live workload blockers without side effects.
pub fn probe() -> S3Probe {
    let p = probe_inline();
    let reason = if let Some(err) = p.hw_err {
        Some(String::from(err))
    } else if !p.active_blockers.is_empty() {
        let blockers = p.active_blockers.as_slice();
        let mut msg = String::with_capacity(32 + blockers.len() * 20);
        write_s3_blocker_reason_into(blockers, &mut msg);
        Some(msg)
    } else {
        None
    };

    S3Probe {
        supported: p.supported,
        ready: p.ready,
        reason,
        ports: p.ports,
        sleep: p.sleep,
        facs_phys: p.facs_phys,
        facs_version: p.facs_version,
        trampoline_phys: p.trampoline_phys,
        pml4_phys: p.pml4_phys,
        active_blockers: p.active_blockers.to_vec(),
    }
}

/// Runs the fail-closed pre-flight check before quiescing any device.
pub fn preflight_check() -> Result<S3Preflight, S3Reject> {
    let p = probe();
    if !p.supported || !p.ready {
        return Err(S3Reject {
            supported: p.supported,
            reason: p
                .reason
                .unwrap_or_else(|| String::from("S3 sleep unavailable")),
            active_blockers: p.active_blockers,
        });
    }
    let plan = acpi::s3_sleep_plan().map_err(|why| S3Reject {
        supported: false,
        reason: String::from(why),
        active_blockers: Vec::new(),
    })?;
    let trampoline_phys = p.trampoline_phys.ok_or_else(|| S3Reject {
        supported: false,
        reason: String::from("no free < 1 MiB page for S3 waking trampoline"),
        active_blockers: Vec::new(),
    })?;
    Ok(S3Preflight {
        plan,
        trampoline_phys,
        pml4_phys: p.pml4_phys,
    })
}

/// Formats `GET /power/sleep/status` JSON telemetry.
pub fn status_json() -> String {
    let p = probe_inline();
    let blockers = p.active_blockers.as_slice();
    let mut blocker_reason = String::new();
    let reason: Option<&str> = if let Some(err) = p.hw_err {
        Some(err)
    } else if !blockers.is_empty() {
        blocker_reason.reserve(32 + blockers.len() * 20);
        write_s3_blocker_reason_into(blockers, &mut blocker_reason);
        Some(blocker_reason.as_str())
    } else {
        None
    };
    let locked = crate::lock_screen::is_locked();
    let m = METRICS.lock();
    let mut out = String::with_capacity(512);
    write_s3_status_json(
        &mut out,
        &S3StatusJsonView {
            supported: p.supported,
            ready: p.ready,
            reason,
            locked,
            pm1a_cnt: p.ports.map(|pp| pp.control_a),
            pm1b_cnt: p.ports.and_then(|pp| pp.control_b),
            pm1a_sts: p.ports.and_then(|pp| pp.status_a),
            pm1b_sts: p.ports.and_then(|pp| pp.status_b),
            s3_slp_typ_a: p.sleep.map(|s| s.a),
            s3_slp_typ_b: p.sleep.map(|s| s.b),
            facs_addr: p.facs_phys,
            facs_version: p.facs_version,
            trampoline_phys: p.trampoline_phys,
            pml4_phys: p.pml4_phys,
            active_blockers: blockers,
            sleep_count: m.sleep_count,
            last_woke_via_trampoline: m.last_woke_via_trampoline,
            last_resume_ms: m.last_resume_ms,
            last_quiesce_ms: m.last_quiesce_ms,
            last_result: m.last_result.as_str(),
        },
    );
    out
}
