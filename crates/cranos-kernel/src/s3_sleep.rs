//! Native ACPI S3 deep sleep and fast hardware resume for CranOS.
//!
//! - Pre-flight capability probe (FADT PM1 ports, FACS header, DSDT/SSDT `_S3_` package,
//!   `< 1 MiB` 4 KiB-aligned real-mode waking trampoline page, `< 4 GiB` PML4, and active
//!   VM / IOMMU / GSP blockers), exposed via `GET /power/sleep/status`.
//! - Fail-closed suspend quiesce order: refuses before touching hardware if S3 capability is
//!   missing or any active VM, GPU-service, or IOMMU isolation domain cannot be parked cleanly;
//!   flushes FAT32, unloads NVIDIA GSP (unlocking WPR2), quiesces Wi-Fi, NICs, HDA, xHCI,
//!   AHCI, NVMe, hardware watchdog, Clevo EC fans, and parks all AP cores (`wbinvd; cli; hlt`).
//! - Relocatable 16-bit real-mode -> 32-bit protected-mode -> 64-bit long-mode waking
//!   trampoline pointed to by `FACS.firmware_waking_vector`, saving/restoring BSP CR3, CR0,
//!   CR4, EFER, GDT, IDT, RSP, callee-saved GPRs, FS/GS/KERNEL_GS bases, PAT, XCR0, MXCSR/FCW,
//!   and LAPIC/TSC/SMP + device controllers on wake.

use alloc::string::String;
use alloc::vec::Vec;
use core::arch::{asm, naked_asm};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_boot_info::MemoryKind;
use cranos_runtime::acpi_sleep::{
    PowerPorts, S3_WAKE_MAGIC, S3_WAKE_STATE_OFFSET, S3_WAKE_WOKE_FLAG_OFFSET, SleepType,
    build_s3_trampoline, build_s3_writes, select_trampoline_page,
};
use cranos_runtime::kernel_boot_s3_search_hotpath::{
    InlineLowRegions, S3BlockerList, format_prefixed_str, write_prefixed_str_into,
};
use cranos_runtime::xapian_hwid_hotpath::{
    S3StatusJsonView, write_s3_blocker_reason_into, write_s3_blockers_json, write_s3_status_json,
};

use crate::acpi::{self, S3Plan};
use crate::pci::inw;
use crate::sync::SpinMutex;
use crate::{
    ahci, buttons, core_tls, cpu, fat32, fb, forensics, gdt, hda, hw_watchdog, i2c_hid, idt, iommu,
    kprintln, local_time, net, nvgpu, nvme, pci, power, ps2, serial, smp, svm, svm_smp, svm_uefi,
    wifi, xhci,
};

static PML4_PHYS: AtomicU64 = AtomicU64::new(0);
static RSDP_PHYS: AtomicU64 = AtomicU64::new(0);
static S3_SUPPORTED: AtomicBool = AtomicBool::new(false);
static SLEEP_IN_PROGRESS: AtomicBool = AtomicBool::new(false);
static NEEDS_RESUME_REPAINT: AtomicBool = AtomicBool::new(false);

struct SleepMetrics {
    sleep_count: u64,
    last_woke_via_trampoline: bool,
    last_resume_ms: Option<u64>,
    last_quiesce_ms: Option<u64>,
    last_result: String,
}

impl SleepMetrics {
    const fn new() -> Self {
        Self {
            sleep_count: 0,
            last_woke_via_trampoline: false,
            last_resume_ms: None,
            last_quiesce_ms: None,
            last_result: String::new(),
        }
    }
}

static METRICS: SpinMutex<SleepMetrics> = SpinMutex::new(SleepMetrics::new());

#[repr(C)]
#[allow(dead_code)]
struct S3WakeState {
    cr3: u64,            // +0x00
    cr0: u64,            // +0x08
    cr4: u64,            // +0x10
    efer: u64,           // +0x18
    resume_rip: u64,     // +0x20
    rsp: u64,            // +0x28
    rbp: u64,            // +0x30
    rbx: u64,            // +0x38
    r12: u64,            // +0x40
    r13: u64,            // +0x48
    r14: u64,            // +0x50
    r15: u64,            // +0x58
    rflags: u64,         // +0x60
    fs_base: u64,        // +0x68
    gs_base: u64,        // +0x70
    kernel_gs_base: u64, // +0x78
    pat: u64,            // +0x80
    xcr0: u64,           // +0x88
    gdtr: [u8; 10],      // +0x90 (limit: u16, base: u64)
    _pad0: [u8; 6],      // +0x9A
    idtr: [u8; 10],      // +0xA0 (limit: u16, base: u64)
    _pad1: [u8; 6],      // +0xAA
    mxcsr: u32,          // +0xB0
    fcw: u16,            // +0xB4
    cs: u16,             // +0xB6
    ds: u16,             // +0xB8
    _pad2: u16,          // +0xBA
    woke_flag: u32,      // +0xBC (set to 1 by real-mode trampoline)
    magic: u64,          // +0xC0
}

const _: () = {
    assert!(core::mem::offset_of!(S3WakeState, cr3) == 0x00);
    assert!(core::mem::offset_of!(S3WakeState, cr0) == 0x08);
    assert!(core::mem::offset_of!(S3WakeState, cr4) == 0x10);
    assert!(core::mem::offset_of!(S3WakeState, efer) == 0x18);
    assert!(core::mem::offset_of!(S3WakeState, resume_rip) == 0x20);
    assert!(core::mem::offset_of!(S3WakeState, rsp) == 0x28);
    assert!(core::mem::offset_of!(S3WakeState, rbp) == 0x30);
    assert!(core::mem::offset_of!(S3WakeState, rbx) == 0x38);
    assert!(core::mem::offset_of!(S3WakeState, r12) == 0x40);
    assert!(core::mem::offset_of!(S3WakeState, r13) == 0x48);
    assert!(core::mem::offset_of!(S3WakeState, r14) == 0x50);
    assert!(core::mem::offset_of!(S3WakeState, r15) == 0x58);
    assert!(core::mem::offset_of!(S3WakeState, rflags) == 0x60);
    assert!(core::mem::offset_of!(S3WakeState, fs_base) == 0x68);
    assert!(core::mem::offset_of!(S3WakeState, gs_base) == 0x70);
    assert!(core::mem::offset_of!(S3WakeState, kernel_gs_base) == 0x78);
    assert!(core::mem::offset_of!(S3WakeState, pat) == 0x80);
    assert!(core::mem::offset_of!(S3WakeState, xcr0) == 0x88);
    assert!(core::mem::offset_of!(S3WakeState, gdtr) == 0x90);
    assert!(core::mem::offset_of!(S3WakeState, idtr) == 0xA0);
    assert!(core::mem::offset_of!(S3WakeState, mxcsr) == 0xB0);
    assert!(core::mem::offset_of!(S3WakeState, fcw) == 0xB4);
    assert!(core::mem::offset_of!(S3WakeState, cs) == 0xB6);
    assert!(core::mem::offset_of!(S3WakeState, ds) == 0xB8);
    assert!(core::mem::offset_of!(S3WakeState, woke_flag) == 0xBC);
    assert!(core::mem::offset_of!(S3WakeState, magic) == 0xC0);
    assert!(S3_WAKE_STATE_OFFSET + 0xBC == S3_WAKE_WOKE_FLAG_OFFSET);
};

#[repr(C)]
#[allow(dead_code)]
struct S3SleepIo {
    status_a: u16,  // +0x00
    status_b: u16,  // +0x02
    pm1a_port: u16, // +0x04
    pm1a_prep: u16, // +0x06
    pm1a_trig: u16, // +0x08
    pm1b_port: u16, // +0x0A
    pm1b_prep: u16, // +0x0C
    pm1b_trig: u16, // +0x0E
}

const _: () = {
    assert!(core::mem::offset_of!(S3SleepIo, status_a) == 0x00);
    assert!(core::mem::offset_of!(S3SleepIo, status_b) == 0x02);
    assert!(core::mem::offset_of!(S3SleepIo, pm1a_port) == 0x04);
    assert!(core::mem::offset_of!(S3SleepIo, pm1a_prep) == 0x06);
    assert!(core::mem::offset_of!(S3SleepIo, pm1a_trig) == 0x08);
    assert!(core::mem::offset_of!(S3SleepIo, pm1b_port) == 0x0A);
    assert!(core::mem::offset_of!(S3SleepIo, pm1b_prep) == 0x0C);
    assert!(core::mem::offset_of!(S3SleepIo, pm1b_trig) == 0x0E);
};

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

/// Validates and runs a full fail-closed ACPI S3 suspend and hardware resume cycle on BSP.
pub fn enter_s3() -> Result<(), String> {
    assert!(core_tls::is_bsp(), "ACPI S3 sleep must execute on BSP");
    let preflight = match preflight_check() {
        Ok(pf) => pf,
        Err(rej) => {
            let mut m = METRICS.lock();
            write_prefixed_str_into(&mut m.last_result, "refused: ", &rej.reason);
            return Err(rej.reason);
        }
    };
    if SLEEP_IN_PROGRESS.swap(true, Ordering::AcqRel) {
        return Err(String::from("S3 sleep already in progress"));
    }

    let result = enter_s3_inner(preflight);
    SLEEP_IN_PROGRESS.store(false, Ordering::Release);
    result
}

fn enter_s3_inner(pf: S3Preflight) -> Result<(), String> {
    let t_quiesce_start = cpu::now_nanos();
    let S3Preflight {
        plan,
        trampoline_phys,
        pml4_phys,
    } = pf;

    // 1. Validate waking trampoline bytes BEFORE touching any hardware.
    let trampoline_bytes = build_s3_trampoline(trampoline_phys)
        .ok_or_else(|| String::from("invalid S3 waking trampoline physical address"))?;

    // Lock the desktop once pre-flight accepts sleep (no-op when no password is set).
    // Clear an uncovered desktop shadow buffer before quiescing devices so neither sleep VRAM
    // nor the initial resume flush can flash unlocked pixels; staying locked on a later abort
    // is safe.
    if crate::lock_screen::lock() && !crate::lock_screen::covers_desktop() {
        fb::clear_shadow_for_lock();
    }

    // 2. Flush pending FAT32 boot-disk writes while NVMe is still fully operational.
    if !fat32::finish(10_000_000_000) {
        let mut m = METRICS.lock();
        m.last_result = String::from("refused: boot disk flush timed out");
        return Err(String::from("boot disk still has unflushed writes"));
    }

    // 3. Unload native NVIDIA GSP cleanly so WPR2 unlocks before GPU power loss.
    let had_nvgpu = nvgpu::is_ready();
    if had_nvgpu && let Err(err) = nvgpu::unload_gsp() {
        let mut m = METRICS.lock();
        write_prefixed_str_into(&mut m.last_result, "refused: nvgpu unload failed: ", &err);
        return Err(format_prefixed_str(
            "refused S3: NVIDIA GSP unload failed: ",
            &err,
        ));
    }

    // 4. Verify ACPI mode is enabled BEFORE shutting down devices (fail-closed if firmware refuses).
    if !acpi::enter_acpi_mode(plan.ports) {
        let mut m = METRICS.lock();
        m.last_result = String::from("refused: firmware refused ACPI mode");
        return Err(String::from("firmware refused to enter ACPI mode"));
    }

    // 5. Park AP cores first while interrupts/LAPIC/timers are still active; if parking fails,
    //    no I/O devices have been shut down yet.
    let parked_aps = match smp::suspend_aps() {
        Ok(n) => n,
        Err(why) => {
            // Re-bring up any AP that already entered park_for_s3 before timeout.
            let _ = smp::resume_after_s3(pml4_phys);
            let mut m = METRICS.lock();
            write_prefixed_str_into(&mut m.last_result, "refused: ", why);
            return Err(String::from(why));
        }
    };

    // 6. Save active PCI/PCIe bridge windows & device BARs before shutting down DMA controllers.
    let pci_saved = pci::save_state_for_s3();
    kprintln!(
        "[s3] Entering ACPI S3 (PM1a={:#x} slp_typ=({},{}) FACS={:#x} v{} hwsig={:#x} tramp={:#x} parked_aps={} pci_saved={} had_nvgpu={})",
        plan.ports.control_a,
        plan.sleep.a,
        plan.sleep.b,
        plan.facs_phys,
        plan.facs.version,
        plan.facs.hardware_signature,
        trampoline_phys,
        parked_aps,
        pci_saved,
        had_nvgpu
    );

    // 7. Quiesce I/O DMA controllers in reverse dependency order.
    crate::input::keys_lost();
    wifi::suspend_for_s3();
    net::suspend_for_s3();
    hda::suspend_for_s3();
    xhci::shutdown();
    ahci::shutdown();
    nvme::shutdown();
    hw_watchdog::suspend_for_s3();
    power::restore_auto_fans();

    // 7. Install 16->32->64-bit waking trampoline and initialize S3WakeState in the low page.
    let state_phys = (trampoline_phys + S3_WAKE_STATE_OFFSET) as u64;
    let state_ptr = state_phys as *mut S3WakeState;
    unsafe {
        core::ptr::write_bytes(trampoline_phys as *mut u8, 0, 4096);
        core::ptr::copy_nonoverlapping(
            trampoline_bytes.as_ptr(),
            trampoline_phys as *mut u8,
            trampoline_bytes.len(),
        );
        core::ptr::write_volatile(&mut (*state_ptr).magic, S3_WAKE_MAGIC);
        core::ptr::write_volatile(&mut (*state_ptr).woke_flag, 0);
    }

    if let Err(err) = acpi::write_facs_waking_vector(plan.facs_phys, trampoline_phys) {
        // Restore devices cleanly if FACS write somehow rejected the vector.
        let _ = resume_hardware(pml4_phys, plan.ports, cpu::now_nanos(), false, false);
        let err_name = match err {
            cranos_runtime::acpi_sleep::FacsError::TooShort => "TooShort",
            cranos_runtime::acpi_sleep::FacsError::BadSignature => "BadSignature",
            cranos_runtime::acpi_sleep::FacsError::InvalidLength => "InvalidLength",
            cranos_runtime::acpi_sleep::FacsError::InvalidWakingVector => "InvalidWakingVector",
        };
        let mut msg = String::with_capacity(34 + err_name.len());
        msg.push_str("failed to write FACS waking vector: ");
        msg.push_str(err_name);
        write_prefixed_str_into(&mut METRICS.lock().last_result, "refused: ", &msg);
        return Err(msg);
    }

    // 8. Build PM1a / PM1b register writes preserving SCI_EN and other control bits.
    let cur_pm1a = unsafe { inw(plan.ports.control_a) };
    let cur_pm1b = plan.ports.control_b.map_or(0, |p| unsafe { inw(p) });
    let writes = build_s3_writes(plan.ports, plan.sleep, cur_pm1a, cur_pm1b);
    let sleep_io = S3SleepIo {
        status_a: writes.clear_status_a.unwrap_or(0),
        status_b: writes.clear_status_b.unwrap_or(0),
        pm1a_port: writes.pm1a.port,
        pm1a_prep: writes.pm1a.prepare,
        pm1a_trig: writes.pm1a.trigger,
        pm1b_port: writes.pm1b.map_or(0, |w| w.port),
        pm1b_prep: writes.pm1b.map_or(0, |w| w.prepare),
        pm1b_trig: writes.pm1b.map_or(0, |w| w.trigger),
    };

    let saved_fs_base = core_tls::current_fs_base();
    let pre_sleep_ns = cpu::now_nanos();
    let quiesce_ms = pre_sleep_ns.saturating_sub(t_quiesce_start) / 1_000_000;

    // 9. Save BSP CPU state, flush caches (wbinvd), and write SLP_TYP | SLP_EN.
    let resumed_flag =
        unsafe { enter_s3_and_wait_resume(state_ptr, &sleep_io as *const S3SleepIo) };
    let saved_rflags = unsafe { core::ptr::read_volatile(&(*state_ptr).rflags) };
    let woke_via_trampoline =
        resumed_flag != 0 && unsafe { core::ptr::read_volatile(&(*state_ptr).woke_flag) } == 1;

    // 10. Clear FACS waking vector and reload BSP TSS/GDT/TLS/IDT/SIMD/PAT immediately.
    let _ = acpi::write_facs_waking_vector(plan.facs_phys, 0);
    gdt::init();
    unsafe { core_tls::load_fs_base(saved_fs_base) };
    idt::load();
    cpu::enable_simd_on_current_core();
    cpu::enable_nxe_on_current_core();
    cpu::configure_pat_wc();

    // 11. Re-anchor monotonic TSC clock before any timer or busy_wait_us call runs.
    cpu::reanchor_clock_after_resume(pre_sleep_ns);
    let t_resume_start = cpu::now_nanos();

    let resumed = resume_hardware(
        pml4_phys,
        plan.ports,
        t_resume_start,
        woke_via_trampoline,
        had_nvgpu,
    );

    // Restore pre-sleep IF state if interrupts were enabled by caller.
    if (saved_rflags & 0x200) != 0 {
        unsafe { asm!("sti", options(nomem, nostack)) };
    }

    let resume_ms = cpu::now_nanos().saturating_sub(t_resume_start) / 1_000_000;
    NEEDS_RESUME_REPAINT.store(true, Ordering::Release);

    let sleep_count = {
        let mut m = METRICS.lock();
        if woke_via_trampoline {
            m.sleep_count = m.sleep_count.saturating_add(1);
            m.last_result = String::from("resumed");
        } else {
            m.last_result = String::from("no_sleep");
        }
        m.last_woke_via_trampoline = woke_via_trampoline;
        m.last_quiesce_ms = Some(quiesce_ms);
        m.last_resume_ms = Some(resume_ms);
        m.sleep_count
    };

    kprintln!(
        "[s3] Resume complete: woke_trampoline={} quiesce={}ms resume={}ms cores={} pci={} nvme={} nics={} wifi_resuming={} stages_us[smp={} pci={} nvme={} ahci={} net={} fb={}] cycles={}",
        woke_via_trampoline,
        quiesce_ms,
        resume_ms,
        resumed.cores_online,
        resumed.pci_restored,
        resumed.nvme_resumed,
        resumed.nics_resumed,
        resumed.wifi_resuming,
        resumed.smp_us,
        resumed.pci_us,
        resumed.nvme_us,
        resumed.ahci_us,
        resumed.net_us,
        resumed.fb_us,
        sleep_count
    );

    Ok(())
}

struct ResumeStats {
    cores_online: usize,
    pci_restored: usize,
    nvme_resumed: usize,
    nics_resumed: usize,
    wifi_resuming: bool,
    smp_us: u64,
    pci_us: u64,
    nvme_us: u64,
    ahci_us: u64,
    net_us: u64,
    fb_us: u64,
}

fn resume_hardware(
    pml4_phys: u64,
    ports: PowerPorts,
    _t_resume_start: u64,
    woke_via_trampoline: bool,
    had_nvgpu: bool,
) -> ResumeStats {
    serial::init();
    kprintln!(
        "[s3] Hardware resume starting (woke_trampoline={} had_nvgpu={})",
        woke_via_trampoline,
        had_nvgpu
    );

    let _ = acpi::enter_acpi_mode(ports);
    buttons::resume_after_s3();
    crate::battery_power_policy::reset_lid_after_wake();
    let t_smp = cpu::now_nanos();
    let cores_online = smp::resume_after_s3(pml4_phys);
    let smp_us = cpu::now_nanos().saturating_sub(t_smp) / 1_000;

    local_time::resume_after_s3();
    hw_watchdog::resume_after_s3();

    let t_pci = cpu::now_nanos();
    let pci_restored = pci::restore_state_after_s3();
    let pci_us = cpu::now_nanos().saturating_sub(t_pci) / 1_000;

    let t_nvme = cpu::now_nanos();
    let nvme_resumed = nvme::resume_after_s3();
    let nvme_us = cpu::now_nanos().saturating_sub(t_nvme) / 1_000;

    let t_ahci = cpu::now_nanos();
    let _ = ahci::resume_after_s3(pml4_phys);
    let ahci_us = cpu::now_nanos().saturating_sub(t_ahci) / 1_000;

    ps2::resume_after_s3();
    i2c_hid::resume_after_s3(pml4_phys);
    xhci::resume_after_s3(pml4_phys);
    let _ = hda::resume_after_s3();

    let t_net = cpu::now_nanos();
    let nics_resumed = net::resume_after_s3(pml4_phys);
    let wifi_resuming = wifi::resume_after_s3(pml4_phys);
    let net_us = cpu::now_nanos().saturating_sub(t_net) / 1_000;

    let t_fb = cpu::now_nanos();
    fb::flush_full_shadow_after_resume(pml4_phys);
    let fb_us = cpu::now_nanos().saturating_sub(t_fb) / 1_000;

    power::apply_current_core_policy();

    ResumeStats {
        cores_online,
        pci_restored,
        nvme_resumed,
        nics_resumed,
        wifi_resuming,
        smp_us,
        pci_us,
        nvme_us,
        ahci_us,
        net_us,
        fb_us,
    }
}

#[unsafe(naked)]
unsafe extern "sysv64" fn enter_s3_and_wait_resume(
    state: *mut S3WakeState,
    io: *const S3SleepIo,
) -> u64 {
    naked_asm!(
        "cli",
        // Save stack pointer (pointing at return address) and callee-saved GPRs.
        "mov [rdi + 0x28], rsp",
        "mov [rdi + 0x30], rbp",
        "mov [rdi + 0x38], rbx",
        "mov [rdi + 0x40], r12",
        "mov [rdi + 0x48], r13",
        "mov [rdi + 0x50], r14",
        "mov [rdi + 0x58], r15",
        // Save RFLAGS.
        "pushfq",
        "pop rax",
        "mov [rdi + 0x60], rax",
        // Save CR3, CR0, CR4.
        "mov rax, cr3",
        "mov [rdi + 0x00], rax",
        "mov rax, cr0",
        "mov [rdi + 0x08], rax",
        "mov rax, cr4",
        "mov [rdi + 0x10], rax",
        // Save IA32_EFER (0xC000_0080).
        "mov ecx, 0xC0000080",
        "rdmsr",
        "shl rdx, 32",
        "or rax, rdx",
        "mov [rdi + 0x18], rax",
        // Save 64-bit higher-half resume stub entry address.
        "lea rax, [rip + {resume_64}]",
        "mov [rdi + 0x20], rax",
        // Save IA32_FS_BASE, IA32_GS_BASE, IA32_KERNEL_GS_BASE, IA32_PAT.
        "mov ecx, 0xC0000100",
        "rdmsr",
        "shl rdx, 32",
        "or rax, rdx",
        "mov [rdi + 0x68], rax",
        "mov ecx, 0xC0000101",
        "rdmsr",
        "shl rdx, 32",
        "or rax, rdx",
        "mov [rdi + 0x70], rax",
        "mov ecx, 0xC0000102",
        "rdmsr",
        "shl rdx, 32",
        "or rax, rdx",
        "mov [rdi + 0x78], rax",
        "mov ecx, 0x277",
        "rdmsr",
        "shl rdx, 32",
        "or rax, rdx",
        "mov [rdi + 0x80], rax",
        // Save XCR0 if CR4.OSXSAVE (bit 18) is enabled.
        "mov rax, [rdi + 0x10]",
        "test eax, 0x40000",
        "jz 2f",
        "xor ecx, ecx",
        "xgetbv",
        "shl rdx, 32",
        "or rax, rdx",
        "mov [rdi + 0x88], rax",
        "2:",
        // Save GDTR, IDTR, MXCSR, x87 FCW, CS, DS.
        "sgdt [rdi + 0x90]",
        "sidt [rdi + 0xA0]",
        "stmxcsr [rdi + 0xB0]",
        "fnstcw [rdi + 0xB4]",
        "mov ax, cs",
        "mov [rdi + 0xB6], ax",
        "mov ax, ds",
        "mov [rdi + 0xB8], ax",
        "mov dword ptr [rdi + 0xBC], 0",
        // Flush all dirty cache lines (trampoline, S3WakeState, FACS, kernel RAM) to DRAM.
        "wbinvd",
        // Clear WAK_STS (bit 15, W1C) in PM1a_STS and PM1b_STS.
        "movzx edx, word ptr [rsi + 0x00]",
        "test dx, dx",
        "jz 3f",
        "mov ax, 0x8000",
        "out dx, ax",
        "3:",
        "movzx edx, word ptr [rsi + 0x02]",
        "test dx, dx",
        "jz 4f",
        "mov ax, 0x8000",
        "out dx, ax",
        "4:",
        // Step 1: write SLP_TYP (without SLP_EN) to PM1a_CNT and optional PM1b_CNT.
        "movzx edx, word ptr [rsi + 0x04]",
        "movzx eax, word ptr [rsi + 0x06]",
        "out dx, ax",
        "movzx edx, word ptr [rsi + 0x0A]",
        "test dx, dx",
        "jz 5f",
        "movzx eax, word ptr [rsi + 0x0C]",
        "out dx, ax",
        "5:",
        // Step 2: write SLP_TYP | SLP_EN to PM1a_CNT and optional PM1b_CNT.
        "movzx edx, word ptr [rsi + 0x04]",
        "movzx eax, word ptr [rsi + 0x08]",
        "out dx, ax",
        "movzx edx, word ptr [rsi + 0x0A]",
        "test dx, dx",
        "jz 6f",
        "movzx eax, word ptr [rsi + 0x0E]",
        "out dx, ax",
        "6:",
        // Bounded wait in case chipset needs a few milliseconds to power off rails.
        "mov ecx, 250000",
        "7:",
        "in al, 0x80",
        "pause",
        "dec ecx",
        "jnz 7b",
        // Platform did not enter S3; return 0 cleanly with callee-saved GPRs intact.
        "xor eax, eax",
        "ret",
        resume_64 = sym s3_resume_64,
    );
}

#[unsafe(naked)]
unsafe extern "sysv64" fn s3_resume_64() {
    naked_asm!(
        // Restore CR0 and CR4.
        "mov rax, [rdi + 0x08]",
        "mov cr0, rax",
        "mov rax, [rdi + 0x10]",
        "mov cr4, rax",
        // Restore XCR0 if CR4.OSXSAVE (bit 18) was enabled.
        "test dword ptr [rdi + 0x10], 0x40000",
        "jz 2f",
        "xor ecx, ecx",
        "mov eax, [rdi + 0x88]",
        "mov edx, [rdi + 0x8C]",
        "xsetbv",
        "2:",
        // Restore IA32_PAT (0x277).
        "mov ecx, 0x277",
        "mov eax, [rdi + 0x80]",
        "mov edx, [rdi + 0x84]",
        "wrmsr",
        // Switch back to saved higher-half kernel stack, load kernel GDTR, and reload CS.
        "mov rsp, [rdi + 0x28]",
        "lgdt [rdi + 0x90]",
        "movzx eax, word ptr [rdi + 0xB6]",
        "push rax",
        "lea rax, [rip + 3f]",
        "push rax",
        "retfq",
        "3:",
        // Reload DS/ES/SS and zero FS/GS BEFORE writing IA32_FS_BASE / IA32_GS_BASE.
        "mov ax, [rdi + 0xB8]",
        "mov ds, ax",
        "mov es, ax",
        "mov ss, ax",
        "xor eax, eax",
        "mov fs, ax",
        "mov gs, ax",
        // Restore IA32_FS_BASE, IA32_GS_BASE, IA32_KERNEL_GS_BASE.
        "mov ecx, 0xC0000100",
        "mov eax, [rdi + 0x68]",
        "mov edx, [rdi + 0x6C]",
        "wrmsr",
        "mov ecx, 0xC0000101",
        "mov eax, [rdi + 0x70]",
        "mov edx, [rdi + 0x74]",
        "wrmsr",
        "mov ecx, 0xC0000102",
        "mov eax, [rdi + 0x78]",
        "mov edx, [rdi + 0x7C]",
        "wrmsr",
        // Restore kernel IDTR and x87/SSE control registers.
        "lidt [rdi + 0xA0]",
        "fninit",
        "fldcw [rdi + 0xB4]",
        "ldmxcsr [rdi + 0xB0]",
        // Restore saved RFLAGS with IF cleared (Rust re-enables IF only after full resume).
        "mov rax, [rdi + 0x60]",
        "and rax, -0x201",
        "push rax",
        "popfq",
        // Restore callee-saved GPRs and return 1 to the caller of `enter_s3_and_wait_resume`.
        "mov rbp, [rdi + 0x30]",
        "mov rbx, [rdi + 0x38]",
        "mov r12, [rdi + 0x40]",
        "mov r13, [rdi + 0x48]",
        "mov r14, [rdi + 0x50]",
        "mov r15, [rdi + 0x58]",
        "mov eax, 1",
        "ret",
    );
}
