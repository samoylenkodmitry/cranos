mod bringup;
mod trampoline;

use core::arch::asm;
use core::arch::x86_64::{__cpuid, __cpuid_count};
use core::cell::Cell;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::acpi;
use crate::cpu;
use crate::gdt;
use crate::idt;
use crate::kprintln;
use crate::mem;
use crate::spare_work;
use crate::sync::SpinMutex;
use cranos_runtime::audio::spare_core;
use cranos_runtime::kernel_core_npt_fat32_hotpath::{SavedApList, SavedApRecord};
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::{InlineCopyVec, filter_madt_ap_ids};

const IA32_APIC_BASE_MSR: u32 = 0x1B;
const IA32_X2APIC_ID_MSR: u32 = 0x802;
const IA32_X2APIC_EOI_MSR: u32 = 0x80B;
const IA32_X2APIC_SIVR_MSR: u32 = 0x80F;
const IA32_X2APIC_ICR_MSR: u32 = 0x830;
const IA32_X2APIC_LVT_TIMER_MSR: u32 = 0x832;
const IA32_X2APIC_LVT_THERMAL_MSR: u32 = 0x833;
const IA32_X2APIC_LVT_PERF_MSR: u32 = 0x834;
const IA32_X2APIC_LVT_LINT0_MSR: u32 = 0x835;
const IA32_X2APIC_LVT_LINT1_MSR: u32 = 0x836;
const IA32_X2APIC_LVT_ERR_MSR: u32 = 0x837;
const IA32_X2APIC_TIMER_INIT_MSR: u32 = 0x838;
const IA32_X2APIC_TIMER_CUR_MSR: u32 = 0x839;
const IA32_X2APIC_TIMER_DCR_MSR: u32 = 0x83E;

const LAPIC_ID: usize = 0x020;
const LAPIC_EOI: usize = 0x0B0;
const LAPIC_SVR: usize = 0x0F0;
const LAPIC_ICR_LO: usize = 0x300;
const LAPIC_ICR_HI: usize = 0x310;
const LAPIC_LVT_TIMER: usize = 0x320;
const LAPIC_LVT_THERMAL: usize = 0x330;
const LAPIC_LVT_PERF: usize = 0x340;
const LAPIC_LVT_LINT0: usize = 0x350;
const LAPIC_LVT_LINT1: usize = 0x360;
const LAPIC_LVT_ERR: usize = 0x370;
const LAPIC_TIMER_INIT: usize = 0x380;
const LAPIC_TIMER_CUR: usize = 0x390;
const LAPIC_TIMER_DCR: usize = 0x3E0;
const LAPIC_TIMER_VECTOR: u32 = 0x40;

static LAPIC_READY: AtomicBool = AtomicBool::new(false);
static LAPIC_X2APIC: AtomicBool = AtomicBool::new(false);
static LAPIC_MMIO: AtomicU64 = AtomicU64::new(0);
static LAPIC_TIMER_READY: AtomicBool = AtomicBool::new(false);
static LAPIC_TICKS_PER_MS: AtomicU32 = AtomicU32::new(0);
static BSP_APIC_ID: AtomicU32 = AtomicU32::new(0);
static USE_MWAIT_IDLE: AtomicBool = AtomicBool::new(false);
/// AMD Zen C2/CC6 ACPI I/O port (`MSR_AMD_CSTATE_BASE_ADDR[15:0] + 1`, e.g. `0x414` on Ryzen 9 3950X).
static AMD_CC6_IO_PORT: AtomicU16 = AtomicU16::new(0);
static AMD_CSTATE_BASE_MSR: AtomicU64 = AtomicU64::new(0);
static AMD_CSTATE_CFG_MSR: AtomicU64 = AtomicU64::new(0);
static AMD_IDLE_MAX_PSTATE: AtomicU32 = AtomicU32::new(u32::MAX);
static AP_CSTATE_SYNCED: AtomicU32 = AtomicU32::new(0);
/// The core sleeps in CC6 or in `hlt`. Only an interrupt wakes it, so each sender of work looks here.
static AP_IN_CC6: [AtomicBool; MAX_WORKERS] = [const { AtomicBool::new(false) }; MAX_WORKERS];
static PRIMARY_APIC_IDS: [AtomicU32; MAX_WORKERS] = [const { AtomicU32::new(u32::MAX) }; MAX_WORKERS];
static ALL_AP_APIC_IDS: [AtomicU32; MAX_WORKERS] = [const { AtomicU32::new(u32::MAX) }; MAX_WORKERS];
static ALL_AP_COUNT: AtomicUsize = AtomicUsize::new(0);
static WARM_PARK_REQUEST: AtomicBool = AtomicBool::new(false);
static WARM_PARKED_APS: AtomicU32 = AtomicU32::new(0);

const MSR_AMD_CSTATE_BASE_ADDR: u32 = 0xC001_0073;
const MSR_AMD_CSTATE_CFG: u32 = 0xC001_0296;
const MSR_AMD_HWCR: u32 = 0xC001_0015;
const MSR_AMD_PSTATE_CTL: u32 = 0xC001_0062;
const MSR_AMD_PSTATE_STS: u32 = 0xC001_0063;
const MSR_AMD_PSTATE_DEF_BASE: u32 = 0xC001_0064;
const HWCR_CPB_DIS: u64 = 1 << 25;
const AP_IDLE_SPINS: u32 = 16_000;

#[repr(align(64))]
struct CoreIdleSlot {
    apic_id: AtomicU32,
    flags: AtomicU32,
    sleep_entry_tsc: AtomicU64,
    sleep_returns: AtomicU64,
    sleep_tsc: AtomicU64,
    last_hw_state: AtomicU32,
}

const CORE_IDLE_ONLINE_BIT: u32 = 1 << 0;
const CORE_IDLE_PRIMARY_BIT: u32 = 1 << 1;

impl CoreIdleSlot {
    const fn new() -> Self {
        Self {
            apic_id: AtomicU32::new(u32::MAX),
            flags: AtomicU32::new(0),
            sleep_entry_tsc: AtomicU64::new(0),
            sleep_returns: AtomicU64::new(0),
            sleep_tsc: AtomicU64::new(0),
            last_hw_state: AtomicU32::new(0),
        }
    }

    fn mark_online(&self, primary: bool) {
        let bits = CORE_IDLE_ONLINE_BIT | if primary { CORE_IDLE_PRIMARY_BIT } else { 0 };
        self.flags.store(bits, Ordering::Release);
    }
}

static CORE_IDLE: [CoreIdleSlot; MAX_WORKERS] = [const { CoreIdleSlot::new() }; MAX_WORKERS];
static NEXT_LOGICAL_SLOT: AtomicUsize = AtomicUsize::new(1);

// Reads AMD Zen hardware P-state control/status (0xC001_0062, 0xC001_0063) and HWCR.CpbDis
// (0xC001_0015 bit 25) locally on the calling thread and stores the packed state in
// CORE_IDLE[logical_slot].
pub fn record_local_hw_clock_state() {
    if !crate::power::has_amd_pstates() && AMD_IDLE_MAX_PSTATE.load(Ordering::Relaxed) == u32::MAX {
        return;
    }
    let Some(ctl) = crate::idt::safe_rdmsr_local(MSR_AMD_PSTATE_CTL) else {
        return;
    };
    let Some(sts) = crate::idt::safe_rdmsr_local(MSR_AMD_PSTATE_STS) else {
        return;
    };
    let Some(hwcr) = crate::idt::safe_rdmsr_local(MSR_AMD_HWCR) else {
        return;
    };
    let packed = cranos_runtime::core_idle::pack_hw_clock_state(
        (ctl & 0x7) as u8,
        (sts & 0x7) as u8,
        (hwcr & HWCR_CPB_DIS) != 0,
    );
    let slot = LOGICAL_SLOT.with(Cell::get);
    if slot < MAX_WORKERS {
        CORE_IDLE[slot].last_hw_state.store(packed, Ordering::Relaxed);
    }
}

#[inline]
fn record_sleep_enter(entry_tsc: u64) {
    let slot = LOGICAL_SLOT.with(Cell::get);
    if slot < MAX_WORKERS {
        CORE_IDLE[slot]
            .sleep_entry_tsc
            .store(entry_tsc.max(1), Ordering::Release);
    }
}

#[inline]
fn clear_sleep_enter() {
    let slot = LOGICAL_SLOT.with(Cell::get);
    if slot < MAX_WORKERS {
        CORE_IDLE[slot].sleep_entry_tsc.store(0, Ordering::Release);
    }
}

#[inline]
fn record_sleep_return(elapsed_tsc: u64) {
    let slot = LOGICAL_SLOT.with(Cell::get);
    if slot < MAX_WORKERS {
        let entry = &CORE_IDLE[slot];
        entry.sleep_entry_tsc.store(0, Ordering::Release);
        entry.sleep_returns.fetch_add(1, Ordering::Relaxed);
        entry.sleep_tsc.fetch_add(elapsed_tsc, Ordering::Relaxed);
    }
    record_local_hw_clock_state();
}
/// This core refills the sound device for a late desktop core while it has no other work. Virtual
/// machines reserve the cores from the top down, so it is the last one that they take.
const SOUND_SLOT: usize = 1;

/// Ensures an AP or SMT sibling matches BSP's AMD Zen C-state MSRs so every core
/// can power-gate into hardware CC6.
fn sync_amd_cstate_msrs_on_ap() {
    // Exercise the lock-free per-core MSR fixup on every AP before readiness
    // (never touches BSP's `FAULT_RECOVERY_ACTIVE` slot).
    let _ = crate::idt::safe_rdmsr_local(0xC000_0080);
    let want_base = AMD_CSTATE_BASE_MSR.load(Ordering::Acquire);
    if want_base != 0
        && let Some(cur) = crate::idt::safe_rdmsr_local(MSR_AMD_CSTATE_BASE_ADDR)
        && cur != want_base
    {
        unsafe { cpu::wrmsr(MSR_AMD_CSTATE_BASE_ADDR, want_base) };
        AP_CSTATE_SYNCED.fetch_add(1, Ordering::Relaxed);
    }
    let want_cfg = AMD_CSTATE_CFG_MSR.load(Ordering::Acquire);
    if want_cfg != 0
        && let Some(cur) = crate::idt::safe_rdmsr_local(MSR_AMD_CSTATE_CFG)
        && cur != want_cfg
    {
        unsafe { cpu::wrmsr(MSR_AMD_CSTATE_CFG, want_cfg) };
    }
}

/// Drops a permanently parked SMT sibling or late AP to the quietest idle P-state
/// (`max_p`, boost off) so parked threads never vote for P0/boost while online
/// primary cores stay at full P0 through the first frame and drop together on tick 1.
fn throttle_parked_ap_pstate() {
    let max_p = AMD_IDLE_MAX_PSTATE.load(Ordering::Acquire);
    if max_p != u32::MAX {
        if let Some(hwcr) = crate::idt::safe_rdmsr_local(MSR_AMD_HWCR) {
            let next = hwcr | HWCR_CPB_DIS;
            if next != hwcr {
                unsafe { cpu::wrmsr(MSR_AMD_HWCR, next) };
            }
        }
        unsafe { cpu::wrmsr(MSR_AMD_PSTATE_CTL, u64::from(max_p)) };
    }
}

/// Enters hardware AMD CC6 deep sleep (I/O C2 trigger port) when available on bare metal,
/// otherwise falls back to architectural `sti; hlt; cli`.
///
/// The `sti` interrupt shadow guarantees the immediately following `in al, dx` or `hlt`
/// executes atomically before any pending maskable interrupt fires, preventing missed wakeups.
#[inline]
pub fn enter_deep_idle_sti() {
    let port = AMD_CC6_IO_PORT.load(Ordering::Acquire);
    let t0 = unsafe { core::arch::x86_64::_rdtsc() };
    record_sleep_enter(t0);
    if port != 0 {
        unsafe {
            asm!(
                "sti",
                "in al, dx",
                "in al, 0x80",
                "cli",
                in("dx") port,
                out("al") _,
                options(nomem, nostack),
            );
        }
    } else {
        unsafe { asm!("sti; hlt; cli", options(nomem, nostack)) };
    }
    let dt = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0);
    record_sleep_return(dt);
}

/// Permanently parks an unused SMT sibling or late AP in the deepest available sleep state.
/// On AMD Zen 2/3/4, both SMT siblings must request CC6 for the physical core to power-gate.
fn park_forever_deep() -> ! {
    if let Some(lapic) = current_lapic() {
        lapic.mask_non_timer_lvts();
        lapic.stop_timer(crate::idt::AP_SVM_WAKE_VECTOR as u32);
    }
    record_local_hw_clock_state();
    let port = AMD_CC6_IO_PORT.load(Ordering::Acquire);
    loop {
        let t0 = unsafe { core::arch::x86_64::_rdtsc() };
        record_sleep_enter(t0);
        if port != 0 {
            unsafe {
                asm!(
                    "cli",
                    "in al, dx",
                    "in al, 0x80",
                    in("dx") port,
                    out("al") _,
                    options(nomem, nostack),
                );
            }
        } else {
            unsafe { asm!("cli; hlt", options(nomem, nostack)) };
        }
        let dt = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0);
        record_sleep_return(dt);
    }
}

fn probe_amd_cc6_port(is_hypervisor: bool) -> u16 {
    if is_hypervisor {
        return 0;
    }
    let leaf0 = __cpuid(0);
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    if &vendor != b"AuthenticAMD" {
        return 0;
    }
    let leaf1 = __cpuid(1);
    let base_fam = (leaf1.eax >> 8) & 0xF;
    let ext_fam = (leaf1.eax >> 20) & 0xFF;
    let family = if base_fam == 0xF {
        base_fam + ext_fam
    } else {
        base_fam
    };
    if !matches!(family, 0x17 | 0x19 | 0x1A) {
        return 0;
    }
    let Ok(msr) = crate::ring0::safe_rdmsr(MSR_AMD_CSTATE_BASE_ADDR) else {
        return 0;
    };
    let base = (msr & 0xFFFF) as u16;
    if (0x100..=0xFFFE).contains(&base) {
        AMD_CSTATE_BASE_MSR.store(msr, Ordering::Release);
        if let Ok(cfg) = crate::ring0::safe_rdmsr(MSR_AMD_CSTATE_CFG) {
            AMD_CSTATE_CFG_MSR.store(cfg, Ordering::Release);
        }
        let mut valid_max = u32::MAX;
        for p in 0u32..8 {
            if let Ok(def) = crate::ring0::safe_rdmsr(MSR_AMD_PSTATE_DEF_BASE + p)
                && (def & (1u64 << 63)) != 0
            {
                valid_max = p;
            }
        }
        if valid_max != u32::MAX {
            AMD_IDLE_MAX_PSTATE.store(valid_max, Ordering::Release);
        }
        base + 1
    } else {
        0
    }
}

struct DedicatedSlot {
    gate: cranos_runtime::ap_service::DedicatedApGate,
    fn_ptr: AtomicUsize,
    ctx_ptr: AtomicPtr<()>,
}

impl DedicatedSlot {
    const fn new() -> Self {
        Self {
            gate: cranos_runtime::ap_service::DedicatedApGate::new(),
            fn_ptr: AtomicUsize::new(0),
            ctx_ptr: AtomicPtr::new(core::ptr::null_mut()),
        }
    }
}

/// Handle to one reserved physical AP core running outside `parallel_run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApHandle {
    pub slot: usize,
    pub apic_id: u32,
}

static DEDICATED_SLOTS: [DedicatedSlot; MAX_WORKERS] = [const { DedicatedSlot::new() }; MAX_WORKERS];
static GPU_SERVICE_SLOT: AtomicUsize = AtomicUsize::new(0);
static GPU_SERVICE_APIC_ID: AtomicU32 = AtomicU32::new(0);

// Fixed physical addresses in conventional low memory (< 1 MiB) for real-mode SIPI startup.
const TRAMPOLINE_PHYS: u64 = trampoline::PHYS_BASE as u64; // SIPI vector 0x08
const MAILBOX_PHYS: u64 = 0x7000;

const MAX_WORKERS: usize = 64;

#[repr(C)]
struct ApMailbox {
    pml4_phys: u64,        // +0
    entry_addr: u64,       // +8
    stack_top: u64,        // +16
    worker_id: u32,        // +24
    reply: bringup::Reply, // +28
    tls_base: u64,         // +32
}

type WorkFn = fn(worker_id: usize, total_workers: usize, ctx: *const ());

#[repr(align(64))]
struct WorkDispatch {
    epoch: AtomicU64,
    active_workers: AtomicUsize,
    fn_ptr: AtomicUsize,
    ctx_ptr: AtomicPtr<()>,
    /// A write here wakes the cores that watch `epoch`, because both share a cache line.
    background: AtomicUsize,
    // Per-slot packed `(epoch << 8) | worker_rank` assignments written with `Release` before
    // `epoch` advances so sparse non-contiguous free cores participate with zero epoch-skew races.
    slot_assignments: [AtomicU64; MAX_WORKERS],
}

#[repr(align(64))]
struct DoneCounter {
    count: AtomicU32,
}

static DISPATCH: WorkDispatch = WorkDispatch {
    epoch: AtomicU64::new(0),
    active_workers: AtomicUsize::new(1),
    fn_ptr: AtomicUsize::new(0),
    ctx_ptr: AtomicPtr::new(core::ptr::null_mut()),
    background: AtomicUsize::new(0),
    slot_assignments: [const { AtomicU64::new(0) }; MAX_WORKERS],
};

thread_local! {
    static PHYSICAL_SLOT: Cell<usize> = const { Cell::new(0) };
    static LOGICAL_SLOT: Cell<usize> = const { Cell::new(0) };
}

/// Returns the physical core slot (`0` on BSP, `1..phys` on pooled APs) of the calling processor.
#[inline]
pub fn current_physical_slot() -> usize {
    PHYSICAL_SLOT.with(Cell::get)
}

static DONE: DoneCounter = DoneCounter {
    count: AtomicU32::new(0),
};

static ONLINE_CORES: AtomicUsize = AtomicUsize::new(1);
static PHYSICAL_CORES: AtomicUsize = AtomicUsize::new(1);
static SUSPEND_APS: AtomicBool = AtomicBool::new(false);
static APS_PARKED: AtomicUsize = AtomicUsize::new(0);

static AP_BOOT_LIST: SpinMutex<SavedApList<MAX_WORKERS>> = SpinMutex::new(SavedApList::new());

fn is_smt_secondary_thread() -> bool {
    // 1. CPUID leaf 0xB subleaf 0: SMT level width in EAX[4:0], x2APIC ID in EDX
    //    (supported on Intel Core and AMD Zen 2 / Ryzen 3950X).
    let max_leaf = core::arch::x86_64::__cpuid(0).eax;
    if max_leaf >= 0xB {
        let smt = __cpuid_count(0xB, 0);
        let level_type = (smt.ecx >> 8) & 0xFF;
        let shift = smt.eax & 0x1F;
        if level_type == 1 && shift > 0 {
            let smt_mask = (1u32 << shift) - 1;
            return (smt.edx & smt_mask) != 0;
        }
    }
    // 2. Fallback: AMD Topology Extensions leaf 0x8000_001E (EBX[15:8] = threads_per_core - 1).
    let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
    if max_ext >= 0x8000_001E {
        let ext1 = core::arch::x86_64::__cpuid(0x8000_0001);
        if (ext1.ecx & (1 << 22)) != 0 {
            let topo = core::arch::x86_64::__cpuid(0x8000_001E);
            let threads_per_core = ((topo.ebx >> 8) & 0xFF) + 1;
            if threads_per_core > 1 {
                return (topo.eax % threads_per_core) != 0;
            }
        }
    }
    false
}

extern "C" fn ap_entry(worker_id: u32) -> ! {
    gdt::load_ap();
    // gdt::load_ap() zeroes FS, which clears IA32_FS_BASE. Load this AP's unique
    // bootstrap TLS block immediately before any Rust code can touch `%fs:` TLS
    // and before `reply.report` hands the mailbox back to BSP.
    let tls_base = unsafe { (*(MAILBOX_PHYS as *const ApMailbox)).tls_base };
    unsafe { crate::core_tls::load_fs_base(tls_base) };
    idt::load();
    cpu::enable_simd_on_current_core();
    cpu::enable_nxe_on_current_core();
    cpu::configure_pat_wc();
    sync_amd_cstate_msrs_on_ap();

    let primary_slot = worker_id as usize;
    PHYSICAL_SLOT.with(|c| c.set(primary_slot));
    let logical_slot = NEXT_LOGICAL_SLOT.load(Ordering::Acquire).min(MAX_WORKERS - 1);
    LOGICAL_SLOT.with(|c| c.set(logical_slot));
    let primary = !is_smt_secondary_thread();
    CORE_IDLE[logical_slot].mark_online(primary);
    let use_mwait = USE_MWAIT_IDLE.load(Ordering::Acquire);
    let until_interrupt = sleeps_until_interrupt();
    // Snapshot the epoch before reporting readiness. The bootstrap processor
    // may dispatch its first job as soon as it sees the last reply.
    let mut last_epoch = DISPATCH.epoch.load(Ordering::Acquire);
    let reply = unsafe { &(*(MAILBOX_PHYS as *const ApMailbox)).reply };
    if !reply.report(primary) || !primary {
        // Park both SMT siblings and processors that missed the deadline at idle P-state in CC6/HLT.
        throttle_parked_ap_pstate();
        park_forever_deep();
    }

    if let Some(ref l) = current_lapic() {
        l.enable();
        l.mask_non_timer_lvts();
    }

    let mut idle_spins: u32 = 0;
    loop {
        if SUSPEND_APS.load(Ordering::Acquire) {
            if let Some(lapic) = current_lapic() {
                lapic.mask_non_timer_lvts();
                lapic.stop_timer(crate::idt::AP_SVM_WAKE_VECTOR as u32);
            }
            if primary_slot < MAX_WORKERS {
                AP_IN_CC6[primary_slot].store(false, Ordering::Release);
            }
            unsafe { asm!("wbinvd", options(nomem, nostack)) };
            APS_PARKED.fetch_add(1, Ordering::SeqCst);
            loop {
                unsafe { asm!("cli; hlt", options(nomem, nostack)) };
            }
        }
        if WARM_PARK_REQUEST.load(Ordering::Acquire) {
            park_for_warm_handoff();
        }
        let cur = DISPATCH.epoch.load(Ordering::Acquire);
        if cur == last_epoch {
            // A core without work does a piece of the spare work or checks memory. It leaves both with the next
            // epoch or for the sound.
            let is_free = || {
                !SUSPEND_APS.load(Ordering::Acquire)
                    && !WARM_PARK_REQUEST.load(Ordering::Acquire)
                    && DISPATCH.epoch.load(Ordering::Acquire) == last_epoch
                    && !cares_for_sound(primary_slot)
            };
            if spare_work::run(is_free) {
                idle_spins = 0;
                continue;
            }
            crate::memory_check::run(primary_slot, || is_free() && !spare_work::waits());
            if WARM_PARK_REQUEST.load(Ordering::Acquire) {
                park_for_warm_handoff();
            }
            if idle_spins < AP_IDLE_SPINS {
                idle_spins += 1;
                core::hint::spin_loop();
            } else if cares_for_sound(primary_slot) {
                sound_turn(last_epoch);
            } else if until_interrupt && primary_slot < MAX_WORKERS {
                // Dekker SeqCst pair with `parallel_run` / `start_dedicated_aps`:
                // guarantees an IPI wakeup whenever this AP enters hardware CC6 or `hlt`.
                AP_IN_CC6[primary_slot].store(true, Ordering::SeqCst);
                if !SUSPEND_APS.load(Ordering::SeqCst)
                    && !WARM_PARK_REQUEST.load(Ordering::SeqCst)
                    && DISPATCH.epoch.load(Ordering::SeqCst) == last_epoch
                    && !crate::memory_check::waits_for(primary_slot)
                    && !spare_work::waits()
                    && !cares_for_sound(primary_slot)
                {
                    enter_deep_idle_sti();
                }
                AP_IN_CC6[primary_slot].store(false, Ordering::Release);
            } else if use_mwait {
                let t0 = unsafe { core::arch::x86_64::_rdtsc() };
                record_sleep_enter(t0);
                let addr = &DISPATCH.epoch as *const AtomicU64 as u64;
                unsafe {
                    asm!(
                        "monitor",
                        in("rax") addr,
                        in("ecx") 0u32,
                        in("edx") 0u32,
                        options(nostack, preserves_flags),
                    );
                }
                if !SUSPEND_APS.load(Ordering::Acquire)
                    && !WARM_PARK_REQUEST.load(Ordering::Acquire)
                    && DISPATCH.epoch.load(Ordering::Acquire) == last_epoch
                    && !crate::memory_check::waits_for(primary_slot)
                    && !spare_work::waits()
                    && !cares_for_sound(primary_slot)
                {
                    unsafe {
                        asm!(
                            "mwait",
                            in("eax") 0u32,
                            in("ecx") 0u32,
                            options(nostack, preserves_flags),
                        );
                    }
                    let dt = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0);
                    record_sleep_return(dt);
                } else {
                    clear_sleep_enter();
                }
            } else {
                for _ in 0..64 {
                    core::hint::spin_loop();
                }
            }
            continue;
        }
        last_epoch = cur;
        if WARM_PARK_REQUEST.load(Ordering::Acquire) {
            park_for_warm_handoff();
        }
        if primary_slot < MAX_WORKERS && DEDICATED_SLOTS[primary_slot].gate.is_reserved() {
            let slot = &DEDICATED_SLOTS[primary_slot];
            let f_raw = slot.fn_ptr.swap(0, Ordering::AcqRel);
            if f_raw != 0 {
                let ctx = slot.ctx_ptr.load(Ordering::Acquire);
                let lapic = current_lapic();
                if let Some(ref l) = lapic {
                    l.enable();
                    l.start_periodic_timer_ticks(
                        crate::idt::AP_SVM_WAKE_VECTOR as u32,
                        LAPIC_TICKS_PER_MS.load(Ordering::Acquire),
                    );
                }
                let f: extern "C" fn(*mut ()) = unsafe { core::mem::transmute(f_raw) };
                f(ctx);
                if let Some(ref l) = lapic {
                    l.stop_timer(crate::idt::AP_SVM_WAKE_VECTOR as u32);
                }
                // Reconcile P-state/boost immediately before waiting for release so a
                // dedicated AP whose POLICY_EPOCH advanced while reserved enters sleep at idle P-state.
                crate::power::apply_current_core_policy();
                let _ = slot.gate.mark_ap_done();
                let mut release_spins = 0u32;
                while !slot.gate.is_releasing() {
                    if WARM_PARK_REQUEST.load(Ordering::Acquire) {
                        park_for_warm_handoff();
                    }
                    if release_spins < 64 {
                        release_spins += 1;
                        core::hint::spin_loop();
                    } else {
                        // Dekker SeqCst pair with `release_dedicated_ap_handle`: sleep in CC6/HLT
                        // instead of busy-spinning while waiting for BSP to reap this slot, and
                        // reconcile P-state/boost on any wakeup (e.g. `wake_reserved_dedicated_aps`).
                        AP_IN_CC6[primary_slot].store(true, Ordering::SeqCst);
                        core::sync::atomic::fence(Ordering::SeqCst);
                        if !slot.gate.is_releasing() && !WARM_PARK_REQUEST.load(Ordering::SeqCst) {
                            enter_deep_idle_sti();
                        }
                        AP_IN_CC6[primary_slot].store(false, Ordering::Release);
                        crate::power::apply_current_core_policy();
                    }
                }
                // Reconcile P-state/boost again AFTER observing release: BSP is single-threaded
                // and blocked inside `release_dedicated_ap_handle()` until `acknowledge_handback()`,
                // closing the race where `power::tick()` dropped P0 -> P2 while this AP was reserved.
                crate::power::apply_current_core_policy();
                // Snapshot DISPATCH.epoch BEFORE acknowledging handback so BSP cannot
                // include this AP in a new `parallel_run` or dedicated launch first.
                last_epoch = DISPATCH.epoch.load(Ordering::Acquire);
                let _ = slot.gate.acknowledge_handback();
                idle_spins = AP_IDLE_SPINS;
            }
            continue;
        }
        let total = DISPATCH.active_workers.load(Ordering::Relaxed);
        let packed = if primary_slot < MAX_WORKERS {
            DISPATCH.slot_assignments[primary_slot].load(Ordering::Acquire)
        } else {
            0
        };
        if let Some(rank) =
            cranos_runtime::ap_service::resolve_slot_assignment(cur, packed, total)
        {
            idle_spins = 0;
            let f_raw = DISPATCH.fn_ptr.load(Ordering::Relaxed);
            if f_raw != 0 {
                let f: WorkFn = unsafe { core::mem::transmute(f_raw) };
                let ctx = DISPATCH.ctx_ptr.load(Ordering::Relaxed) as *const ();
                f(rank, total, ctx);
            }
            DONE.count.fetch_add(1, Ordering::Release);
            // Many short jobs in a row leave no time for a sleep, so the timer does not come.
            between_pieces(primary_slot);
        } else {
            // Unused core for this dispatch (or non-work epoch):
            // return straight to its sleep so it burns ~0 W instead of spinning.
            idle_spins = AP_IDLE_SPINS;
        }
    }
}

/// Only an interrupt ends the sleep of a core on this computer. A processor with CC6 works this way. A
/// processor without MWAIT has only `hlt`, and each emulator hides MWAIT.
pub fn sleeps_until_interrupt() -> bool {
    AMD_CC6_IO_PORT.load(Ordering::Acquire) != 0 || !USE_MWAIT_IDLE.load(Ordering::Acquire)
}

/// Returns true while this core sleeps until an interrupt.
pub fn sleeps(slot: usize) -> bool {
    slot < MAX_WORKERS && AP_IN_CC6[slot].load(Ordering::SeqCst)
}

/// Returns true while sound plays and this core refills the device. Without a timer it cannot wake up in
/// time.
fn cares_for_sound(slot: usize) -> bool {
    slot == SOUND_SLOT
        && LAPIC_TICKS_PER_MS.load(Ordering::Acquire) != 0
        && crate::hda::stream::needs_spare_core()
}

/// Each worker of a long job calls this between two pieces of its share. The desktop core waits for the
/// job and no core is idle, so the physical sound core looks after the sound.
pub fn between_pieces(_worker: usize) {
    if cares_for_sound(current_physical_slot()) {
        crate::hda::stream::spare_core_looks(false);
    }
}

/// Looks after the sound device once and sleeps until the next turn or until new work comes.
fn sound_turn(last_epoch: u64) {
    crate::hda::stream::spare_core_looks(true);
    let turn = (spare_core::TURN_NS / 1_000_000) as u32;
    arm_ap_oneshot_timer_ticks(ap_lapic_ticks_per_ms().saturating_mul(turn));
    // New work sends an interrupt to a core that sleeps.
    AP_IN_CC6[SOUND_SLOT].store(true, Ordering::SeqCst);
    if DISPATCH.epoch.load(Ordering::SeqCst) == last_epoch {
        enter_deep_idle_sti();
    }
    AP_IN_CC6[SOUND_SLOT].store(false, Ordering::Release);
}

/// The sound starts. The core that looks after the device can be in a sleep without an end.
pub fn wake_sound_core() {
    // A write to this line ends a sleep in MWAIT.
    DISPATCH.epoch.fetch_add(0, Ordering::SeqCst);
    wake_sleeping_ap(SOUND_SLOT);
}

/// Sends an interrupt to a pooled core in a sleep that no write to the memory ends.
fn wake_sleeping_ap(slot: usize) {
    if sleeps(slot) {
        let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
        if apic_id != u32::MAX {
            wake_ap(apic_id);
        }
    }
}

struct Lapic {
    mmio: u64,
    x2apic: bool,
}

impl Lapic {
    fn new(mmio_phys: u64, pml4_phys: u64) -> Self {
        let base_msr = unsafe { cpu::rdmsr(IA32_APIC_BASE_MSR) };
        let x2apic = (base_msr & (1 << 10)) != 0;
        let mmio = if mmio_phys != 0 {
            mmio_phys
        } else {
            base_msr & 0xFFFF_F000
        };
        if !x2apic {
            cpu::set_identity_range_cache_attr(pml4_phys, mmio, 4096, cpu::PAT_UC_BITS);
        }
        Self { mmio, x2apic }
    }

    fn enable(&self) {
        unsafe {
            if self.x2apic {
                let svr = cpu::rdmsr(IA32_X2APIC_SIVR_MSR);
                cpu::wrmsr(IA32_X2APIC_SIVR_MSR, svr | 0x1FF);
            } else {
                let ptr = (self.mmio as usize + LAPIC_SVR) as *mut u32;
                let v = ptr.read_volatile();
                ptr.write_volatile(v | 0x1FF);
            }
        }
    }

    fn current_id(&self) -> u32 {
        unsafe {
            if self.x2apic {
                cpu::rdmsr(IA32_X2APIC_ID_MSR) as u32
            } else {
                let ptr = (self.mmio as usize + LAPIC_ID) as *const u32;
                ptr.read_volatile() >> 24
            }
        }
    }

    fn send_ipi(&self, dest_apic_id: u32, icr_lo: u32) {
        unsafe {
            if self.x2apic {
                let val = ((dest_apic_id as u64) << 32) | (icr_lo as u64);
                cpu::wrmsr(IA32_X2APIC_ICR_MSR, val);
            } else {
                let hi = (self.mmio as usize + LAPIC_ICR_HI) as *mut u32;
                let lo = (self.mmio as usize + LAPIC_ICR_LO) as *mut u32;
                while (lo.read_volatile() & (1 << 12)) != 0 {
                    core::hint::spin_loop();
                }
                hi.write_volatile(dest_apic_id << 24);
                lo.write_volatile(icr_lo);
                while (lo.read_volatile() & (1 << 12)) != 0 {
                    core::hint::spin_loop();
                }
            }
        }
    }
    fn write_reg(&self, mmio_off: usize, x2_msr: u32, val: u32) {
        unsafe {
            if self.x2apic {
                cpu::wrmsr(x2_msr, val as u64);
            } else {
                let ptr = (self.mmio as usize + mmio_off) as *mut u32;
                ptr.write_volatile(val);
            }
        }
    }

    fn read_reg(&self, mmio_off: usize, x2_msr: u32) -> u32 {
        unsafe {
            if self.x2apic {
                cpu::rdmsr(x2_msr) as u32
            } else {
                let ptr = (self.mmio as usize + mmio_off) as *const u32;
                ptr.read_volatile()
            }
        }
    }

    fn mask_non_timer_lvts(&self) {
        const MASKED: u32 = 1 << 16;
        self.write_reg(LAPIC_LVT_THERMAL, IA32_X2APIC_LVT_THERMAL_MSR, MASKED);
        self.write_reg(LAPIC_LVT_PERF, IA32_X2APIC_LVT_PERF_MSR, MASKED);
        self.write_reg(LAPIC_LVT_LINT0, IA32_X2APIC_LVT_LINT0_MSR, MASKED);
        self.write_reg(LAPIC_LVT_LINT1, IA32_X2APIC_LVT_LINT1_MSR, MASKED);
        self.write_reg(LAPIC_LVT_ERR, IA32_X2APIC_LVT_ERR_MSR, MASKED);
    }

    fn begin_oneshot_calibration(&self) -> Option<u64> {
        self.mask_non_timer_lvts();
        // Divide by 16
        self.write_reg(LAPIC_TIMER_DCR, IA32_X2APIC_TIMER_DCR_MSR, 0x3);
        if cpu::hypervisor_lapic_div16_hz().is_some() {
            return None;
        }
        // Masked one-shot calibration window against calibrated TSC.
        self.write_reg(
            LAPIC_LVT_TIMER,
            IA32_X2APIC_LVT_TIMER_MSR,
            (1 << 16) | LAPIC_TIMER_VECTOR,
        );
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, u32::MAX);
        Some(cpu::now_nanos())
    }

    fn finish_periodic_timer_hz(&self, hz: u32, cal_start_ns: Option<u64>) -> bool {
        if hz == 0 {
            return false;
        }
        let ticks_per_sec = if let Some(hv_hz) = cpu::hypervisor_lapic_div16_hz() {
            hv_hz
        } else {
            let sample_window = |started_ns: u64| -> bringup::LapicCalibration {
                let rem_us = bringup::remaining_wait_us(
                    started_ns,
                    cpu::now_nanos(),
                    bringup::LAPIC_MIN_CAL_US,
                );
                if rem_us > 0 {
                    cpu::busy_wait_us(rem_us);
                }
                let cur = self.read_reg(LAPIC_TIMER_CUR, IA32_X2APIC_TIMER_CUR_MSR);
                let elapsed_ns = cpu::now_nanos().saturating_sub(started_ns);
                self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, 0);
                bringup::lapic_ticks_per_sec_from_window(cur, elapsed_ns)
            };

            let first = match cal_start_ns {
                Some(started_ns) => sample_window(started_ns),
                None => bringup::LapicCalibration::Underflowed,
            };
            let result = match first {
                bringup::LapicCalibration::Hz(hz) => bringup::LapicCalibration::Hz(hz),
                bringup::LapicCalibration::TooFewTicks => bringup::LapicCalibration::TooFewTicks,
                bringup::LapicCalibration::Underflowed => {
                    // Counter underflowed or was not pre-armed: run a fresh 2 ms window.
                    self.write_reg(LAPIC_TIMER_DCR, IA32_X2APIC_TIMER_DCR_MSR, 0x3);
                    self.write_reg(
                        LAPIC_LVT_TIMER,
                        IA32_X2APIC_LVT_TIMER_MSR,
                        (1 << 16) | LAPIC_TIMER_VECTOR,
                    );
                    self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, u32::MAX);
                    sample_window(cpu::now_nanos())
                }
            };
            match result {
                bringup::LapicCalibration::Hz(hz) => hz,
                bringup::LapicCalibration::Underflowed | bringup::LapicCalibration::TooFewTicks => {
                    return false;
                }
            }
        };
        let ticks_per_ms = (ticks_per_sec / 1000).clamp(500, u32::MAX as u64) as u32;
        LAPIC_TICKS_PER_MS.store(ticks_per_ms, Ordering::Release);
        let period_ticks = (ticks_per_sec / (hz as u64)).clamp(500, u32::MAX as u64) as u32;
        // Periodic mode (bit 17 = 1), unmasked (bit 16 = 0), vector 0x40
        self.write_reg(
            LAPIC_LVT_TIMER,
            IA32_X2APIC_LVT_TIMER_MSR,
            (1 << 17) | LAPIC_TIMER_VECTOR,
        );
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, period_ticks);
        true
    }

    fn start_periodic_timer_ticks(&self, vector: u32, period_ticks: u32) {
        if period_ticks == 0 {
            return;
        }
        self.mask_non_timer_lvts();
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, 0);
        self.write_reg(LAPIC_TIMER_DCR, IA32_X2APIC_TIMER_DCR_MSR, 0x3);
        self.write_reg(LAPIC_LVT_TIMER, IA32_X2APIC_LVT_TIMER_MSR, (1 << 17) | vector);
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, period_ticks);
    }

    fn start_oneshot_timer_ticks(&self, vector: u32, ticks: u32) {
        if ticks == 0 {
            return;
        }
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, 0);
        self.write_reg(LAPIC_TIMER_DCR, IA32_X2APIC_TIMER_DCR_MSR, 0x3);
        self.write_reg(LAPIC_LVT_TIMER, IA32_X2APIC_LVT_TIMER_MSR, vector);
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, ticks);
    }

    fn stop_timer(&self, vector: u32) {
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, 0);
        self.write_reg(LAPIC_LVT_TIMER, IA32_X2APIC_LVT_TIMER_MSR, (1 << 16) | vector);
    }
}

/// The desktop core calls this when the clock changes from the rate `first` to `hz`. The timers of all
/// cores were measured with the first rate.
pub fn correct_timers(first: u64, hz: u64) {
    let before = LAPIC_TICKS_PER_MS.load(Ordering::Acquire);
    if before == 0 || cpu::hypervisor_lapic_div16_hz().is_some() {
        return;
    }
    let right = |ticks: u32| (ticks as u128 * hz as u128 / first.max(1) as u128).clamp(500, u32::MAX as u128) as u32;
    LAPIC_TICKS_PER_MS.store(right(before), Ordering::Release);
    kprintln!("[smp] the timers of the cores have {} ticks in 1 ms, before {before}", right(before));
    if let Some(lapic) = current_lapic().filter(|lapic| lapic_timer_ready() && lapic.current_id() == bsp_apic_id()) {
        let period = lapic.read_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR);
        lapic.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, right(period));
    }
}

pub fn ap_lapic_ticks_per_ms() -> u32 {
    LAPIC_TICKS_PER_MS.load(Ordering::Acquire)
}

pub fn arm_ap_oneshot_timer_ticks(ticks: u32) {
    if let Some(lapic) = current_lapic() {
        lapic.start_oneshot_timer_ticks(crate::idt::AP_SVM_WAKE_VECTOR as u32, ticks.max(1));
    }
}

pub fn restore_ap_periodic_timer() {
    if let Some(lapic) = current_lapic() {
        lapic.start_periodic_timer_ticks(
            crate::idt::AP_SVM_WAKE_VECTOR as u32,
            LAPIC_TICKS_PER_MS.load(Ordering::Acquire),
        );
    }
}

fn current_lapic() -> Option<Lapic> {
    if !LAPIC_READY.load(Ordering::Acquire) {
        return None;
    }
    Some(Lapic {
        mmio: LAPIC_MMIO.load(Ordering::Relaxed),
        x2apic: LAPIC_X2APIC.load(Ordering::Relaxed),
    })
}

/// Sends End-Of-Interrupt to the calling core's Local APIC (invoked from `idt::isr_lapic_eoi`).
#[unsafe(no_mangle)]
pub extern "C" fn lapic_eoi() {
    if !LAPIC_READY.load(Ordering::Acquire) {
        return;
    }
    unsafe {
        if LAPIC_X2APIC.load(Ordering::Relaxed) {
            cpu::wrmsr(IA32_X2APIC_EOI_MSR, 0);
        } else {
            let mmio = LAPIC_MMIO.load(Ordering::Relaxed);
            if mmio != 0 {
                ((mmio as usize + LAPIC_EOI) as *mut u32).write_volatile(0);
            }
        }
    }
}

pub fn lapic_timer_ready() -> bool {
    LAPIC_TIMER_READY.load(Ordering::Acquire)
}

/// Returns the Local APIC ID of the boot processor (Core 0) for physical MSI/MSI-X targeting.
pub fn bsp_apic_id() -> u32 {
    BSP_APIC_ID.load(Ordering::Acquire)
}

/// Puts Core 0 (BSP) into hardware CC6 deep sleep (or C1/C1E HLT) until the next
/// 4 ms LAPIC timer tick or IPI when idle. Falls back to `pause` if LAPIC timer is unavailable.
#[inline]
pub fn idle_wait_tick() {
    if LAPIC_TIMER_READY.load(Ordering::Acquire) {
        enter_deep_idle_sti();
    } else {
        cpu_relax();
    }
}

/// State carried across pre-sandbox BSP initialization so the architectural 10 ms AP
/// `INIT` reset delay and 2 ms LAPIC calibration window overlap with device discovery.
pub struct PendingInit {
    lapic: Lapic,
    bsp_id: u32,
    cal_start_ns: Option<u64>,
    ap_ids: InlineCopyVec<u32, MAX_WORKERS>,
    init_sent_ns: Option<u64>,
}

/// Phase 1 of SMP startup: enables the BSP LAPIC, arms masked LAPIC timer calibration
/// when needed, sends `INIT` IPIs to all MADT APs, and returns immediately without
/// spinning on the 10 ms reset delay or 2 ms calibration window.
pub fn begin_init(rsdp_addr: u64, pml4_phys: u64) -> Option<PendingInit> {
    // Enable hardware MONITOR/MWAIT C1 and AMD Zen CC6 deep sleep on bare metal (skip in VMs).
    let leaf1 = __cpuid(1);
    let has_monitor = (leaf1.ecx & (1 << 3)) != 0;
    let is_hypervisor = (leaf1.ecx & (1 << 31)) != 0;
    USE_MWAIT_IDLE.store(has_monitor && !is_hypervisor, Ordering::Release);
    let cc6_port = probe_amd_cc6_port(is_hypervisor);
    AMD_CC6_IO_PORT.store(cc6_port, Ordering::Release);
    CORE_IDLE[0].apic_id.store(0, Ordering::Release);
    CORE_IDLE[0].mark_online(true);

    let Some(madt) = acpi::parse_madt(rsdp_addr) else {
        kprintln!("[smp] ACPI MADT not found; running single-core");
        return None;
    };

    let lapic = Lapic::new(madt.lapic_addr, pml4_phys);
    lapic.enable();
    LAPIC_MMIO.store(lapic.mmio, Ordering::Relaxed);
    LAPIC_X2APIC.store(lapic.x2apic, Ordering::Relaxed);
    LAPIC_READY.store(true, Ordering::Release);

    let cal_start_ns = lapic.begin_oneshot_calibration();

    let bsp_id = lapic.current_id();
    BSP_APIC_ID.store(bsp_id, Ordering::Release);
    PRIMARY_APIC_IDS[0].store(bsp_id, Ordering::Release);
    CORE_IDLE[0].apic_id.store(bsp_id, Ordering::Release);

    // Exclude the broadcast ID and IDs that would truncate in xAPIC mode.
    let ap_ids = filter_madt_ap_ids::<MAX_WORKERS>(&madt.apic_ids, bsp_id, lapic.x2apic);

    for (idx, &id) in ap_ids.iter().enumerate() {
        ALL_AP_APIC_IDS[idx].store(id, Ordering::Release);
    }
    ALL_AP_COUNT.store(ap_ids.len(), Ordering::Release);

    let init_sent_ns = bringup::send_init(
        ap_ids.as_slice(),
        |id| lapic.send_ipi(id, 0x0000_4500),
        cpu::now_nanos,
    );

    Some(PendingInit {
        lapic,
        bsp_id,
        cal_start_ns,
        ap_ids,
        init_sent_ns,
    })
}

/// Phase 2 of SMP startup: allocates AP stacks, finishes LAPIC timer calibration and
/// starts the 250 Hz periodic timer (including on single-CPU boots), waits only any
/// remaining microseconds of the 10 ms `INIT` interval, and sends SIPIs to wake APs.
pub fn finish_init(pending: Option<PendingInit>, pml4_phys: u64) {
    let Some(PendingInit {
        lapic,
        bsp_id,
        cal_start_ns,
        ap_ids,
        init_sent_ns,
    }) = pending
    else {
        return;
    };

    const AP_STACK_SIZE: usize = 256 * 1024;
    let mut target_aps: InlineCopyVec<(u32, u64), MAX_WORKERS> = InlineCopyVec::new_with((0, 0));
    for &id in ap_ids.as_slice() {
        let Some(base) = mem::alloc_dma_zeroed(AP_STACK_SIZE, 4096) else {
            break;
        };
        let _ = target_aps.push((id, base + AP_STACK_SIZE as u64));
    }

    if !target_aps.is_empty() {
        // Copy 16-bit -> 64-bit trampoline to 0x8000 while INIT and LAPIC windows finish.
        unsafe {
            core::ptr::copy_nonoverlapping(
                trampoline::BYTES.as_ptr(),
                TRAMPOLINE_PHYS as *mut u8,
                trampoline::BYTES.len(),
            );
        }
    }

    let timer_ok = lapic.finish_periodic_timer_hz(250, cal_start_ns);
    LAPIC_TIMER_READY.store(timer_ok, Ordering::Release);

    if target_aps.is_empty() {
        kprintln!("[smp] 1 core detected (BSP apic_id={})", bsp_id);
        return;
    }

    let Some(init_sent_ns) = init_sent_ns else {
        return;
    };
    let failed = bringup::wake_after_init(
        &target_aps,
        init_sent_ns,
        cpu::now_nanos,
        cpu::busy_wait_us,
        |id, stack_top| {
            let slot = physical_cores();
            let logical_slot = online_cores().min(MAX_WORKERS - 1);
            NEXT_LOGICAL_SLOT.store(logical_slot, Ordering::Release);
            CORE_IDLE[logical_slot].apic_id.store(id, Ordering::Release);
            // Allocate a distinct TLS block per AP startup entry (including SMT
            // siblings and late APs) so parked siblings never alias a primary core's
            // `%fs:` TCB even though `slot` stays unchanged for siblings.
            let Some(tls_base) = crate::core_tls::alloc_ap_tcb() else {
                return false;
            };
            let mailbox = MAILBOX_PHYS as *mut ApMailbox;
            // Only one processor receives a startup vector at a time.
            // The previous reply ends that processor's access to the mailbox.
            unsafe {
                mailbox.write(ApMailbox {
                    pml4_phys,
                    entry_addr: ap_entry as *const () as u64,
                    stack_top,
                    worker_id: slot as u32,
                    reply: bringup::Reply::new(),
                    tls_base,
                });
            }
            core::sync::atomic::fence(Ordering::SeqCst);
            let reply = unsafe { &(*mailbox).reply };
            for _ in 0..2 {
                if !reply.pending() {
                    break;
                }
                lapic.send_ipi(id, 0x0000_4608);
                let deadline = cpu::now_nanos() + 20_000_000;
                while reply.pending() && cpu::now_nanos() < deadline {
                    core::hint::spin_loop();
                }
            }
            let Some(primary) = reply.finish() else {
                return false;
            };
            if primary {
                PRIMARY_APIC_IDS[slot].store(id, Ordering::Release);
                PHYSICAL_CORES.store(slot + 1, Ordering::Release);
            }
            let _ = AP_BOOT_LIST.lock().push(SavedApRecord {
                apic_id: id,
                stack_top,
                tls_base,
                worker_id: slot as u32,
            });
            ONLINE_CORES.fetch_add(1, Ordering::Release);
            true
        },
    );
    if let Some(id) = failed {
        kprintln!("[smp] Startup timed out at APIC ID {}. Stopping further starts.", id);
    }

    // Keep the CC6 probe off the boot critical path (two 4 ms timer sleeps add up to 8 ms before
    // the first desktop frame).
    kprintln!(
        "[smp] Online: {} logical cores ({} physical cores), BSP apic_id={}, x2apic={}, mwait={}, cc6_port={:#x}, cc6_cfg={:#x}, cc6_sleep_us=skipped, ap_cstate_synced={}, bsp_hlt_timer={}",
        online_cores(),
        physical_cores(),
        bsp_id,
        lapic.x2apic,
        USE_MWAIT_IDLE.load(Ordering::Relaxed),
        AMD_CC6_IO_PORT.load(Ordering::Relaxed),
        AMD_CSTATE_CFG_MSR.load(Ordering::Acquire),
        AP_CSTATE_SYNCED.load(Ordering::Acquire),
        LAPIC_TIMER_READY.load(Ordering::Relaxed)
    );
}

pub fn online_cores() -> usize {
    ONLINE_CORES.load(Ordering::Acquire)
}

pub fn physical_cores() -> usize {
    PHYSICAL_CORES.load(Ordering::Acquire).max(1)
}

/// Returns `true` when any physical AP core is currently reserved outside `parallel_run`
/// (e.g. GPU-service, Direct-GPU guest, or shared vCPU pool worker).
pub fn has_reserved_dedicated_aps() -> bool {
    let phys = physical_cores().min(MAX_WORKERS);
    (1..phys).any(|slot| DEDICATED_SLOTS[slot].gate.is_reserved())
}

/// Wakes every currently reserved dedicated AP core (vCPU pool workers and dedicated
/// service APs) via LAPIC IPI so sleeping dedicated cores reconcile host-wide policy updates.
pub fn wake_reserved_dedicated_aps() {
    let phys = physical_cores().min(MAX_WORKERS);
    for slot in 1..phys {
        if DEDICATED_SLOTS[slot].gate.is_reserved() {
            let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
            if apic_id != u32::MAX {
                wake_ap(apic_id);
            }
        }
    }
}

/// Appends the per-logical-thread `"core_idle"` telemetry array into a `/vm/status` JSON object.
pub fn append_core_idle_field_to_vm_status_json(out: &mut alloc::string::String) {
    use cranos_runtime::core_idle::{
        CoreIdleSample, append_core_idle_field_to_json_object, tsc_ticks_to_us,
        unpack_hw_clock_state,
    };

    let tsc_hz = cpu::tsc_hz();
    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let total = online_cores().min(MAX_WORKERS);
    let mut samples = [CoreIdleSample {
        id: 0,
        apic_id: 0,
        primary: true,
        asleep_now: false,
        current_sleep_us: 0,
        sleep_returns: 0,
        sleep_us: 0,
        hw_clock: None,
    }; MAX_WORKERS];
    let mut count = 0usize;
    for (idx, slot) in CORE_IDLE.iter().take(total).enumerate() {
        let flags = slot.flags.load(Ordering::Acquire);
        if (flags & CORE_IDLE_ONLINE_BIT) == 0 && idx > 0 {
            continue;
        }
        let apic_id = slot.apic_id.load(Ordering::Relaxed);
        let entry_tsc = slot.sleep_entry_tsc.load(Ordering::Acquire);
        let asleep_now = entry_tsc != 0;
        let current_sleep_us = if asleep_now {
            tsc_ticks_to_us(now_tsc.saturating_sub(entry_tsc), tsc_hz)
        } else {
            0
        };
        samples[count] = CoreIdleSample {
            id: idx as u8,
            apic_id: if apic_id == u32::MAX { 0 } else { apic_id },
            primary: (flags & CORE_IDLE_PRIMARY_BIT) != 0 || idx == 0,
            asleep_now,
            current_sleep_us,
            sleep_returns: slot.sleep_returns.load(Ordering::Relaxed),
            sleep_us: tsc_ticks_to_us(slot.sleep_tsc.load(Ordering::Relaxed), tsc_hz),
            hw_clock: unpack_hw_clock_state(slot.last_hw_state.load(Ordering::Relaxed)),
        };
        count += 1;
    }
    append_core_idle_field_to_json_object(out, &samples[..count]);
}

/// Flushes caches and parks all online pooled AP cores into `cli; hlt` before ACPI S3 sleep.
/// Fails closed if any dedicated AP slot is still reserved or an AP fails to park in time.
pub fn suspend_aps() -> Result<usize, &'static str> {
    if has_reserved_dedicated_aps() {
        return Err("dedicated AP cores are still reserved");
    }
    let expected = physical_cores().saturating_sub(1);
    if expected == 0 {
        return Ok(0);
    }
    APS_PARKED.store(0, Ordering::SeqCst);
    SUSPEND_APS.store(true, Ordering::SeqCst);
    DISPATCH.active_workers.store(0, Ordering::Relaxed);
    DISPATCH.epoch.fetch_add(1, Ordering::SeqCst);
    for slot in 1..physical_cores().min(MAX_WORKERS) {
        let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
        if apic_id != u32::MAX {
            wake_ap(apic_id);
        }
    }
    let deadline = cpu::now_nanos().saturating_add(500_000_000);
    let mut last_nudge = cpu::now_nanos();
    while APS_PARKED.load(Ordering::Acquire) < expected {
        let now = cpu::now_nanos();
        if now >= deadline {
            SUSPEND_APS.store(false, Ordering::SeqCst);
            return Err("timed out waiting for AP cores to park before S3");
        }
        if now.saturating_sub(last_nudge) >= 5_000_000 {
            last_nudge = now;
            for slot in 1..physical_cores().min(MAX_WORKERS) {
                let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
                if apic_id != u32::MAX {
                    wake_ap(apic_id);
                }
            }
        }
        core::hint::spin_loop();
    }
    Ok(expected)
}

/// Restores BSP LAPIC + 250 Hz periodic timer and re-boots every saved AP core via INIT-SIPI-SIPI
/// after ACPI S3 resume, reusing existing AP stacks and `%fs:` TLS blocks.
pub fn resume_after_s3(pml4_phys: u64) -> usize {
    let Some(lapic) = current_lapic() else {
        return 1;
    };
    if !lapic.x2apic {
        cpu::set_identity_range_cache_attr(pml4_phys, lapic.mmio, 4096, cpu::PAT_UC_BITS);
    }
    lapic.enable();
    lapic.mask_non_timer_lvts();

    let ticks_per_ms = LAPIC_TICKS_PER_MS.load(Ordering::Acquire);
    let timer_ok = if ticks_per_ms > 0 {
        lapic.start_periodic_timer_ticks(LAPIC_TIMER_VECTOR, ticks_per_ms.saturating_mul(4));
        true
    } else {
        lapic.finish_periodic_timer_hz(250, None)
    };
    LAPIC_TIMER_READY.store(timer_ok, Ordering::Release);

    SUSPEND_APS.store(false, Ordering::SeqCst);
    APS_PARKED.store(0, Ordering::SeqCst);
    DONE.count.store(0, Ordering::Relaxed);
    for slot in &AP_IN_CC6 {
        slot.store(false, Ordering::Release);
    }

    let saved = *AP_BOOT_LIST.lock();
    if saved.is_empty() {
        return 1;
    }

    unsafe {
        core::ptr::copy_nonoverlapping(
            trampoline::BYTES.as_ptr(),
            TRAMPOLINE_PHYS as *mut u8,
            trampoline::BYTES.len(),
        );
    }

    for ap in saved.as_slice() {
        lapic.send_ipi(ap.apic_id, 0x0000_4500);
    }
    cpu::busy_wait_us(bringup::INIT_RESET_DELAY_US);

    let mut online = 1usize;
    let mut phys = 1usize;
    for ap in saved.as_slice() {
        let logical_slot = online.min(MAX_WORKERS - 1);
        NEXT_LOGICAL_SLOT.store(logical_slot, Ordering::Release);
        CORE_IDLE[logical_slot].apic_id.store(ap.apic_id, Ordering::Release);
        let mailbox = MAILBOX_PHYS as *mut ApMailbox;
        unsafe {
            mailbox.write(ApMailbox {
                pml4_phys,
                entry_addr: ap_entry as *const () as u64,
                stack_top: ap.stack_top,
                worker_id: ap.worker_id,
                reply: bringup::Reply::new(),
                tls_base: ap.tls_base,
            });
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        let reply = unsafe { &(*mailbox).reply };
        for _ in 0..2 {
            if !reply.pending() {
                break;
            }
            lapic.send_ipi(ap.apic_id, 0x0000_4608);
            let deadline = cpu::now_nanos() + 20_000_000;
            while reply.pending() && cpu::now_nanos() < deadline {
                core::hint::spin_loop();
            }
        }
        match reply.finish() {
            Some(primary) => {
                online += 1;
                if primary {
                    let slot = ap.worker_id as usize;
                    if slot < MAX_WORKERS {
                        PRIMARY_APIC_IDS[slot].store(ap.apic_id, Ordering::Release);
                    }
                    phys += 1;
                }
            }
            None => {
                kprintln!("[smp] S3 resume: AP apic_id={} did not respond to SIPI", ap.apic_id);
                break;
            }
        }
    }
    PHYSICAL_CORES.store(phys, Ordering::Release);
    ONLINE_CORES.store(online, Ordering::Release);
    kprintln!("[smp] S3 resume: {} logical ({} physical) cores online", online, phys);
    online
}

/// Returns how many physical AP cores (`1..phys`) are currently free for dedicated VM execution
/// with xAPIC-routable APIC IDs (`< 0xFF`) and an initialized LAPIC preemption timer.
pub fn available_dedicated_aps() -> usize {
    count_aps(|slot| !DEDICATED_SLOTS[slot].gate.is_reserved())
}

/// Returns how many cores can run a guest, also when each one has work now. The graphics service and a local
/// model take some of them for a time. This number stays the same until the power off, so a stored guest
/// fits at each start.
pub fn guest_aps() -> usize {
    count_aps(|_| true)
}

fn count_aps(wanted: impl Fn(usize) -> bool) -> usize {
    let phys = physical_cores().min(MAX_WORKERS);
    if phys < 2 || !lapic_timer_ready() || LAPIC_TICKS_PER_MS.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut count = 0usize;
    for slot in 1..phys {
        let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
        if apic_id < 0xFF && wanted(slot) {
            count += 1;
        }
    }
    count
}

/// Reserves one physical AP core top-down (`phys - 1` down to `1`) for dedicated VM execution.
/// Must be called on BSP. Every returned handle must either be cancelled via
/// [`cancel_unstarted_ap`] or started via [`start_dedicated_aps`] and later released via
/// [`release_dedicated_ap_handle`].
pub fn alloc_dedicated_ap() -> Option<ApHandle> {
    let phys = physical_cores().min(MAX_WORKERS);
    if phys < 2 || !lapic_timer_ready() || LAPIC_TICKS_PER_MS.load(Ordering::Acquire) == 0 {
        return None;
    }
    for slot in (1..phys).rev() {
        let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
        if apic_id < 0xFF && DEDICATED_SLOTS[slot].gate.try_claim() {
            DEDICATED_SLOTS[slot].fn_ptr.store(0, Ordering::Release);
            DEDICATED_SLOTS[slot]
                .ctx_ptr
                .store(core::ptr::null_mut(), Ordering::Release);
            return Some(ApHandle { slot, apic_id });
        }
    }
    None
}

/// Cancels a freshly allocated AP handle that was never passed to [`start_dedicated_aps`].
pub fn cancel_unstarted_ap(handle: ApHandle) {
    if handle.slot > 0 && handle.slot < MAX_WORKERS {
        let _ = DEDICATED_SLOTS[handle.slot].gate.cancel_unstarted();
    }
}

/// Dispatches one or more dedicated AP functions in lockstep on previously allocated AP handles.
/// Each AP runs with its own 1000 Hz preemption timer on `idt::AP_SVM_WAKE_VECTOR`.
pub unsafe fn start_dedicated_aps(tasks: &[(ApHandle, extern "C" fn(*mut ()), *mut ())]) {
    if tasks.is_empty() {
        return;
    }
    for &(handle, f, ctx) in tasks {
        if handle.slot > 0 && handle.slot < MAX_WORKERS {
            let slot = &DEDICATED_SLOTS[handle.slot];
            slot.ctx_ptr.store(ctx, Ordering::Release);
            slot.fn_ptr.store(f as usize, Ordering::Release);
        }
    }
    // Wake reserved APs from MWAIT or hardware CC6 without dispatching WorkFn on pooled APs.
    DISPATCH.active_workers.store(0, Ordering::Relaxed);
    DISPATCH.epoch.fetch_add(1, Ordering::SeqCst);
    for &(handle, _, _) in tasks {
        wake_sleeping_ap(handle.slot);
    }
}

/// Returns `true` once the AP owned by `handle` has exited its function and stopped its timer.
pub fn is_ap_done(handle: ApHandle) -> bool {
    handle.slot == 0
        || handle.slot >= MAX_WORKERS
        || DEDICATED_SLOTS[handle.slot].gate.is_done()
}

/// Releases one dedicated AP handle back to `parallel_run` only after the AP has exited,
/// observed release, snapshotted `DISPATCH.epoch`, and acknowledged handback.
pub fn release_dedicated_ap_handle(handle: ApHandle) {
    if handle.slot == 0 || handle.slot >= MAX_WORKERS {
        return;
    }
    let gate = &DEDICATED_SLOTS[handle.slot].gate;
    while !gate.is_done() {
        core::hint::spin_loop();
    }
    if gate.begin_release() {
        // Dekker SeqCst pair with `ap_entry`'s handback sleep wait so an AP that entered
        // CC6/HLT after `mark_ap_done()` wakes immediately to complete handback.
        core::sync::atomic::fence(Ordering::SeqCst);
        wake_sleeping_ap(handle.slot);
        let mut spins = 0u32;
        while gate.is_reserved() {
            spins = spins.wrapping_add(1);
            if (spins & 0x3FFF) == 0 {
                wake_sleeping_ap(handle.slot);
            }
            core::hint::spin_loop();
        }
    }
}

/// The last core that has no work now. It stays free for guests and for [`parallel_run`].
pub fn sleeping_core() -> Option<usize> {
    let cores = physical_cores().min(MAX_WORKERS);
    (1..cores).rev().find(|&slot| !DEDICATED_SLOTS[slot].gate.is_reserved())
}

/// Wakes a core for its part of [`crate::memory_check`]. The part must be ready before the call.
pub fn wake_sleeping_core(slot: usize) {
    DISPATCH.background.fetch_add(1, Ordering::SeqCst);
    let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
    if AP_IN_CC6[slot].load(Ordering::SeqCst) && apic_id != u32::MAX {
        wake_ap(apic_id);
    }
}

/// Wakes so many cores without work for [`crate::spare_work`]. The work must be ready before the call.
pub fn wake_for_spare_work(count: usize) {
    // A write to this line ends a sleep in MWAIT.
    DISPATCH.background.fetch_add(1, Ordering::SeqCst);
    let cores = (1..physical_cores().min(MAX_WORKERS)).rev();
    let asleep = |slot: &usize| !DEDICATED_SLOTS[*slot].gate.is_reserved() && AP_IN_CC6[*slot].load(Ordering::SeqCst);
    for slot in cores.filter(asleep).take(count) {
        wake_sleeping_ap(slot);
    }
}

/// Sends a fixed edge-triggered IPI (`AP_SVM_WAKE_VECTOR`) to `apic_id` from BSP or any AP core.
#[inline]
pub fn wake_ap(apic_id: u32) {
    send_interrupt(apic_id, crate::idt::AP_SVM_WAKE_VECTOR);
}

#[inline]
fn send_interrupt(apic_id: u32, vector: u8) {
    if let Some(lapic) = current_lapic() {
        lapic.send_ipi(apic_id, u32::from(vector) | 0x4000);
    }
}

/// Sends the interrupt of a device to a pooled core. The self test uses it.
pub fn interrupt_core(slot: usize, vector: u8) {
    send_interrupt(PRIMARY_APIC_IDS[slot].load(Ordering::Acquire), vector);
}

/// Sends a fixed edge-triggered IPI (`AP_SVM_WAKE_VECTOR`) to Core 0 (BSP) so BSP wakes
/// immediately out of `idle_wait_tick()` (`HLT`) when an AP enqueues host proxy work.
#[inline]
pub fn wake_bsp() {
    wake_ap(bsp_apic_id());
}

/// Returns the Local APIC ID of the highest free physical AP core available for dedicated GPU
/// service execution, or `None` on single-core systems or when no AP fits 8-bit xAPIC MSI routing.
pub fn dedicated_ap_apic_id() -> Option<u32> {
    let phys = physical_cores().min(MAX_WORKERS);
    if phys < 2 || !lapic_timer_ready() || LAPIC_TICKS_PER_MS.load(Ordering::Acquire) == 0 {
        return None;
    }
    for slot in (1..phys).rev() {
        let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
        if apic_id < 0xFF && !DEDICATED_SLOTS[slot].gate.is_reserved() {
            return Some(apic_id);
        }
    }
    None
}

/// Dispatches `f(ctx)` onto a reserved physical AP core for the single GPU-service micro-VM.
pub unsafe fn spawn_dedicated_ap(f: extern "C" fn(*mut ()), ctx: *mut ()) -> Option<u32> {
    if GPU_SERVICE_SLOT.load(Ordering::Acquire) != 0 {
        return None;
    }
    let handle = alloc_dedicated_ap()?;
    GPU_SERVICE_APIC_ID.store(handle.apic_id, Ordering::Release);
    GPU_SERVICE_SLOT.store(handle.slot, Ordering::Release);
    unsafe { start_dedicated_aps(&[(handle, f, ctx)]) };
    Some(handle.apic_id)
}

/// Returns `true` once the GPU-service dedicated AP has exited `f(ctx)` and stopped its timer.
pub fn is_dedicated_ap_done() -> bool {
    let slot = GPU_SERVICE_SLOT.load(Ordering::Acquire);
    slot == 0 || is_ap_done(ApHandle { slot, apic_id: 0 })
}

/// Releases the GPU-service dedicated AP slot back to `parallel_run`.
pub fn release_dedicated_ap() {
    let slot = GPU_SERVICE_SLOT.swap(0, Ordering::AcqRel);
    if slot != 0 {
        release_dedicated_ap_handle(ApHandle { slot, apic_id: 0 });
    }
}

/// Sends a fixed edge-triggered IPI (`AP_SVM_WAKE_VECTOR`) from BSP to the active GPU-service AP.
pub fn wake_dedicated_ap() {
    let slot = GPU_SERVICE_SLOT.load(Ordering::Acquire);
    if slot != 0 && slot < MAX_WORKERS && DEDICATED_SLOTS[slot].gate.is_active() {
        wake_ap(GPU_SERVICE_APIC_ID.load(Ordering::Acquire));
    }
}

/// Snapshot of live physical-core availability for a `parallel_run` dispatch.
#[derive(Clone, Copy, Debug)]
pub struct ParallelWorkerSnapshot {
    pub phys_cores: usize,
    pub unreserved_cores: usize,
    pub reserved_mask: u64,
}

/// Reads the live reserved-slot bitmask from [`DEDICATED_SLOTS`] for diagnostics.
pub fn parallel_worker_snapshot() -> ParallelWorkerSnapshot {
    let phys = physical_cores().min(MAX_WORKERS);
    let mut reserved_mask = 0u64;
    for slot in 1..phys {
        if DEDICATED_SLOTS[slot].gate.is_reserved() {
            reserved_mask |= 1u64 << slot;
        }
    }
    let all = cranos_runtime::ap_service::plan_sparse_parallel_workers(phys, phys, reserved_mask);
    ParallelWorkerSnapshot {
        phys_cores: phys,
        unreserved_cores: all.worker_count,
        reserved_mask,
    }
}

/// Runs `f(worker_id, num_workers)` across up to `max_workers` unreserved bare-metal cores
/// simultaneously using a lock-free packed `(epoch, rank)` dispatch barrier.
/// Worker 0 runs on the calling core (BSP); workers `1..num_workers` run densely across every
/// unreserved physical AP core (even when lower slots are reserved by VMs).
pub fn parallel_run<F: Fn(usize, usize) + Sync>(max_workers: usize, f: &F) {
    let phys = physical_cores().min(MAX_WORKERS);
    let mut reserved_mask = 0u64;
    for slot in 1..phys {
        if DEDICATED_SLOTS[slot].gate.is_reserved() {
            reserved_mask |= 1u64 << slot;
        }
    }
    let plan = cranos_runtime::ap_service::plan_sparse_parallel_workers(
        phys,
        max_workers,
        reserved_mask,
    );
    let workers = plan.worker_count;
    if workers <= 1 {
        f(0, 1);
        return;
    }

    fn trampoline<F: Fn(usize, usize) + Sync>(worker_id: usize, total: usize, ctx: *const ()) {
        let func = unsafe { &*(ctx as *const F) };
        func(worker_id, total);
    }

    let next_epoch = DISPATCH.epoch.load(Ordering::Relaxed).wrapping_add(1);
    DONE.count.store(0, Ordering::Relaxed);
    DISPATCH.active_workers.store(workers, Ordering::Relaxed);
    DISPATCH
        .fn_ptr
        .store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
    DISPATCH
        .ctx_ptr
        .store(f as *const F as *mut (), Ordering::Relaxed);
    let mut publish = plan.ap_slot_mask;
    while publish != 0 {
        let slot = publish.trailing_zeros() as usize;
        publish &= publish - 1;
        let packed = cranos_runtime::ap_service::pack_slot_assignment(
            next_epoch,
            plan.slot_ranks[slot],
        );
        DISPATCH.slot_assignments[slot].store(packed, Ordering::Release);
    }

    // SeqCst epoch increment wakes spinning/MWAIT APs immediately; IPI wakes any CC6-parked APs.
    DISPATCH.epoch.fetch_add(1, Ordering::SeqCst);
    let mut wake = plan.ap_slot_mask;
    while wake != 0 {
        let slot = wake.trailing_zeros() as usize;
        wake &= wake - 1;
        wake_sleeping_ap(slot);
    }

    // Execute worker 0 on BSP immediately.
    f(0, workers);

    let expected = (workers - 1) as u32;
    while DONE.count.load(Ordering::Acquire) < expected {
        core::hint::spin_loop();
    }
}

/// Keeps `asm` import live and provides a light memory pause helper.
#[inline]
pub fn cpu_relax() {
    unsafe { asm!("pause", options(nomem, nostack, preserves_flags)) };
}

/// AP-side warm-handoff park routine: masks local interrupts, clears `EFER.SVME` if set,
/// signals readiness to BSP, and halts cleanly until BSP delivers an architectural `INIT` IPI.
fn park_for_warm_handoff() -> ! {
    unsafe { asm!("cli", options(nomem, nostack)) };
    if let Some(lapic) = current_lapic() {
        lapic.mask_non_timer_lvts();
        lapic.stop_timer(crate::idt::AP_SVM_WAKE_VECTOR as u32);
    }
    crate::svm::quiesce_for_warm_handoff();
    WARM_PARKED_APS.fetch_add(1, Ordering::AcqRel);
    loop {
        unsafe { asm!("cli; hlt", options(nomem, nostack)) };
    }
}

/// Quiesces and parks every Application Processor before warm kernel handoff, then sends an
/// architectural `INIT` IPI to every MADT APIC ID (including parked SMT siblings) so all APs
/// sit in hardware Wait-for-SIPI state, completely decoupled from Boot 1 page tables and code.
pub fn park_aps_for_warm_handoff() -> usize {
    let phys = physical_cores().min(MAX_WORKERS);
    let expected = phys.saturating_sub(1) as u32;
    if expected > 0 {
        WARM_PARK_REQUEST.store(true, Ordering::SeqCst);
        DISPATCH.active_workers.store(0, Ordering::Relaxed);
        DISPATCH.epoch.fetch_add(1, Ordering::SeqCst);

        let deadline = cpu::now_nanos().saturating_add(100_000_000);
        let mut next_nudge = 0u64;
        while WARM_PARKED_APS.load(Ordering::Acquire) < expected {
            let now = cpu::now_nanos();
            if now >= next_nudge {
                DISPATCH.background.fetch_add(1, Ordering::SeqCst);
                for slot in 1..phys {
                    let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
                    if apic_id != u32::MAX {
                        wake_ap(apic_id);
                    }
                }
                next_nudge = now.saturating_add(2_000_000);
            }
            if now >= deadline {
                break;
            }
            core::hint::spin_loop();
        }
    }

    let mut init_sent = 0usize;
    if let Some(lapic) = current_lapic() {
        let total_aps = ALL_AP_COUNT.load(Ordering::Acquire).min(MAX_WORKERS);
        for idx in 0..total_aps {
            let apic_id = ALL_AP_APIC_IDS[idx].load(Ordering::Acquire);
            if apic_id != u32::MAX {
                // Edge-triggered INIT assert puts each AP into Wait-for-SIPI state cleanly.
                lapic.send_ipi(apic_id, 0x0000_4500);
                init_sent += 1;
            }
        }
        if init_sent > 0 {
            cpu::busy_wait_us(1_000);
        }
    }
    init_sent
}

/// Stops BSP's LAPIC periodic timer and masks all local LVT interrupt lines before switching CR3.
pub fn stop_bsp_lapic_for_warm_handoff() {
    LAPIC_TIMER_READY.store(false, Ordering::Release);
    if let Some(lapic) = current_lapic() {
        lapic.stop_timer(LAPIC_TIMER_VECTOR);
        lapic.mask_non_timer_lvts();
    }
    lapic_eoi();
}
