use alloc::vec::Vec;
use core::arch::{asm, global_asm};
use core::arch::x86_64::{__cpuid, __cpuid_count};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::acpi;
use crate::cpu;
use crate::gdt;
use crate::idt;
use crate::kprintln;
use crate::mem;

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
static PRIMARY_APIC_IDS: [AtomicU32; MAX_WORKERS] = [const { AtomicU32::new(u32::MAX) }; MAX_WORKERS];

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
const TRAMPOLINE_PHYS: u64 = 0x8000; // SIPI vector 0x08
const MAILBOX_PHYS: u64 = 0x7000;

const MAX_WORKERS: usize = 64;

#[repr(C)]
struct ApMailbox {
    pml4_phys: u64,   // +0
    entry_addr: u64,  // +8
    stack_top: u64,   // +16
    worker_id: u32,   // +24
    ready: AtomicU32, // +28
}

// 16-bit real mode -> 32-bit protected mode -> 64-bit long mode AP trampoline.
// Copied verbatim to physical address 0x8000 before sending INIT-SIPI-SIPI.
global_asm!(
    ".section .rodata",
    ".global __ap_trampoline_start",
    ".global __ap_trampoline_end",
    "__ap_trampoline_start:",
    ".code16",
    "cli",
    "cld",
    "xor ax, ax",
    "mov ds, ax",
    "mov es, ax",
    "mov ss, ax",
    // Load temporary 32/64-bit GDT located at 0x8000 + (__ap_gdt_desc - __ap_trampoline_start)
    // Encoding of 16-bit `lgdt [disp16]` with DS=0: 0F 01 16 <disp16>
    ".byte 0x0F, 0x01, 0x16",
    ".word 0x8000 + (__ap_gdt_desc - __ap_trampoline_start)",
    // Enter 32-bit protected mode (CR0.PE = 1)
    "mov eax, cr0",
    "or eax, 1",
    "mov cr0, eax",
    // Far jump to 32-bit code selector 0x08
    ".byte 0x66, 0xEA",
    ".long 0x8000 + (__ap_pm32 - __ap_trampoline_start)",
    ".word 0x0008",

    ".code32",
    "__ap_pm32:",
    "mov ax, 0x10",
    "mov ds, ax",
    "mov es, ax",
    "mov ss, ax",
    "mov fs, ax",
    "mov gs, ax",
    // Enable PAE (CR4.PAE = 1 << 5)
    "mov eax, cr4",
    "or eax, 0x20",
    "mov cr4, eax",
    // Load PML4 physical address from mailbox at 0x7000
    "mov eax, dword ptr [0x7000]",
    "mov cr3, eax",
    // Enable Long Mode (IA32_EFER.LME = 1 << 8)
    "mov ecx, 0xC0000080",
    "rdmsr",
    "or eax, 0x100",
    "wrmsr",
    // Enable Paging (CR0.PG = 1 << 31)
    "mov eax, cr0",
    "or eax, 0x80000000",
    "mov cr0, eax",
    // Far jump to 64-bit code selector 0x18
    ".byte 0xEA",
    ".long 0x8000 + (__ap_lm64 - __ap_trampoline_start)",
    ".word 0x0018",

    ".code64",
    "__ap_lm64:",
    "mov ax, 0x10",
    "mov ds, ax",
    "mov es, ax",
    "mov ss, ax",
    // Load per-AP stack and worker_id from mailbox at 0x7000
    "mov rsp, qword ptr [0x7010]",
    "sub rsp, 8",
    "xor rbp, rbp",
    "mov edi, dword ptr [0x7018]",
    "mov rax, qword ptr [0x7008]",
    "jmp rax",

    ".balign 8",
    "__ap_gdt:",
    ".quad 0x0000000000000000", // 0x00 null
    ".quad 0x00CF9A000000FFFF", // 0x08 32-bit code
    ".quad 0x00CF92000000FFFF", // 0x10 data
    ".quad 0x00AF9A000000FFFF", // 0x18 64-bit code
    "__ap_gdt_desc:",
    ".word 31",
    ".long 0x8000 + (__ap_gdt - __ap_trampoline_start)",
    "__ap_trampoline_end:",
);

unsafe extern "C" {
    static __ap_trampoline_start: u8;
    static __ap_trampoline_end: u8;
}

type WorkFn = fn(worker_id: usize, total_workers: usize, ctx: *const ());

#[repr(align(64))]
struct WorkDispatch {
    epoch: AtomicU64,
    active_workers: AtomicUsize,
    fn_ptr: AtomicUsize,
    ctx_ptr: AtomicPtr<()>,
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
};

static DONE: DoneCounter = DoneCounter {
    count: AtomicU32::new(0),
};

static ONLINE_CORES: AtomicUsize = AtomicUsize::new(1);
static PHYSICAL_CORES: AtomicUsize = AtomicUsize::new(1);

// Tracks whether each worker_id is a primary physical core (SMT thread 0).
static WORKER_IS_PRIMARY: [AtomicU32; MAX_WORKERS] = [const { AtomicU32::new(0) }; MAX_WORKERS];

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
    idt::load();
    cpu::enable_simd_on_current_core();
    cpu::enable_nxe_on_current_core();
    cpu::configure_pat_wc();

    let secondary = is_smt_secondary_thread();
    let idx = worker_id as usize;
    if idx < MAX_WORKERS {
        WORKER_IS_PRIMARY[idx].store(u32::from(!secondary), Ordering::Relaxed);
    }
    ONLINE_CORES.fetch_add(1, Ordering::Release);

    let mailbox = unsafe { &*(MAILBOX_PHYS as *const ApMailbox) };

    // Park SMT secondary threads in HLT immediately: memory-bandwidth-bound LLM
    // matmul runs faster on dedicated physical cores, and halting sibling
    // threads avoids unnecessary heat and L1/L2 contention (e.g. Ryzen 9 3950X).
    if secondary {
        mailbox.ready.store(1, Ordering::Release);
        loop {
            unsafe { asm!("cli; hlt", options(nomem, nostack)) };
        }
    }

    // Claim a dense physical-core slot (1..PHYSICAL_CORES) before signalling ready.
    let primary_slot = PHYSICAL_CORES.fetch_add(1, Ordering::AcqRel);
    if primary_slot < MAX_WORKERS
        && let Some(lapic) = current_lapic()
    {
        PRIMARY_APIC_IDS[primary_slot].store(lapic.current_id(), Ordering::Release);
    }
    mailbox.ready.store(1, Ordering::Release);

    // Tight zero-jitter spin-barrier loop during active inference, transitioning
    // into hardware MONITOR/MWAIT C1 sleep on bare metal once idle so unused cores
    // stay silent and near 0 W between prompts (waking in < 1 us on epoch write!).
    let use_mwait = USE_MWAIT_IDLE.load(Ordering::Acquire);
    let mut last_epoch = DISPATCH.epoch.load(Ordering::Acquire);
    let mut idle_spins: u32 = 0;
    loop {
        let cur = DISPATCH.epoch.load(Ordering::Acquire);
        if cur == last_epoch {
            if idle_spins < 80_000 {
                idle_spins += 1;
                core::hint::spin_loop();
            } else if use_mwait {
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
                if DISPATCH.epoch.load(Ordering::Acquire) == last_epoch {
                    unsafe {
                        asm!(
                            "mwait",
                            in("eax") 0u32,
                            in("ecx") 0u32,
                            options(nostack, preserves_flags),
                        );
                    }
                }
            } else {
                for _ in 0..64 {
                    core::hint::spin_loop();
                }
            }
            continue;
        }
        last_epoch = cur;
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
                let _ = slot.gate.mark_ap_done();
                while !slot.gate.is_releasing() {
                    core::hint::spin_loop();
                }
                // Snapshot DISPATCH.epoch BEFORE acknowledging handback so BSP cannot
                // include this AP in a new `parallel_run` or dedicated launch first.
                last_epoch = DISPATCH.epoch.load(Ordering::Acquire);
                let _ = slot.gate.acknowledge_handback();
                idle_spins = 80_000;
            }
            continue;
        }
        let total = DISPATCH.active_workers.load(Ordering::Relaxed);
        if primary_slot < total {
            idle_spins = 0;
            let f_raw = DISPATCH.fn_ptr.load(Ordering::Relaxed);
            if f_raw != 0 {
                let f: WorkFn = unsafe { core::mem::transmute(f_raw) };
                let ctx = DISPATCH.ctx_ptr.load(Ordering::Relaxed) as *const ();
                f(primary_slot, total, ctx);
            }
            DONE.count.fetch_add(1, Ordering::Release);
        } else if use_mwait {
            // Unused core for this dispatch (e.g. cores 8..15 during 8-core decode):
            // return straight to MWAIT C1 sleep so it burns ~0 W instead of spinning!
            idle_spins = 80_000;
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

    fn start_periodic_timer_hz(&self, hz: u32) -> bool {
        if hz == 0 {
            return false;
        }
        self.mask_non_timer_lvts();
        // Divide by 16
        self.write_reg(LAPIC_TIMER_DCR, IA32_X2APIC_TIMER_DCR_MSR, 0x3);
        // Masked one-shot for 5ms calibration against calibrated TSC
        self.write_reg(
            LAPIC_LVT_TIMER,
            IA32_X2APIC_LVT_TIMER_MSR,
            (1 << 16) | LAPIC_TIMER_VECTOR,
        );
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, 0xFFFF_FFFF);
        cpu::busy_wait_us(5_000);
        let cur = self.read_reg(LAPIC_TIMER_CUR, IA32_X2APIC_TIMER_CUR_MSR);
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, 0);

        let elapsed = 0xFFFF_FFFFu32.saturating_sub(cur) as u64;
        if elapsed < 100 {
            return false;
        }
        let ticks_per_sec = elapsed * 200;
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

/// Puts Core 0 (BSP) into low-power C1/C1E HLT until the next 4 ms LAPIC timer tick
/// when idle between prompts. Falls back to `pause` if the LAPIC timer is unavailable.
#[inline]
pub fn idle_wait_tick() {
    if LAPIC_TIMER_READY.load(Ordering::Acquire) {
        unsafe { asm!("sti; hlt; cli", options(nomem, nostack)) };
    } else {
        cpu_relax();
    }
}

pub fn init(rsdp_addr: u64, pml4_phys: u64) {
    WORKER_IS_PRIMARY[0].store(1, Ordering::Relaxed);

    // Enable hardware MONITOR/MWAIT C1 idle for APs on bare metal (skip in hypervisors).
    let leaf1 = __cpuid(1);
    let has_monitor = (leaf1.ecx & (1 << 3)) != 0;
    let is_hypervisor = (leaf1.ecx & (1 << 31)) != 0;
    USE_MWAIT_IDLE.store(has_monitor && !is_hypervisor, Ordering::Release);

    let Some(madt) = acpi::parse_madt(rsdp_addr) else {
        kprintln!("[smp] ACPI MADT not found; running single-core");
        return;
    };

    let lapic = Lapic::new(madt.lapic_addr, pml4_phys);
    lapic.enable();
    LAPIC_MMIO.store(lapic.mmio, Ordering::Relaxed);
    LAPIC_X2APIC.store(lapic.x2apic, Ordering::Relaxed);
    LAPIC_READY.store(true, Ordering::Release);

    let timer_ok = lapic.start_periodic_timer_hz(250);
    LAPIC_TIMER_READY.store(timer_ok, Ordering::Release);

    let bsp_id = lapic.current_id();
    BSP_APIC_ID.store(bsp_id, Ordering::Release);
    PRIMARY_APIC_IDS[0].store(bsp_id, Ordering::Release);

    let mut target_aps: Vec<u32> = madt
        .apic_ids
        .into_iter()
        .filter(|&id| id != bsp_id)
        .collect();
    // Cap workers to MAX_WORKERS - 1.
    if target_aps.len() >= MAX_WORKERS {
        target_aps.truncate(MAX_WORKERS - 1);
    }

    if target_aps.is_empty() {
        kprintln!("[smp] 1 core detected (BSP apic_id={})", bsp_id);
        return;
    }

    // Copy 16-bit -> 64-bit trampoline to 0x8000.
    unsafe {
        let start = &__ap_trampoline_start as *const u8;
        let end = &__ap_trampoline_end as *const u8;
        let len = end as usize - start as usize;
        core::ptr::copy_nonoverlapping(start, TRAMPOLINE_PHYS as *mut u8, len);
    }

    let mut next_worker_id = 1u32;
    for apic_id in target_aps {
        const AP_STACK_SIZE: usize = 256 * 1024;
        let Some(stack_phys) = mem::alloc_dma_zeroed(AP_STACK_SIZE, 4096) else {
            break;
        };

        let mailbox = unsafe { &mut *(MAILBOX_PHYS as *mut ApMailbox) };
        mailbox.pml4_phys = pml4_phys;
        mailbox.entry_addr = ap_entry as *const () as u64;
        mailbox.stack_top = stack_phys + AP_STACK_SIZE as u64;
        mailbox.worker_id = next_worker_id;
        mailbox.ready.store(0, Ordering::Release);

        // INIT IPI (assert, level)
        lapic.send_ipi(apic_id, 0x0000_4500);
        cpu::busy_wait_us(10_000);
        // SIPI #1 (vector 0x08 -> 0x8000)
        lapic.send_ipi(apic_id, 0x0000_4608);

        let mut booted = false;
        for attempt in 0..2 {
            let deadline = cpu::now_nanos() + 20_000_000; // 20 ms
            while cpu::now_nanos() < deadline {
                if mailbox.ready.load(Ordering::Acquire) != 0 {
                    booted = true;
                    break;
                }
                core::hint::spin_loop();
            }
            if booted {
                break;
            }
            if attempt == 0 {
                // SIPI #2 retry per Intel MP spec
                lapic.send_ipi(apic_id, 0x0000_4608);
            }
        }

        if booted {
            next_worker_id += 1;
        }
    }

    kprintln!(
        "[smp] Online: {} logical cores ({} physical cores), BSP apic_id={}, x2apic={}, mwait={}, bsp_hlt_timer={}",
        online_cores(),
        physical_cores(),
        bsp_id,
        lapic.x2apic,
        USE_MWAIT_IDLE.load(Ordering::Relaxed),
        LAPIC_TIMER_READY.load(Ordering::Relaxed)
    );
}

pub fn online_cores() -> usize {
    ONLINE_CORES.load(Ordering::Acquire)
}

pub fn physical_cores() -> usize {
    PHYSICAL_CORES.load(Ordering::Acquire).max(1)
}

/// Returns how many physical AP cores (`1..phys`) are currently free for dedicated VM execution
/// with xAPIC-routable APIC IDs (`< 0xFF`) and an initialized LAPIC preemption timer.
pub fn available_dedicated_aps() -> usize {
    let phys = physical_cores().min(MAX_WORKERS);
    if phys < 2 || !lapic_timer_ready() || LAPIC_TICKS_PER_MS.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut count = 0usize;
    for slot in 1..phys {
        let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
        if apic_id < 0xFF && !DEDICATED_SLOTS[slot].gate.is_reserved() {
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
    // Wake reserved APs from MWAIT without dispatching WorkFn on pooled APs.
    DISPATCH.active_workers.store(0, Ordering::Relaxed);
    DISPATCH.epoch.fetch_add(1, Ordering::Release);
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
        while gate.is_reserved() {
            core::hint::spin_loop();
        }
    }
}

/// Sends a fixed edge-triggered IPI (`AP_SVM_WAKE_VECTOR`) to `apic_id` from BSP or any AP core.
#[inline]
pub fn wake_ap(apic_id: u32) {
    if let Some(lapic) = current_lapic() {
        let icr_lo = (crate::idt::AP_SVM_WAKE_VECTOR as u32) | 0x4000;
        lapic.send_ipi(apic_id, icr_lo);
    }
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

/// Runs `f(worker_id, num_workers)` across `num_workers` bare-metal cores
/// simultaneously using our lock-free atomic spin barrier.
/// Worker 0 runs on the calling core (BSP); workers 1..num_workers run on contiguous pooled APs.
pub fn parallel_run<F: Fn(usize, usize) + Sync>(max_workers: usize, f: &F) {
    let phys = physical_cores().min(MAX_WORKERS);
    let first_reserved = (1..phys)
        .find(|&s| DEDICATED_SLOTS[s].gate.is_reserved())
        .unwrap_or(phys);
    let workers = max_workers.min(first_reserved).max(1);
    if workers == 1 {
        f(0, 1);
        return;
    }

    fn trampoline<F: Fn(usize, usize) + Sync>(worker_id: usize, total: usize, ctx: *const ()) {
        let func = unsafe { &*(ctx as *const F) };
        func(worker_id, total);
    }

    DONE.count.store(0, Ordering::Relaxed);
    DISPATCH.active_workers.store(workers, Ordering::Relaxed);
    DISPATCH
        .fn_ptr
        .store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
    DISPATCH
        .ctx_ptr
        .store(f as *const F as *mut (), Ordering::Relaxed);

    // Release fence via epoch increment wakes all APs within tens of nanoseconds.
    DISPATCH.epoch.fetch_add(1, Ordering::Release);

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
