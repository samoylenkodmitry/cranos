//! Hardware Ring-3 (`CPL=3`) `W^X` + `NX` + guard-page user-mode sandbox for untrusted
//! LLM-generated native x86_64 code.
//!
//! Virtual address layout inside `PML4[1].PDPT[0]` (`0x0000_0080_0000_0000`, completely
//! disjoint from the supervisor-only `[0..512 GiB)` identity map and higher-half kernel):
//! - `0x80_0000_0000` (4 KiB):  UNMAPPED guard page
//! - `0x80_0000_1000` (64 KiB): CODE (`P | U`, `W=0`, `NX=0`) — hardware read+execute only (`W^X`)
//!   - `+0x000`: 16-byte Ring-3 exit stub (`int 0x80; ud2; int3...`)
//!   - `+0x010`: assembled user code entry (`SANDBOX_CODE_ENTRY_VA`)
//! - `0x80_0001_1000` (4 KiB):  UNMAPPED guard page
//! - `0x80_0001_2000` (64 KiB): SCRATCH/DATA (`P | W | U | NX`) — passed to user code in `r8`, len in `r9`
//! - `0x80_0002_2000` (4 KiB):  UNMAPPED guard page (stack overflow guard)
//! - `0x80_0002_3000` (32 KiB): USER STACK (`P | W | U | NX`), top at `0x80_0002_B000`
//! - `0x80_0002_B000` (4 KiB):  UNMAPPED guard page (stack underflow guard)
//!
//! Because `PML4[0]` and `PML4[511]` are supervisor-only (`U=0`), Ring-3 code can never read,
//! write, or jump to kernel RAM or MMIO, cannot execute Ring-0 instructions (`cli`/`hlt`/`rdmsr`/
//! `in`/`out`), and is preempted cleanly by the 250 Hz LAPIC timer if it enters an infinite loop.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::cpu;
use crate::idt::{self, FaultInfo};
use crate::kprintln;
use crate::mem;
use crate::ring0;
use crate::smp;

const PAGE_SIZE: usize = 4096;
const PTE_PRESENT: u64 = 1 << 0;
const PTE_WRITABLE: u64 = 1 << 1;
const PTE_USER: u64 = 1 << 2;
const PTE_NX: u64 = 1 << 63;

pub const SANDBOX_BASE_VA: u64 = 0x0000_0080_0000_0000; // PML4[1]
pub const SANDBOX_EXIT_STUB_VA: u64 = SANDBOX_BASE_VA + 0x1000;
pub const SANDBOX_CODE_ENTRY_VA: u64 = SANDBOX_EXIT_STUB_VA + 0x10;
pub const SANDBOX_CODE_PAGES: usize = 16; // 64 KiB
pub const SANDBOX_CODE_SIZE: usize = SANDBOX_CODE_PAGES * PAGE_SIZE;

pub const SANDBOX_DATA_VA: u64 = SANDBOX_BASE_VA + 0x12000;
pub const SANDBOX_DATA_PAGES: usize = 16; // 64 KiB
pub const SANDBOX_DATA_SIZE: usize = SANDBOX_DATA_PAGES * PAGE_SIZE;

pub const SANDBOX_STACK_PAGES: usize = 8; // 32 KiB
pub const SANDBOX_STACK_SIZE: usize = SANDBOX_STACK_PAGES * PAGE_SIZE;
pub const SANDBOX_STACK_TOP_VA: u64 = SANDBOX_BASE_VA + 0x2B000;

pub const DEFAULT_TIMEOUT_MS: u64 = 100;
pub const MAX_TIMEOUT_MS: u64 = 2000;

static SANDBOX_READY: AtomicBool = AtomicBool::new(false);
static SANDBOX_NX_ENABLED: AtomicBool = AtomicBool::new(false);
static CODE_PHYS: AtomicU64 = AtomicU64::new(0);
static DATA_PHYS: AtomicU64 = AtomicU64::new(0);
static STACK_PHYS: AtomicU64 = AtomicU64::new(0);
static SANDBOX_RUNS: AtomicU64 = AtomicU64::new(0);
static SANDBOX_FAULTS: AtomicU64 = AtomicU64::new(0);

// The bootstrap runner has one mapped code region and one stack. Acquire
// ownership before touching either, including preparation on the host side.
static IN_USE: AtomicBool = AtomicBool::new(false);

pub(crate) fn process_ready() -> bool {
    is_ready() && SANDBOX_NX_ENABLED.load(Ordering::Acquire)
}

pub(crate) struct Invocation;

impl Invocation {
    pub(crate) fn acquire() -> Result<Self, SandboxError> {
        if !is_ready() {
            return Err(SandboxError::NotReady("Ring-3 sandbox not initialized"));
        }
        IN_USE
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map_err(|_| SandboxError::NotReady("Ring-3 runner busy"))?;
        Ok(Self)
    }

    fn regions(&self) -> [(u64, usize); 3] {
        [
            (CODE_PHYS.load(Ordering::Acquire), SANDBOX_CODE_SIZE),
            (DATA_PHYS.load(Ordering::Acquire), SANDBOX_DATA_SIZE),
            (STACK_PHYS.load(Ordering::Acquire), SANDBOX_STACK_SIZE),
        ]
    }
}

impl Drop for Invocation {
    fn drop(&mut self) {
        // The CPU has returned from user mode even on a fault or timeout.
        // No later caller can acquire these pages until after the release.
        for (base, len) in self.regions() {
            unsafe {
                core::ptr::write_bytes(base as *mut u8, 0, len);
            }
        }
        IN_USE.store(false, Ordering::Release);
    }
}

#[derive(Clone, Debug)]
pub struct SandboxRun {
    pub rax: u64,
    pub elapsed_ns: u64,
    pub code_bytes: usize,
    pub code_va: u64,
    pub scratch_va: u64,
    pub scratch_nonzero_qwords: Vec<(usize, u64)>,
}

#[derive(Clone, Debug)]
pub struct SandboxFault {
    pub fault: FaultInfo,
    pub elapsed_ns: u64,
    pub code_bytes: usize,
    pub code_offset: Option<usize>,
    pub faulting_bytes_hex: String,
    pub pf_reason: String,
    pub patch_hint: String,
}

#[derive(Clone, Debug)]
pub enum SandboxError {
    NotReady(&'static str),
    Assemble(String),
    Fault(SandboxFault),
}

/// Strips `;` comment text from multi-line assembly and joins non-empty statements with `; `.
pub fn clean_asm_source(src: &str) -> String {
    let cleaned: Vec<&str> = src
        .lines()
        .map(|l| l.split(';').next().unwrap_or("").trim())
        .filter(|l| !l.is_empty())
        .collect();
    cleaned.join("; ")
}

/// Validates and assembles Ring-3 x86_64 source without touching executable sandbox memory.
/// Returns the assembled byte length on success so callers can swap active artifacts atomically.
pub fn validate_x86_ring3(source: &str) -> Result<usize, String> {
    let joined = clean_asm_source(source);
    if joined.is_empty() {
        return Err(String::from("assembly source contains no instructions"));
    }
    let bytes = ring0::assemble_x86_64(&joined)?;
    if bytes.len() > SANDBOX_CODE_SIZE - 32 {
        return Err(String::from(
            "assembled code exceeds 64 KiB Ring-3 code region",
        ));
    }
    Ok(bytes.len())
}

pub fn is_ready() -> bool {
    SANDBOX_READY.load(Ordering::Acquire)
}

pub fn summary_line() -> String {
    if !is_ready() {
        return String::from("unavailable");
    }
    format!(
        "Ring-3 W^X+NX={} guard=4x4K preempt={} runs={} faults={}",
        SANDBOX_NX_ENABLED.load(Ordering::Relaxed),
        smp::lapic_timer_ready(),
        SANDBOX_RUNS.load(Ordering::Relaxed),
        SANDBOX_FAULTS.load(Ordering::Relaxed),
    )
}

fn decode_pf_error(err: u64, cr2: u64) -> String {
    let mut parts: Vec<&'static str> = Vec::new();
    parts.push(if (err & 1) != 0 { "PROTECTION" } else { "NOT_PRESENT" });
    if (err & (1 << 1)) != 0 {
        parts.push("WRITE");
    } else if (err & (1 << 4)) != 0 {
        parts.push("IFETCH");
    } else {
        parts.push("READ");
    }
    if (err & (1 << 2)) != 0 {
        parts.push("USER");
    }
    if (err & (1 << 3)) != 0 {
        parts.push("RSVD");
    }
    let region = if cr2 >= SANDBOX_EXIT_STUB_VA && cr2 < SANDBOX_EXIT_STUB_VA + SANDBOX_CODE_SIZE as u64 {
        "CODE_RX_WX"
    } else if cr2 >= SANDBOX_DATA_VA && cr2 < SANDBOX_DATA_VA + SANDBOX_DATA_SIZE as u64 {
        "DATA_RW_NX"
    } else if cr2 >= SANDBOX_STACK_TOP_VA - SANDBOX_STACK_SIZE as u64 && cr2 < SANDBOX_STACK_TOP_VA {
        "STACK_RW_NX"
    } else if cr2 == SANDBOX_BASE_VA
        || cr2 == SANDBOX_EXIT_STUB_VA + SANDBOX_CODE_SIZE as u64
        || cr2 == SANDBOX_DATA_VA + SANDBOX_DATA_SIZE as u64
        || cr2 == SANDBOX_STACK_TOP_VA
    {
        "GUARD_PAGE"
    } else if cr2 < 0x0000_0080_0000_0000 || cr2 >= 0xFFFF_8000_0000_0000 {
        "KERNEL_SUPERVISOR"
    } else {
        "UNMAPPED"
    };
    format!("{} @ {}", parts.join("|"), region)
}

fn build_patch_hint(fault: &FaultInfo, pf_reason: &str) -> String {
    match fault.vector {
        0 => String::from("Division by zero or quotient overflow: guard divisor != 0 before div/idiv."),
        6 => String::from("Invalid opcode (#UD): replace unsupported instruction or verify byte encoding."),
        13 => String::from("Privileged instruction or invalid segment/int (#GP): Ring-3 code cannot run cli/sti/hlt/rdmsr/wrmsr/in/out; use scratch RAM at r8."),
        14 => {
            if pf_reason.contains("CODE_RX_WX") && (fault.error_code & 2) != 0 {
                String::from("Hardware W^X violation: code pages are read-only; write mutable data to scratch buffer [r8] instead.")
            } else if (pf_reason.contains("DATA_RW_NX") || pf_reason.contains("STACK_RW_NX"))
                && (fault.error_code & (1 << 4)) != 0
            {
                String::from("Hardware NX violation: data and stack pages are non-executable; jump only within assembled code.")
            } else if pf_reason.contains("GUARD_PAGE") {
                String::from("Guard page hit: stack overflow/underflow or out-of-bounds scratch access.")
            } else if pf_reason.contains("KERNEL_SUPERVISOR") {
                String::from("Supervisor memory isolation (#PF): Ring-3 sandbox cannot access kernel/physical addresses; operate within [r8..r8+r9] and stack.")
            } else {
                String::from("Unmapped page access (#PF): dereference only valid pointers in [r8..r8+65536] or the Ring-3 stack.")
            }
        }
        0x40 => String::from("Preemptive time-slice timeout: add a loop termination condition or raise timeout_ms (max 2000 ms)."),
        _ => String::from("Inspect faulting RIP/offset and registers, patch offending instruction, and re-run."),
    }
}

fn format_bytes_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&format!("{:02x}", b));
    }
    out
}

/// Set up the same protected mappings on every boot. Exercise the invocation
/// boundary before running applications. Diagnostic boots also run the
/// hardware fault suite, including a deliberate timer overrun.
pub fn init(pml4_phys: u64, diagnostics: bool) {
    if pml4_phys == 0 {
        return;
    }
    let nx_ok = cpu::enable_nxe_on_current_core();
    SANDBOX_NX_ENABLED.store(nx_ok, Ordering::Release);
    let nx_flag = if nx_ok { PTE_NX } else { 0 };

    // Firmware may place 64-bit PCI BARs in this 512 GiB slot. Keep the
    // supervisor-only sibling PDPT entries created during device discovery.
    // Never replace a live mapping at the sandbox's fixed ABI address.
    let parent = unsafe { (*(pml4_phys as *const [u64; 512]))[1] };
    let pdpt_phys = if parent & PTE_PRESENT != 0 {
        let phys = parent & 0x000F_FFFF_FFFF_F000;
        let table = unsafe { &*(phys as *const [u64; 512]) };
        if table[0] & PTE_PRESENT != 0 || table.iter().any(|e| e & PTE_USER != 0) {
            kprintln!("[sandbox] Address space occupied, leaving existing mappings intact");
            return;
        }
        phys
    } else if let Some(phys) = mem::alloc_zeroed_page_phys() {
        phys
    } else {
        kprintln!("[sandbox] Failed to allocate PDPT");
        return;
    };
    let Some(pd_phys) = mem::alloc_zeroed_page_phys() else {
        kprintln!("[sandbox] Failed to allocate PD");
        return;
    };
    let Some(pt_phys) = mem::alloc_zeroed_page_phys() else {
        kprintln!("[sandbox] Failed to allocate PT");
        return;
    };
    let Some(code_phys) = mem::alloc_dma_zeroed(SANDBOX_CODE_SIZE, PAGE_SIZE) else {
        kprintln!("[sandbox] Failed to allocate 64 KiB code buffer");
        return;
    };
    let Some(data_phys) = mem::alloc_dma_zeroed(SANDBOX_DATA_SIZE, PAGE_SIZE) else {
        kprintln!("[sandbox] Failed to allocate 64 KiB scratch buffer");
        return;
    };
    let Some(stack_phys) = mem::alloc_dma_zeroed(SANDBOX_STACK_SIZE, PAGE_SIZE) else {
        kprintln!("[sandbox] Failed to allocate 32 KiB stack buffer");
        return;
    };

    unsafe {
        let pml4 = &mut *(pml4_phys as *mut [u64; 512]);
        let pdpt = &mut *(pdpt_phys as *mut [u64; 512]);
        let pd = &mut *(pd_phys as *mut [u64; 512]);
        let pt = &mut *(pt_phys as *mut [u64; 512]);

        // PT[0]: unmapped guard page (0x80_0000_0000)
        // PT[1..17]: 64 KiB CODE (Read + Execute ONLY, W=0, NX=0)
        for i in 0..SANDBOX_CODE_PAGES {
            pt[1 + i] = (code_phys + (i * PAGE_SIZE) as u64) | PTE_PRESENT | PTE_USER;
        }
        // PT[17]: unmapped guard page (0x80_0001_1000)
        // PT[18..34]: 64 KiB DATA/SCRATCH (Read + Write + NX)
        for i in 0..SANDBOX_DATA_PAGES {
            pt[18 + i] =
                (data_phys + (i * PAGE_SIZE) as u64) | PTE_PRESENT | PTE_WRITABLE | PTE_USER | nx_flag;
        }
        // PT[34]: unmapped guard page (0x80_0002_2000, stack overflow guard)
        // PT[35..43]: 32 KiB USER STACK (Read + Write + NX)
        for i in 0..SANDBOX_STACK_PAGES {
            pt[35 + i] =
                (stack_phys + (i * PAGE_SIZE) as u64) | PTE_PRESENT | PTE_WRITABLE | PTE_USER | nx_flag;
        }
        // PT[43]: unmapped guard page (0x80_0002_B000, stack underflow guard)

        pd[0] = pt_phys | PTE_PRESENT | PTE_WRITABLE | PTE_USER;
        pdpt[0] = pd_phys | PTE_PRESENT | PTE_WRITABLE | PTE_USER;
        pml4[1] = parent | pdpt_phys | PTE_PRESENT | PTE_WRITABLE | PTE_USER;

        // Flush CR3 so PML4[1] mappings are immediately active.
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack));
    }

    CODE_PHYS.store(code_phys, Ordering::Release);
    DATA_PHYS.store(data_phys, Ordering::Release);
    STACK_PHYS.store(stack_phys, Ordering::Release);
    SANDBOX_READY.store(true, Ordering::Release);

    let ok_exchange = check_exchange();
    if ok_exchange {
        kprintln!("[sandbox] exchange verified owner=exclusive fault=discarded pages=clean");
    } else {
        kprintln!("[sandbox] exchange verification failed");
    }
    if diagnostics {
        verify_isolation(nx_ok, ok_exchange);
    }
    // User telemetry starts after all boot checks.
    SANDBOX_RUNS.store(0, Ordering::Release);
    SANDBOX_FAULTS.store(0, Ordering::Release);
}

fn verify_isolation(nx_ok: bool, ok_exchange: bool) {
    // 5-point hardware verification on live silicon (QEMU/KVM + real bare-metal CPU):
    // 1. Valid Ring-3 computation + scratch write via r8 + clean ret -> INT 0x80
    let ok_exec = matches!(
        exec_x86_ring3(
            "mov rax, rdi; add rax, rsi; imul rax, rdx; mov [r8], rax; ret",
            5,
            2,
            6,
            0,
            50
        ),
        Ok(ref r) if r.rax == 42 && r.scratch_nonzero_qwords.first() == Some(&(0, 42))
    );
    // 2. W^X check: writing to Read+Exec code VA 0x80_0000_1010 must trigger hardware #PF (Protection+Write+User)
    let ok_wx = matches!(
        exec_x86_ring3("mov rax, 0x8000001010; mov [rax], rdi; ret", 0x90, 0, 0, 0, 50),
        Err(SandboxError::Fault(ref f))
            if f.fault.vector == 14 && (f.fault.error_code & 0x7) == 0x7 && f.fault.cr2 == SANDBOX_CODE_ENTRY_VA
    );
    // 3. NX check: jumping to writable scratch page r8 (0x80_0001_2000) must trigger hardware #PF (IFetch+User)
    let ok_nx = if nx_ok {
        matches!(
            exec_x86_ring3("mov rax, 0xc3; mov [r8], rax; push r8; ret", 0, 0, 0, 0, 50),
            Err(SandboxError::Fault(ref f))
                if f.fault.vector == 14 && (f.fault.error_code & 0x15) == 0x15 && f.fault.cr2 == SANDBOX_DATA_VA
        )
    } else {
        true
    };
    // 4. Kernel isolation & Ring-3 privilege: reading supervisor physical 0x1000 (#PF) + `cli` (#GP)
    let ok_kern = matches!(
        exec_x86_ring3("mov rax, 0x1000; mov rbx, [rax]; ret", 0, 0, 0, 0, 50),
        Err(SandboxError::Fault(ref f)) if f.fault.vector == 14 && f.fault.cr2 == 0x1000
    );
    let ok_priv = matches!(
        exec_x86_ring3("cli; ret", 0, 0, 0, 0, 50),
        Err(SandboxError::Fault(ref f)) if f.fault.vector == 13
    );
    // 5. Preemptive LAPIC timer timeout on runaway infinite loop
    let ok_preempt = if smp::lapic_timer_ready() {
        matches!(
            exec_x86_ring3("spin: pause; jmp spin", 0, 0, 0, 0, 20),
            Err(SandboxError::Fault(ref f)) if f.fault.vector == 0x40
        )
    } else {
        true
    };

    let all_ok = ok_exec && ok_wx && ok_nx && ok_kern && ok_priv && ok_preempt && ok_exchange;
    if all_ok {
        kprintln!(
            "[sandbox] Ring-3 W^X hardware isolation verified (exec=42 W^X=#PF NX={} kern=#PF priv=#GP preempt={})",
            if nx_ok { "#PF" } else { "n/a" },
            if smp::lapic_timer_ready() { "#TIMEOUT" } else { "off" }
        );
    } else {
        kprintln!(
            "[sandbox] Ring-3 self-test detail: exec={} wx={} nx={} kern={} priv={} preempt={} exchange={}",
            ok_exec, ok_wx, ok_nx, ok_kern, ok_priv, ok_preempt, ok_exchange
        );
    }
}

fn check_exchange() -> bool {
    let Ok(owner) = Invocation::acquire() else {
        return false;
    };
    let mut bytes = 42_u64.to_le_bytes();
    let mut plan = crate::elf_loader::LoadedElfPlan {
        entry_va: SANDBOX_CODE_ENTRY_VA,
        code_segs: Vec::new(),
        data_segs: Vec::new(),
        total_code_bytes: 0,
        total_data_bytes: 0,
    };
    let denied = matches!(
        exec_with_exchange(&[], &plan, [0; 4], &mut bytes, 50),
        Err(SandboxError::NotReady("Ring-3 runner busy"))
    ) && matches!(
        exec_x86_ring3("ret", 0, 0, 0, 0, 50),
        Err(SandboxError::NotReady("Ring-3 runner busy"))
    );
    drop(owner);
    if !denied {
        return false;
    }
    for (program, fails) in [
        ("mov [rsi], rdi; mov [r8], rdi; ud2", true),
        ("mov [rsi], rdi; ret", false),
    ] {
        let Ok(code) = ring0::assemble_x86_64(program) else {
            return false;
        };
        plan.code_segs = alloc::vec![(0, code.len(), 16, code.len())];
        plan.total_code_bytes = code.len();
        let result = exec_with_exchange(&code, &plan, [73, 0, 0, 0], &mut bytes, 50);
        if fails {
            if !matches!(result, Err(SandboxError::Fault(ref f)) if f.fault.vector == 6)
                || u64::from_le_bytes(bytes) != 42
            {
                return false;
            }
        } else if result.is_err() || u64::from_le_bytes(bytes) != 73 {
            return false;
        }
        let Ok(owner) = Invocation::acquire() else {
            return false;
        };
        // Inspect the previous call before preparing any new memory.
        for (base, len) in owner.regions() {
            if unsafe { core::slice::from_raw_parts(base as *const u8, len) }
                .iter()
                .any(|&b| b != 0)
            {
                return false;
            }
        }
    }
    true
}

fn run_prepared_ring3(
    entry_va: u64,
    code_phys: u64,
    data_phys: u64,
    stack_phys: u64,
    code_bytes: usize,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    timeout_ms: u64,
) -> Result<SandboxRun, SandboxError> {
    let clamped_timeout = timeout_ms.clamp(10, MAX_TIMEOUT_MS);
    unsafe {
        // Place `SANDBOX_EXIT_STUB_VA` as the System V return address at top of user stack.
        let ret_slot = (stack_phys + SANDBOX_STACK_SIZE as u64 - 8) as *mut u64;
        ret_slot.write_volatile(SANDBOX_EXIT_STUB_VA);
    }
    SANDBOX_RUNS.fetch_add(1, Ordering::Relaxed);
    let user_rsp = SANDBOX_STACK_TOP_VA - 8;
    let t0 = cpu::now_nanos();
    let res = unsafe {
        idt::try_call_ring3(
            entry_va,
            user_rsp,
            a0,
            a1,
            a2,
            a3,
            SANDBOX_DATA_VA,
            SANDBOX_DATA_SIZE as u64,
            clamped_timeout,
        )
    };
    let elapsed_ns = cpu::now_nanos().saturating_sub(t0);

    match res {
        Ok(rax) => {
            let mut scratch_nonzero = Vec::new();
            let qwords = unsafe {
                core::slice::from_raw_parts(data_phys as *const u64, SANDBOX_DATA_SIZE / 8)
            };
            for (idx, &v) in qwords.iter().enumerate() {
                if v != 0 {
                    scratch_nonzero.push((idx * 8, v));
                    if scratch_nonzero.len() >= 8 {
                        break;
                    }
                }
            }
            Ok(SandboxRun {
                rax,
                elapsed_ns,
                code_bytes,
                code_va: entry_va,
                scratch_va: SANDBOX_DATA_VA,
                scratch_nonzero_qwords: scratch_nonzero,
            })
        }
        Err(fault) => {
            SANDBOX_FAULTS.fetch_add(1, Ordering::Relaxed);
            let code_end = SANDBOX_EXIT_STUB_VA + SANDBOX_CODE_SIZE as u64;
            let code_offset = if fault.rip >= entry_va && fault.rip < code_end {
                Some((fault.rip - entry_va) as usize)
            } else {
                None
            };
            let faulting_bytes_hex = if fault.rip >= SANDBOX_EXIT_STUB_VA && fault.rip < code_end {
                let off = (fault.rip - SANDBOX_EXIT_STUB_VA) as usize;
                let end = (off + 8).min(SANDBOX_CODE_SIZE);
                let slice = unsafe {
                    core::slice::from_raw_parts((code_phys as *const u8).add(off), end - off)
                };
                format_bytes_hex(slice)
            } else {
                String::new()
            };
            let pf_reason = if fault.vector == 14 {
                decode_pf_error(fault.error_code, fault.cr2)
            } else {
                String::new()
            };
            let patch_hint = build_patch_hint(&fault, &pf_reason);
            Err(SandboxError::Fault(SandboxFault {
                fault,
                elapsed_ns,
                code_bytes,
                code_offset,
                faulting_bytes_hex,
                pf_reason,
                patch_hint,
            }))
        }
    }
}

/// Loads a validated static ELF64 plan (`elf_loader::parse_and_validate`) into hardware
/// `W^X` (`PML4[1]`) Ring-3 memory and executes from `plan.entry_va`.
pub fn exec_loaded_elf_ring3(
    elf: &[u8],
    plan: &crate::elf_loader::LoadedElfPlan,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    timeout_ms: u64,
) -> Result<SandboxRun, SandboxError> {
    exec_with_exchange(elf, plan, [a0, a1, a2, a3], &mut [], timeout_ms)
}

/// Copy a bounded message into the end of the private data mapping. Register
/// one names this region. The host retains ownership of the destination.
pub(crate) fn exec_with_exchange(
    elf: &[u8],
    plan: &crate::elf_loader::LoadedElfPlan,
    mut args: [u64; 4],
    exchange: &mut [u8],
    timeout_ms: u64,
) -> Result<SandboxRun, SandboxError> {
    let _owner = Invocation::acquire()?;
    let code_phys = CODE_PHYS.load(Ordering::Acquire);
    let data_phys = DATA_PHYS.load(Ordering::Acquire);
    let stack_phys = STACK_PHYS.load(Ordering::Acquire);
    let offset = SANDBOX_DATA_SIZE
        .checked_sub(exchange.len())
        .ok_or(SandboxError::NotReady("exchange too large"))?;
    if !exchange.is_empty() {
        if plan.data_segs.iter().any(|&(_, _, dest, size)| dest.saturating_add(size) > offset) {
            return Err(SandboxError::NotReady("exchange overlaps executable data"));
        }
        args[1] = SANDBOX_DATA_VA + offset as u64;
    }
    let scratch = (data_phys as *mut u8).wrapping_add(offset);
    unsafe {
        let code_dst = code_phys as *mut u8;
        let data_dst = data_phys as *mut u8;
        core::ptr::write_bytes(code_dst, 0xCC, SANDBOX_CODE_SIZE);
        let stub: [u8; 4] = [0xCD, 0x80, 0x0F, 0x0B];
        core::ptr::copy_nonoverlapping(stub.as_ptr(), code_dst, stub.len());
        core::ptr::write_bytes(data_dst, 0, SANDBOX_DATA_SIZE);
        core::ptr::write_bytes(stack_phys as *mut u8, 0, SANDBOX_STACK_SIZE);
        for &(file_off, file_sz, dst_off, mem_sz) in &plan.code_segs {
            if mem_sz > file_sz {
                core::ptr::write_bytes(code_dst.add(dst_off + file_sz), 0, mem_sz - file_sz);
            }
            if file_sz > 0 {
                core::ptr::copy_nonoverlapping(
                    elf.as_ptr().add(file_off),
                    code_dst.add(dst_off),
                    file_sz,
                );
            }
        }
        for &(file_off, file_sz, dst_off, _mem_sz) in &plan.data_segs {
            if file_sz > 0 {
                core::ptr::copy_nonoverlapping(
                    elf.as_ptr().add(file_off),
                    data_dst.add(dst_off),
                    file_sz,
                );
            }
        }
        if !exchange.is_empty() {
            core::ptr::copy_nonoverlapping(exchange.as_ptr(), scratch, exchange.len());
        }
    }
    let result = run_prepared_ring3(
        plan.entry_va,
        code_phys,
        data_phys,
        stack_phys,
        plan.total_code_bytes,
        args[0],
        args[1],
        args[2],
        args[3],
        timeout_ms,
    );
    if !exchange.is_empty() && result.is_ok() {
        // Only publish a successful reply. The owner clears all pages on exit.
        unsafe {
            core::ptr::copy_nonoverlapping(scratch, exchange.as_mut_ptr(), exchange.len());
        }
    }
    result
}

/// Assembles and executes x86_64 code in hardware-isolated Ring 3 (`CPL=3`) with `W^X` code,
/// `NX` stack/scratch, 4 unmapped guard pages, and preemptive LAPIC timeout.
/// Always usable even while the `F8` Ring-0 write lock stays LOCKED.
pub fn exec_x86_ring3(
    source: &str,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    timeout_ms: u64,
) -> Result<SandboxRun, SandboxError> {
    let _owner = Invocation::acquire()?;
    let code_phys = CODE_PHYS.load(Ordering::Acquire);
    let data_phys = DATA_PHYS.load(Ordering::Acquire);
    let stack_phys = STACK_PHYS.load(Ordering::Acquire);
    let bytes = ring0::assemble_x86_64(source).map_err(SandboxError::Assemble)?;
    if bytes.len() > SANDBOX_CODE_SIZE - 32 {
        return Err(SandboxError::Assemble(String::from(
            "assembled code exceeds 64 KiB Ring-3 code region",
        )));
    }
    unsafe {
        let code_dst = code_phys as *mut u8;
        core::ptr::write_bytes(code_dst, 0xCC, SANDBOX_CODE_SIZE);
        let stub: [u8; 4] = [0xCD, 0x80, 0x0F, 0x0B];
        core::ptr::copy_nonoverlapping(stub.as_ptr(), code_dst, stub.len());
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), code_dst.add(0x10), bytes.len());
        core::ptr::write_bytes(data_phys as *mut u8, 0, SANDBOX_DATA_SIZE);
        core::ptr::write_bytes(stack_phys as *mut u8, 0, SANDBOX_STACK_SIZE);
    }
    run_prepared_ring3(
        SANDBOX_CODE_ENTRY_VA,
        code_phys,
        data_phys,
        stack_phys,
        bytes.len(),
        a0,
        a1,
        a2,
        a3,
        timeout_ms,
    )
}

/// Formats a `SandboxResult` as structured JSON suitable for `POST /sandbox` and self-healing
/// agent fault-to-patch loops.
pub fn format_result_json(res: &Result<SandboxRun, SandboxError>) -> String {
    match res {
        Ok(r) => {
            let mut scratch = String::from("[");
            for (i, &(off, val)) in r.scratch_nonzero_qwords.iter().enumerate() {
                if i > 0 {
                    scratch.push(',');
                }
                scratch.push_str(&format!("{{\"offset\":{},\"value\":{},\"hex\":\"{:#018x}\"}}", off, val, val));
            }
            scratch.push(']');
            format!(
                "{{\"ok\":true,\"ring\":3,\"wx\":true,\"nx\":{},\"rax\":{},\"rax_hex\":\"{:#018x}\",\"elapsed_ns\":{},\"code_bytes\":{},\"code_va\":\"{:#018x}\",\"scratch_va\":\"{:#018x}\",\"scratch\":{}}}\n",
                SANDBOX_NX_ENABLED.load(Ordering::Relaxed),
                r.rax,
                r.rax,
                r.elapsed_ns,
                r.code_bytes,
                r.code_va,
                r.scratch_va,
                scratch
            )
        }
        Err(SandboxError::NotReady(msg)) => {
            format!("{{\"ok\":false,\"stage\":\"init\",\"error\":\"{}\"}}\n", crate::tools::json_escape(msg))
        }
        Err(SandboxError::Assemble(msg)) => {
            format!("{{\"ok\":false,\"stage\":\"assemble\",\"error\":\"{}\"}}\n", crate::tools::json_escape(msg))
        }
        Err(SandboxError::Fault(f)) => {
            let off_json = match f.code_offset {
                Some(o) => format!("{}", o),
                None => String::from("null"),
            };
            format!(
                "{{\"ok\":false,\"stage\":\"runtime\",\"ring\":3,\"fault\":{{\"vector\":{},\"name\":\"{}\",\"error_code\":{},\"error_hex\":\"{:#x}\",\"pf_reason\":\"{}\",\"rip\":\"{:#018x}\",\"code_offset\":{},\"faulting_bytes\":\"{}\",\"cr2\":\"{:#018x}\",\"rsp\":\"{:#018x}\",\"rax\":\"{:#018x}\",\"rbx\":\"{:#018x}\",\"rcx\":\"{:#018x}\",\"rdx\":\"{:#018x}\",\"rsi\":\"{:#018x}\",\"rdi\":\"{:#018x}\"}},\"elapsed_ns\":{},\"code_bytes\":{},\"patch_hint\":\"{}\"}}\n",
                f.fault.vector,
                crate::tools::json_escape(f.fault.vector_name()),
                f.fault.error_code,
                f.fault.error_code,
                crate::tools::json_escape(&f.pf_reason),
                f.fault.rip,
                off_json,
                crate::tools::json_escape(&f.faulting_bytes_hex),
                f.fault.cr2,
                f.fault.rsp,
                f.fault.rax,
                f.fault.rbx,
                f.fault.rcx,
                f.fault.rdx,
                f.fault.rsi,
                f.fault.rdi,
                f.elapsed_ns,
                f.code_bytes,
                crate::tools::json_escape(&f.patch_hint),
            )
        }
    }
}
