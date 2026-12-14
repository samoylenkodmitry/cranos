//! Ring-0 bare-metal workbench: fault-trapped MMIO/RAM/MSR/PCI/IO access,
//! NVIDIA/PCIe GPU BAR0 mapping & live register inspection, executable 256 KiB
//! `JIT_CODE_ARENA` with a built-in x86_64 mini-assembler, and `F8` write-lock gate.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::arch::x86_64::__cpuid_count;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::cpu;
use crate::idt;
use crate::kprintln;
use crate::mem;
use crate::nvme;
use crate::serial::{inb, outb};

const PCI_CONFIG_ADDR: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;
const JIT_ARENA_SIZE: usize = 256 * 1024;

static RING0_WRITE_UNLOCKED: AtomicBool = AtomicBool::new(false);
static PML4_PHYS: AtomicU64 = AtomicU64::new(0);
static JIT_ARENA_PHYS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug)]
pub struct GpuDeviceInfo {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor: u16,
    pub device: u16,
    pub bar0: u64,
    pub bar1: u64,
    pub bar3: u64,
    pub bar0_mapped_uc: bool,
}

static mut GPU_DEVICES: Vec<GpuDeviceInfo> = Vec::new();

#[inline]
unsafe fn outl(port: u16, val: u32) {
    unsafe { asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags)) };
}

#[inline]
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    unsafe { asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags)) };
    val
}

#[inline]
unsafe fn outw(port: u16, val: u16) {
    unsafe { asm!("out dx, ax", in("dx") port, in("ax") val, options(nomem, nostack, preserves_flags)) };
}

#[inline]
unsafe fn inw(port: u16) -> u16 {
    let val: u16;
    unsafe { asm!("in ax, dx", in("dx") port, out("ax") val, options(nomem, nostack, preserves_flags)) };
    val
}

pub fn pci_read32(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    let _guard = crate::sync::PCI_CF8_LOCK.lock();
    let addr = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        inl(PCI_CONFIG_DATA)
    }
}

pub(crate) fn pci_enable_bus_master(bus: u8, dev: u8, func: u8) {
    let cur = pci_read32(bus, dev, func, 0x04);
    let want = cur | 0x0000_0006; // Memory Space + Bus Master Enable
    if want != cur {
        let _guard = crate::sync::PCI_CF8_LOCK.lock();
        let addr = 0x8000_0000u32
            | ((bus as u32) << 16)
            | ((dev as u32) << 11)
            | ((func as u32) << 8)
            | 0x04;
        unsafe {
            outl(PCI_CONFIG_ADDR, addr);
            outl(PCI_CONFIG_DATA, want);
        }
    }
}

pub fn pci_write32(bus: u8, dev: u8, func: u8, offset: u8, val: u32) -> Result<(), &'static str> {
    if !is_write_unlocked() {
        return Err("Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)");
    }
    let _guard = crate::sync::PCI_CF8_LOCK.lock();
    let addr = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        outl(PCI_CONFIG_DATA, val);
    }
    Ok(())
}

/// Pre-maps the 4 KiB PCIe ECAM page for `(bus, dev, func)` as uncacheable on BSP
/// and returns its host physical base so AP cores can read extended config space
/// directly without mutating host page tables or touching single-core fault traps.
pub fn map_ecam_func_uc(bus: u8, dev: u8, func: u8) -> Option<u64> {
    ecam_config_addr(bus, dev, func, 0)
}

fn ecam_config_addr(bus: u8, dev: u8, func: u8, offset: u16) -> Option<u64> {
    if dev >= 32 || func >= 8 || offset >= 4096 {
        return None;
    }
    let (base, start_bus, end_bus) = crate::acpi::find_mcfg_ecam_base()?;
    if bus < start_bus || bus > end_bus {
        return None;
    }
    let phys = base
        + (((bus - start_bus) as u64) << 20)
        + ((dev as u64) << 15)
        + ((func as u64) << 12)
        + ((offset as u64) & 0xFFC);
    if !(start_bus == 0 && bus < 16) {
        map_mmio_uc(phys & !0xFFF, 4096).ok()?;
    }
    Some(phys)
}

/// Reads a 32-bit PCI/PCIe config dword across legacy (`0x00..=0xFC`) and ECAM (`0x100..=0xFFC`) space.
pub fn pci_read32_ext(bus: u8, dev: u8, func: u8, offset: u16) -> u32 {
    if offset < 256 {
        return pci_read32(bus, dev, func, offset as u8);
    }
    ecam_config_addr(bus, dev, func, offset)
        .and_then(|phys| safe_mmio_read32(phys).ok())
        .unwrap_or(0xFFFF_FFFF)
}

/// Writes a 32-bit PCI/PCIe config dword across legacy or ECAM space (requires F8 Ring-0 unlock).
pub fn pci_write32_ext(bus: u8, dev: u8, func: u8, offset: u16, val: u32) -> Result<(), &'static str> {
    if offset < 256 {
        return pci_write32(bus, dev, func, offset as u8, val);
    }
    if !is_write_unlocked() {
        return Err("Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)");
    }
    let phys = ecam_config_addr(bus, dev, func, offset).ok_or("PCIe ECAM address unavailable")?;
    safe_mmio_write32(phys, val).map_err(|_| "PCIe ECAM write faulted")
}

/// Reads `[cr0, cr2, cr3, cr4, efer, xcr0, apic_base]` on the executing CPU core.
pub fn cpu_control_regs() -> [u64; 7] {
    let (cr0, cr2, cr3, cr4): (u64, u64, u64, u64);
    unsafe {
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack, preserves_flags));
        asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack, preserves_flags));
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
    }
    let efer = safe_rdmsr(0xC000_0080).unwrap_or(0);
    let xcr0 = if (cr4 & (1 << 18)) != 0 {
        let (lo, hi): (u32, u32);
        unsafe {
            asm!("xgetbv", in("ecx") 0u32, out("eax") lo, out("edx") hi, options(nomem, nostack, preserves_flags));
        }
        ((hi as u64) << 32) | (lo as u64)
    } else {
        0
    };
    let apic_base = safe_rdmsr(0x1B).unwrap_or(0);
    [cr0, cr2, cr3, cr4, efer, xcr0, apic_base]
}

fn read_pci_bar(bus: u8, dev: u8, func: u8, reg: u8) -> u64 {
    let lo = pci_read32(bus, dev, func, reg);
    if lo == 0 || lo == 0xFFFF_FFFF {
        return 0;
    }
    if (lo & 1) != 0 {
        return (lo & !0x3) as u64;
    }
    let is_64 = ((lo >> 1) & 0x3) == 2;
    let hi = if is_64 && reg <= 0x20 {
        pci_read32(bus, dev, func, reg + 4) as u64
    } else {
        0
    };
    (hi << 32) | ((lo & !0xF) as u64)
}

pub fn is_write_unlocked() -> bool {
    RING0_WRITE_UNLOCKED.load(Ordering::Acquire)
}

pub fn toggle_write_unlock() -> bool {
    let next = !RING0_WRITE_UNLOCKED.load(Ordering::Acquire);
    RING0_WRITE_UNLOCKED.store(next, Ordering::Release);
    kprintln!(
        "[ring0] Hardware write/JIT gate -> {}",
        if next { "UNLOCKED" } else { "LOCKED" }
    );
    next
}

pub fn jit_arena_phys() -> u64 {
    JIT_ARENA_PHYS.load(Ordering::Acquire)
}

static MMIO_MAP_LOCK: crate::sync::SpinMutex<()> = crate::sync::SpinMutex::new(());

pub fn map_mmio_uc(phys: u64, size: u64) -> Result<(), &'static str> {
    let _guard = MMIO_MAP_LOCK.lock();
    let pml4 = PML4_PHYS.load(Ordering::Acquire);
    if pml4 == 0 {
        return Err("ring0 not initialized");
    }
    if phys == 0 || phys.saturating_add(size) > (512u64 << 30) {
        return Err("address outside 512 GiB identity map");
    }
    if size == 0 || size > (64 << 20) {
        return Err("MMIO map size must be 1..=64 MiB");
    }
    cpu::set_identity_range_cache_attr(pml4, phys, size, cpu::PAT_UC_BITS);
    Ok(())
}

/// Initializes the Ring-0 workbench, allocates the 256 KiB RWX `JIT_CODE_ARENA`,
/// discovers PCIe GPUs (mapping NVIDIA BAR0 as UC), and self-tests the IDT fault trampoline.
pub fn init(pml4_phys: u64) {
    PML4_PHYS.store(pml4_phys, Ordering::Release);
    if let Some(arena) = mem::alloc_dma_zeroed(JIT_ARENA_SIZE, 4096) {
        JIT_ARENA_PHYS.store(arena, Ordering::Release);
        kprintln!(
            "[ring0] Executable JIT_CODE_ARENA ready ({} KiB @ {:#x})",
            JIT_ARENA_SIZE / 1024,
            arena
        );
    }

    // Discover PCIe GPUs (class 0x03) and map BAR0 as UC for safe live register reads.
    let mut gpus = Vec::new();
    for d in nvme::pci_devices() {
        if d.class == 0x03 {
            let bar0 = read_pci_bar(d.bus, d.dev, d.func, 0x10);
            let bar1 = read_pci_bar(d.bus, d.dev, d.func, 0x14);
            let bar3 = read_pci_bar(d.bus, d.dev, d.func, 0x1C);
            let mut mapped = false;
            // Only auto-map dedicated MMIO BAR0 (NVIDIA 0x10DE / AMD 0x1002); skip legacy
            // VGA BAR0s that alias the PAT-WC GOP linear framebuffer (e.g. QEMU 1234:1111).
            if bar0 != 0 && bar0 < (512u64 << 30) && matches!(d.vendor, 0x10DE | 0x1002) {
                let map_sz: u64 = if d.vendor == 0x10DE {
                    16 * 1024 * 1024
                } else {
                    256 * 1024
                };
                if map_mmio_uc(bar0, map_sz).is_ok() {
                    mapped = true;
                }
            }
            kprintln!(
                "[ring0] GPU {:02x}:{:02x}.{} {:04x}:{:04x} BAR0={:#x} BAR1={:#x} BAR3={:#x} uc={}",
                d.bus,
                d.dev,
                d.func,
                d.vendor,
                d.device,
                bar0,
                bar1,
                bar3,
                mapped
            );
            gpus.push(GpuDeviceInfo {
                bus: d.bus,
                dev: d.dev,
                func: d.func,
                vendor: d.vendor,
                device: d.device,
                bar0,
                bar1,
                bar3,
                bar0_mapped_uc: mapped,
            });
        }
    }
    unsafe {
        GPU_DEVICES = gpus;
    }

    self_test_fault_trampoline();
}

fn self_test_fault_trampoline() {
    let arena = jit_arena_phys();
    if arena == 0 {
        return;
    }
    // 1. Test native execution: `lea rax, [rdi + rsi]; ret` -> 19 + 23 = 42
    let add_code: [u8; 5] = [0x48, 0x8D, 0x04, 0x37, 0xC3];
    unsafe {
        core::ptr::copy_nonoverlapping(add_code.as_ptr(), arena as *mut u8, add_code.len());
    }
    let f_ok: extern "sysv64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { core::mem::transmute(arena as usize) };
    let res_ok = unsafe { idt::try_call_u64(f_ok, 19, 23, 0, 0) };

    // 2. Test hardware exception recovery: `ud2; ret` -> must trap #UD (vec 6) without reboot!
    let ud2_code: [u8; 3] = [0x0F, 0x0B, 0xC3];
    unsafe {
        core::ptr::copy_nonoverlapping(ud2_code.as_ptr(), (arena + 64) as *mut u8, ud2_code.len());
    }
    let f_fault: extern "sysv64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { core::mem::transmute((arena + 64) as usize) };
    let res_fault = unsafe { idt::try_call_u64(f_fault, 0, 0, 0, 0) };

    // 3. Verify assembler handles JSON byte arrays `[0x0f, 0x31]` and `;`-separated asm `"rdtsc; shl rdx, 32; or rax, rdx"`.
    let arr_ok = assemble_x86_64("[0x0f, 0x31]")
        .map(|b| b == [0x0F, 0x31, 0xC3])
        .unwrap_or(false);
    let asm_ok = assemble_x86_64("rdtsc; shl rdx, 32; or rax, rdx")
        .map(|b| b.last().copied() == Some(0xC3) && b.starts_with(&[0x0F, 0x31]))
        .unwrap_or(false);

    match (res_ok, res_fault, arr_ok, asm_ok) {
        (Ok(42), Err(f), true, true) if f.vector == 6 => {
            kprintln!(
                "[ring0] Fault-trapping JIT trampoline verified (exec=42, caught #UD @ {:#x}, arr+asm ok)",
                f.rip
            );
        }
        other => {
            kprintln!("[ring0] WARNING: fault trampoline self-test unexpected: {:?}", other);
        }
    }
}

extern "sysv64" fn helper_read32(addr: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe { (addr as *const u32).read_volatile() as u64 }
}

extern "sysv64" fn helper_write32(addr: u64, val: u64, _: u64, _: u64) -> u64 {
    unsafe { (addr as *mut u32).write_volatile(val as u32) };
    0
}

extern "sysv64" fn helper_read64(addr: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe { (addr as *const u64).read_volatile() }
}

extern "sysv64" fn helper_write64(addr: u64, val: u64, _: u64, _: u64) -> u64 {
    unsafe { (addr as *mut u64).write_volatile(val) };
    0
}

extern "sysv64" fn helper_rdmsr(msr: u64, _: u64, _: u64, _: u64) -> u64 {
    unsafe { cpu::rdmsr(msr as u32) }
}

extern "sysv64" fn helper_wrmsr(msr: u64, val: u64, _: u64, _: u64) -> u64 {
    unsafe { cpu::wrmsr(msr as u32, val) };
    0
}

extern "sysv64" fn helper_io_in(port: u64, width: u64, _: u64, _: u64) -> u64 {
    let p = port as u16;
    unsafe {
        match width {
            1 => inb(p) as u64,
            2 => inw(p) as u64,
            _ => inl(p) as u64,
        }
    }
}

extern "sysv64" fn helper_io_out(port: u64, width: u64, val: u64, _: u64) -> u64 {
    let p = port as u16;
    unsafe {
        match width {
            1 => outb(p, val as u8),
            2 => outw(p, val as u16),
            _ => outl(p, val as u32),
        }
    }
    0
}

pub fn safe_mmio_read32(phys: u64) -> Result<u32, String> {
    unsafe { idt::try_call_u64(helper_read32, phys, 0, 0, 0) }
        .map(|v| v as u32)
        .map_err(|f| f.format_short())
}

pub fn safe_mmio_write32(phys: u64, val: u32) -> Result<(), String> {
    if !is_write_unlocked() {
        return Err(String::from(
            "Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)",
        ));
    }
    unsafe { idt::try_call_u64(helper_write32, phys, val as u64, 0, 0) }
        .map(|_| ())
        .map_err(|f| f.format_short())
}

pub fn safe_mem_read64(phys: u64) -> Result<u64, String> {
    unsafe { idt::try_call_u64(helper_read64, phys, 0, 0, 0) }.map_err(|f| f.format_short())
}

/// Reads an unaligned 1-, 2-, or 4-byte little-endian integer from normal physical memory using fault-trapped reads.
pub fn safe_mem_read_le(phys: u64, width: u8) -> Result<u64, String> {
    let aligned = phys & !7;
    let shift = ((phys & 7) * 8) as u32;
    let w_bytes = width as u64;
    let mask = match width {
        1 => 0xFFu64,
        2 => 0xFFFFu64,
        4 => 0xFFFF_FFFFu64,
        _ => return Err(String::from("width must be 1, 2, or 4")),
    };
    let lo = safe_mem_read64(aligned)?;
    if (phys & 7) + w_bytes <= 8 {
        Ok((lo >> shift) & mask)
    } else {
        let hi = safe_mem_read64(aligned.checked_add(8).ok_or("address overflow")?)?;
        Ok(((lo >> shift) | (hi << (64 - shift))) & mask)
    }
}

/// Allocates zeroed physically contiguous DMA memory for unlocked scripts (max 1 MiB/call, 8 MiB total).
pub fn alloc_script_dma(size: usize, align: usize) -> Result<u64, String> {
    const MAX_CALL: usize = 1024 * 1024;
    const MAX_TOTAL: usize = 8 * 1024 * 1024;
    static USED: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
    if !is_write_unlocked() {
        return Err(String::from(
            "DMA allocation requires Ring-0 unlock (press F8 or click Ring-0)",
        ));
    }
    if size == 0 || size > MAX_CALL {
        return Err(String::from("dma_alloc size must be 1..=1048576"));
    }
    let align = align.clamp(64, 4096);
    if !align.is_power_of_two() {
        return Err(String::from("dma_alloc align must be a power of two"));
    }
    let prev = USED.fetch_add(size, core::sync::atomic::Ordering::AcqRel);
    if prev.saturating_add(size) > MAX_TOTAL {
        USED.fetch_sub(size, core::sync::atomic::Ordering::AcqRel);
        return Err(String::from("dma_alloc exceeded 8 MiB cumulative budget"));
    }
    crate::mem::alloc_dma_zeroed(size, align).ok_or_else(|| {
        USED.fetch_sub(size, core::sync::atomic::Ordering::AcqRel);
        String::from("dma_alloc out of DMA memory")
    })
}

pub fn safe_mem_write64(phys: u64, val: u64) -> Result<(), String> {
    if !is_write_unlocked() {
        return Err(String::from(
            "Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)",
        ));
    }
    unsafe { idt::try_call_u64(helper_write64, phys, val, 0, 0) }
        .map(|_| ())
        .map_err(|f| f.format_short())
}

pub fn safe_rdmsr(msr: u32) -> Result<u64, String> {
    unsafe { idt::try_call_u64(helper_rdmsr, msr as u64, 0, 0, 0) }.map_err(|f| f.format_short())
}

pub fn safe_wrmsr(msr: u32, val: u64) -> Result<(), String> {
    if !is_write_unlocked() {
        return Err(String::from(
            "Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)",
        ));
    }
    unsafe { idt::try_call_u64(helper_wrmsr, msr as u64, val, 0, 0) }
        .map(|_| ())
        .map_err(|f| f.format_short())
}

pub fn safe_io_in(port: u16, width: u8) -> Result<u32, String> {
    unsafe { idt::try_call_u64(helper_io_in, port as u64, width as u64, 0, 0) }
        .map(|v| v as u32)
        .map_err(|f| f.format_short())
}

pub fn safe_io_out(port: u16, width: u8, val: u32) -> Result<(), String> {
    if !is_write_unlocked() {
        return Err(String::from(
            "Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)",
        ));
    }
    unsafe { idt::try_call_u64(helper_io_out, port as u64, width as u64, val as u64, 0) }
        .map(|_| ())
        .map_err(|f| f.format_short())
}

pub fn cpuid_read(leaf: u32, subleaf: u32) -> (u32, u32, u32, u32) {
    let r = __cpuid_count(leaf, subleaf);
    (r.eax, r.ebx, r.ecx, r.edx)
}

pub fn gpu_devices() -> Vec<GpuDeviceInfo> {
    unsafe { (*(&raw const GPU_DEVICES)).clone() }
}

pub fn primary_gpu_bars() -> Option<(u64, u64, u64)> {
    let gpus = gpu_devices();
    let g = gpus
        .iter()
        .find(|g| g.vendor == 0x10DE)
        .or_else(|| gpus.first())?;
    Some((g.bar0, g.bar1, g.bar3))
}

pub fn gpu_report() -> String {
    let gpus = gpu_devices();
    if gpus.is_empty() {
        return String::from("no PCI display/GPU devices detected");
    }
    let mut out = format!("GPUs ({}):\n", gpus.len());
    for g in &gpus {
        let vendor_name = match g.vendor {
            0x10DE => "NVIDIA",
            0x1002 => "AMD",
            0x8086 => "Intel",
            0x1234 => "QEMU Bochs VGA",
            _ => "Unknown",
        };
        out.push_str(&format!(
            "  {:02x}:{:02x}.{} {} {:04x}:{:04x} BAR0={:#x} (uc={}) BAR1={:#x} BAR3={:#x}\n",
            g.bus,
            g.dev,
            g.func,
            vendor_name,
            g.vendor,
            g.device,
            g.bar0,
            g.bar0_mapped_uc,
            g.bar1,
            g.bar3
        ));
        if g.vendor == 0x10DE && g.bar0 != 0 && g.bar0_mapped_uc {
            let boot0 = safe_mmio_read32(g.bar0);
            let pmc_en = safe_mmio_read32(g.bar0 + 0x0200);
            let therm = safe_mmio_read32(g.bar0 + 0x0002_0400);
            let pfb_cstatus = safe_mmio_read32(g.bar0 + 0x0010_020C);
            let pfb_local = safe_mmio_read32(g.bar0 + 0x0010_0CE0);
            let pmu_ctl = safe_mmio_read32(g.bar0 + 0x0010_A100);
            let gsp_ctl = safe_mmio_read32(g.bar0 + 0x0011_0100);
            let sec2_ctl = safe_mmio_read32(g.bar0 + 0x0084_0100);
            let fecs_ctl = safe_mmio_read32(g.bar0 + 0x0040_9100);
            let mut fw_dir: Option<&'static str> = None;
            if let Ok(b0) = boot0 {
                let chip_id = (b0 >> 20) & 0x1FF;
                let rev = b0 & 0xFF;
                let chip_name = match chip_id {
                    0x162 => { fw_dir = Some("tu102"); "TU102 (Turing)" }
                    0x164 => { fw_dir = Some("tu104"); "TU104 (Turing)" }
                    0x166 => { fw_dir = Some("tu106"); "TU106 (Turing)" }
                    0x167 => { fw_dir = Some("tu116"); "TU116 (Turing)" }
                    0x168 => { fw_dir = Some("tu117"); "TU117 (Turing)" }
                    0x172 => { fw_dir = Some("ga102"); "GA102 (Ampere)" }
                    0x174 => { fw_dir = Some("ga104"); "GA104 (Ampere)" }
                    0x176 => { fw_dir = Some("ga106"); "GA106 (Ampere)" }
                    0x192 => { fw_dir = Some("ad102"); "AD102 (Ada)" }
                    _ => "NVIDIA GPU",
                };
                out.push_str(&format!(
                    "    NV_PMC_BOOT_0={:#010x} ({} chip={:#x} rev={:#x}) PMC_ENABLE={:#010x}\n",
                    b0,
                    chip_name,
                    chip_id,
                    rev,
                    pmc_en.unwrap_or(0)
                ));
            }
            if let Ok(th) = therm {
                let lo = th & 0xFF;
                let hi = (th >> 8) & 0xFF;
                let temp_c = if (20..=115).contains(&lo) { lo } else { hi };
                let cstatus = pfb_cstatus.unwrap_or(0);
                // On Turing+, NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE encodes VRAM size = (mag << scale) MiB
                let local_r = pfb_local.unwrap_or(0);
                let l_scale = local_r & 0xF;
                let l_mag = (local_r >> 4) & 0x3F;
                let vram_mib = if l_mag > 0 && l_scale <= 16 {
                    (l_mag as u64) << (l_scale as u64)
                } else {
                    (cstatus >> 20) as u64
                };
                out.push_str(&format!(
                    "    NV_THERM={:#010x} ({} C) | VRAM~{} MiB (PFB_CSTATUS={:#010x} LOCAL_MEM={:#010x})\n",
                    th, temp_c, vram_mib, cstatus, local_r
                ));
            }
            out.push_str(&format!(
                "    Falcons CPUCTL: PMU={:#010x} GSP={:#010x} SEC2={:#010x} FECS={:#010x}\n",
                pmu_ctl.unwrap_or(0),
                gsp_ctl.unwrap_or(0),
                sec2_ctl.unwrap_or(0),
                fecs_ctl.unwrap_or(0)
            ));
            if let Some(sub) = fw_dir {
                let path = format!("/usr/lib/firmware/nvidia/{}", sub);
                if let Ok(entries) = crate::ext4::list_dir(&path) {
                    let names: Vec<String> = entries.into_iter().take(12).map(|e| e.name).collect();
                    out.push_str(&format!(
                        "    SSD Firmware ({}): [{}]\n",
                        path,
                        names.join(", ")
                    ));
                }
            }
        }
    }
    out
}

// ============================================================================
// Built-in Ring-0 x86_64 Mini-Assembler & Hex Machine-Code Executor
// ============================================================================

fn parse_reg64(s: &str) -> Option<(u8, bool)> {
    // Returns (reg_num 0..15, is_64bit)
    match s.trim().to_ascii_lowercase().as_str() {
        "rax" => Some((0, true)),
        "rcx" => Some((1, true)),
        "rdx" => Some((2, true)),
        "rbx" => Some((3, true)),
        "rsp" => Some((4, true)),
        "rbp" => Some((5, true)),
        "rsi" => Some((6, true)),
        "rdi" => Some((7, true)),
        "r8" => Some((8, true)),
        "r9" => Some((9, true)),
        "r10" => Some((10, true)),
        "r11" => Some((11, true)),
        "r12" => Some((12, true)),
        "r13" => Some((13, true)),
        "r14" => Some((14, true)),
        "r15" => Some((15, true)),
        "eax" => Some((0, false)),
        "ecx" => Some((1, false)),
        "edx" => Some((2, false)),
        "ebx" => Some((3, false)),
        "esp" => Some((4, false)),
        "ebp" => Some((5, false)),
        "esi" => Some((6, false)),
        "edi" => Some((7, false)),
        "r8d" => Some((8, false)),
        "r9d" => Some((9, false)),
        "r10d" => Some((10, false)),
        "r11d" => Some((11, false)),
        "r12d" => Some((12, false)),
        "r13d" => Some((13, false)),
        "r14d" => Some((14, false)),
        "r15d" => Some((15, false)),
        _ => None,
    }
}

fn parse_imm_u64(s: &str) -> Option<u64> {
    let t = s.trim();
    if let Some(neg) = t.strip_prefix('-') {
        let v = parse_imm_u64(neg)?;
        return Some(v.wrapping_neg());
    }
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(&h.replace('_', ""), 16).ok()
    } else if let Some(b) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        u64::from_str_radix(&b.replace('_', ""), 2).ok()
    } else {
        t.replace('_', "").parse::<u64>().ok()
    }
}

fn parse_mem_reg(s: &str) -> Option<u8> {
    let t = s.trim();
    let inner = t.strip_prefix('[')?.strip_suffix(']')?.trim();
    let (r, is64) = parse_reg64(inner)?;
    if is64 { Some(r) } else { None }
}

fn emit_rex(out: &mut Vec<u8>, w: bool, r: u8, b: u8) {
    let byte = 0x40
        | if w { 0x08 } else { 0 }
        | if r >= 8 { 0x04 } else { 0 }
        | if b >= 8 { 0x01 } else { 0 };
    if byte != 0x40 {
        out.push(byte);
    }
}

fn emit_modrm_mem(out: &mut Vec<u8>, reg: u8, base: u8) {
    let r = reg & 7;
    let b = base & 7;
    if b == 5 {
        // [rbp] / [r13] requires disp8=0
        out.push(0x40 | (r << 3) | b);
        out.push(0);
    } else if b == 4 {
        // [rsp] / [r12] requires SIB 0x24
        out.push((r << 3) | 4);
        out.push(0x24);
    } else {
        out.push((r << 3) | b);
    }
}

fn try_parse_pure_hex(src: &str) -> Option<Vec<u8>> {
    let trimmed = src.trim();
    let body = trimmed
        .strip_prefix("hex:")
        .or_else(|| trimmed.strip_prefix("HEX:"))
        .unwrap_or(trimmed)
        .trim();
    let is_bracketed = body.starts_with('[') && body.ends_with(']');
    let inner = if is_bracketed {
        &body[1..body.len() - 1]
    } else {
        body
    };
    let mut bytes = Vec::new();
    for tok in inner.split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';') {
        let t = tok.trim_matches(|c| c == '"' || c == '\'');
        if t.is_empty() {
            continue;
        }
        if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
            if hex.is_empty() || hex.len() > 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return None;
            }
            bytes.push(u8::from_str_radix(hex, 16).ok()?);
        } else if is_bracketed && t.bytes().all(|b| b.is_ascii_digit()) {
            let v: u16 = t.parse().ok()?;
            if v > 255 {
                return None;
            }
            bytes.push(v as u8);
        } else if t.len() == 2 && t.bytes().all(|b| b.is_ascii_hexdigit()) {
            bytes.push(u8::from_str_radix(t, 16).ok()?);
        } else {
            return None;
        }
    }
    if bytes.is_empty() { None } else { Some(bytes) }
}

pub fn assemble_x86_64(source: &str) -> Result<Vec<u8>, String> {
    if let Some(mut raw) = try_parse_pure_hex(source) {
        // Ensure bare-metal snippets without a trailing `ret` return cleanly instead of running into zeros.
        if raw.last().copied() != Some(0xC3) {
            raw.push(0xC3);
        }
        return Ok(raw);
    }
    let mut out = Vec::new();
    let mut labels: Vec<(String, usize)> = Vec::new();
    let mut fixups: Vec<(usize, String)> = Vec::new();

    for (line_no, raw_line) in source.lines().enumerate() {
        let no_comment = raw_line
            .split("//")
            .next()
            .unwrap_or("")
            .split('#')
            .next()
            .unwrap_or("");
        // Allow `;` to separate multiple instructions on one line (e.g. `rdtsc; shl rdx, 32; or rax, rdx; ret`).
        for stmt in no_comment.split(';') {
            let line = stmt.trim();
            if line.is_empty() {
                continue;
            }
            let line = if let Some((lbl, rest)) = line.split_once(':') {
                labels.push((String::from(lbl.trim()), out.len()));
                rest.trim()
            } else {
                line
            };
            if line.is_empty() {
                continue;
            }

            let (op_raw, args_raw) = match line.find(|c: char| c.is_ascii_whitespace()) {
                Some(i) => (&line[..i], line[i..].trim()),
                None => (line, ""),
            };
            let op = op_raw.to_ascii_lowercase();
            let args: Vec<&str> = if args_raw.is_empty() {
                Vec::new()
            } else {
                args_raw.split(',').map(str::trim).collect()
            };

            match op.as_str() {
                "nop" => out.push(0x90),
                "ret" | "retn" => out.push(0xC3),
                "ud2" => out.extend_from_slice(&[0x0F, 0x0B]),
                "cli" => out.push(0xFA),
                "sti" => out.push(0xFB),
                "hlt" => out.push(0xF4),
                "cqo" => out.extend_from_slice(&[0x48, 0x99]),
                "cdq" => out.push(0x99),
                "rdtsc" => out.extend_from_slice(&[0x0F, 0x31]),
                "rdtscp" => out.extend_from_slice(&[0x0F, 0x01, 0xF9]),
                "rdmsr" => out.extend_from_slice(&[0x0F, 0x32]),
                "wrmsr" => out.extend_from_slice(&[0x0F, 0x30]),
                "cpuid" => out.extend_from_slice(&[0x0F, 0xA2]),
                "endbr64" => out.extend_from_slice(&[0xF3, 0x0F, 0x1E, 0xFA]),
                "mfence" => out.extend_from_slice(&[0x0F, 0xAE, 0xF0]),
                "lfence" => out.extend_from_slice(&[0x0F, 0xAE, 0xE8]),
                "sfence" => out.extend_from_slice(&[0x0F, 0xAE, 0xF8]),
                "pause" => out.extend_from_slice(&[0xF3, 0x90]),
                "int" if args.len() == 1 => {
                    let v = parse_imm_u64(args[0])
                        .ok_or_else(|| format!("line {}: bad int vector '{}'", line_no + 1, args[0]))?;
                    out.push(0xCD);
                    out.push(v as u8);
                }
                "div" | "idiv" if args.len() == 1 => {
                    let (r, w) = parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad {} reg", line_no + 1, op))?;
                    let ext = if op == "div" { 6u8 } else { 7u8 };
                    emit_rex(&mut out, w, 0, r);
                    out.push(0xF7);
                    out.push(0xC0 | (ext << 3) | (r & 7));
                }
                "db" => {
                    for a in &args {
                        let v = parse_imm_u64(a)
                            .ok_or_else(|| format!("line {}: bad db byte '{}'", line_no + 1, a))?;
                        out.push(v as u8);
                    }
                }
                "push" if args.len() == 1 => {
                    let (r, _) = parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad push reg", line_no + 1))?;
                    if r >= 8 {
                        out.push(0x41);
                    }
                    out.push(0x50 + (r & 7));
                }
                "pop" if args.len() == 1 => {
                    let (r, _) = parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad pop reg", line_no + 1))?;
                    if r >= 8 {
                        out.push(0x41);
                    }
                    out.push(0x58 + (r & 7));
                }
                "inc" | "dec" | "neg" | "not" if args.len() == 1 => {
                    let (r, w) = parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad reg", line_no + 1))?;
                    emit_rex(&mut out, w, 0, r);
                    match op.as_str() {
                        "inc" => {
                            out.push(0xFF);
                            out.push(0xC0 | (r & 7));
                        }
                        "dec" => {
                            out.push(0xFF);
                            out.push(0xC8 | (r & 7));
                        }
                        "not" => {
                            out.push(0xF7);
                            out.push(0xD0 | (r & 7));
                        }
                        "neg" => {
                            out.push(0xF7);
                            out.push(0xD8 | (r & 7));
                        }
                        _ => unreachable!(),
                    }
                }
                "mov" if args.len() == 2 => {
                    if let (Some((dst, dw)), Some((src, _))) =
                        (parse_reg64(args[0]), parse_reg64(args[1]))
                    {
                        emit_rex(&mut out, dw, src, dst);
                        out.push(0x89);
                        out.push(0xC0 | ((src & 7) << 3) | (dst & 7));
                    } else if let (Some((dst, dw)), Some(imm)) =
                        (parse_reg64(args[0]), parse_imm_u64(args[1]))
                    {
                        if dw {
                            emit_rex(&mut out, true, 0, dst);
                            out.push(0xB8 + (dst & 7));
                            out.extend_from_slice(&imm.to_le_bytes());
                        } else {
                            emit_rex(&mut out, false, 0, dst);
                            out.push(0xB8 + (dst & 7));
                            out.extend_from_slice(&(imm as u32).to_le_bytes());
                        }
                    } else if let (Some((dst, dw)), Some(base)) =
                        (parse_reg64(args[0]), parse_mem_reg(args[1]))
                    {
                        emit_rex(&mut out, dw, dst, base);
                        out.push(0x8B);
                        emit_modrm_mem(&mut out, dst, base);
                    } else if let (Some(base), Some((src, sw))) =
                        (parse_mem_reg(args[0]), parse_reg64(args[1]))
                    {
                        emit_rex(&mut out, sw, src, base);
                        out.push(0x89);
                        emit_modrm_mem(&mut out, src, base);
                    } else {
                        return Err(format!("line {}: unsupported mov '{}'", line_no + 1, line));
                    }
                }
                "add" | "sub" | "xor" | "and" | "or" | "cmp" if args.len() == 2 => {
                    let (dst, dw) = parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad dst reg", line_no + 1))?;
                    if let Some((src, _)) = parse_reg64(args[1]) {
                        let opcode = match op.as_str() {
                            "add" => 0x01,
                            "or" => 0x09,
                            "and" => 0x21,
                            "sub" => 0x29,
                            "xor" => 0x31,
                            "cmp" => 0x39,
                            _ => unreachable!(),
                        };
                        emit_rex(&mut out, dw, src, dst);
                        out.push(opcode);
                        out.push(0xC0 | ((src & 7) << 3) | (dst & 7));
                    } else if let Some(imm) = parse_imm_u64(args[1]) {
                        let ext = match op.as_str() {
                            "add" => 0u8,
                            "or" => 1,
                            "and" => 4,
                            "sub" => 5,
                            "xor" => 6,
                            "cmp" => 7,
                            _ => unreachable!(),
                        };
                        emit_rex(&mut out, dw, 0, dst);
                        out.push(0x81);
                        out.push(0xC0 | (ext << 3) | (dst & 7));
                        out.extend_from_slice(&(imm as i32).to_le_bytes());
                    } else {
                        return Err(format!("line {}: bad operand '{}'", line_no + 1, args[1]));
                    }
                }
                "imul" if args.len() == 2 => {
                    let (dst, dw) = parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad imul dst", line_no + 1))?;
                    let (src, _) = parse_reg64(args[1])
                        .ok_or_else(|| format!("line {}: bad imul src", line_no + 1))?;
                    emit_rex(&mut out, dw, dst, src);
                    out.extend_from_slice(&[0x0F, 0xAF]);
                    out.push(0xC0 | ((dst & 7) << 3) | (src & 7));
                }
                "shl" | "shr" if args.len() == 2 => {
                    let (dst, dw) = parse_reg64(args[0])
                        .ok_or_else(|| format!("line {}: bad shift dst", line_no + 1))?;
                    let imm = parse_imm_u64(args[1])
                        .ok_or_else(|| format!("line {}: bad shift imm", line_no + 1))?;
                    let ext = if op == "shl" { 4u8 } else { 5u8 };
                    emit_rex(&mut out, dw, 0, dst);
                    out.push(0xC1);
                    out.push(0xC0 | (ext << 3) | (dst & 7));
                    out.push(imm as u8);
                }
                "jmp" | "je" | "jz" | "jne" | "jnz" | "jl" | "jle" | "jg" | "jge"
                    if args.len() == 1 =>
                {
                    match op.as_str() {
                        "jmp" => out.push(0xE9),
                        "je" | "jz" => out.extend_from_slice(&[0x0F, 0x84]),
                        "jne" | "jnz" => out.extend_from_slice(&[0x0F, 0x85]),
                        "jl" => out.extend_from_slice(&[0x0F, 0x8C]),
                        "jge" => out.extend_from_slice(&[0x0F, 0x8D]),
                        "jle" => out.extend_from_slice(&[0x0F, 0x8E]),
                        "jg" => out.extend_from_slice(&[0x0F, 0x8F]),
                        _ => unreachable!(),
                    }
                    let patch_at = out.len();
                    out.extend_from_slice(&0i32.to_le_bytes());
                    fixups.push((patch_at, String::from(args[0])));
                }
                _ => {
                    return Err(format!("line {}: unsupported instruction '{}'", line_no + 1, line));
                }
            }
        }
    }

    for (patch_at, target) in fixups {
        let Some((_, dest)) = labels.iter().find(|(n, _)| n == &target) else {
            return Err(format!("undefined label '{}'", target));
        };
        let rel = (*dest as isize) - ((patch_at + 4) as isize);
        let bytes = (rel as i32).to_le_bytes();
        out[patch_at..patch_at + 4].copy_from_slice(&bytes);
    }

    if out.is_empty() {
        return Err(String::from("empty assembly program"));
    }
    if out.last().copied() != Some(0xC3) {
        out.push(0xC3);
    }
    Ok(out)
}

/// Assembles and executes native Ring-0 x86_64 code in `JIT_CODE_ARENA` under IDT fault trapping.
/// Returns `(rax_result, elapsed_ns, machine_code_bytes)`.
pub fn exec_x86(
    code: &str,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) -> Result<(u64, u64, usize), String> {
    if !is_write_unlocked() {
        return Err(String::from(
            "Ring-0 native execution is LOCKED (use exec_sandbox for hardware-isolated Ring-3 W^X execution without unlocking, or press F8 in CranOS UI to authorize Ring-0)",
        ));
    }
    let arena = jit_arena_phys();
    if arena == 0 {
        return Err(String::from("JIT_CODE_ARENA not allocated"));
    }
    let bytes = assemble_x86_64(code)?;
    if bytes.len() > JIT_ARENA_SIZE - 16 {
        return Err(String::from("assembled code exceeds 256 KiB JIT_CODE_ARENA"));
    }
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), arena as *mut u8, bytes.len());
    }
    let func: extern "sysv64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { core::mem::transmute(arena as usize) };
    let t0 = cpu::now_nanos();
    let res = unsafe { idt::try_call_u64(func, a0, a1, a2, a3) };
    let elapsed_ns = cpu::now_nanos().saturating_sub(t0);
    match res {
        Ok(rax) => Ok((rax, elapsed_ns, bytes.len())),
        Err(fault) => Err(format!("CPU fault trapped safely: {}", fault.format_short())),
    }
}
