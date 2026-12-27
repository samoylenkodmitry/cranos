//! Ring-0 bare-metal workbench: fault-trapped MMIO/RAM/MSR/PCI/IO access,
//! NVIDIA/PCIe GPU BAR0 mapping & live register inspection, executable 256 KiB
//! `JIT_CODE_ARENA` with a built-in x86_64 mini-assembler, and `F8` write-lock gate.

use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::arch::x86_64::__cpuid_count;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

use cranos_runtime::kernel_audio_acpi_native_hotpath::write_ring0_fault_err_into;
use cranos_runtime::kernel_services_hotpath::{
    Ring0GpuReportEntry, Ring0NvidiaRegs, X86AsmScratch, assemble_x86_64_into,
    write_ring0_gpu_report_into,
};
use cranos_runtime::process::is_device_range;

use crate::cpu;
use crate::idt;
use crate::kprintln;
use crate::mem;
pub(crate) use crate::pci::pci_read32;
use crate::serial::{inb, outb};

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

static GPU_DEVICES: OnceLock<Vec<GpuDeviceInfo>> = OnceLock::new();

#[inline]
unsafe fn outl(port: u16, val: u32) {
    unsafe {
        asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags))
    };
}

#[inline]
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    unsafe {
        asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags))
    };
    val
}

#[inline]
unsafe fn outw(port: u16, val: u16) {
    unsafe {
        asm!("out dx, ax", in("dx") port, in("ax") val, options(nomem, nostack, preserves_flags))
    };
}

#[inline]
unsafe fn inw(port: u16) -> u16 {
    let val: u16;
    unsafe {
        asm!("in ax, dx", in("dx") port, out("ax") val, options(nomem, nostack, preserves_flags))
    };
    val
}

pub(crate) fn pci_enable_bus_master(bus: u8, dev: u8, func: u8) {
    let cur = pci_read32(bus, dev, func, 0x04);
    let want = cur | 0x0000_0006; // Memory Space + Bus Master Enable
    if want != cur {
        crate::pci::pci_write32(bus, dev, func, 0x04, want);
    }
}

pub fn pci_write32(bus: u8, dev: u8, func: u8, offset: u8, val: u32) -> Result<(), &'static str> {
    if !is_write_unlocked() {
        return Err("Ring-0 writes are LOCKED (press F8 or click Ring-0 to unlock)");
    }
    crate::pci::pci_write32(bus, dev, func, offset, val);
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
pub fn pci_write32_ext(
    bus: u8,
    dev: u8,
    func: u8,
    offset: u16,
    val: u32,
) -> Result<(), &'static str> {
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
    if size == 0 || size > (64 << 20) {
        return Err("MMIO map size must be 1..=64 MiB");
    }
    if !is_device_range(phys, size) {
        return Err("no device address");
    }
    if !cpu::set_identity_range_cache_attr(pml4, phys, size, cpu::PAT_UC_BITS) {
        return Err("no memory for the page tables");
    }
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
    let mut gpus = Vec::with_capacity(2);
    for d in crate::pci::devices() {
        if d.class == 0x03 {
            let bar0 = read_pci_bar(d.bus, d.dev, d.func, 0x10);
            let bar1 = read_pci_bar(d.bus, d.dev, d.func, 0x14);
            let bar3 = read_pci_bar(d.bus, d.dev, d.func, 0x1C);
            let mut mapped = false;
            // Only auto-map dedicated MMIO BAR0 (NVIDIA 0x10DE / AMD 0x1002); skip legacy
            // VGA BAR0s that alias the PAT-WC GOP linear framebuffer (e.g. QEMU 1234:1111).
            if matches!(d.vendor, 0x10DE | 0x1002) {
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
    let _ = GPU_DEVICES.set(gpus);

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
    let mut asm_buf = Vec::with_capacity(16);
    let mut asm_scratch = X86AsmScratch::new();
    let arr_ok = assemble_x86_64_into("[0x0f, 0x31]", &mut asm_buf, &mut asm_scratch).is_ok()
        && asm_buf.as_slice() == [0x0F, 0x31, 0xC3];
    let asm_ok = assemble_x86_64_into(
        "rdtsc; shl rdx, 32; or rax, rdx",
        &mut asm_buf,
        &mut asm_scratch,
    )
    .is_ok()
        && asm_buf.last().copied() == Some(0xC3)
        && asm_buf.starts_with(&[0x0F, 0x31]);

    match (res_ok, res_fault, arr_ok, asm_ok) {
        (Ok(42), Err(f), true, true) if f.vector == 6 => {
            kprintln!(
                "[ring0] Fault-trapping JIT trampoline verified (exec=42, caught #UD @ {:#x}, arr+asm ok)",
                f.rip
            );
        }
        other => {
            kprintln!(
                "[ring0] WARNING: fault trampoline self-test unexpected: {:?}",
                other
            );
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
    GPU_DEVICES.get().cloned().unwrap_or_default()
}

pub fn primary_gpu_bars() -> Option<(u64, u64, u64)> {
    let gpus = GPU_DEVICES.get()?;
    let g = gpus
        .iter()
        .find(|g| g.vendor == 0x10DE)
        .or_else(|| gpus.first())?;
    Some((g.bar0, g.bar1, g.bar3))
}

pub fn gpu_report() -> String {
    let gpus = GPU_DEVICES.get().map_or(&[][..], Vec::as_slice);
    if gpus.is_empty() {
        return String::from("no PCI display/GPU devices detected");
    }
    let image = crate::svm::GRAPHICS_IMAGE;
    let mut fw_lists: Vec<Option<Vec<String>>> = Vec::with_capacity(gpus.len());
    let mut nv_regs: Vec<Option<Ring0NvidiaRegs>> = Vec::with_capacity(gpus.len());
    for g in gpus {
        if g.vendor == 0x10DE && g.bar0 != 0 && g.bar0_mapped_uc {
            let boot0 = safe_mmio_read32(g.bar0).ok();
            let pmc_en = safe_mmio_read32(g.bar0 + 0x0200).unwrap_or(0);
            let therm = safe_mmio_read32(g.bar0 + 0x0002_0400).ok();
            let pfb_cstatus = safe_mmio_read32(g.bar0 + 0x0010_020C).unwrap_or(0);
            let pfb_local = safe_mmio_read32(g.bar0 + 0x0010_0CE0).unwrap_or(0);
            let pmu_ctl = safe_mmio_read32(g.bar0 + 0x0010_A100).unwrap_or(0);
            let gsp_ctl = safe_mmio_read32(g.bar0 + 0x0011_0100).unwrap_or(0);
            let sec2_ctl = safe_mmio_read32(g.bar0 + 0x0084_0100).unwrap_or(0);
            let fecs_ctl = safe_mmio_read32(g.bar0 + 0x0040_9100).unwrap_or(0);
            nv_regs.push(Some(Ring0NvidiaRegs {
                boot0,
                pmc_en,
                therm,
                pfb_cstatus,
                pfb_local,
                pmu_ctl,
                gsp_ctl,
                sec2_ctl,
                fecs_ctl,
            }));
            fw_lists.push(crate::ext4::container_folder(
                image,
                "usr/lib/firmware/nvidia",
            ));
        } else {
            nv_regs.push(None);
            fw_lists.push(None);
        }
    }
    let mut entries = Vec::with_capacity(gpus.len());
    for ((g, nv), fw) in gpus.iter().zip(nv_regs.iter()).zip(fw_lists.iter()) {
        entries.push(Ring0GpuReportEntry {
            bus: g.bus,
            dev: g.dev,
            func: g.func,
            vendor: g.vendor,
            device: g.device,
            bar0: g.bar0,
            bar1: g.bar1,
            bar3: g.bar3,
            bar0_mapped_uc: g.bar0_mapped_uc,
            nvidia: *nv,
            firmware: fw.as_deref().map(|v| (image, v)),
        });
    }
    let mut out = String::with_capacity(128 + gpus.len() * 320);
    write_ring0_gpu_report_into(&entries, &mut out);
    out
}

// ============================================================================
// Built-in Ring-0 x86_64 Mini-Assembler & Hex Machine-Code Executor
// ============================================================================

pub fn assemble_x86_64(source: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(64);
    let mut scratch = X86AsmScratch::new();
    assemble_x86_64_into(source, &mut out, &mut scratch)?;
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
        return Err(String::from(
            "assembled code exceeds 256 KiB JIT_CODE_ARENA",
        ));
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
        Err(fault) => {
            let short = fault.format_short();
            let mut msg = String::with_capacity(26 + short.len());
            write_ring0_fault_err_into(&mut msg, &short);
            Err(msg)
        }
    }
}
