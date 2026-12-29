use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::process::is_device_range;

use super::{gpu, jit};
use crate::cpu;
use crate::kprintln;
use crate::mem;

pub(super) const JIT_ARENA_SIZE: usize = 256 * 1024;

static RING0_WRITE_UNLOCKED: AtomicBool = AtomicBool::new(false);
static PML4_PHYS: AtomicU64 = AtomicU64::new(0);
static JIT_ARENA_PHYS: AtomicU64 = AtomicU64::new(0);
static MMIO_MAP_LOCK: crate::sync::SpinMutex<()> = crate::sync::SpinMutex::new(());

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

/// Allocates zeroed physically contiguous DMA memory for unlocked scripts (max 1 MiB/call, 8 MiB total).
pub fn alloc_script_dma(size: usize, align: usize) -> Result<u64, String> {
    const MAX_CALL: usize = 1024 * 1024;
    const MAX_TOTAL: usize = 8 * 1024 * 1024;
    static USED: AtomicUsize = AtomicUsize::new(0);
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
    let prev = USED.fetch_add(size, Ordering::AcqRel);
    if prev.saturating_add(size) > MAX_TOTAL {
        USED.fetch_sub(size, Ordering::AcqRel);
        return Err(String::from("dma_alloc exceeded 8 MiB cumulative budget"));
    }
    mem::alloc_dma_zeroed(size, align).ok_or_else(|| {
        USED.fetch_sub(size, Ordering::AcqRel);
        String::from("dma_alloc out of DMA memory")
    })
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

    gpu::discover_gpus();
    jit::self_test_fault_trampoline();
}
