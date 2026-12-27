//! Bare-metal warm kernel handoff (`kexec`-style CranOS-to-CranOS reboot skipping BIOS/UEFI POST).
//!
//! Lifecycle:
//! 1. At kernel entry (`main.rs` + `kernel_main`), snapshots the immutable UEFI `BootInfo` /
//!    `BootInfoV2`, physical memory map, GOP framebuffer, ACPI RSDP, SMBIOS, UEFI boot entries,
//!    and PCI root bus list before any runtime mutation.
//! 2. On `POST /boot/warm-reboot`, asynchronously loads the target `cranos-kernel` ELF from ESP
//!    (Slot B candidate, Stable bank, or explicit path), verifies SHA-256 and physical placement
//!    via [`cranos_runtime::warm_handoff::plan_warm_handoff`], builds fresh `< 4 GiB` page tables
//!    and a clean `BootInfoV2` + updated `MemoryRegion` table, and (for Slot B trials) durably
//!    decrements one try on ESP before answering HTTP 200.
//! 3. After a 200 ms TCP flush window, quiesces all DMA/interrupt devices (`wifi`, `net`, `hda`,
//!    `nvgpu`, `iommu`, `svm`, `xhci`, `ahci`, `nvme`), parks all AP cores into Wait-for-SIPI via
//!    `INIT` IPI, stops BSP's LAPIC timer, moves the live `BoardKey` into the outgoing `BootInfoV2`,
//!    and jumps to an identity-mapped trampoline page with interrupts disabled to copy segments,
//!    zero BSS, switch `CR3` + `RSP`, and enter the new kernel's `_start`.

use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::x86_64::__cpuid;
use core::arch::{asm, global_asm};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

use cranos_boot_info::board_key::BoardKey;
use cranos_boot_info::slots::{
    BootInfoV2, BootUpdate, FirmwareExit, FirmwareRandom, HibernateLocation, LoaderTiming,
};
use cranos_boot_info::{
    BOOT_INFO_MAGIC, BootInfo, FramebufferInfo, KERNEL_STACK_PAGES, KERNEL_STACK_TOP, MemoryKind,
    MemoryRegion, PixelFormat, UefiBootEntry,
};
use cranos_runtime::kernel_boot_s3_search_hotpath::{
    StackSha256Hex, plan_handoff_meta_pt_layout, write_warm_oom_error_into,
    write_warm_trampoline_size_error_into,
};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    effective_trial_watchdog_secs, format_warm_handoff_error_string, usable_ram_bytes_and_max_phys,
};
use cranos_runtime::warm_handoff::{
    CopyDirection, DEFAULT_MIN_DEST_PHYS, HandoffConstraints, MAX_LOAD_SEGMENTS, PAGE_SIZE,
    PhysRange, WarmHandoffPlan, WarmHandoffScratch, plan_warm_handoff_into,
    reserve_regions_in_memory_map_into, validate_elf_image,
};
use cranos_runtime::xapian_hwid_hotpath::{
    WarmHandoffArmedView, WarmHandoffDryRunView, WarmHandoffStatusView,
    write_warm_handoff_armed_json, write_warm_handoff_dry_run_json, write_warm_handoff_error_json,
    write_warm_handoff_status_json,
};

use crate::boot_slots::{self, WarmTarget};
use crate::net::HttpClient;
use crate::sync::SpinMutex;
use crate::{
    cpu, fat32, hw_watchdog, iommu, kprintln, mem, net, nvgpu, nvme, pal, serial, smp, store_key,
    svm, xhci,
};

const MAX_BOOT_REGIONS: usize = 1024;
const MAX_BOOT_ENTRIES: usize = 32;
const HANDOFF_FLUSH_DELAY_NS: u64 = 200_000_000;
const TRAMPOLINE_ARGS_OFFSET: usize = 0x800;
const TRAMPOLINE_CODE_MAX: usize = TRAMPOLINE_ARGS_OFFSET;

const PTE_PRESENT: u64 = 1 << 0;
const PTE_WRITABLE: u64 = 1 << 1;
const PTE_HUGE: u64 = 1 << 7;
const PTE_ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

global_asm!(
    r#"
.section .text.warm_trampoline,"ax",@progbits
.balign 16
.globl __cranos_warm_handoff_trampoline_start
.globl __cranos_warm_handoff_trampoline_end
__cranos_warm_handoff_trampoline_start:
    cli
    cld
    mov r12, rdi

    # 1. Execute overlap-safe CopyOps (Forward qword+byte or Backward byte-by-byte)
    mov r13, qword ptr [r12 + 72]
    lea r14, [r12 + 88]
1:
    test r13, r13
    jz 4f
    mov rsi, qword ptr [r14 + 0]
    mov rdi, qword ptr [r14 + 8]
    mov rcx, qword ptr [r14 + 16]
    mov rax, qword ptr [r14 + 24]
    test rcx, rcx
    jz 3f
    test rax, rax
    jnz 2f
    cld
    mov rdx, rcx
    shr rcx, 3
    rep movsq
    mov rcx, rdx
    and rcx, 7
    rep movsb
    jmp 3f
2:
    lea rsi, [rsi + rcx - 1]
    lea rdi, [rdi + rcx - 1]
    std
    rep movsb
    cld
3:
    add r14, 32
    dec r13
    jmp 1b

4:
    # 2. Execute ZeroOps (BSS zero-fill) strictly after all CopyOps finish
    mov r13, qword ptr [r12 + 80]
    lea r14, [r12 + 1112]
    xor eax, eax
    cld
5:
    test r13, r13
    jz 6f
    mov rdi, qword ptr [r14 + 0]
    mov rcx, qword ptr [r14 + 8]
    test rcx, rcx
    jz 7f
    mov rdx, rcx
    shr rcx, 3
    rep stosq
    mov rcx, rdx
    and rcx, 7
    rep stosb
7:
    add r14, 16
    dec r13
    jmp 5b

6:
    # 3. Switch CR3 to the new kernel's page tables (trampoline page is identity-mapped in both)
    mov rax, qword ptr [r12 + 0]
    mov cr3, rax

    # 4. Pivot to the new 1 MiB higher-half kernel stack (16n+8 aligned for SysV entry)
    mov rsp, qword ptr [r12 + 8]
    xor rbp, rbp

    # 5. Load exact cranos-boot SysV entry registers and jump directly to _start
    mov rdi, qword ptr [r12 + 24]
    mov rsi, qword ptr [r12 + 32]
    mov rdx, qword ptr [r12 + 40]
    mov rcx, qword ptr [r12 + 48]
    mov r8,  qword ptr [r12 + 56]
    mov r9,  qword ptr [r12 + 64]
    mov rax, qword ptr [r12 + 16]
    jmp rax
__cranos_warm_handoff_trampoline_end:
"#
);

unsafe extern "C" {
    static __cranos_warm_handoff_trampoline_start: u8;
    static __cranos_warm_handoff_trampoline_end: u8;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TrampolineCopyOp {
    src: u64,
    dst: u64,
    len: u64,
    backward: u64,
}

impl TrampolineCopyOp {
    const ZERO: Self = Self {
        src: 0,
        dst: 0,
        len: 0,
        backward: 0,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TrampolineZeroOp {
    dst: u64,
    len: u64,
}

impl TrampolineZeroOp {
    const ZERO: Self = Self { dst: 0, len: 0 };
}

#[repr(C)]
struct TrampolineArgs {
    new_cr3: u64,
    new_stack_top: u64,
    entry_virt: u64,
    boot_info_phys: u64,
    timing_tag: u64,
    loader_tsc: u64,
    exit_tsc: u64,
    pci_tag: u64,
    pci_roots: u64,
    copy_count: u64,
    zero_count: u64,
    copy_ops: [TrampolineCopyOp; MAX_LOAD_SEGMENTS],
    zero_ops: [TrampolineZeroOp; MAX_LOAD_SEGMENTS],
}

const _: () = {
    assert!(core::mem::offset_of!(TrampolineArgs, new_cr3) == 0);
    assert!(core::mem::offset_of!(TrampolineArgs, new_stack_top) == 8);
    assert!(core::mem::offset_of!(TrampolineArgs, entry_virt) == 16);
    assert!(core::mem::offset_of!(TrampolineArgs, boot_info_phys) == 24);
    assert!(core::mem::offset_of!(TrampolineArgs, timing_tag) == 32);
    assert!(core::mem::offset_of!(TrampolineArgs, loader_tsc) == 40);
    assert!(core::mem::offset_of!(TrampolineArgs, exit_tsc) == 48);
    assert!(core::mem::offset_of!(TrampolineArgs, pci_tag) == 56);
    assert!(core::mem::offset_of!(TrampolineArgs, pci_roots) == 64);
    assert!(core::mem::offset_of!(TrampolineArgs, copy_count) == 72);
    assert!(core::mem::offset_of!(TrampolineArgs, zero_count) == 80);
    assert!(core::mem::offset_of!(TrampolineArgs, copy_ops) == 88);
    assert!(core::mem::offset_of!(TrampolineArgs, zero_ops) == 1112);
    assert!(core::mem::size_of::<TrampolineCopyOp>() == 32);
    assert!(core::mem::size_of::<TrampolineZeroOp>() == 16);
    assert!(core::mem::size_of::<TrampolineArgs>() <= 4096 - TRAMPOLINE_ARGS_OFFSET);
};

const ZERO_REGION: MemoryRegion = MemoryRegion {
    start: 0,
    len: 0,
    kind: MemoryKind::Reserved,
    note: 0,
};

const ZERO_BOOT_INFO: BootInfo = BootInfo {
    magic: 0,
    fb: FramebufferInfo {
        phys_addr: 0,
        size: 0,
        width: 0,
        height: 0,
        stride_pixels: 0,
        format: PixelFormat::Bgrx8,
    },
    memory_map_ptr: 0,
    memory_map_len: 0,
    acpi_rsdp_addr: 0,
    kernel_phys_base: 0,
    kernel_size: 0,
    pml4_phys_addr: 0,
    model_phys_addr: 0,
    model_size: 0,
    model_name: [0; 64],
    model_name_len: 0,
    trial_watchdog_tagged: 0,
    has_1gib_pages: 0,
    has_static_net: 0,
    airgap_mode: 0,
    active_slot: 0,
    boot_current: 0,
    vnc_disabled: 0,
    watchdog_secs: 0,
    smbios_addr: 0,
    uefi_runtime_services: 0,
    boot_entries_ptr: 0,
    boot_entries_len: 0,
    auth_token_len: 0,
    auth_token: [0; 64],
    static_ip: [0; 4],
    static_mask: [0; 4],
    static_gw: [0; 4],
    static_dns: [0; 4],
    ventoy_os_param_addr: 0,
    ventoy_os_param_len: 0,
    ventoy_img_loc_len: 0,
    ventoy_img_loc_addr: 0,
};

const ZERO_BOOT_UPDATE: BootUpdate = BootUpdate {
    generation: 0,
    active_kernel_sha256: [0; 32],
    trial_metadata_sha256: [0; 32],
    trial_boot: 0,
};

struct BootSnapshot {
    captured: bool,
    has_v2: bool,
    boot_info_phys: u64,
    boot_info: BootInfo,
    update: BootUpdate,
    esp_guid: [u8; 16],
    hibernate_location: HibernateLocation,
    firmware_random: FirmwareRandom,
    memory_map: [MemoryRegion; MAX_BOOT_REGIONS],
    memory_map_len: usize,
    boot_entries: [UefiBootEntry; MAX_BOOT_ENTRIES],
    boot_entries_len: usize,
}

impl BootSnapshot {
    const fn empty() -> Self {
        Self {
            captured: false,
            has_v2: false,
            boot_info_phys: 0,
            boot_info: ZERO_BOOT_INFO,
            update: ZERO_BOOT_UPDATE,
            esp_guid: [0; 16],
            hibernate_location: HibernateLocation::NONE,
            firmware_random: FirmwareRandom::NONE,
            memory_map: [ZERO_REGION; MAX_BOOT_REGIONS],
            memory_map_len: 0,
            boot_entries: [UefiBootEntry::ZERO; MAX_BOOT_ENTRIES],
            boot_entries_len: 0,
        }
    }
}

static ENTRY_PCI_TAG: AtomicU64 = AtomicU64::new(0);
static ENTRY_PCI_ROOTS: AtomicU64 = AtomicU64::new(0);
static SNAPSHOT: SpinMutex<BootSnapshot> = SpinMutex::new(BootSnapshot::empty());
static HANDOFF_PENDING: AtomicBool = AtomicBool::new(false);
static HANDOFF_EXECUTE_AT_NS: AtomicU64 = AtomicU64::new(0);
static PENDING: SpinMutex<Option<PreparedWarmHandoff>> = SpinMutex::new(None);
static REUSABLE_TRAMPOLINE: AtomicU64 = AtomicU64::new(0);

/// Parsed HTTP parameters for `POST /boot/warm-reboot`.
#[derive(Clone, Debug)]
pub struct WarmRebootRequest {
    pub target: WarmTarget,
    pub expected_sha256: Option<[u8; 32]>,
    pub dry_run: bool,
    pub consume_try: bool,
}

struct PageBlock {
    ptr: *mut u8,
    layout: Layout,
}

unsafe impl Send for PageBlock {}

impl PageBlock {
    fn alloc_zeroed(size: usize) -> Result<Self, String> {
        let aligned = size
            .max(PAGE_SIZE as usize)
            .checked_next_multiple_of(PAGE_SIZE as usize)
            .ok_or_else(|| String::from("page block size overflow"))?;
        let layout = Layout::from_size_align(aligned, PAGE_SIZE as usize)
            .map_err(|_| String::from("invalid page block layout"))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            let mut msg = String::with_capacity(64);
            write_warm_oom_error_into(&mut msg, aligned >> 10);
            return Err(msg);
        }
        Ok(Self { ptr, layout })
    }

    fn phys_addr(&self) -> u64 {
        self.ptr as u64
    }

    fn size(&self) -> u64 {
        self.layout.size() as u64
    }
}

impl Drop for PageBlock {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }
}

struct PreparedWarmHandoff {
    // Keep source ELF, destination image buffer, and new stack alive until jump.
    _source_elf: Vec<u8>,
    _dest_kernel_buf: PageBlock,
    _stack_buf: PageBlock,
    trampoline_phys: u64,
    args_phys: u64,
    boot_info_phys: u64,
    new_cr3: u64,
    entry_virt: u64,
    effective_watchdog_secs: u32,
    target_label: &'static str,
    copy_ops_count: usize,
    zero_ops_count: usize,
    sha256_hex: StackSha256Hex,
}

/// Records the raw UEFI PCI root bus registers (`R8`/`R9`) right at `_start` before `gdt::init()`
/// or TLS setup so warm handoff can pass them verbatim to the next kernel.
pub fn record_entry_pci(pci_tag: u64, pci_roots: u64) {
    ENTRY_PCI_TAG.store(pci_tag, Ordering::Relaxed);
    ENTRY_PCI_ROOTS.store(pci_roots, Ordering::Relaxed);
}

/// Snapshots the immutable UEFI `BootInfo` / `BootInfoV2`, memory map, and UEFI boot entries
/// into fixed `.bss` storage at kernel entry (before `mem::init` or `store_key::take`).
pub fn snapshot_boot_info(boot_info_ptr: u64, has_v2: bool) {
    if boot_info_ptr == 0 {
        return;
    }
    let bi = unsafe { &*(boot_info_ptr as *const BootInfo) };
    if bi.magic != BOOT_INFO_MAGIC {
        return;
    }

    let mut snap = SNAPSHOT.lock();
    snap.captured = true;
    snap.has_v2 = has_v2;
    snap.boot_info_phys = boot_info_ptr;
    snap.boot_info = *bi;

    if has_v2 {
        let v2 = unsafe { &*(boot_info_ptr as *const BootInfoV2) };
        snap.update = v2.update;
        snap.esp_guid = v2.esp_guid;
        snap.hibernate_location = v2.hibernate_location;
        snap.firmware_random = v2.firmware_random;
    }

    let regions = unsafe { bi.memory_regions() };
    let r_len = regions.len().min(MAX_BOOT_REGIONS);
    snap.memory_map[..r_len].copy_from_slice(&regions[..r_len]);
    snap.memory_map_len = r_len;

    let entries = unsafe { bi.uefi_boot_entries() };
    let e_len = entries.len().min(MAX_BOOT_ENTRIES);
    snap.boot_entries[..e_len].copy_from_slice(&entries[..e_len]);
    snap.boot_entries_len = e_len;
}

/// Returns `true` when a validated warm handoff is armed and waiting for its TCP flush timer.
pub fn has_pending() -> bool {
    HANDOFF_PENDING.load(Ordering::Acquire)
}

/// Returns `true` when the armed warm handoff's TCP flush delay has elapsed.
pub fn is_ready_to_execute() -> bool {
    if !HANDOFF_PENDING.load(Ordering::Acquire) {
        return false;
    }
    cpu::now_nanos() >= HANDOFF_EXECUTE_AT_NS.load(Ordering::Acquire)
}

/// Returns `GET /boot/warm-handoff/status` JSON telemetry without blocking Core 0.
pub fn status_json() -> String {
    let snap = SNAPSHOT.lock();
    let captured = snap.captured && snap.memory_map_len > 0;
    let (usable_bytes, _) =
        usable_ram_bytes_and_max_phys(&snap.memory_map[..snap.memory_map_len], 0, 0);
    let bi = snap.boot_info;
    let has_v2 = snap.has_v2;
    let map_len = snap.memory_map_len;
    let boot_info_phys = snap.boot_info_phys;
    drop(snap);

    let iommu_busy = iommu::is_busy();
    let iommu_quarantined = iommu::is_quarantined();
    let dedicated_aps_busy = smp::has_reserved_dedicated_aps();
    let pending = has_pending();
    let ready = captured && !iommu_busy && !iommu_quarantined && !dedicated_aps_busy && !pending;
    let has_pci_roots = ENTRY_PCI_TAG.load(Ordering::Relaxed) == cranos_boot_info::pci::ROOTS_V1;

    let mut out = String::with_capacity(576);
    write_warm_handoff_status_json(
        &mut out,
        &WarmHandoffStatusView {
            supported: captured,
            ready,
            active_slot: boot_slots::active_slot_label(),
            has_v2,
            boot_info_phys,
            memory_map_regions: map_len,
            usable_ram_mib: usable_bytes >> 20,
            acpi_rsdp_addr: bi.acpi_rsdp_addr,
            smbios_addr: bi.smbios_addr,
            fb_phys_addr: bi.fb.phys_addr,
            fb_width: bi.fb.width,
            fb_height: bi.fb.height,
            fb_stride: bi.fb.stride_pixels,
            kernel_phys_base: bi.kernel_phys_base,
            kernel_size: bi.kernel_size,
            has_board_key: store_key::has_board_key(),
            has_pci_roots,
            esp_mounted: boot_slots::mounted(),
            online_cores: smp::online_cores(),
            physical_cores: smp::physical_cores(),
            iommu_busy,
            iommu_quarantined,
            dedicated_aps_busy,
            pending_warm_reboot: pending,
        },
    );
    out
}

/// Enqueues an asynchronous `POST /boot/warm-reboot` request on the serialized `boot_slots` worker.
pub fn start_http(client: HttpClient, req: WarmRebootRequest) {
    boot_slots::enqueue_async(async move {
        match handle_warm_reboot_later(req).await {
            Ok(body) => client.answer(&body),
            Err((status, err)) => {
                let mut body = String::with_capacity(28 + err.len());
                write_warm_handoff_error_json(&mut body, &err);
                client.answer_status(status, &body);
            }
        }
    });
}

fn check_runtime_preconditions() -> Result<(), (&'static str, String)> {
    {
        let snap = SNAPSHOT.lock();
        if !snap.captured || snap.memory_map_len == 0 {
            return Err((
                "422 Unprocessable Entity",
                String::from("immutable UEFI BootInfo/memory map snapshot unavailable"),
            ));
        }
    }
    if has_pending() {
        return Err((
            "409 Conflict",
            String::from("warm reboot is already staged and pending execution"),
        ));
    }
    if iommu::is_quarantined() {
        return Err((
            "409 Conflict",
            String::from("IOMMU is quarantined; cold hardware reboot (POST /reboot) is required"),
        ));
    }
    if iommu::is_busy() {
        return Err((
            "409 Conflict",
            String::from(
                "active IOMMU domain in use; stop isolated GPU/PCI workloads before warm reboot",
            ),
        ));
    }
    if smp::has_reserved_dedicated_aps() {
        return Err((
            "409 Conflict",
            String::from("dedicated AP cores are active; stop running VMs before warm reboot"),
        ));
    }
    Ok(())
}

fn cpu_supports_1gib_pages() -> bool {
    let ext = __cpuid(0x8000_0000);
    if ext.eax < 0x8000_0001 {
        return false;
    }
    (__cpuid(0x8000_0001).edx & (1 << 26)) != 0
}

struct LowPagePool {
    next_phys: u64,
    end_phys: u64,
}

impl LowPagePool {
    fn new(start_phys: u64, bytes: u64) -> Self {
        Self {
            next_phys: start_phys,
            end_phys: start_phys + bytes,
        }
    }

    fn alloc_zero_page(&mut self) -> Result<u64, String> {
        if self.next_phys + PAGE_SIZE > self.end_phys {
            return Err(String::from(
                "exhausted <4 GiB warm-handoff page-table pool",
            ));
        }
        let page = self.next_phys;
        self.next_phys += PAGE_SIZE;
        unsafe { core::ptr::write_bytes(page as *mut u8, 0, PAGE_SIZE as usize) };
        Ok(page)
    }
}

unsafe fn table_mut(phys: u64) -> &'static mut [u64; 512] {
    unsafe { &mut *(phys as *mut [u64; 512]) }
}

fn ensure_table(pool: &mut LowPagePool, entry: &mut u64) -> Result<u64, String> {
    if (*entry & PTE_PRESENT) != 0 && (*entry & PTE_HUGE) == 0 {
        return Ok(*entry & PTE_ADDR_MASK);
    }
    let next = pool.alloc_zero_page()?;
    *entry = next | PTE_PRESENT | PTE_WRITABLE;
    Ok(next)
}

fn map_4k(
    pool: &mut LowPagePool,
    pml4: u64,
    virt: u64,
    phys: u64,
    flags: u64,
) -> Result<(), String> {
    let i4 = ((virt >> 39) & 0x1FF) as usize;
    let i3 = ((virt >> 30) & 0x1FF) as usize;
    let i2 = ((virt >> 21) & 0x1FF) as usize;
    let i1 = ((virt >> 12) & 0x1FF) as usize;

    let pdpt = ensure_table(pool, unsafe { &mut table_mut(pml4)[i4] })?;
    let pd = ensure_table(pool, unsafe { &mut table_mut(pdpt)[i3] })?;
    let pt = ensure_table(pool, unsafe { &mut table_mut(pd)[i2] })?;
    unsafe {
        table_mut(pt)[i1] = (phys & PTE_ADDR_MASK) | flags;
    }
    Ok(())
}

fn build_handoff_page_tables(
    pool: &mut LowPagePool,
    plan: &WarmHandoffPlan,
    stack_phys: u64,
    max_phys_addr: u64,
    has_1gib: bool,
) -> Result<u64, String> {
    let pml4 = pool.alloc_zero_page()?;
    let id_pdpt = pool.alloc_zero_page()?;
    unsafe {
        table_mut(pml4)[0] = id_pdpt | PTE_PRESENT | PTE_WRITABLE;
    }

    if has_1gib {
        let pdpt_tbl = unsafe { table_mut(id_pdpt) };
        for (g, entry) in pdpt_tbl.iter_mut().enumerate() {
            *entry = ((g as u64) << 30) | PTE_PRESENT | PTE_WRITABLE | PTE_HUGE;
        }
    } else {
        let map_gib =
            ((max_phys_addr.max(64 * 1024 * 1024 * 1024) + (1 << 30) - 1) >> 30).clamp(1, 128);
        for g in 0..map_gib as usize {
            let pd = pool.alloc_zero_page()?;
            unsafe {
                table_mut(id_pdpt)[g] = pd | PTE_PRESENT | PTE_WRITABLE;
            }
            let pd_tbl = unsafe { table_mut(pd) };
            for (m, entry) in pd_tbl.iter_mut().enumerate() {
                let phys = ((g as u64) << 30) | ((m as u64) << 21);
                *entry = phys | PTE_PRESENT | PTE_WRITABLE | PTE_HUGE;
            }
        }
    }

    // Map every planned PT_LOAD segment at 4 KiB granularity (matching cranos-boot/src/paging.rs).
    for seg in &plan.segments {
        let v_start = seg.vaddr & !(PAGE_SIZE - 1);
        let p_start = seg.paddr & !(PAGE_SIZE - 1);
        let v_end = (seg.vaddr + seg.memsz + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let pages = (v_end - v_start) / PAGE_SIZE;
        for p in 0..pages {
            let off = p * PAGE_SIZE;
            map_4k(
                pool,
                pml4,
                v_start + off,
                p_start + off,
                PTE_PRESENT | PTE_WRITABLE,
            )?;
        }
    }

    // Map 1 MiB higher-half kernel stack below KERNEL_STACK_TOP (leaving guard page unmapped).
    let stack_bottom = KERNEL_STACK_TOP - KERNEL_STACK_PAGES * PAGE_SIZE;
    for p in 0..KERNEL_STACK_PAGES {
        map_4k(
            pool,
            pml4,
            stack_bottom + p * PAGE_SIZE,
            stack_phys + p * PAGE_SIZE,
            PTE_PRESENT | PTE_WRITABLE,
        )?;
    }

    Ok(pml4)
}

fn alloc_or_reuse_trampoline_page() -> Result<u64, String> {
    let existing = REUSABLE_TRAMPOLINE.load(Ordering::Acquire);
    if existing != 0 {
        unsafe { core::ptr::write_bytes(existing as *mut u8, 0, PAGE_SIZE as usize) };
        return Ok(existing);
    }
    let page = mem::alloc_dma_zeroed(PAGE_SIZE as usize, PAGE_SIZE as usize)
        .ok_or_else(|| String::from("failed to allocate identity-mapped trampoline page"))?;
    if page + PAGE_SIZE > 0x1_0000_0000 {
        return Err(String::from(
            "warm-handoff trampoline page fell above 4 GiB",
        ));
    }
    REUSABLE_TRAMPOLINE.store(page, Ordering::Release);
    Ok(page)
}

fn plan_dry_run_sync(
    elf_bytes: &[u8],
    expected_sha256: [u8; 32],
    target_label: &'static str,
    base_map: &[MemoryRegion],
    bi_snap: &BootInfo,
    fb_range: Option<PhysRange>,
) -> Result<String, (&'static str, String)> {
    let tmp_tramp = PageBlock::alloc_zeroed(PAGE_SIZE as usize)
        .map_err(|e| ("500 Internal Server Error", e))?;
    let tmp_bi = PageBlock::alloc_zeroed(PAGE_SIZE as usize)
        .map_err(|e| ("500 Internal Server Error", e))?;
    let mut constraints = HandoffConstraints::new(
        base_map,
        PhysRange::new(tmp_tramp.phys_addr(), PAGE_SIZE),
        PhysRange::new(tmp_bi.phys_addr(), PAGE_SIZE),
        elf_bytes.as_ptr() as u64,
    );
    constraints.framebuffer = fb_range;
    constraints.acpi_rsdp_phys = bi_snap.acpi_rsdp_addr;
    constraints.min_dest_phys = DEFAULT_MIN_DEST_PHYS;

    let mut scratch = WarmHandoffScratch::new();
    let mut plan = WarmHandoffPlan::empty();
    plan_warm_handoff_into(
        elf_bytes,
        expected_sha256,
        &constraints,
        &mut scratch,
        &mut plan,
    )
    .map_err(|e| {
        (
            "422 Unprocessable Entity",
            format_warm_handoff_error_string(&e),
        )
    })?;

    let mut resp = String::with_capacity(320);
    write_warm_handoff_dry_run_json(
        &mut resp,
        &WarmHandoffDryRunView {
            target_slot: target_label,
            sha256: &plan.sha256,
            entry_virt: plan.entry_virt,
            virt_base: plan.virt_base,
            dest_phys_base: plan.dest_phys_base,
            image_size: plan.image_size,
            segments: plan.segments.len(),
            copy_ops: plan.copy_ops.len(),
            zero_ops: plan.zero_ops.len(),
            bss_bytes: plan.total_bss_bytes(),
        },
    );
    Ok(resp)
}

struct LivePlanInputs<'a> {
    elf_bytes: &'a [u8],
    expected_sha256: [u8; 32],
    base_map: &'a [MemoryRegion],
    fb_range: Option<PhysRange>,
    acpi_rsdp_addr: u64,
    trampoline_phys: u64,
    boot_info_phys: u64,
    regions_phys: u64,
    regions_pages: usize,
    boot_entries_phys: u64,
    pt_pool_phys: u64,
    pt_pool_bytes: u64,
    dest_kernel_phys: u64,
    stack_phys: u64,
    stack_size: u64,
    meta_pt_bytes: usize,
    max_phys: u64,
    has_1gib: bool,
}

fn prepare_live_plan_and_pt_sync(
    inp: &LivePlanInputs<'_>,
    plan: &mut WarmHandoffPlan,
    updated_map: &mut Vec<MemoryRegion>,
) -> Result<u64, (&'static str, String)> {
    let reserved_ranges = [
        PhysRange::new(inp.regions_phys, (inp.regions_pages as u64) * PAGE_SIZE),
        PhysRange::new(inp.boot_entries_phys, PAGE_SIZE),
        PhysRange::new(inp.pt_pool_phys, inp.pt_pool_bytes),
        PhysRange::new(inp.stack_phys, inp.stack_size),
    ];
    let mut constraints = HandoffConstraints::new(
        inp.base_map,
        PhysRange::new(inp.trampoline_phys, PAGE_SIZE),
        PhysRange::new(inp.boot_info_phys, PAGE_SIZE),
        inp.elf_bytes.as_ptr() as u64,
    );
    constraints.framebuffer = inp.fb_range;
    constraints.acpi_rsdp_phys = inp.acpi_rsdp_addr;
    constraints.reserved_ranges = &reserved_ranges;
    constraints.target_phys_base = Some(inp.dest_kernel_phys);
    constraints.min_dest_phys = DEFAULT_MIN_DEST_PHYS;

    let mut scratch = WarmHandoffScratch::new();
    plan_warm_handoff_into(
        inp.elf_bytes,
        inp.expected_sha256,
        &constraints,
        &mut scratch,
        plan,
    )
    .map_err(|e| {
        (
            "422 Unprocessable Entity",
            format_warm_handoff_error_string(&e),
        )
    })?;

    let claimed_kernel_ranges = [
        PhysRange::new(plan.dest_phys_base, plan.image_size),
        PhysRange::new(inp.stack_phys, inp.stack_size),
        PhysRange::new(inp.boot_info_phys, inp.meta_pt_bytes as u64),
    ];
    reserve_regions_in_memory_map_into(
        inp.base_map,
        &claimed_kernel_ranges,
        MAX_BOOT_REGIONS,
        &mut scratch,
        updated_map,
    )
    .map_err(|e| {
        (
            "422 Unprocessable Entity",
            format_warm_handoff_error_string(&e),
        )
    })?;

    let mut pt_pool = LowPagePool::new(inp.pt_pool_phys, inp.pt_pool_bytes);
    build_handoff_page_tables(
        &mut pt_pool,
        plan,
        inp.stack_phys,
        inp.max_phys,
        inp.has_1gib,
    )
    .map_err(|e| ("500 Internal Server Error", e))
}

async fn handle_warm_reboot_later(
    req: WarmRebootRequest,
) -> Result<String, (&'static str, String)> {
    check_runtime_preconditions()?;

    let selection = boot_slots::load_warm_handoff_target_later(
        req.target,
        req.expected_sha256,
        req.consume_try,
    )
    .await
    .map_err(|e| ("422 Unprocessable Entity", e))?;

    // Pure preflight ELF + SHA-256 verification before touching any physical page allocation.
    let summary =
        validate_elf_image(&selection.elf_bytes, selection.expected_sha256).map_err(|e| {
            (
                "422 Unprocessable Entity",
                format_warm_handoff_error_string(&e),
            )
        })?;

    let (base_map, bi_snap, esp_guid, hibernate_location) = {
        let snap = SNAPSHOT.lock();
        (
            snap.memory_map[..snap.memory_map_len].to_vec(),
            snap.boot_info,
            snap.esp_guid,
            snap.hibernate_location,
        )
    };

    let fb_range = (bi_snap.fb.phys_addr != 0 && bi_snap.fb.size != 0)
        .then(|| PhysRange::new(bi_snap.fb.phys_addr, bi_snap.fb.size));

    if req.dry_run {
        return plan_dry_run_sync(
            &selection.elf_bytes,
            selection.expected_sha256,
            selection.target_label,
            &base_map,
            &bi_snap,
            fb_range,
        );
    }

    // Live warm handoff preparation: allocate destination image + stack (RAII) and <4 GiB metadata/PTs.
    let dest_kernel_buf = PageBlock::alloc_zeroed(summary.image_size as usize)
        .map_err(|e| ("500 Internal Server Error", e))?;
    let stack_buf = PageBlock::alloc_zeroed((KERNEL_STACK_PAGES * PAGE_SIZE) as usize)
        .map_err(|e| ("500 Internal Server Error", e))?;
    let trampoline_phys =
        alloc_or_reuse_trampoline_page().map_err(|e| ("500 Internal Server Error", e))?;

    let has_1gib = cpu_supports_1gib_pages();
    let (_, base_max_phys) =
        usable_ram_bytes_and_max_phys(&base_map, bi_snap.fb.phys_addr, bi_snap.fb.size);
    let max_phys = base_max_phys
        .max(
            dest_kernel_buf
                .phys_addr()
                .saturating_add(dest_kernel_buf.size()),
        )
        .max(stack_buf.phys_addr().saturating_add(stack_buf.size()));

    // Layout inside contiguous `< 4 GiB` block:
    //   [0]: BootInfoV2 (1 page)
    //   [1..1+regions_pages]: MemoryRegion array (6 pages)
    //   [1+regions_pages]: UefiBootEntry array (1 page)
    //   [rest]: PML4 + PDPT + PD + PT pages
    let pt_layout = plan_handoff_meta_pt_layout(
        max_phys,
        summary.image_size,
        MAX_BOOT_REGIONS,
        core::mem::size_of::<MemoryRegion>(),
        has_1gib,
    )
    .ok_or_else(|| {
        (
            "500 Internal Server Error",
            String::from("warm-handoff page-table layout size overflow"),
        )
    })?;
    let regions_pages = pt_layout.regions_pages;
    let pt_pages = pt_layout.pt_pages;
    let meta_pt_bytes = pt_layout.total_bytes;
    let meta_pt_phys =
        mem::alloc_dma_zeroed(meta_pt_bytes, PAGE_SIZE as usize).ok_or_else(|| {
            (
                "500 Internal Server Error",
                String::from(
                    "failed to allocate <4 GiB BootInfo/page-table block for warm handoff",
                ),
            )
        })?;
    if meta_pt_phys + meta_pt_bytes as u64 > 0x1_0000_0000 {
        return Err((
            "500 Internal Server Error",
            String::from("warm-handoff page tables fell above 4 GiB (unsafe for 32-bit AP SIPI)"),
        ));
    }

    let boot_info_phys = meta_pt_phys;
    let regions_phys = boot_info_phys + PAGE_SIZE;
    let boot_entries_phys = regions_phys + (regions_pages as u64) * PAGE_SIZE;
    let pt_pool_phys = boot_entries_phys + PAGE_SIZE;
    let pt_pool_bytes = (pt_pages as u64) * PAGE_SIZE;

    let mut plan = WarmHandoffPlan::empty();
    let mut updated_map = Vec::with_capacity(base_map.len().saturating_add(8));
    let new_cr3 = prepare_live_plan_and_pt_sync(
        &LivePlanInputs {
            elf_bytes: &selection.elf_bytes,
            expected_sha256: selection.expected_sha256,
            base_map: &base_map,
            fb_range,
            acpi_rsdp_addr: bi_snap.acpi_rsdp_addr,
            trampoline_phys,
            boot_info_phys,
            regions_phys,
            regions_pages,
            boot_entries_phys,
            pt_pool_phys,
            pt_pool_bytes,
            dest_kernel_phys: dest_kernel_buf.phys_addr(),
            stack_phys: stack_buf.phys_addr(),
            stack_size: stack_buf.size(),
            meta_pt_bytes,
            max_phys,
            has_1gib,
        },
        &mut plan,
        &mut updated_map,
    )?;

    // Commit durable Slot B trial debit ONLY after ELF, memory map, and page tables are ready.
    let final_update = match selection.pending_trial_debit {
        Some(debit) => boot_slots::commit_trial_debit_later(debit)
            .await
            .map_err(|e| ("422 Unprocessable Entity", e))?,
        None => selection.update,
    };

    let trial_watchdog_secs = effective_trial_watchdog_secs(
        bi_snap.trial_watchdog_tagged,
        final_update.trial_boot,
        cranos_boot_info::watchdog::DEFAULT_TRIAL_WATCHDOG_SECS,
    );
    let effective_watchdog_secs = cranos_boot_info::watchdog::WatchdogPolicy::new(
        bi_snap.watchdog_secs,
        trial_watchdog_secs,
        final_update.trial_boot != 0,
    )
    .effective_secs();

    let mut fresh_rng = [0u8; 64];
    let rng_ok = pal::fill_random(&mut fresh_rng).is_ok();

    // Populate outgoing MemoryRegion and UefiBootEntry tables in `< 4 GiB` handoff memory
    // without cloning `boot_entries` onto the heap.
    let (boot_entries_len, snap_random) = unsafe {
        let out_regions =
            core::slice::from_raw_parts_mut(regions_phys as *mut MemoryRegion, MAX_BOOT_REGIONS);
        out_regions[..updated_map.len()].copy_from_slice(&updated_map);

        let out_entries = core::slice::from_raw_parts_mut(
            boot_entries_phys as *mut UefiBootEntry,
            MAX_BOOT_ENTRIES,
        );
        for slot in out_entries.iter_mut() {
            *slot = UefiBootEntry::ZERO;
        }
        let snap = SNAPSHOT.lock();
        let e_len = snap.boot_entries_len.min(MAX_BOOT_ENTRIES);
        out_entries[..e_len].copy_from_slice(&snap.boot_entries[..e_len]);
        (e_len as u32, snap.firmware_random)
    };
    let firmware_random = if rng_ok {
        FirmwareRandom::new(fresh_rng)
    } else {
        snap_random
    };

    let mut next_bi = bi_snap;
    next_bi.magic = BOOT_INFO_MAGIC;
    next_bi.memory_map_ptr = regions_phys;
    next_bi.memory_map_len = updated_map.len() as u64;
    next_bi.kernel_phys_base = plan.dest_phys_base;
    next_bi.kernel_size = plan.image_size;
    next_bi.pml4_phys_addr = new_cr3;
    next_bi.has_1gib_pages = u8::from(has_1gib);
    next_bi.active_slot = selection.active_slot;
    next_bi.trial_watchdog_tagged =
        cranos_boot_info::watchdog::encode_trial_watchdog_word(trial_watchdog_secs);
    if boot_entries_len > 0 {
        next_bi.boot_entries_ptr = boot_entries_phys;
        next_bi.boot_entries_len = boot_entries_len;
    }

    unsafe {
        (boot_info_phys as *mut BootInfoV2).write(BootInfoV2 {
            prefix: next_bi,
            update: final_update,
            esp_guid,
            hibernate_location,
            firmware_random,
            board_key: BoardKey::NONE,
            loader_timing: LoaderTiming::NONE,
            firmware_exit: FirmwareExit::NONE,
        });
    }

    // Install trampoline machine code + TrampolineArgs onto the identity-mapped trampoline page.
    let code_start = (&raw const __cranos_warm_handoff_trampoline_start) as usize;
    let code_end = (&raw const __cranos_warm_handoff_trampoline_end) as usize;
    let code_len = code_end.saturating_sub(code_start);
    if code_len == 0 || code_len > TRAMPOLINE_CODE_MAX {
        let mut msg = String::with_capacity(56);
        write_warm_trampoline_size_error_into(&mut msg, code_len);
        return Err(("500 Internal Server Error", msg));
    }

    let mut copy_ops = [TrampolineCopyOp::ZERO; MAX_LOAD_SEGMENTS];
    for (i, op) in plan.copy_ops.iter().enumerate() {
        copy_ops[i] = TrampolineCopyOp {
            src: op.src_phys,
            dst: op.dst_phys,
            len: op.len,
            backward: u64::from(op.direction == CopyDirection::Backward),
        };
    }
    let mut zero_ops = [TrampolineZeroOp::ZERO; MAX_LOAD_SEGMENTS];
    for (i, op) in plan.zero_ops.iter().enumerate() {
        zero_ops[i] = TrampolineZeroOp {
            dst: op.dst_phys,
            len: op.len,
        };
    }

    let args_phys = trampoline_phys + TRAMPOLINE_ARGS_OFFSET as u64;
    unsafe {
        core::ptr::copy_nonoverlapping(
            code_start as *const u8,
            trampoline_phys as *mut u8,
            code_len,
        );
        (args_phys as *mut TrampolineArgs).write(TrampolineArgs {
            new_cr3,
            new_stack_top: KERNEL_STACK_TOP - 8,
            entry_virt: plan.entry_virt,
            boot_info_phys,
            timing_tag: cranos_boot_info::timing::TIMING_V2,
            loader_tsc: 0,
            exit_tsc: 0,
            pci_tag: ENTRY_PCI_TAG.load(Ordering::Relaxed),
            pci_roots: ENTRY_PCI_ROOTS.load(Ordering::Relaxed),
            copy_count: plan.copy_ops.len() as u64,
            zero_count: plan.zero_ops.len() as u64,
            copy_ops,
            zero_ops,
        });
    }

    let sha256_hex = StackSha256Hex::from_digest(&plan.sha256);
    let mut resp = String::with_capacity(320);
    write_warm_handoff_armed_json(
        &mut resp,
        &WarmHandoffArmedView {
            target_slot: selection.target_label,
            sha256_hex: sha256_hex.as_str(),
            entry_virt: plan.entry_virt,
            dest_phys_base: plan.dest_phys_base,
            image_size: plan.image_size,
            copy_ops: plan.copy_ops.len(),
            zero_ops: plan.zero_ops.len(),
            bss_bytes: plan.total_bss_bytes(),
            handoff_delay_ms: HANDOFF_FLUSH_DELAY_NS / 1_000_000,
        },
    );

    let prepared = PreparedWarmHandoff {
        _source_elf: selection.elf_bytes,
        _dest_kernel_buf: dest_kernel_buf,
        _stack_buf: stack_buf,
        trampoline_phys,
        args_phys,
        boot_info_phys,
        new_cr3,
        entry_virt: plan.entry_virt,
        effective_watchdog_secs,
        target_label: selection.target_label,
        copy_ops_count: plan.copy_ops.len(),
        zero_ops_count: plan.zero_ops.len(),
        sha256_hex,
    };

    *PENDING.lock() = Some(prepared);
    HANDOFF_EXECUTE_AT_NS.store(
        cpu::now_nanos().saturating_add(HANDOFF_FLUSH_DELAY_NS),
        Ordering::Release,
    );
    HANDOFF_PENDING.store(true, Ordering::Release);
    Ok(resp)
}

fn flush_com1_tx() {
    let deadline = cpu::now_nanos().saturating_add(2_000_000);
    while cpu::now_nanos() < deadline {
        let lsr = unsafe { serial::inb(0x3F8 + 5) };
        if lsr == 0xFF || (lsr & 0x40) != 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

/// Executes a staged warm kernel handoff once its TCP flush window has elapsed.
/// Re-checks isolation preconditions before tearing down devices; if a VM or IOMMU domain became
/// active during the 200 ms flush window, aborts cleanly without destabilizing the running system.
pub fn execute_pending_if_ready() {
    if !is_ready_to_execute() {
        return;
    }
    let Some(prepared) = PENDING.lock().take() else {
        HANDOFF_PENDING.store(false, Ordering::Release);
        return;
    };
    HANDOFF_PENDING.store(false, Ordering::Release);

    if iommu::is_quarantined() || iommu::is_busy() || smp::has_reserved_dedicated_aps() {
        kprintln!(
            "[warm-handoff] aborted before teardown: IOMMU or dedicated AP became active during flush window"
        );
        return;
    }

    let handoff_start_tsc = cranos_boot_info::timing::stamp();
    kprintln!(
        "[warm-handoff] starting CranOS -> CranOS warm handoff (slot={} sha256={}...)",
        prepared.target_label,
        prepared.sha256_hex.prefix16()
    );

    // 1. Flush persistence & unmount guest storage cleanly before stopping DMA controllers.
    crate::interactive::checkpoint();
    crate::storage_bridge::unmount_before_restart();
    let _ = crate::vr_captures::finish(5_000_000_000);
    let _ = fat32::finish(5_000_000_000);

    // 2. Quiesce all PCI/DMA devices in reverse dependency order.
    crate::wifi::shutdown_for_reboot();
    net::shutdown_for_reboot();
    crate::hda::shutdown();
    nvgpu::shutdown_if_active();
    iommu::shutdown_for_warm_handoff();
    svm::quiesce_for_warm_handoff();
    xhci::shutdown();
    crate::ahci::shutdown();
    nvme::shutdown();
    crate::power::restore_auto_fans();
    hw_watchdog::prepare_for_warm_handoff(prepared.effective_watchdog_secs);

    // 3. Park all Application Processors into Wait-for-SIPI and stop BSP LAPIC timer.
    let parked_aps = smp::park_aps_for_warm_handoff();
    smp::stop_bsp_lapic_for_warm_handoff();

    // 4. Move the single live BoardKey into the outgoing BootInfoV2 and stamp exit TSC.
    unsafe {
        let out_v2 = &mut *(prepared.boot_info_phys as *mut BootInfoV2);
        store_key::move_to_handoff(&mut out_v2.board_key);
    }
    let handoff_exit_tsc =
        cranos_boot_info::timing::stamp().max(handoff_start_tsc.saturating_add(1));
    unsafe {
        let args = &mut *(prepared.args_phys as *mut TrampolineArgs);
        args.loader_tsc = handoff_start_tsc;
        args.exit_tsc = handoff_exit_tsc;
    }

    kprintln!(
        "[warm-handoff] jumping to trampoline={:#x} entry={:#x} cr3={:#x} boot_info={:#x} parked_aps={} copy_ops={} zero_ops={}",
        prepared.trampoline_phys,
        prepared.entry_virt,
        prepared.new_cr3,
        prepared.boot_info_phys,
        parked_aps,
        prepared.copy_ops_count,
        prepared.zero_ops_count,
    );
    flush_com1_tx();

    // Prevent RAII drops from touching the allocator while we jump out of Boot 1.
    let trampoline_phys = prepared.trampoline_phys;
    let args_phys = prepared.args_phys;
    core::mem::forget(prepared);

    fence(Ordering::SeqCst);
    unsafe {
        asm!(
            "cli",
            "jmp rax",
            in("rax") trampoline_phys,
            in("rdi") args_phys,
            options(noreturn)
        );
    }
}
