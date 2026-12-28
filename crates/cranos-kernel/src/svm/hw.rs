use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::ptr::write_volatile;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::mem;
use crate::ring0;
use cranos_runtime::frame_pool::{ContiguousLease, SparseVmId};
use cranos_runtime::guest::Exhausted;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::SLOTS;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    ServiceExitStatsSnap, ServiceExitsSnap, SvmProbeJsonView, write_svm_probe_json_into,
};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_svm_missing_caps_err, format_svm_tls_corrupt_err, format_svm_unsupported_vendor_err,
};
use cranos_runtime::win_platform::VirtualRtc;

use super::hypercalls::*;
use cranos_runtime::guest::Window;

/// Output produced by executing a workspace script inside a disposable AMD SVM Linux micro-VM.
pub struct VmExecOutput {
    pub exit_code: u64,
    pub total_exits: u32,
    pub blk_reads: u32,
    pub arena_bytes_after: usize,
    pub serial_out: Vec<u8>,
    pub out_files: Vec<(String, Vec<u8>)>,
}
pub(super) const DEFAULT_LINUX_CMDLINE: &str = "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1";
pub(crate) const GPU_SERVICE_LINUX_CMDLINE: &str = "console=ttyS0,115200 loglevel=5 nokaslr acpi=off noapic pci=conf1 io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1 printk.devkmsg=on";
pub(super) const PROGRAM_LINUX_CMDLINE: &str = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check rcupdate.rcu_expedited=1 panic=-1 printk.devkmsg=on";
pub(super) const PROGRAM_LINUX_CMDLINE_ONE_CPU: &str = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check rcupdate.rcu_expedited=1 panic=-1 printk.devkmsg=on";

/// Guest general-purpose registers not stored automatically inside the AMD VMCB.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GuestRegs {
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
}

/// One disjoint reservation. The matching control slot stays pinned across polls.
pub struct DisposableGuestRam {
    pub(super) lease: ContiguousLease,
    pub phys_base: u64,
    pub size_bytes: usize,
}

impl DisposableGuestRam {
    pub fn allocate(size_bytes: usize) -> Result<Self, String> {
        let (phys_base, lease) = mem::acquire_vm_arena(size_bytes).map_err(String::from)?;
        Ok(Self {
            phys_base,
            size_bytes: lease.bytes(),
            lease,
        })
    }
}

impl Drop for DisposableGuestRam {
    fn drop(&mut self) {
        // Do not touch quarantined pages. Every new guest scrubs all its pages
        // before the first VMRUN, including after a cancelled partial scrub.
        mem::release_vm_arena(self.lease);
    }
}

pub(super) enum GuestRamBacking {
    Contiguous(DisposableGuestRam),
    Sparse {
        vm_id: SparseVmId,
        size_bytes: usize,
    },
}

impl GuestRamBacking {
    pub(super) fn size_bytes(&self) -> usize {
        match self {
            Self::Contiguous(ram) => ram.size_bytes,
            Self::Sparse { size_bytes, .. } => *size_bytes,
        }
    }

    pub(super) fn contiguous_lease(&self) -> Option<(u64, ContiguousLease)> {
        match self {
            Self::Contiguous(ram) => Some((ram.phys_base, ram.lease)),
            Self::Sparse { .. } => None,
        }
    }

    pub(super) fn sparse_vm_id(&self) -> Option<SparseVmId> {
        match self {
            Self::Contiguous(_) => None,
            Self::Sparse { vm_id, .. } => Some(*vm_id),
        }
    }
}

impl Drop for GuestRamBacking {
    fn drop(&mut self) {
        if let Self::Sparse { vm_id, .. } = self {
            let _ = mem::release_all_sparse_guest_frames(*vm_id);
        }
    }
}

/// Summary returned when a 64-bit direct-boot micro-VM guest yields or halts.
pub struct GuestRunResult {
    pub(super) shutdown: Option<u64>,
    pub(super) exhausted: Option<Exhausted>,
    pub exit_code: u64,
    pub exit_info1: u64,
    pub exit_info2: u64,
    pub guest_rax: u64,
    pub guest_rip: u64,
    pub guest_cr2: u64,
    pub guest_cr3: u64,
    pub guest_cr4: u64,
    pub total_exits: u32,
    pub io_exits: u32,
    pub msr_exits: u32,
    pub cpuid_exits: u32,
    pub pause_exits: u32,
    pub intr_exits: u32,
    pub mmio_exits: u32,
    pub pci_npt_syncs: u32,
    pub pci_msix_traps: u32,
    pub pci_msix_vector0: Option<u8>,
    pub iommu_summary: Option<cranos_runtime::iommu_domain::IsolationSummary>,
    pub virtio_status: u32,
    pub virtio_console_out: Vec<u8>,
    pub virtio_blk_reads: u32,
    pub virtio_blk_writes_rejected: u32,
    pub virtio_notifies: u32,
    pub window_presents: u32,
    pub window_rejected: u32,
    pub window_w: u32,
    pub window_h: u32,
    pub window_rgba: Vec<u8>,
    pub guest_r8: u64,
    pub guest_r9: u64,
    pub guest_r10: u64,
    pub guest_r11: u64,
    pub guest_r12: u64,
    pub serial_out: Vec<u8>,
    pub shared_px: [u8; 4],
    pub arena_bytes_during: usize,
    pub timed_out: bool,
    pub cow_faults: u64,
    pub demand_faults: u64,
    pub fork_us: u64,
    pub captured_snapshot_us: u64,
}

pub(crate) static LAST_WINDOW_W: AtomicU64 = AtomicU64::new(0);
pub(crate) static LAST_WINDOW_H: AtomicU64 = AtomicU64::new(0);
pub(crate) static LAST_WINDOW_PRESENTS: AtomicU64 = AtomicU64::new(0);

pub(super) static PROBE_RUNS: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_EXIT_CODE: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_GUEST_RAX: AtomicU64 = AtomicU64::new(0);

pub(super) static ACTIVE_VR_GUESTS: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Returns `true` while any VR-bus (`vrbus`) container guest is actively running.
pub fn has_active_vr_guest() -> bool {
    ACTIVE_VR_GUESTS.load(Ordering::Acquire) > 0
}

pub(super) struct ActiveVrGuestGuard(pub(super) bool);

impl ActiveVrGuestGuard {
    pub(super) fn new(vrbus: bool) -> Self {
        if vrbus {
            ACTIVE_VR_GUESTS.fetch_add(1, Ordering::AcqRel);
        }
        Self(vrbus)
    }
}

impl Drop for ActiveVrGuestGuard {
    fn drop(&mut self) {
        if self.0 {
            ACTIVE_VR_GUESTS.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

pub(crate) static AP_GPU_BLK_CHANNEL: crate::svm_mmio::ApBlkChannel =
    crate::svm_mmio::ApBlkChannel::new();
pub(super) static AP_GPU_STOP: AtomicBool = AtomicBool::new(false);

pub(super) const SERVICE_HALT_POLL_START_US: u64 = 4;
pub(super) const SERVICE_HALT_POLL_MAX_US: u64 = 30;

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum ServiceExitStat {
    Intr = 0,
    Hlt = 1,
    HaltPollHit = 2,
    Io = 3,
    Msr = 4,
    NpfPci = 5,
    NpfMmio = 6,
    Cpuid = 7,
}

pub(super) const SERVICE_EXIT_STAT_COUNT: usize = 8;

pub(super) struct AtomicServiceExitStats(pub(super) [AtomicU64; SERVICE_EXIT_STAT_COUNT]);

impl AtomicServiceExitStats {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; SERVICE_EXIT_STAT_COUNT])
    }

    pub(super) fn reset(&self) {
        for slot in &self.0 {
            slot.store(0, Ordering::Relaxed);
        }
    }

    pub(super) fn flush_from(&self, local: &mut [u64; SERVICE_EXIT_STAT_COUNT]) {
        for (dst, src) in self.0.iter().zip(local.iter_mut()) {
            if *src != 0 {
                dst.fetch_add(*src, Ordering::Relaxed);
                *src = 0;
            }
        }
    }

    pub(super) fn load(&self, kind: ServiceExitStat) -> u64 {
        self.0[kind as usize].load(Ordering::Relaxed)
    }
}

pub(super) static SERVICE_EXIT_STATS: AtomicServiceExitStats = AtomicServiceExitStats::new();

pub(super) fn service_exit_stats_snap() -> ServiceExitsSnap {
    if let Some(smp_snap) = crate::svm_smp::smp_service_exit_stats_snap() {
        return ServiceExitsSnap::Smp(smp_snap);
    }
    ServiceExitsSnap::Single(ServiceExitStatsSnap {
        intr: SERVICE_EXIT_STATS.load(ServiceExitStat::Intr),
        hlt: SERVICE_EXIT_STATS.load(ServiceExitStat::Hlt),
        halt_poll_hit: SERVICE_EXIT_STATS.load(ServiceExitStat::HaltPollHit),
        ipi_skipped: crate::gpu_bridge::service_ipi_skipped(),
        io: SERVICE_EXIT_STATS.load(ServiceExitStat::Io),
        msr: SERVICE_EXIT_STATS.load(ServiceExitStat::Msr),
        npf_pci: SERVICE_EXIT_STATS.load(ServiceExitStat::NpfPci),
        npf_mmio: SERVICE_EXIT_STATS.load(ServiceExitStat::NpfMmio),
        cpuid: SERVICE_EXIT_STATS.load(ServiceExitStat::Cpuid),
    })
}

/// Returns `true` when the dedicated AP `gpu_service` micro-VM has a pending
/// block read, deferred BAR1 update, shutdown acknowledgement, or stop transition for BSP.
pub fn gpu_service_ap_needs_bsp_tick() -> bool {
    let ap_done = if crate::svm_smp::is_smp_service_active() {
        crate::svm_smp::is_smp_service_done()
    } else {
        crate::smp::is_dedicated_ap_done()
    };
    AP_GPU_BLK_CHANNEL.has_pending()
        || ap_done
        || crate::gpu_bridge::has_pending_fb_updates()
        || crate::gpu_bridge::is_service_stopping()
}

pub(super) unsafe fn write_mp_tables_to_guest(
    mem: &GuestMemTable,
    mp: &cranos_runtime::mp_table::MpTables,
) {
    unsafe {
        let _ = mem.write_bytes(cranos_runtime::mp_table::MP_FP_GPA, &mp.floating_pointer);
        let _ = mem.write_bytes(cranos_runtime::mp_table::MP_CFG_GPA, &mp.config_table);
    }
}

#[derive(Clone, Debug)]
pub struct SvmCaps {
    pub vendor: [u8; 12],
    pub is_amd: bool,
    pub svm_supported: bool,
    pub svmdis: bool,
    pub svm_lock: bool,
    pub rev: u8,
    pub nasid: u32,
    pub npt: bool,
    pub lbr_virt: bool,
    pub nrips: bool,
    pub vmcb_clean: bool,
    pub flush_by_asid: bool,
    pub decode_assists: bool,
}

#[inline]
pub(crate) unsafe fn rdmsr(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!("rdmsr", in("ecx") msr, out("eax") lo, out("edx") hi, options(nostack, preserves_flags));
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
pub(crate) unsafe fn wrmsr(msr: u32, val: u64) {
    unsafe {
        asm!(
            "wrmsr",
            in("ecx") msr,
            in("eax") (val as u32),
            in("edx") ((val >> 32) as u32),
            options(nostack, preserves_flags)
        );
    }
}

/// Probes CPUID and AMD `VM_CR` safely across AMD, Intel, and QEMU virtual CPUs.
pub fn probe() -> SvmCaps {
    let (_, ebx, ecx, edx) = ring0::cpuid_read(0, 0);
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&ecx.to_le_bytes());
    let is_amd = &vendor == b"AuthenticAMD";

    let (max_ext, _, _, _) = ring0::cpuid_read(0x8000_0000, 0);
    let svm_supported = if is_amd && max_ext >= 0x8000_0001 {
        let (_, _, ext_ecx, _) = ring0::cpuid_read(0x8000_0001, 0);
        (ext_ecx & (1 << 2)) != 0
    } else {
        false
    };

    let mut caps = SvmCaps {
        vendor,
        is_amd,
        svm_supported,
        svmdis: false,
        svm_lock: false,
        rev: 0,
        nasid: 0,
        npt: false,
        lbr_virt: false,
        nrips: false,
        vmcb_clean: false,
        flush_by_asid: false,
        decode_assists: false,
    };

    if svm_supported {
        if max_ext >= 0x8000_000A {
            let (eax, ebx, _, edx) = ring0::cpuid_read(0x8000_000A, 0);
            caps.rev = (eax & 0xFF) as u8;
            caps.nasid = ebx;
            caps.npt = (edx & (1 << 0)) != 0;
            caps.lbr_virt = (edx & (1 << 1)) != 0;
            caps.nrips = (edx & (1 << 3)) != 0;
            caps.vmcb_clean = (edx & (1 << 5)) != 0;
            caps.flush_by_asid = (edx & (1 << 6)) != 0;
            caps.decode_assists = (edx & (1 << 7)) != 0;
        }
        let vm_cr = unsafe { rdmsr(MSR_VM_CR) };
        caps.svm_lock = (vm_cr & (1 << 3)) != 0;
        caps.svmdis = (vm_cr & VM_CR_SVMDIS) != 0;
    }

    caps
}

/// Clears `EFER.SVME` and zeroes `MSR_VM_HSAVE_PA` on the current CPU core before warm kernel
/// handoff whenever AMD SVM is supported. Safe to call on Intel and non-SVM hypervisors.
pub fn quiesce_for_warm_handoff() {
    let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
    if max_ext < 0x8000_0001 {
        return;
    }
    let ext1 = core::arch::x86_64::__cpuid(0x8000_0001);
    if (ext1.ecx & (1 << 2)) == 0 {
        return;
    }
    if let Some(efer) = crate::idt::safe_rdmsr_local(MSR_EFER)
        && (efer & EFER_SVME) != 0
    {
        let _ = ring0::safe_wrmsr(MSR_EFER, efer & !EFER_SVME);
    }
    let _ = ring0::safe_wrmsr(MSR_VM_HSAVE_PA, 0);
}

#[inline]
pub(crate) unsafe fn wr_u8(base: u64, off: usize, v: u8) {
    unsafe { write_volatile((base as *mut u8).add(off), v) };
}
#[inline]
pub(crate) unsafe fn wr_u16(base: u64, off: usize, v: u16) {
    unsafe { write_volatile((base as *mut u8).add(off) as *mut u16, v) };
}
#[inline]
pub(crate) unsafe fn wr_u32(base: u64, off: usize, v: u32) {
    unsafe { write_volatile((base as *mut u8).add(off) as *mut u32, v) };
}
#[inline]
pub(crate) unsafe fn wr_u64(base: u64, off: usize, v: u64) {
    unsafe { write_volatile((base as *mut u8).add(off) as *mut u64, v) };
}
pub(super) struct DisplayBar1OuterGuard {
    pub(super) generation: Option<u64>,
    pub(super) func0: cranos_runtime::iommu_domain::PciFuncInfo,
    pub(super) expected_bar1_base: u64,
    pub(super) saved_bar1_block: Option<u32>,
    pub(super) finished: bool,
}

impl DisplayBar1OuterGuard {
    pub(super) fn acquire_if_overlapping(
        func0: cranos_runtime::iommu_domain::PciFuncInfo,
        gpu_service_ctrl: bool,
    ) -> Result<Option<Self>, String> {
        let Some(console) = crate::fb::console_geometry() else {
            return Ok(None);
        };
        let Some((bar1_base, max_bar1_size)) =
            crate::pci_passthrough::read_func0_bar1_base_and_max_size(func0)
        else {
            return Ok(None);
        };
        if cranos_runtime::bar1_console::classify_bar1_console_overlap(
            console,
            bar1_base,
            max_bar1_size,
        ) == cranos_runtime::bar1_console::Bar1ConsoleOverlap::Disjoint
        {
            return Ok(None);
        }
        let Some(generation) = crate::fb::begin_service_bar1_probe() else {
            return Err(String::from(
                "display BAR1 unavailable (previous teardown still suspended)",
            ));
        };
        if gpu_service_ctrl && !crate::gpu_bridge::record_active_service_bar1_generation(generation)
        {
            crate::fb::cancel_disjoint_bar1_probe(generation);
            return Err(String::from("GPU-service cancelled before BAR1 attach"));
        }
        let saved_bar1_block = crate::pci_passthrough::snapshot_host_bar1_block(func0);
        Ok(Some(Self {
            generation: Some(generation),
            func0,
            expected_bar1_base: bar1_base,
            saved_bar1_block,
            finished: false,
        }))
    }

    pub(super) fn release_disjoint(mut self) {
        if let Some(generation) = self.generation {
            crate::fb::cancel_disjoint_bar1_probe(generation);
        }
        self.finished = true;
    }

    pub(super) fn finish(mut self, flr_ok: bool) {
        self.restore(flr_ok);
        self.finished = true;
    }

    pub(super) fn restore(&self, flr_ok: bool) {
        let quarantined = crate::iommu::is_quarantined();
        let (aperture_ok, bar1_blk, restored_from) = if !flr_ok || quarantined {
            (false, None, None)
        } else {
            crate::pci_passthrough::verify_and_restore_host_bar1_aperture(
                self.func0,
                self.expected_bar1_base,
                self.saved_bar1_block,
            )
        };
        crate::fb::restore_host_bar1_and_redraw(
            flr_ok,
            quarantined,
            aperture_ok,
            bar1_blk,
            restored_from,
        );
    }
}

impl Drop for DisplayBar1OuterGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.restore(true);
        }
    }
}

pub(super) struct DisplayBar1InnerGuard {
    pub(super) generation: Option<u64>,
}

impl Drop for DisplayBar1InnerGuard {
    fn drop(&mut self) {
        if let Some(generation) = self.generation {
            crate::fb::suspend_bar1_for_teardown_generation(generation);
        } else {
            crate::fb::suspend_bar1_for_teardown();
        }
    }
}

pub(super) unsafe fn configure_gpu_service_screen_info(
    mem: &GuestMemTable,
    boot_params_gpa: u64,
    generation: u64,
    bar1_spec: (u64, u64, u64),
) {
    let Some(console) = crate::fb::console_geometry() else {
        return;
    };
    let (guest_bar1_base, host_bar1_base, bar1_size) = bar1_spec;
    let Some(plan) = cranos_runtime::bar1_console::ScreenInfoPlan::from_console_and_bar1(
        console,
        guest_bar1_base,
        host_bar1_base,
        bar1_size,
    ) else {
        crate::kprintln!(
            "[gpu-service] EFI screen_info skipped (gop={:#x} bar1={:#x} size={:#x})",
            console.phys_base,
            host_bar1_base,
            bar1_size,
        );
        return;
    };
    let Some(gbase) = mem.linear_base() else {
        return;
    };
    let ram_bytes = mem.ram_bytes();
    if boot_params_gpa == 0 || (boot_params_gpa as usize).saturating_add(4096) > ram_bytes {
        return;
    }
    let bp = unsafe { core::slice::from_raw_parts_mut((gbase + boot_params_gpa) as *mut u8, 4096) };
    if let Err(err) = plan.write_into_boot_params(bp) {
        crate::kprintln!("[gpu-service] EFI screen_info write skipped: {}", err);
        return;
    }
    let cmdline_gpa = u64::from(u32::from_le_bytes([
        bp[0x228], bp[0x229], bp[0x22A], bp[0x22B],
    ]));
    if cmdline_gpa != 0 && (cmdline_gpa as usize).saturating_add(1024) <= ram_bytes {
        let cmd_buf =
            unsafe { core::slice::from_raw_parts_mut((gbase + cmdline_gpa) as *mut u8, 1024) };
        let len = cmd_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(cmd_buf.len());
        let arg = cranos_runtime::bar1_console::SYSFB_BLACKLIST_ARG.as_bytes();
        let existing = core::str::from_utf8(&cmd_buf[..len]).unwrap_or("");
        if !existing.contains(cranos_runtime::bar1_console::SYSFB_BLACKLIST_ARG)
            && len.saturating_add(1 + arg.len()) < cmd_buf.len()
        {
            cmd_buf[len] = b' ';
            cmd_buf[len + 1..len + 1 + arg.len()].copy_from_slice(arg);
            cmd_buf[len + 1 + arg.len()] = 0;
        }
    }
    crate::fb::record_advertised_screen_info(generation, plan.guest_bar1_base, plan.reserved_bytes);
    crate::kprintln!(
        "[gpu-service] advertised EFI screen_info ({}x{} stride={} lfb={:#x} size={}B reserved={}B, sysfb_init blacklisted)",
        console.width,
        console.height,
        console.stride_pixels,
        plan.guest_bar1_base,
        plan.framebuffer_bytes,
        plan.reserved_bytes,
    );
}

#[inline]
pub(crate) unsafe fn rd_u8(base: u64, off: usize) -> u8 {
    unsafe { ((base as usize + off) as *const u8).read_volatile() }
}

#[inline]
pub(crate) unsafe fn rd_u16(base: u64, off: usize) -> u16 {
    unsafe { core::ptr::read_volatile((base as *const u8).add(off) as *const u16) }
}

#[inline]
pub(crate) unsafe fn rd_u32(base: u64, off: usize) -> u32 {
    unsafe { core::ptr::read_volatile((base as *const u8).add(off) as *const u32) }
}

#[inline]
pub(crate) unsafe fn rd_u64(base: u64, off: usize) -> u64 {
    unsafe { core::ptr::read_volatile((base as *const u8).add(off) as *const u64) }
}

pub(crate) unsafe fn read_seg(
    vmcb: u64,
    off: usize,
) -> cranos_runtime::vm_snapshot::SegmentSnapshot {
    unsafe {
        cranos_runtime::vm_snapshot::SegmentSnapshot {
            selector: rd_u16(vmcb, off),
            attrib: rd_u16(vmcb, off + 2),
            limit: rd_u32(vmcb, off + 4),
            base: rd_u64(vmcb, off + 8),
        }
    }
}

pub(crate) unsafe fn write_seg(
    vmcb: u64,
    off: usize,
    selector: u16,
    attrib: u16,
    limit: u32,
    base: u64,
) {
    unsafe {
        wr_u16(vmcb, off, selector);
        wr_u16(vmcb, off + 2, attrib);
        wr_u32(vmcb, off + 4, limit);
        wr_u64(vmcb, off + 8, base);
    }
}

#[repr(C, align(64))]
pub(crate) struct XsaveState([u8; 832]);

impl XsaveState {
    pub(crate) fn reset_default() -> Self {
        let mut s = Self([0u8; 832]);
        s.0[0..2].copy_from_slice(&0x037Fu16.to_le_bytes());
        s.0[24..28].copy_from_slice(&0x1F80u32.to_le_bytes());
        // XSTATE_BV = x87 | SSE so XRSTOR64 loads FCW/MXCSR and initializes YMM_Hi128 to zero.
        s.0[512..520].copy_from_slice(&0x3u64.to_le_bytes());
        s
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub(crate) fn load_bytes(&mut self, src: &[u8]) {
        let take = src.len().min(self.0.len());
        self.0[..take].copy_from_slice(&src[..take]);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct HostXsaveCaps {
    pub(crate) host_xcr0: u64,
    pub(crate) host_sub1_eax: u32,
}

#[repr(C)]
pub(super) struct Xcr0Pair {
    pub(super) host: u64,
    pub(super) guest: u64,
}

pub(crate) fn probe_host_xsave_avx() -> Option<HostXsaveCaps> {
    let (_, _, c1, _) = ring0::cpuid_read(1, 0);
    let required = (1u32 << 26) | (1u32 << 27) | (1u32 << 28); // XSAVE | OSXSAVE | AVX
    if (c1 & required) != required {
        return None;
    }
    let (a0, _, _, _) = ring0::cpuid_read(0xD, 0);
    if (a0 & 0x7) != 0x7 {
        return None;
    }
    let (a2, b2, _, _) = ring0::cpuid_read(0xD, 2);
    if a2 != cranos_runtime::svm_xstate::YMM_HI_SIZE
        || b2 != cranos_runtime::svm_xstate::YMM_HI_OFFSET
    {
        return None;
    }
    let (lo, hi): (u32, u32);
    unsafe {
        asm!(
            "xgetbv",
            in("ecx") 0u32,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack)
        );
    }
    let host_xcr0 = (lo as u64) | ((hi as u64) << 32);
    if (host_xcr0 & 0x7) != 0x7 {
        return None;
    }
    let (host_sub1_eax, _, _, _) = ring0::cpuid_read(0xD, 1);
    Some(HostXsaveCaps {
        host_xcr0,
        host_sub1_eax,
    })
}

pub(crate) unsafe fn handle_guest_xsetbv(
    vmcb_pa: u64,
    regs: &GuestRegs,
    host_xsave: Option<HostXsaveCaps>,
    guest_xcr0: &mut u64,
) {
    let cpl = unsafe { rd_u8(vmcb_pa, SAVE_CPL) };
    let cr4 = unsafe { rd_u64(vmcb_pa, SAVE_CR4) };
    let eax = unsafe { rd_u64(vmcb_pa, SAVE_RAX) } as u32;
    let valid = host_xsave.and_then(|caps| {
        if cpl != 0 || (cr4 & (1 << 18)) == 0 {
            return None;
        }
        cranos_runtime::svm_xstate::validate_guest_xsetbv(
            regs.rcx as u32,
            eax,
            regs.rdx as u32,
            caps.host_xcr0,
        )
    });
    if let Some(new_xcr0) = valid {
        *guest_xcr0 = new_xcr0;
        let nrip = unsafe { rd_u64(vmcb_pa, VMCB_NEXT_RIP) };
        let next = if nrip != 0 {
            nrip
        } else {
            unsafe { rd_u64(vmcb_pa, SAVE_RIP) }.wrapping_add(3)
        };
        unsafe { wr_u64(vmcb_pa, SAVE_RIP, next) };
    } else {
        // Inject #GP(0): Valid | ErrorCodeValid | Exception (3) | Vector 13.
        unsafe {
            wr_u64(
                vmcb_pa,
                VMCB_EVENTINJ,
                (1u64 << 31) | (1u64 << 11) | (3u64 << 8) | 13,
            )
        };
    }
}

#[inline(never)]
pub(crate) unsafe fn execute_vmrun_regs(
    vmcb_pa: u64,
    host_vmcb_pa: u64,
    regs: *mut GuestRegs,
    host_fx: *mut XsaveState,
    guest_fx: *mut XsaveState,
) {
    unsafe {
        asm!(
            "push rbx",
            "push rbp",
            "push r12",
            "push r13",
            "push r14",
            "push r15",
            "pushfq",
            "cli",
            "clgi",
            // With V_INTR_MASKING the saved host IF controls physical IRQs
            // during VMRUN. GIF stays clear throughout the host state swap.
            "test dword ptr [rax + {int_ctl}], {mask}",
            "jz 2f",
            "sti",
            "2:",
            "fxsave64 [r10]",
            "fxrstor64 [r11]",
            "mov r9, rax",
            "mov rax, r8",
            "vmsave rax",
            "mov rax, r9",
            "vmload rax",
            "push r10",
            "push r11",
            "push r8",
            "push rdi",
            "mov rbx, [rdi + 0]",
            "mov rcx, [rdi + 8]",
            "mov rdx, [rdi + 16]",
            "mov rsi, [rdi + 24]",
            "mov rbp, [rdi + 40]",
            "mov r8,  [rdi + 48]",
            "mov r9,  [rdi + 56]",
            "mov r10, [rdi + 64]",
            "mov r11, [rdi + 72]",
            "mov r12, [rdi + 80]",
            "mov r13, [rdi + 88]",
            "mov r14, [rdi + 96]",
            "mov r15, [rdi + 104]",
            "mov rdi, [rdi + 32]",
            "vmrun rax",
            "cli",
            "xchg rdi, [rsp]",
            "mov [rdi + 0],   rbx",
            "mov [rdi + 8],   rcx",
            "mov [rdi + 16],  rdx",
            "mov [rdi + 24],  rsi",
            "mov [rdi + 40],  rbp",
            "mov [rdi + 48],  r8",
            "mov [rdi + 56],  r9",
            "mov [rdi + 64],  r10",
            "mov [rdi + 72],  r11",
            "mov [rdi + 80],  r12",
            "mov [rdi + 88],  r13",
            "mov [rdi + 96],  r14",
            "mov [rdi + 104], r15",
            "pop rcx",
            "mov [rdi + 32],  rcx",
            "vmsave rax",
            "pop rax",
            "vmload rax",
            "pop r11",
            "fxsave64 [r11]",
            "pop r10",
            "fxrstor64 [r10]",
            "stgi",
            "popfq",
            "pop r15",
            "pop r14",
            "pop r13",
            "pop r12",
            "pop rbp",
            "pop rbx",
            int_ctl = const VMCB_INT_CTL,
            mask = const V_INTR_MASKING,
            inout("rax") vmcb_pa => _,
            inout("r8") host_vmcb_pa => _,
            inout("rdi") regs => _,
            inout("r10") host_fx => _,
            inout("r11") guest_fx => _,
            out("rcx") _,
            out("rdx") _,
            out("rsi") _,
            out("r9") _,
            options(preserves_flags)
        );
    }
}

macro_rules! define_vmrun_xsave_fn {
    ($name:ident, $save_insn:literal) => {
        #[inline(never)]
        pub(crate) unsafe fn $name(
            vmcb_pa: u64,
            host_vmcb_pa: u64,
            regs: *mut GuestRegs,
            host_xs: *mut XsaveState,
            guest_xs: *mut XsaveState,
            host_xcr0: u64,
            guest_xcr0: u64,
        ) {
            let xcr0 = Xcr0Pair {
                host: host_xcr0,
                guest: guest_xcr0,
            };
            let xcr0_ptr = &xcr0 as *const Xcr0Pair;
            unsafe {
                asm!(
                    "push rbx",
                    "push rbp",
                    "push r12",
                    "push r13",
                    "push r14",
                    "push r15",
                    "pushfq",
                    "cli",
                    "clgi",
                    "test dword ptr [rax + {int_ctl}], {mask}",
                    "jz 2f",
                    "sti",
                    "2:",
                    "mov r9, rax",
                    "mov eax, 7",
                    "xor edx, edx",
                    concat!($save_insn, " [r10]"),
                    "mov eax, 7",
                    "xor edx, edx",
                    "xrstor64 [r11]",
                    "mov rax, [rsi + 8]",
                    "cmp rax, [rsi + 0]",
                    "je 3f",
                    "mov rdx, rax",
                    "shr rdx, 32",
                    "xor ecx, ecx",
                    "xsetbv",
                    "3:",
                    "mov rax, r8",
                    "vmsave rax",
                    "mov rax, r9",
                    "vmload rax",
                    "push rsi",
                    "push r10",
                    "push r11",
                    "push r8",
                    "push rdi",
                    "mov rbx, [rdi + 0]",
                    "mov rcx, [rdi + 8]",
                    "mov rdx, [rdi + 16]",
                    "mov rsi, [rdi + 24]",
                    "mov rbp, [rdi + 40]",
                    "mov r8,  [rdi + 48]",
                    "mov r9,  [rdi + 56]",
                    "mov r10, [rdi + 64]",
                    "mov r11, [rdi + 72]",
                    "mov r12, [rdi + 80]",
                    "mov r13, [rdi + 88]",
                    "mov r14, [rdi + 96]",
                    "mov r15, [rdi + 104]",
                    "mov rdi, [rdi + 32]",
                    "vmrun rax",
                    "cli",
                    "xchg rdi, [rsp]",
                    "mov [rdi + 0],   rbx",
                    "mov [rdi + 8],   rcx",
                    "mov [rdi + 16],  rdx",
                    "mov [rdi + 24],  rsi",
                    "mov [rdi + 40],  rbp",
                    "mov [rdi + 48],  r8",
                    "mov [rdi + 56],  r9",
                    "mov [rdi + 64],  r10",
                    "mov [rdi + 72],  r11",
                    "mov [rdi + 80],  r12",
                    "mov [rdi + 88],  r13",
                    "mov [rdi + 96],  r14",
                    "mov [rdi + 104], r15",
                    "pop rcx",
                    "mov [rdi + 32],  rcx",
                    "vmsave rax",
                    "pop rax",
                    "vmload rax",
                    "pop r11",
                    "pop r10",
                    "pop rsi",
                    "mov rax, [rsi + 0]",
                    "cmp rax, [rsi + 8]",
                    "je 4f",
                    "mov rdx, rax",
                    "shr rdx, 32",
                    "xor ecx, ecx",
                    "xsetbv",
                    "4:",
                    "mov eax, 7",
                    "xor edx, edx",
                    concat!($save_insn, " [r11]"),
                    "mov eax, 7",
                    "xor edx, edx",
                    "xrstor64 [r10]",
                    "stgi",
                    "popfq",
                    "pop r15",
                    "pop r14",
                    "pop r13",
                    "pop r12",
                    "pop rbp",
                    "pop rbx",
                    int_ctl = const VMCB_INT_CTL,
                    mask = const V_INTR_MASKING,
                    inout("rax") vmcb_pa => _,
                    inout("r8") host_vmcb_pa => _,
                    inout("rdi") regs => _,
                    inout("r10") host_xs => _,
                    inout("r11") guest_xs => _,
                    inout("rsi") xcr0_ptr => _,
                    out("rcx") _,
                    out("rdx") _,
                    out("r9") _,
                    options(preserves_flags)
                );
            }
        }
    };
}

define_vmrun_xsave_fn!(execute_vmrun_regs_xsave, "xsave64");
define_vmrun_xsave_fn!(execute_vmrun_regs_xsaveopt, "xsaveopt64");

#[inline]
pub(crate) unsafe fn run_vmrun_with_state(
    vmcb_pa: u64,
    host_vmcb_pa: u64,
    regs: *mut GuestRegs,
    host_xs: *mut XsaveState,
    guest_xs: *mut XsaveState,
    host_xsave: Option<HostXsaveCaps>,
    guest_xcr0: u64,
) {
    let run = || unsafe {
        if let Some(caps) = host_xsave {
            if (caps.host_sub1_eax & 1) != 0 {
                execute_vmrun_regs_xsaveopt(
                    vmcb_pa,
                    host_vmcb_pa,
                    regs,
                    host_xs,
                    guest_xs,
                    caps.host_xcr0,
                    guest_xcr0,
                );
            } else {
                execute_vmrun_regs_xsave(
                    vmcb_pa,
                    host_vmcb_pa,
                    regs,
                    host_xs,
                    guest_xs,
                    caps.host_xcr0,
                    guest_xcr0,
                );
            }
        } else {
            execute_vmrun_regs(vmcb_pa, host_vmcb_pa, regs, host_xs, guest_xs);
        }
    };
    unsafe { crate::guest_clock::with_rate(vmcb_pa, run) }
}

pub(crate) struct SvmProbePages {
    pub(crate) hsave_pa: u64,
    pub(crate) vmcb_pa: u64,
    pub(crate) host_vmcb_pa: u64,
    pub(crate) iopm_pa: u64,
    pub(crate) msrpm_pa: u64,
    pub(super) npt_pml4_pa: u64,
    pub(super) npt_pdpt_pa: u64,
    pub(super) npt_pd_pas: [u64; MAX_NPT_PD_PAGES],
    pub(super) guest_pa: u64,
}

// The small synchronous VMRUN probe never borrows a suspended VM's pages.
// All VMRUNs execute on the BSP. One allocation per slot avoids partial leaks.
pub(super) static CONTROL: [std::sync::OnceLock<SvmProbePages>; SLOTS + 1] =
    [const { std::sync::OnceLock::new() }; SLOTS + 1];
pub(super) static CONTROL_BUSY: [AtomicBool; SLOTS] = [const { AtomicBool::new(false) }; SLOTS];

pub(crate) struct ControlPagesLease {
    pub(super) slot: usize,
    pub(crate) pages: &'static SvmProbePages,
}

impl ControlPagesLease {
    pub(crate) fn acquire() -> Result<Self, String> {
        for (slot, busy) in CONTROL_BUSY.iter().enumerate() {
            if busy
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                match get_or_alloc_pages(slot) {
                    Ok(pages) => return Ok(Self { slot, pages }),
                    Err(err) => {
                        busy.store(false, Ordering::Release);
                        return Err(err);
                    }
                }
            }
        }
        Err(String::from("all SVM control page slots are busy"))
    }
}

impl Drop for ControlPagesLease {
    fn drop(&mut self) {
        CONTROL_BUSY[self.slot].store(false, Ordering::Release);
    }
}

pub(crate) fn get_or_alloc_pages(slot: usize) -> Result<&'static SvmProbePages, String> {
    let cell = &CONTROL[slot];
    if cell.get().is_none() {
        let probe = slot == SLOTS;
        let size = if probe {
            4 << 20
        } else {
            (10 + MAX_NPT_PD_PAGES) * 4096
        };
        let align = if probe { 2 << 20 } else { 4096 };
        let base = mem::alloc_dma_zeroed(size, align).ok_or("alloc SVM control pages failed")?;
        let page = |i: usize| base + (i * 4096) as u64;
        let _ = cell.set(SvmProbePages {
            hsave_pa: page(0),
            vmcb_pa: page(1),
            host_vmcb_pa: page(2),
            iopm_pa: page(3),  // three pages
            msrpm_pa: page(6), // two pages
            npt_pml4_pa: page(8),
            npt_pdpt_pa: page(9),
            npt_pd_pas: core::array::from_fn(|i| page(10 + i)),
            guest_pa: if probe { base + (2 << 20) } else { 0 },
        });
    }
    Ok(cell.get().expect("SVM control pages initialized"))
}

pub fn is_supported() -> bool {
    require_svm_caps().is_ok()
}

pub(crate) fn require_svm_caps() -> Result<SvmCaps, String> {
    let caps = probe();
    if !caps.svm_supported {
        let v = core::str::from_utf8(&caps.vendor).unwrap_or("unknown");
        return Err(format_svm_unsupported_vendor_err(v));
    }
    if caps.svmdis {
        return Err(String::from("AMD SVM disabled in BIOS (VM_CR.SVMDIS=1)"));
    }
    if !caps.npt || caps.nasid < 2 {
        return Err(format_svm_missing_caps_err(caps.npt, caps.nasid));
    }
    Ok(caps)
}

pub(super) unsafe fn write_linux_e820(
    mem: &GuestMemTable,
    boot_params_gpa: u64,
    include_ecam: bool,
) {
    let layout = mem.layout();
    let (high_start, high_end) = layout
        .high_gpa_range()
        .map_or((0u64, 0u64), |r| (r.start, r.end));
    let (count, entries) = crate::ring3_vmm::build_linux_e820_ring3(
        layout.low_bytes(),
        high_start,
        high_end,
        include_ecam,
    )
    .unwrap_or_else(|| {
        let mut entries = [0u8; 20 * 4];
        let mut count = 0u8;
        let mut push = |addr: u64, size: u64, ty: u32| {
            let base = (count as usize) * 20;
            entries[base..base + 8].copy_from_slice(&addr.to_le_bytes());
            entries[base + 8..base + 16].copy_from_slice(&size.to_le_bytes());
            entries[base + 16..base + 20].copy_from_slice(&ty.to_le_bytes());
            count += 1;
        };
        push(0, 0x0009_FC00, 1);
        push(
            0x0010_0000,
            layout.low_bytes().saturating_sub(0x0010_0000),
            1,
        );
        if include_ecam {
            push(
                crate::pci_passthrough::VIRTUAL_ECAM_BASE,
                crate::pci_passthrough::VIRTUAL_ECAM_SIZE,
                2,
            );
        }
        if high_end > high_start {
            push(high_start, high_end - high_start, 1);
        }
        (count, entries)
    });
    unsafe {
        let _ = mem.write_bytes(boot_params_gpa + 0x2D0, &entries[..(count as usize) * 20]);
        let _ = mem.write_u8(boot_params_gpa + 0x1E8, count);
    }
}

pub(super) unsafe fn map_npt_2mib(pages: &SvmProbePages, guest_hpa: u64, size_bytes: usize) {
    unsafe {
        core::ptr::write_bytes(pages.npt_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.npt_pdpt_pa as *mut u8, 0, 4096);
        wr_u64(pages.npt_pml4_pa, 0, pages.npt_pdpt_pa | 0x07);
        let max_chunks = MAX_NPT_PD_PAGES * 512;
        let chunks = size_bytes.div_ceil(2 << 20).min(max_chunks);
        let pds_needed = chunks.div_ceil(512);
        for (pd_i, &pd_pa) in pages.npt_pd_pas.iter().take(pds_needed).enumerate() {
            core::ptr::write_bytes(pd_pa as *mut u8, 0, 4096);
            wr_u64(pages.npt_pdpt_pa, pd_i * 8, pd_pa | 0x07);
        }
        for i in 0..chunks {
            let pd_pa = pages.npt_pd_pas[i / 512];
            let slot = i % 512;
            wr_u64(pd_pa, slot * 8, (guest_hpa + (i as u64) * (2 << 20)) | 0x87);
        }
    }
}

/// Runs a live bare-metal AMD `SVM` + `NPT` `VMRUN` proof:
/// maps one 2 MiB guest page via 4-level `NPT`, executes `mov eax, 19; add eax, 23; vmmcall`,
/// checks `exitcode == 0x81` (`VMEXIT_VMMCALL`) and `guest_rax == 42`, and disables `EFER.SVME`.
pub fn run_vmrun_probe() -> Result<String, String> {
    let caps = require_svm_caps()?;
    let pages = get_or_alloc_pages(SLOTS)?;

    unsafe {
        core::ptr::write_bytes(pages.hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.vmcb_pa as *mut u8, 0, 4096);
        map_npt_2mib(pages, pages.guest_pa, 2 << 20);

        // Tiny 16-bit real-mode guest at GPA 0x1000:
        //   mov eax, 19    (66 B8 13 00 00 00)
        //   add eax, 23    (66 05 17 00 00 00)
        //   vmmcall        (0F 01 D9)
        //   hlt            (F4)
        const GUEST_CODE: [u8; 16] = [
            0x66, 0xB8, 0x13, 0x00, 0x00, 0x00, 0x66, 0x05, 0x17, 0x00, 0x00, 0x00, 0x0F, 0x01,
            0xD9, 0xF4,
        ];
        core::ptr::copy_nonoverlapping(
            GUEST_CODE.as_ptr(),
            (pages.guest_pa + 0x1000) as *mut u8,
            GUEST_CODE.len(),
        );

        let v = pages.vmcb_pa;
        wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8); // #DF safety guard
        // INTR (0) | NMI (1) | HLT (24) | SHUTDOWN (31): keep physical host IRQs on the host.
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC1,
            (1 << 0) | (1 << 1) | (1 << 24) | (1 << 31),
        );
        wr_u32(v, VMCB_INTERCEPT_MISC2, (1 << 0) | (1 << 1)); // INTERCEPT_VMRUN (mandatory) | VMMCALL
        wr_u32(v, VMCB_GUEST_ASID, 1);
        wr_u8(v, VMCB_TLB_CONTROL, 1); // Flush TLB for clean ASID entry
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, pages.npt_pml4_pa);

        write_seg(v, SAVE_ES, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_CS, 0, 0x009B, 0xFFFF, 0);
        write_seg(v, SAVE_SS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_DS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_FS, 0x1230, 0x0093, 0xFFFF, 0x12300);
        write_seg(v, SAVE_GDTR, 0, 0, 0xFFFF, 0);
        write_seg(v, SAVE_IDTR, 0, 0, 0xFFFF, 0);
        wr_u8(v, SAVE_CPL, 0);
        wr_u64(v, SAVE_EFER, EFER_SVME); // Mandatory guest EFER.SVME=1 per AMD APM §15.5.1
        wr_u64(v, SAVE_CR4, 0);
        wr_u64(v, SAVE_CR3, 0);
        wr_u64(v, SAVE_CR0, 0x10); // ET=1, PE=0, PG=0, CD=0, NW=0
        wr_u64(v, SAVE_DR7, 0x0400);
        wr_u64(v, SAVE_DR6, 0xFFFF_0FF0);
        wr_u64(v, SAVE_RFLAGS, 0x0002);
        wr_u64(v, SAVE_RIP, 0x1000);
        wr_u64(v, SAVE_RSP, 0x8000);
        wr_u64(v, SAVE_RAX, 0);
        wr_u64(v, SAVE_G_PAT, 0x0007_0406_0007_0406);

        let mut regs = GuestRegs::default();
        let mut host_fx = XsaveState::reset_default();
        let mut guest_fx = XsaveState::reset_default();
        let orig_efer = rdmsr(MSR_EFER);
        let host_fs_before = crate::core_tls::current_fs_base();
        let tls_sentinel = crate::smp_selftest::set_bsp_tls_sentinel(0x564D_5255_4E5F_544C);
        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
        wrmsr(MSR_VM_HSAVE_PA, pages.hsave_pa);
        execute_vmrun_regs(
            v,
            pages.host_vmcb_pa,
            &mut regs,
            &mut host_fx,
            &mut guest_fx,
        );
        wrmsr(MSR_VM_HSAVE_PA, 0);
        wrmsr(MSR_EFER, orig_efer);
        let host_fs_after = crate::core_tls::current_fs_base();
        let tls_after = crate::smp_selftest::read_bsp_tls_sentinel();
        if host_fs_after != host_fs_before || tls_after != tls_sentinel {
            return Err(format_svm_tls_corrupt_err(
                host_fs_before,
                host_fs_after,
                tls_sentinel,
                tls_after,
            ));
        }
    }

    let exit_code = unsafe { rd_u64(pages.vmcb_pa, VMCB_EXITCODE) };
    let exit_info1 = unsafe { rd_u64(pages.vmcb_pa, VMCB_EXITINFO1) };
    let exit_info2 = unsafe { rd_u64(pages.vmcb_pa, VMCB_EXITINFO2) };
    let guest_rax = unsafe { rd_u64(pages.vmcb_pa, SAVE_RAX) };
    let guest_rip = unsafe { rd_u64(pages.vmcb_pa, SAVE_RIP) };
    let next_rip = unsafe { rd_u64(pages.vmcb_pa, VMCB_NEXT_RIP) };

    PROBE_RUNS.fetch_add(1, Ordering::Relaxed);
    LAST_EXIT_CODE.store(exit_code, Ordering::Relaxed);
    LAST_GUEST_RAX.store(guest_rax, Ordering::Relaxed);

    let ok = exit_code == VMEXIT_VMMCALL && guest_rax == 42;
    let mut out = String::with_capacity(224);
    write_svm_probe_json_into(
        &mut out,
        &SvmProbeJsonView {
            ok,
            rev: caps.rev,
            nasid: caps.nasid,
            exit_code,
            exit_info1,
            exit_info2,
            guest_rax,
            guest_rip,
            next_rip,
        },
    );
    Ok(out)
}

#[derive(Default)]
pub(crate) struct Uart16550 {
    pub(super) ier: u8,
    pub(super) lcr: u8,
    pub(super) mcr: u8,
    pub(super) scr: u8,
    pub(super) port61_toggle: u8,
    pub(super) rtc: VirtualRtc,
    pub(super) builder_job_id: u64,
}

impl Uart16550 {
    pub(crate) fn for_window(window: Option<Window>) -> Self {
        let builder_job_id = match window {
            Some(Window::Application(binding, _, _)) => {
                crate::app_installer::builder_job_for_session(binding.instance)
            }
            _ => 0,
        };
        Self {
            builder_job_id,
            ..Self::default()
        }
    }

    pub(crate) fn read_port(&mut self, port: u16) -> u64 {
        let dlab = (self.lcr & 0x80) != 0;
        match port {
            0x3F8 => 0,
            0x3F9 => {
                if dlab {
                    0
                } else {
                    self.ier as u64
                }
            }
            0x3FA => 0x01, // no pending interrupt
            0x3FB => self.lcr as u64,
            0x3FC => self.mcr as u64,
            0x3FD => 0x60, // THRE | TEMT
            0x3FE => 0xB0, // DCD | DSR | CTS
            0x3FF => self.scr as u64,
            0x060 | 0x064 => 0xFF, // No legacy i8042 PS/2 controller present
            0x061 => {
                // Toggle both PIT refresh detect (bit 4) and channel 2 output (bit 5) for legacy TSC calibration loops.
                self.port61_toggle ^= 0x30;
                self.port61_toggle as u64
            }
            // Linux takes its first time from here.
            0x071 => u64::from(self.rtc.answer(crate::local_time::unix_now())),
            0xCFC..=0xCFF => 0xFFFF_FFFF,
            _ => 0,
        }
    }

    pub(crate) fn write_port(&mut self, port: u16, val: u8, out: &mut Vec<u8>) {
        let _ = self.write_port_tx(port, val, out);
    }

    pub(crate) fn write_port_tx(&mut self, port: u16, val: u8, out: &mut Vec<u8>) -> Option<u8> {
        let dlab = (self.lcr & 0x80) != 0;
        match port {
            0x3F8 if !dlab => {
                if out.len() >= MAX_SERIAL_BYTES {
                    out.drain(..4096);
                }
                out.push(val);
                if val == b'\n' {
                    crate::card_test::note_line(out);
                }
                if self.builder_job_id != 0 && val == b'\n' {
                    let end = out.len().saturating_sub(1);
                    let start = out[..end]
                        .iter()
                        .rposition(|&b| b == b'\n')
                        .map_or(0, |idx| idx + 1);
                    crate::app_installer::observe_builder_serial_line(
                        self.builder_job_id,
                        &out[start..end],
                    );
                }
                Some(val)
            }
            0x3F9 if !dlab => {
                self.ier = val;
                None
            }
            0x3FB => {
                self.lcr = val;
                None
            }
            0x3FC => {
                self.mcr = val;
                None
            }
            0x3FF => {
                self.scr = val;
                None
            }
            0x070 => {
                self.rtc.write_index(val);
                None
            }
            0x071 => {
                self.rtc.write_data(val);
                None
            }
            _ => None,
        }
    }

    pub(crate) fn snapshot_state(&self) -> (u8, u8, u8, u8) {
        (self.ier, self.lcr, self.mcr, self.scr)
    }

    pub(crate) fn restore_state(&mut self, ier: u8, lcr: u8, mcr: u8, scr: u8) {
        self.ier = ier;
        self.lcr = lcr;
        self.mcr = mcr;
        self.scr = scr;
    }
}
