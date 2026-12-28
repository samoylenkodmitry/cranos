use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::mem;
use cranos_runtime::frame_pool::{ContiguousLease, SparseVmId};
use cranos_runtime::guest::Exhausted;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{ServiceExitStatsSnap, ServiceExitsSnap};

/// Output produced by executing a workspace script inside a disposable AMD SVM Linux micro-VM.
pub struct VmExecOutput {
    pub exit_code: u64,
    pub total_exits: u32,
    pub blk_reads: u32,
    pub arena_bytes_after: usize,
    pub serial_out: Vec<u8>,
    pub out_files: Vec<(String, Vec<u8>)>,
}
pub(in crate::svm) const DEFAULT_LINUX_CMDLINE: &str = "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1";
pub(crate) const GPU_SERVICE_LINUX_CMDLINE: &str = "console=ttyS0,115200 loglevel=5 nokaslr acpi=off noapic pci=conf1 io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1 printk.devkmsg=on";
pub(in crate::svm) const PROGRAM_LINUX_CMDLINE: &str = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check rcupdate.rcu_expedited=1 panic=-1 printk.devkmsg=on";
pub(in crate::svm) const PROGRAM_LINUX_CMDLINE_ONE_CPU: &str = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check rcupdate.rcu_expedited=1 panic=-1 printk.devkmsg=on";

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
    pub(in crate::svm) lease: ContiguousLease,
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

pub(in crate::svm) enum GuestRamBacking {
    Contiguous(DisposableGuestRam),
    Sparse {
        vm_id: SparseVmId,
        size_bytes: usize,
    },
}

impl GuestRamBacking {
    pub(in crate::svm) fn size_bytes(&self) -> usize {
        match self {
            Self::Contiguous(ram) => ram.size_bytes,
            Self::Sparse { size_bytes, .. } => *size_bytes,
        }
    }

    pub(in crate::svm) fn contiguous_lease(&self) -> Option<(u64, ContiguousLease)> {
        match self {
            Self::Contiguous(ram) => Some((ram.phys_base, ram.lease)),
            Self::Sparse { .. } => None,
        }
    }

    pub(in crate::svm) fn sparse_vm_id(&self) -> Option<SparseVmId> {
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
    pub(in crate::svm) shutdown: Option<u64>,
    pub(in crate::svm) exhausted: Option<Exhausted>,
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

pub(in crate::svm) static PROBE_RUNS: AtomicU64 = AtomicU64::new(0);
pub(in crate::svm) static LAST_EXIT_CODE: AtomicU64 = AtomicU64::new(0);
pub(in crate::svm) static LAST_GUEST_RAX: AtomicU64 = AtomicU64::new(0);

pub(in crate::svm) static ACTIVE_VR_GUESTS: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Returns `true` while any VR-bus (`vrbus`) container guest is actively running.
pub fn has_active_vr_guest() -> bool {
    ACTIVE_VR_GUESTS.load(Ordering::Acquire) > 0
}

pub(in crate::svm) struct ActiveVrGuestGuard(pub(in crate::svm) bool);

impl ActiveVrGuestGuard {
    pub(in crate::svm) fn new(vrbus: bool) -> Self {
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
pub(in crate::svm) static AP_GPU_STOP: AtomicBool = AtomicBool::new(false);

pub(in crate::svm) const SERVICE_HALT_POLL_START_US: u64 = 4;
pub(in crate::svm) const SERVICE_HALT_POLL_MAX_US: u64 = 30;

#[derive(Clone, Copy)]
#[repr(usize)]
pub(in crate::svm) enum ServiceExitStat {
    Intr = 0,
    Hlt = 1,
    HaltPollHit = 2,
    Io = 3,
    Msr = 4,
    NpfPci = 5,
    NpfMmio = 6,
    Cpuid = 7,
}

pub(in crate::svm) const SERVICE_EXIT_STAT_COUNT: usize = 8;

pub(in crate::svm) struct AtomicServiceExitStats(
    pub(in crate::svm) [AtomicU64; SERVICE_EXIT_STAT_COUNT],
);

impl AtomicServiceExitStats {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; SERVICE_EXIT_STAT_COUNT])
    }

    pub(in crate::svm) fn reset(&self) {
        for slot in &self.0 {
            slot.store(0, Ordering::Relaxed);
        }
    }

    pub(in crate::svm) fn flush_from(&self, local: &mut [u64; SERVICE_EXIT_STAT_COUNT]) {
        for (dst, src) in self.0.iter().zip(local.iter_mut()) {
            if *src != 0 {
                dst.fetch_add(*src, Ordering::Relaxed);
                *src = 0;
            }
        }
    }

    pub(in crate::svm) fn load(&self, kind: ServiceExitStat) -> u64 {
        self.0[kind as usize].load(Ordering::Relaxed)
    }
}

pub(in crate::svm) static SERVICE_EXIT_STATS: AtomicServiceExitStats =
    AtomicServiceExitStats::new();

pub(in crate::svm) fn service_exit_stats_snap() -> ServiceExitsSnap {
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
