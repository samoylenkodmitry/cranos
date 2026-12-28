use crate::cpu;
use crate::ended_programs::MemoryQuestion;
use crate::kprintln;
use crate::live_window;
use crate::mem;
use crate::npt::NptTable;
use crate::own_core;
use crate::svm::EFER_SVME;
use crate::svm::HostXsaveCaps;
use crate::svm::MSR_EFER;
use crate::svm::MSR_VM_HSAVE_PA;
use crate::svm::SvmProbePages;
use crate::svm::Uart16550;
use crate::svm::rdmsr;
use crate::svm::require_svm_caps;
use crate::svm::wrmsr;
use crate::svm_smp;
use crate::sync::SpinMutex;
use crate::win_agent_host::WinAgentHost;
use crate::win_agent_host::WinAgentTelemetry;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::AtomicBool;
use core::sync::atomic::AtomicU64;
use core::sync::atomic::Ordering;
use core::task::Context;
use core::task::Poll;
use core::task::Waker;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_apics::Apics;
use cranos_runtime::guest_eth::GuestEthBridge;
use cranos_runtime::guest_eth::GuestNetRecovery;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::guest_net::MTU as GUEST_NET_MTU;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::UefiCowRejectView;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::UefiRegsView;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::UefiStatusJsonView;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::UefiVbeView;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::UefiWinAgentView;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_managed_image_rev_tag_into;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_uefi_status_json_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_uefi_managed_image_missing_err;
use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::InlineFmtBuf;
use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::format_uefi_core_waits_inline;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::surface::Binding;
use cranos_runtime::vcpu_sched::UEFI_SLOT;
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::CowReject;
use cranos_runtime::virtual_nvme::Doorbells;
use cranos_runtime::virtual_nvme::VirtualNvme;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::win_lifecycle::ActiveWindowsBacking;
use cranos_runtime::win_lifecycle::TempDiskContainer;
use cranos_runtime::win_lifecycle::TempDiskOverlayId;
use cranos_runtime::win_lifecycle::TempDiskUsage;
use cranos_runtime::win_lifecycle::TempDiskWarning;
use cranos_runtime::win_lifecycle::TempDiskWarningTracker;
use cranos_runtime::win_lifecycle::classify_uefi_disk_spec_with_mode;
use cranos_runtime::win_platform::AcpiPm;
use cranos_runtime::win_platform::BOCHS_FB_SIZE;
use cranos_runtime::win_platform::BochsFbBuffer;
use cranos_runtime::win_platform::BochsVbe;
use cranos_runtime::win_platform::FwCfg;
use cranos_runtime::win_platform::HyperVState;
use cranos_runtime::win_platform::VirtualCmos;
use cranos_runtime::win_platform::VirtualHpet;
use cranos_runtime::win_platform::WarmResetBudget;
use cranos_runtime::win_platform::WarmResetSource;
use cranos_runtime::win_platform::WinPointerRouter;
use cranos_runtime::windows_container::GiveWay;
use cranos_runtime::windows_container::MOST_PROCESSORS;
use cranos_runtime::windows_container::Preparation;

use super::boot::boot_uefi_vm_http;
use super::disks::*;
use super::platform::*;
use super::processors::{self, *};
use super::stored;
use super::windows_base;

pub(super) const MAX_OVMF_BYTES: usize = 8 << 20;
pub(super) const LAPIC_BASE: u64 = 0xFEE0_0000;
pub(super) const LAPIC_END: u64 = LAPIC_BASE + 0x1000;
pub(super) use cranos_runtime::guest_memory_wait::ROOM_FOR_DEVICES;
pub(super) const BOCHS_FB_FRAMES: usize = (BOCHS_FB_SIZE / PAGE_2M) as usize;
pub(super) const MAX_DEBUG_LOG_BYTES: usize = 32 * 1024;
pub(super) const VMEXIT_SHUTDOWN: u64 = 0x7F;
pub(super) const VMEXIT_VINTR: u64 = 0x64;
pub(super) const INTERCEPT_VINTR: u32 = 1 << 4;
pub(super) const BASE_MISC1_INTERCEPTS: u32 =
    (1 << 0) | (1 << 1) | (1 << 18) | (1 << 24) | (1 << 27) | (1 << 28) | (1 << 31);
pub(super) const SLICE_BUDGET_NS: u64 = 4_000_000; // 4 ms cooperative slice so desktop stays 60+ fps
pub(super) const LONGEST_REST_NS: u64 = 100_000_000;
pub(super) const MOST_UNSEEN_LINES: u64 = 8;
pub(super) const LOOK_AGAIN_NS: u64 = 1_000_000;
pub(super) const LOOK_FOR_MEMORY_NS: u64 = 10_000_000;
pub(super) const SLICE_MAX_EXITS: u32 = 2048; // Hard exit cap per cooperative slice (never starve Core 0)
pub(super) const HV_CALL_NOTIFY_LONG_SPIN_WAIT: u16 = 0x0008;
pub(super) const HV_STATUS_INVALID_HYPERCALL_CODE: u64 = 2;
pub(super) const X2APIC_MSR_ICR: u32 = 0x830;
pub(super) const INJECT_NMI: u64 = 1 << 31 | 2 << 8 | 2;
pub(super) const MOST_HYPERCALLS: usize = 32;
pub(super) const FB_PRESENT_INTERVAL_NS: u64 = 16_666_667; // 60 Hz desktop window refresh
pub(super) const PERIPH_POLL_INTERVAL_NS: u64 = 250_000; // 4 kHz peripheral poll when idle
pub(super) const NET_RX_POLL_INTERVAL_NS: u64 = 250_000; // 4 kHz active-loop RX poll; HLT/refill polls immediately
pub(super) const NET_RX_BURST_MAX: usize = 16;
pub(super) const DEBUG_SNAPSHOT_INTERVAL_NS: u64 = 250_000_000; // Throttle heavy guest-memory status snapshots
pub(super) const DEFAULT_FIRMWARE_PATH: &str = "vol0:/cranos/OVMF.fd";
pub(super) const ESP_FIRMWARE_PATH: &str = "/esp/EFI/cranos/OVMF.fd";

/// Resolves the first readable default OVMF firmware image (`vol0:/cranos/OVMF.fd`, then
/// `/esp/EFI/cranos/OVMF.fd`) so availability detection and cold-start loading stay identical.
pub fn resolve_default_firmware_path() -> Option<&'static str> {
    if crate::ext4::OpenFile::open(DEFAULT_FIRMWARE_PATH).is_ok() {
        Some(DEFAULT_FIRMWARE_PATH)
    } else if crate::fat32::read_file(ESP_FIRMWARE_PATH, 16).is_ok() {
        Some(ESP_FIRMWARE_PATH)
    } else {
        None
    }
}

pub(super) static UEFI_RUNNING: AtomicBool = AtomicBool::new(false);
pub(super) static UEFI_IN_POOL: AtomicU64 = AtomicU64::new(0);
pub(super) static UEFI_WAKES: [AtomicU64; MOST_PROCESSORS] =
    [const { AtomicU64::new(0) }; MOST_PROCESSORS];
pub(super) static UEFI_AGENT_MODE: AtomicBool = AtomicBool::new(false);
pub(super) static UEFI_STOP_REQ: AtomicBool = AtomicBool::new(false);
pub(super) static UEFI_GRACEFUL_SHUTDOWN_REQ: AtomicBool = AtomicBool::new(false);
pub(super) static UEFI_STORE_REQ: AtomicBool = AtomicBool::new(false);
pub(super) static UEFI_NOBODY_WAITS: AtomicBool = AtomicBool::new(false);
pub(super) static UEFI_GIVES_MEMORY: AtomicBool = AtomicBool::new(false);

pub(super) const OTHERS_NEED_MEMORY: &str = "other programs use the memory";

/// Ends a preparation of Windows that nobody waits for. Returns false when none runs. CranOS prepares it
/// again later.
pub fn gives_memory() -> bool {
    let runs = UEFI_NOBODY_WAITS.load(Ordering::Acquire)
        && crate::win_agent_host::pending_launches().is_empty();
    if runs {
        UEFI_GIVES_MEMORY.store(true, Ordering::Release);
        wake();
    }
    runs
}
pub(super) static UEFI_CLOCK_READS: AtomicU64 = AtomicU64::new(0);
pub(super) static UEFI_CLOCK_READ_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static UEFI_ROLE: SpinMutex<Role> = SpinMutex::new(Role::Desktop);
pub(super) static UEFI_ACPI_POWER_BUTTON_READY: AtomicBool = AtomicBool::new(false);
pub(super) static UEFI_ACTIVE_BACKING: SpinMutex<Option<ActiveWindowsBacking>> =
    SpinMutex::new(None);
pub(super) static UEFI_BG_TASK: SpinMutex<Option<Pin<Box<dyn Future<Output = ()> + Send>>>> =
    SpinMutex::new(None);

pub(super) static UEFI_PENDING_TOAST_ERR: SpinMutex<Option<String>> = SpinMutex::new(None);
pub(super) static NEXT_TEMP_DISK_OVERLAY_ID: AtomicU64 = AtomicU64::new(1);
pub(super) static TEMP_DISK_TRACKER: SpinMutex<TempDiskWarningTracker> =
    SpinMutex::new(TempDiskWarningTracker::new());

pub(super) struct TempDiskOverlayGuard(pub(super) TempDiskOverlayId);

impl Drop for TempDiskOverlayGuard {
    fn drop(&mut self) {
        TEMP_DISK_TRACKER.lock().end_overlay(self.0);
    }
}

/// Monotonic revision bumped whenever the temporary disk banner, Apps usage readout, or fatal
/// notice changes.
pub fn temp_disk_revision() -> u64 {
    TEMP_DISK_TRACKER.lock().revision()
}

/// Returns the active non-modal temporary disk warning banner, if any.
pub fn active_temp_disk_warning() -> Option<TempDiskWarning> {
    TEMP_DISK_TRACKER.lock().active_warning()
}

/// Returns the live temporary disk container identity and usage for the persistent Apps readout.
pub fn active_temp_disk_usage() -> Option<(TempDiskContainer, TempDiskUsage)> {
    TEMP_DISK_TRACKER.lock().active_usage()
}

/// Dismisses the active temporary disk warning for `overlay_id` until a fresh overlay opens.
pub fn dismiss_temp_disk_warning(overlay_id: TempDiskOverlayId) -> bool {
    TEMP_DISK_TRACKER.lock().dismiss(overlay_id)
}

/// Returns and clears any pending host-authored fatal temporary-disk / low-memory stop notice.
pub fn take_temp_disk_fatal_notice() -> Option<String> {
    TEMP_DISK_TRACKER.lock().take_fatal_notice()
}

/// Returns and clears any unacknowledged background UEFI/Windows VM error so the desktop UI
/// surfaces it cleanly as a toast instead of failing silently.
pub fn take_error_toast() -> Option<String> {
    UEFI_PENDING_TOAST_ERR.lock().take()
}

/// Returns the most recent UEFI/Windows VM error message, if any.
pub fn last_error() -> String {
    UEFI_STATUS.lock().last_error.clone()
}

/// The stored Windows goes to the disk again when the disk does not have it any more.
pub fn save_stored_again() {
    stored::disk::save_again();
}

/// Returns `true` while a UEFI / Windows 11 guest VM is actively executing.
pub fn is_running() -> bool {
    UEFI_RUNNING.load(Ordering::Acquire) || UEFI_BG_TASK.lock().is_some()
}

/// The desktop core runs the guest, so it must not sleep.
pub fn is_on_desktop_core() -> bool {
    is_running() && UEFI_IN_POOL.load(Ordering::Acquire) == 0
}

/// CranOS starts a Windows for its copy. It shows nothing and takes no program.
pub fn is_preparing() -> bool {
    is_running() && *UEFI_ROLE.lock() == Role::Preparation
}

/// Returns `true` while the running (or spawning) UEFI / Windows 11 VM has the VM-private
/// multi-window agent endpoint enabled.
pub fn is_agent_mode_enabled() -> bool {
    is_running() && UEFI_AGENT_MODE.load(Ordering::Acquire)
}

pub(super) fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

static MANAGED_REV_TAG_CACHE: SpinMutex<Option<(String, String)>> = SpinMutex::new(None);

pub(super) fn managed_image_rev_tag(file: &mut crate::ext4::OpenFile) -> String {
    let stamp = file.stamp().ok();
    if let Some(stamp) = stamp.as_deref()
        && let Some((cached_stamp, cached_tag)) = MANAGED_REV_TAG_CACHE.lock().as_ref()
        && cached_stamp == stamp
    {
        return cached_tag.clone();
    }
    let mut hdr = [0u8; 4096];
    let _ = read_ext4_range(file, 0, &mut hdr);
    let mut out = String::with_capacity(48);
    write_managed_image_rev_tag_into(&mut out, file.size(), fnv1a_64_bytes(&hdr));
    if let Some(stamp) = stamp {
        *MANAGED_REV_TAG_CACHE.lock() = Some((stamp, out.clone()));
    }
    out
}

/// Resolves the live [`ActiveWindowsBacking`] for a managed Windows disk image by probing its
/// actual size and MBR/GPT header fingerprint on storage.
pub fn resolve_managed_image_backing(
    profile_id: &str,
    image_path: &str,
    overlay_id: &str,
    shared: bool,
    agent_enabled: bool,
) -> Result<ActiveWindowsBacking, String> {
    let mut file = crate::ext4::OpenFile::open(image_path)
        .map_err(|_| format_uefi_managed_image_missing_err(image_path))?;
    let rev_tag = managed_image_rev_tag(&mut file);
    Ok(ActiveWindowsBacking::ManagedImage {
        profile_id: String::from(profile_id),
        image_path: String::from(image_path),
        overlay_id: String::from(overlay_id),
        base_rev_tag: rev_tag,
        shared,
        agent_enabled,
    })
}

/// Returns the active backing classification (`ManagedImage(path)` vs `PhysicalOrMixed`) if a
/// UEFI / Windows 11 guest VM is currently running or queued to boot.
pub fn active_backing_mode() -> Option<ActiveWindowsBacking> {
    if !is_running() {
        return None;
    }
    UEFI_ACTIVE_BACKING.lock().clone()
}

/// What a UEFI guest can reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestNetwork {
    /// The network of the computer and the agent endpoint.
    Full,
    /// Only the agent endpoint of CranOS. No packet of the guest leaves the computer.
    AgentOnly,
    /// The guest has no network card.
    NoCard,
}

impl GuestNetwork {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "full" => Some(Self::Full),
            "agent" => Some(Self::AgentOnly),
            "none" => Some(Self::NoCard),
            _ => None,
        }
    }
}

/// What a UEFI guest does for CranOS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A system with its own desktop.
    Desktop,
    /// An installed Windows that opens the agent and not its desktop. It starts from the copy when one fits.
    Container,
    /// The same Windows without a program. CranOS stores it when it is ready, see [`windows_base`].
    Preparation,
    /// The same Windows for the programs of a person. It starts only from the copy.
    Programs,
}

pub(super) const NO_COPY: &str = "no stored Windows fits: ";

/// Launch parameters for a bare-metal AMD SVM UEFI / Windows 11 guest VM.
#[derive(Clone, Debug)]
pub struct UefiVmLaunchConfig {
    pub firmware_path: Option<String>,
    pub disk_spec: Option<String>,
    pub mem_mib: usize,
    pub max_ms: u64,
    pub open_window: bool,
    pub title: Option<String>,
    /// Enables the VM-private `10.77.0.1:47701` Windows multi-window agent endpoint and keeps the
    /// e1000 local link UP offline. Desktop-only VMs leave this `false` to preserve `#327`
    /// host-link-loss semantics unchanged.
    pub agent_mode: bool,
    pub role: Role,
    pub network: GuestNetwork,
    /// A test asks for this number of processors. `None`: the setting of the person counts, see
    /// [`processors::setting`].
    pub processors: Option<usize>,
    /// Optional explicit backing identity (e.g. dedicated vs profile-scoped managed image)
    /// checked by `check_running_windows_reuse`.
    pub backing_override: Option<ActiveWindowsBacking>,
    /// Optional host-authored container display name for temporary-disk notices and Apps usage.
    pub container_label: Option<String>,
}

impl UefiVmLaunchConfig {
    /// The container for the programs of a person.
    pub fn programs(
        disk: String,
        backing: Option<ActiveWindowsBacking>,
        label: Option<String>,
    ) -> Self {
        Self {
            firmware_path: None,
            disk_spec: Some(disk),
            mem_mib: 4096,
            max_ms: 0,
            open_window: true,
            title: Some(String::from("Windows")),
            agent_mode: true,
            role: Role::Programs,
            network: GuestNetwork::Full,
            processors: None,
            backing_override: backing,
            container_label: label,
        }
    }
}

/// Spawns a UEFI / Windows 11 guest VM into the background desktop loop so the CranOS compositor
/// presents its Bochs VBE GOP window (and any v2 Windows agent app windows) live at 60 Hz while
/// staying responsive to HTTP and input.
pub fn spawn_background(cfg: UefiVmLaunchConfig) -> Result<String, String> {
    let _caps = require_svm_caps()?;
    if is_running() {
        return Err(String::from(
            "A UEFI / Windows VM is already running (POST /vm/uefi/stop first).",
        ));
    }
    crate::session_end::may_start()?;
    let backing = cfg.backing_override.clone().unwrap_or_else(|| {
        classify_uefi_disk_spec_with_mode(cfg.disk_spec.as_deref(), cfg.agent_mode)
    });
    *UEFI_ACTIVE_BACKING.lock() = Some(backing);
    UEFI_AGENT_MODE.store(cfg.agent_mode, Ordering::Release);
    *UEFI_ROLE.lock() = cfg.role;
    let fut = Box::pin(async move {
        let min_overlay_id = TempDiskOverlayId(NEXT_TEMP_DISK_OVERLAY_ID.load(Ordering::Relaxed));
        let role = cfg.role;
        let result = boot_uefi_vm_http(cfg).await;
        // The desktop names the programs that wait for this guest.
        let speaks = !matches!(role, Role::Preparation | Role::Programs);
        windows_base::ended(role, result.as_ref().map(|_| ()).map_err(String::clone));
        if let Err(err) = result {
            *UEFI_ACTIVE_BACKING.lock() = None;
            UEFI_AGENT_MODE.store(false, Ordering::Release);
            let mut st = UEFI_STATUS.lock();
            st.running = false;
            st.last_error = err.clone();
            drop(st);
            if speaks && !TEMP_DISK_TRACKER.lock().had_fatal_since(min_overlay_id) {
                let mut toast = UEFI_PENDING_TOAST_ERR.lock();
                if toast.is_none() {
                    *toast = Some(cranos_runtime::user_message::windows_vm_failure(&err));
                }
            }
            kprintln!("[uefi] background VM error: {err}");
        }
    });
    cranos_runtime::guest_start::queue(&mut *UEFI_STATUS.lock(), &mut *UEFI_BG_TASK.lock(), fut);
    Ok(String::from(
        "{\"ok\":true,\"started\":true,\"background\":true,\"status\":\"/vm/uefi/status\"}\n",
    ))
}

/// Does the work of the desktop core for the guest. Without a pool it also runs the guest for a step of 4 ms.
pub fn poll() {
    own_core::serve_calls();
    let mut task = UEFI_BG_TASK.lock().take();
    if let Some(mut fut) = task.take() {
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        if matches!(fut.as_mut().poll(&mut cx), Poll::Pending) {
            *UEFI_BG_TASK.lock() = Some(fut);
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct UefiStatus {
    pub(super) running: bool,
    pub(super) firmware: String,
    pub(super) disk: String,
    pub(super) mem_mib: usize,
    pub(super) exits: u64,
    pub(super) elapsed_ms: u64,
    pub(super) vbe_enabled: bool,
    pub(super) vbe_width: u16,
    pub(super) vbe_height: u16,
    pub(super) vbe_bpp: u16,
    pub(super) bochs_fb_gpa: u64,
    pub(super) nvme_bar_gpa: u64,
    pub(super) xhci_bar_gpa: u64,
    pub(super) tablet_active: bool,
    pub(super) tablet_reports: u64,
    pub(super) xhci_cmds: u64,
    pub(super) xhci_ep0: u64,
    pub(super) xhci_port_resets: u32,
    pub(super) e1000_bar_gpa: u64,
    pub(super) e1000_io_bar: u16,
    pub(super) e1000_link_up: bool,
    pub(super) e1000_tx_frames: u64,
    pub(super) e1000_rx_frames: u64,
    pub(super) e1000_irqs: u64,
    pub(super) e1000_dhcp_acks: u64,
    pub(super) e1000_arp_replies: u64,
    pub(super) net_lease_active: bool,
    pub(super) net_lease_recoveries: u64,
    pub(super) agent: WinAgentTelemetry,
    pub(super) nvme_reads: u64,
    pub(super) nvme_writes: u64,
    pub(super) nvme_read_us: u64,
    pub(super) nvme_write_us: u64,
    pub(super) nvme_image_bytes: u64,
    pub(super) nvme_image_bytes_again: u64,
    pub(super) nvme_doorbells: Doorbells,
    pub(super) cow_pages: usize,
    pub(super) cow_cap_pages: usize,
    pub(super) cow_allocated_bytes: usize,
    pub(super) cow_overflows: u64,
    pub(super) cow_first_reject: Option<CowReject>,
    pub(super) frames_presented: u64,
    pub(super) fb_blits_skipped: u64,
    pub(super) halted: bool,
    pub(super) hlt_count: u64,
    pub(super) hlt_immediate_wakes: u64,
    pub(super) yield_count: u64,
    pub(super) yield_wait_us: u64,
    pub(super) max_yield_gap_us: u64,
    pub(super) warm_resets: u32,
    pub(super) last_reset_source: String,
    pub(super) started_from: &'static str,
    pub(super) copy_refused: String,
    pub(super) store_error: String,
    pub(super) processors: usize,
    pub(super) waits_for_memory: bool,
    pub(super) stop_error: String,
    pub(super) start_us: u64,
    pub(super) memory_copies: u64,
    pub(super) memory_copied_bytes: u64,
    pub(super) shutdown_reason: String,
    pub(super) last_error: String,
    pub(super) last_exit_code: u64,
    pub(super) last_rip: u64,
    pub(super) last_rax: u64,
    pub(super) last_rcx: u64,
    pub(super) last_rdx: u64,
    pub(super) last_rsp: u64,
    pub(super) last_r8: u64,
    pub(super) last_r9: u64,
    pub(super) last_rflags: u64,
    pub(super) last_cr0: u64,
    pub(super) last_cr2: u64,
    pub(super) last_cr3: u64,
    pub(super) last_cr4: u64,
    pub(super) last_pre_code_hex: String,
    pub(super) last_code_hex: String,
    pub(super) stack_top: Vec<u64>,
    pub(super) bugcheck_data: Vec<u64>,
    pub(super) nvme_pci_summary: String,
    pub(super) nvme_trace_tail: Vec<String>,
    pub(super) hypercalls: Vec<(u16, u64)>,
    pub(super) unseen_events: u64,
    pub(super) trace_tail: String,
    pub(super) debug_tail: String,
    pub(super) serial_tail: String,
}

pub(super) static UEFI_STATUS: SpinMutex<UefiStatus> = SpinMutex::new(UefiStatus {
    running: false,
    firmware: String::new(),
    disk: String::new(),
    mem_mib: 0,
    exits: 0,
    elapsed_ms: 0,
    vbe_enabled: false,
    vbe_width: 0,
    vbe_height: 0,
    vbe_bpp: 0,
    bochs_fb_gpa: 0,
    nvme_bar_gpa: 0,
    xhci_bar_gpa: 0,
    tablet_active: false,
    tablet_reports: 0,
    xhci_cmds: 0,
    xhci_ep0: 0,
    xhci_port_resets: 0,
    e1000_bar_gpa: 0,
    e1000_io_bar: 0,
    e1000_link_up: false,
    e1000_tx_frames: 0,
    e1000_rx_frames: 0,
    e1000_irqs: 0,
    e1000_dhcp_acks: 0,
    e1000_arp_replies: 0,
    net_lease_active: false,
    net_lease_recoveries: 0,
    agent: WinAgentTelemetry {
        agent_mode: false,
        agent_connected: false,
        agent_phase: String::new(),
        input_owner: String::new(),
        host_file_grants_enabled: false,
        agent_gen: 0,
        session_gen: 0,
        mapped_windows: 0,
        frames_decoded: 0,
        events_sent: 0,
        launches_sent: 0,
        launches_succeeded: 0,
        launches_failed: 0,
        clock_off_ms: None,
        forced_resets: 0,
        concurrent_syn_resets: 0,
        last_launch_error: String::new(),
    },
    nvme_reads: 0,
    nvme_writes: 0,
    nvme_read_us: 0,
    nvme_write_us: 0,
    nvme_image_bytes: 0,
    nvme_image_bytes_again: 0,
    nvme_doorbells: Doorbells {
        count: 0,
        requests: 0,
        most: 0,
    },
    cow_pages: 0,
    cow_cap_pages: 0,
    cow_allocated_bytes: 0,
    cow_overflows: 0,
    cow_first_reject: None,
    frames_presented: 0,
    fb_blits_skipped: 0,
    halted: false,
    hlt_count: 0,
    hlt_immediate_wakes: 0,
    yield_count: 0,
    yield_wait_us: 0,
    max_yield_gap_us: 0,
    warm_resets: 0,
    last_reset_source: String::new(),
    started_from: "",
    copy_refused: String::new(),
    store_error: String::new(),
    processors: 0,
    waits_for_memory: false,
    stop_error: String::new(),
    start_us: 0,
    memory_copies: 0,
    memory_copied_bytes: 0,
    shutdown_reason: String::new(),
    last_error: String::new(),
    last_exit_code: 0,
    last_rip: 0,
    last_rax: 0,
    last_rcx: 0,
    last_rdx: 0,
    last_rsp: 0,
    last_r8: 0,
    last_r9: 0,
    last_rflags: 0,
    last_cr0: 0,
    last_cr2: 0,
    last_cr3: 0,
    last_cr4: 0,
    last_pre_code_hex: String::new(),
    last_code_hex: String::new(),
    stack_top: Vec::new(),
    bugcheck_data: Vec::new(),
    nvme_pci_summary: String::new(),
    nvme_trace_tail: Vec::new(),
    hypercalls: Vec::new(),
    unseen_events: 0,
    trace_tail: String::new(),
    debug_tail: String::new(),
    serial_tail: String::new(),
});

/// An event for the guest waits. The guest finds it at its next look, so the event must be there before this
/// call. Outside of the pool the guest looks at each turn of the desktop.
pub fn wake() {
    if UEFI_IN_POOL.load(Ordering::Acquire) != 0 {
        UEFI_WAKES[0].fetch_add(1, Ordering::AcqRel);
        svm_smp::wake_sleeper(UEFI_SLOT, 0);
    }
}

/// [`wake`] for an event of one guest.
pub fn wake_for(id: Binding) {
    if UEFI_IN_POOL.load(Ordering::Acquire) == id.instance {
        wake();
    }
}

/// Stores the running guest at its next halt, see [`stored`]. The guest ends there.
pub fn request_store() -> bool {
    let running = UEFI_RUNNING.load(Ordering::Acquire);
    UEFI_STORE_REQ.store(running, Ordering::Release);
    wake();
    running
}

/// Requests clean forced termination of any running UEFI / Windows 11 guest VM.
pub fn request_stop() -> bool {
    if UEFI_RUNNING.load(Ordering::Acquire) {
        UEFI_STOP_REQ.store(true, Ordering::Release);
        wake();
        true
    } else {
        false
    }
}

/// Returns true when the running UEFI / Windows guest has enabled ACPI power-button SCI.
pub fn accepts_graceful_shutdown() -> bool {
    UEFI_RUNNING.load(Ordering::Acquire) && UEFI_ACPI_POWER_BUTTON_READY.load(Ordering::Acquire)
}

/// Signals an ACPI power-button event (`PWRBTN_STS` + SCI IRQ 9) so Windows shuts down
/// gracefully without discarding unsaved buffers.
pub fn request_graceful_shutdown() -> bool {
    if UEFI_RUNNING.load(Ordering::Acquire) {
        UEFI_GRACEFUL_SHUTDOWN_REQ.store(true, Ordering::Release);
        wake();
        true
    } else {
        false
    }
}

pub(super) fn cow_reject_view(r: CowReject) -> UefiCowRejectView<'static> {
    UefiCowRejectView {
        nsid: r.nsid,
        lba: r.lba,
        sectors: r.sectors,
        reason: r.reason.as_str(),
    }
}

/// Returns live JSON telemetry for `GET /vm/uefi/status`.
pub fn status_json() -> String {
    // A guest that waits for its copy from the disk has no state of its own yet.
    let running = is_running();
    let in_pool = UEFI_IN_POOL.load(Ordering::Acquire) != 0;
    let clock_reads = UEFI_CLOCK_READS.load(Ordering::Relaxed);
    let windows_state_val = windows_base::state();
    let windows_state = windows_state_val.name();
    let core_waits_val = svm_smp::core_waits_json(UEFI_SLOT);
    let core_waits_buf = if let Some(obj) = core_waits_val.as_object()
        && obj.len() == 3
        && let (Some(cw_count), Some(longest_us), Some(us)) = (
            obj.get("count").and_then(|v| v.as_u64()),
            obj.get("longest_us").and_then(|v| v.as_u64()),
            obj.get("us").and_then(|v| v.as_u64()),
        ) {
        format_uefi_core_waits_inline(cw_count, longest_us, us)
    } else {
        let mut fallback = InlineFmtBuf::new();
        let _ = core::fmt::write(&mut fallback, format_args!("{core_waits_val}"));
        fallback
    };
    let core_waits = core_waits_buf.as_str();
    let st = UEFI_STATUS.lock();
    let count = (running || st.running)
        .then_some(st.processors)
        .filter(|count| *count > 0);
    processors::with_status_json(count, |processors| {
        let cap = 2048
            + core_waits.len()
            + processors.len()
            + st.nvme_pci_summary.len()
            + st.trace_tail.len()
            + st.debug_tail.len()
            + st.serial_tail.len()
            + st.nvme_trace_tail.len() * 48;
        let mut out = String::with_capacity(cap);
        write_uefi_status_json_into(
            &mut out,
            &UefiStatusJsonView {
                running: running || st.running,
                in_pool,
                core_waits_json: core_waits,
                firmware: &st.firmware,
                disk: &st.disk,
                mem_mib: st.mem_mib,
                exits: st.exits,
                elapsed_ms: st.elapsed_ms,
                vbe: UefiVbeView {
                    enabled: st.vbe_enabled,
                    width: st.vbe_width,
                    height: st.vbe_height,
                    bpp: st.vbe_bpp,
                },
                bochs_fb_gpa: st.bochs_fb_gpa,
                nvme_bar_gpa: st.nvme_bar_gpa,
                nvme_reads: st.nvme_reads,
                nvme_writes: st.nvme_writes,
                nvme_read_us: st.nvme_read_us,
                nvme_write_us: st.nvme_write_us,
                nvme_image_bytes: st.nvme_image_bytes,
                nvme_image_bytes_again: st.nvme_image_bytes_again,
                nvme_doorbells: st.nvme_doorbells.count,
                nvme_requests: st.nvme_doorbells.requests,
                nvme_requests_most: u64::from(st.nvme_doorbells.most),
                cow_pages: st.cow_pages,
                cow_cap_pages: st.cow_cap_pages,
                cow_allocated_bytes: st.cow_allocated_bytes,
                cow_overflows: st.cow_overflows,
                cow_first_reject: st.cow_first_reject.map(cow_reject_view),
                frames_presented: st.frames_presented,
                fb_blits_skipped: st.fb_blits_skipped,
                halted: st.halted,
                hlt_count: st.hlt_count,
                clock_reads,
                hlt_immediate_wakes: st.hlt_immediate_wakes,
                yield_count: st.yield_count,
                yield_wait_us: st.yield_wait_us,
                max_yield_gap_us: st.max_yield_gap_us,
                warm_resets: st.warm_resets,
                last_reset_source: &st.last_reset_source,
                shutdown_reason: &st.shutdown_reason,
                last_error: &st.last_error,
                last_exit_code: st.last_exit_code,
                last_rip: st.last_rip,
                regs: UefiRegsView {
                    rax: st.last_rax,
                    rcx: st.last_rcx,
                    rdx: st.last_rdx,
                    rsp: st.last_rsp,
                    r8: st.last_r8,
                    r9: st.last_r9,
                    rflags: st.last_rflags,
                    cr0: st.last_cr0,
                    cr2: st.last_cr2,
                    cr3: st.last_cr3,
                    cr4: st.last_cr4,
                },
                started_from: st.started_from,
                windows_state,
                copy_refused: &st.copy_refused,
                store_error: &st.store_error,
                waits_for_memory: st.waits_for_memory,
                stop_error: &st.stop_error,
                start_us: st.start_us,
                memory_copies: st.memory_copies,
                memory_copied_mib: st.memory_copied_bytes >> 20,
                last_pre_code_hex: &st.last_pre_code_hex,
                last_code_hex: &st.last_code_hex,
                stack_top: &st.stack_top,
                bugcheck_data: &st.bugcheck_data,
                xhci_bar_gpa: st.xhci_bar_gpa,
                tablet_active: st.tablet_active,
                tablet_reports: st.tablet_reports,
                xhci_cmds: st.xhci_cmds,
                xhci_ep0: st.xhci_ep0,
                xhci_port_resets: u64::from(st.xhci_port_resets),
                e1000_bar_gpa: st.e1000_bar_gpa,
                e1000_io_bar: u32::from(st.e1000_io_bar),
                e1000_link_up: st.e1000_link_up,
                e1000_tx_frames: st.e1000_tx_frames,
                e1000_rx_frames: st.e1000_rx_frames,
                e1000_irqs: st.e1000_irqs,
                e1000_dhcp_acks: st.e1000_dhcp_acks,
                e1000_arp_replies: st.e1000_arp_replies,
                net_lease_active: st.net_lease_active,
                net_lease_recoveries: st.net_lease_recoveries,
                win_agent: UefiWinAgentView {
                    enabled: st.agent.agent_mode,
                    connected: st.agent.agent_connected,
                    phase: &st.agent.agent_phase,
                    input_owner: &st.agent.input_owner,
                    host_file_grants_enabled: st.agent.host_file_grants_enabled,
                    agent_gen: st.agent.agent_gen,
                    session_gen: st.agent.session_gen,
                    mapped_windows: st.agent.mapped_windows,
                    frames_decoded: st.agent.frames_decoded,
                    events_sent: st.agent.events_sent,
                    launches_sent: st.agent.launches_sent,
                    launches_succeeded: st.agent.launches_succeeded,
                    launches_failed: st.agent.launches_failed,
                    clock_off_ms: st.agent.clock_off_ms,
                    forced_resets: st.agent.forced_resets,
                    concurrent_syn_resets: st.agent.concurrent_syn_resets,
                    last_launch_error: &st.agent.last_launch_error,
                },
                nvme_pci: &st.nvme_pci_summary,
                nvme_trace_tail: &st.nvme_trace_tail,
                hypercalls: &st.hypercalls,
                unseen_events: st.unseen_events,
                processors_json: processors,
                trace_tail: &st.trace_tail,
                debug_tail: &st.debug_tail,
                serial_tail: &st.serial_tail,
            },
        );
        out
    })
}

pub(super) struct SparseVmFramesGuard(pub(super) SparseVmId);

impl Drop for SparseVmFramesGuard {
    fn drop(&mut self) {
        let _ = mem::release_all_sparse_guest_frames(self.0);
    }
}

pub(super) struct RunningFlagGuard;

impl Drop for RunningFlagGuard {
    fn drop(&mut self) {
        UEFI_RUNNING.store(false, Ordering::Release);
        UEFI_AGENT_MODE.store(false, Ordering::Release);
        UEFI_STOP_REQ.store(false, Ordering::Release);
        UEFI_GRACEFUL_SHUTDOWN_REQ.store(false, Ordering::Release);
        UEFI_STORE_REQ.store(false, Ordering::Release);
        UEFI_NOBODY_WAITS.store(false, Ordering::Release);
        UEFI_GIVES_MEMORY.store(false, Ordering::Release);
        UEFI_ACPI_POWER_BUTTON_READY.store(false, Ordering::Release);
        *UEFI_ACTIVE_BACKING.lock() = None;
        crate::win_agent_host::clear_global_state();
        UEFI_STATUS.lock().running = false;
    }
}

pub(super) struct SvmEferGuard {
    pub(super) orig_efer: u64,
}

impl SvmEferGuard {
    pub(super) unsafe fn enable(hsave_pa: u64) -> Self {
        let orig_efer = unsafe { rdmsr(MSR_EFER) };
        if (orig_efer & EFER_SVME) == 0 {
            unsafe { wrmsr(MSR_EFER, orig_efer | EFER_SVME) };
        }
        unsafe { wrmsr(MSR_VM_HSAVE_PA, hsave_pa) };
        Self { orig_efer }
    }
}

impl Drop for SvmEferGuard {
    fn drop(&mut self) {
        if (self.orig_efer & EFER_SVME) == 0 {
            unsafe { wrmsr(MSR_EFER, self.orig_efer) };
        }
    }
}

pub(super) struct Boot {
    pub(super) exec: Box<UefiExecBox>,
    pub(super) guest_mem: Arc<GuestMemTable>,
    pub(super) npt: NptTable,
    pub(super) flash_frames: Vec<u64>,
    pub(super) fb_frames: [u64; BOCHS_FB_FRAMES],
    pub(super) bochs_fb_gpa: u64,
    pub(super) vm_id: SparseVmId,
    pub(super) boot_start_ns: u64,
    pub(super) fb_buf: BochsFbBuffer,
    pub(super) last_fb_present_ns: u64,
    pub(super) draws: bool,
    pub(super) last_periph_poll_ns: u64,
    pub(super) periph_dirty: bool,
    pub(super) last_net_rx_poll_ns: u64,
    pub(super) logged_vbe: bool,
    pub(super) logged_nvme: bool,
    pub(super) logged_tablet: bool,
    pub(super) logged_e1000: bool,
    pub(super) looks_at_start: bool,
    pub(super) apics: Apics,
    pub(super) wants_still: bool,
    pub(super) still: u32,
    pub(super) halted: u32,
    pub(super) halts: u64,
    pub(super) all_rest: u64,
    pub(super) shutdown_reason: String,
    pub(super) reset_req: Option<WarmResetSource>,
    pub(super) _frames: SparseVmFramesGuard,
    pub(super) copy: Option<Arc<stored::StoredGuest>>,
}

pub(super) struct Guest<'a> {
    pub(super) cfg: &'a UefiVmLaunchConfig,
    pub(super) fw_path: &'a str,
    pub(super) fw_bytes: Arc<Vec<u8>>,
    pub(super) fw_sha256: [u8; 32],
    pub(super) disk: UefiDiskSet,
    pub(super) mem_mib: usize,
    pub(super) ram_bytes: usize,
    pub(super) ram_layout: GuestRamLayout,
    pub(super) acpi_cfg: GuestAcpiConfig,
    pub(super) pages: &'static SvmProbePages,
    pub(super) base_int_ctl: u32,
    pub(super) vmcb_clean_supported: bool,
    pub(super) flush_tlb_ctrl: u8,
    pub(super) v_spec_ctrl: bool,
    pub(super) host_xsave: Option<HostXsaveCaps>,
    pub(super) host_ucode_rev: u64,
    pub(super) tsc_hz: u64,
    pub(super) flash_gpa: u64,
    pub(super) fw_frame_count: usize,
    pub(super) fw_start_off: usize,
    pub(super) fw_varstore_len: usize,
    pub(super) fw_varstore: Vec<u8>,
    pub(super) overlay_id: TempDiskOverlayId,
    pub(super) session_id: u64,
    pub(super) started_from: &'static str,
    pub(super) copy_refused: String,
    pub(super) called_ns: u64,
    pub(super) start_ns: u64,
    pub(super) deadline_ns: Option<u64>,
    pub(super) win_title: String,
    pub(super) window_sess: Option<live_window::Lease>,
    pub(super) net_binding: Binding,
    pub(super) win_binding: Option<Binding>,
    pub(super) agent_host: WinAgentHost,
    pub(super) preparation: Preparation,
    pub(super) give_way: GiveWay,
    pub(super) quiet: bool,
    pub(super) has_memory: bool,
    pub(super) may_leave: bool,
    pub(super) net_lease: Option<crate::net::guest::Lease>,
    pub(super) net_recovery: GuestNetRecovery,
    pub(super) rx_ip_scratch: [u8; GUEST_NET_MTU],
    pub(super) fb_publish_buf: Vec<u8>,
    pub(super) serial_out: Vec<u8>,
    pub(super) debug_out: Vec<u8>,
    pub(super) trace_log: Vec<String>,
    pub(super) nvme_trace: Vec<String>,
    pub(super) hypercalls: Vec<(u16, u64)>,
    pub(super) rests_empty: bool,
    pub(super) rests_until_ns: Option<u64>,
    pub(super) unseen_events: u64,
    pub(super) frames_presented: u64,
    pub(super) fb_blits_skipped: u64,
    pub(super) exits: u64,
    pub(super) yielded_ns: Option<u64>,
    pub(super) stood_ns: Option<u64>,
    pub(super) hlt_count_base: u64,
    pub(super) hlt_imm_base: u64,
    pub(super) yield_count: u64,
    pub(super) yield_wait_ns: u64,
    pub(super) max_yield_gap_ns: u64,
    pub(super) last_debug_snap_ns: u64,
    pub(super) last_error: String,
    pub(super) last_exit_code: u64,
    pub(super) last_rip: u64,
    pub(super) device_places: [u64; 8],
    pub(super) device_uses: usize,
    pub(super) cow_budget_configured: bool,
    pub(super) memory_question: Option<MemoryQuestion>,
    pub(super) warm_resets: WarmResetBudget,
}

pub(super) enum Slice {
    Preempted,
    Rest { until_ns: u64 },
    Ended,
}

pub(super) fn waits_for_memory(
    question: &mut Option<MemoryQuestion>,
    npt: &NptTable,
    role: Role,
    guest: Binding,
    name: &str,
    p: &mut Processor,
) -> Result<Option<Slice>, String> {
    if mem::free_guest_ram_bytes() < ROOM_FOR_DEVICES && npt.can_grow() {
        if role == Role::Preparation {
            return Err(String::from(OTHERS_NEED_MEMORY));
        }
        if question.is_none() {
            kprintln!(
                "[uefi] the guest stands still: {} MiB are free",
                mem::free_guest_ram_bytes() >> 20
            );
            *question = Some(MemoryQuestion::new(guest, name));
            UEFI_STATUS.lock().waits_for_memory = true;
        }
        p.hlt.on_yield();
        return Ok(Some(Slice::Rest {
            until_ns: cpu::now_nanos() + LOOK_FOR_MEMORY_NS,
        }));
    }
    if question.take().is_some() {
        kprintln!("[uefi] the guest has memory and goes on");
        UEFI_STATUS.lock().waits_for_memory = false;
    }
    Ok(None)
}

pub(super) struct UefiExecBox {
    pub(super) pci: VirtualPciBus,
    pub(super) vbe: BochsVbe,
    pub(super) nvme: VirtualNvme,
    pub(super) xhci: VirtualXhci,
    pub(super) e1000: VirtualE1000,
    pub(super) eth_bridge: GuestEthBridge,
    pub(super) pointer_route: WinPointerRouter,
    pub(super) ioapic: VirtualIoapic,
    pub(super) hpet: VirtualHpet,
    pub(super) acpi_pm: AcpiPm,
    pub(super) cmos: VirtualCmos,
    pub(super) hyperv: HyperVState,
    pub(super) legacy: LegacyPcState,
    pub(super) uart: Uart16550,
    pub(super) fw_cfg: FwCfg,
}
