//! Bare-metal AMD `SVM` UEFI (`OVMF.fd`) and Windows 11 guest hypervisor engine.
//!
//! Boots standard x86-64 UEFI firmware straight from the 16-bit real-mode reset vector
//! (`CS=0xF000, base=0xFFFF_0000, RIP=0xFFF0`) through 32-bit PEI into 64-bit DXE and
//! Windows 11 (`bootmgfw.efi` -> `winload.efi` -> `ntoskrnl.exe`) using:
//! - Sparse 2 MiB demand-paged AMD `NPT` (dynamic RAM + OVMF flash + 16 MiB Bochs VBE FB)
//! - Q35 virtual PCIe bus (`00:00.0` MCH, `00:02.0` Bochs VBE, `00:03.0` Virtual NVMe, `00:1F.0` LPC)
//! - Inbox-driver NVMe 1.4 controller (`NvmExpressDxe` & Windows `stornvme.sys`) with CoW protection
//! - ACPI 2.0+ (`RSDP/XSDT/FADT/MADT/MCFG/HPET/DSDT`) delivered via QEMU `fw_cfg` DMA
//! - Intel 82093AA I/O APIC, xAPIC/x2APIC, Virtual HPET, CMOS/RTC, Hyper-V enlightenments
//! - Live CranOS desktop window output via `live_window::publish_cpu_xrgb`

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::arch::asm;
use core::arch::x86_64::{__cpuid_count, _rdtsc};
use core::cell::UnsafeCell;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_acpi::{
    ACPI_ECAM_BASE, ACPI_ECAM_SIZE, ACPI_RESET_PORT, GuestAcpiConfig,
};
use cranos_runtime::guest_apics::{Apic, Apics, Start, topology};
use cranos_runtime::guest_eth::{
    DEFAULT_NET_RECOVERY_INTERVAL_NS, GUEST_MAC, GuestEthBridge, GuestNetRecovery,
};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::{GuestRamLayout, MAX_GUEST_RAM_MIB};
use cranos_runtime::guest_net::MTU as GUEST_NET_MTU;
use cranos_runtime::guest_room::Need;
use cranos_runtime::ioapic::{IOAPIC_MMIO_BASE, IOAPIC_MMIO_SIZE, VirtualIoapic};
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    NvmePciSummaryFields, UefiCowRejectView, UefiRegsView, UefiResultJsonView, UefiStatusJsonView,
    UefiVbeView, UefiWinAgentView, join_lines_into, push_capped_trace_with, push_hex_byte_lower,
    sync_string_vec_in_place, write_cow_full_error_into, write_eoi_retrigger_trace_into,
    write_managed_image_rev_tag_into, write_nvme_pci_summary_into, write_rdmsr_trace_into,
    write_uefi_result_json_into, write_uefi_status_json_into, write_utf8_lossy_tail_into,
    write_vmmcall_trace_into, write_warm_reset_nvme_trace_into, write_warm_reset_trace_into,
    write_wrmsr_trace_into,
};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_disk_idx_stack, format_fs_read_err, format_joined_3, format_joined_5,
    format_uefi_cannot_store_reason, format_uefi_managed_image_missing_err,
    format_uefi_nvme_not_found_err, format_uefi_ovmf_size_err, recycle_piece_buf,
    take_zeroed_piece_buf, with_uefi_namespace_backing_id, write_uefi_guest_fault_err_into,
    write_uefi_guest_mem_err_into, write_uefi_mmio_insn_err_into, write_uefi_npf_exec_err_into,
    write_uefi_npf_fetch_err_into, write_uefi_raw_hw_identity_into, write_uefi_stop_error_into,
    write_uefi_unexpected_vmexit_err_into, write_uefi_vmexit_shutdown_reason_into,
    write_uefi_warm_reset_limit_err_into,
};
use cranos_runtime::npt_plan::{NptDiff, NptMemoryType, NptPageSize, NptSpan, PAGE_2M};
use cranos_runtime::page_copies::StartPages;
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::surface::{BUTTON, Binding, FOCUS, KEY, MOTION, WHEEL};
use cranos_runtime::time_zone::Zone;
use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::{
    InlineFmtBuf, InlineUefiVcpuStates, format_uefi_core_waits_inline,
};
use cranos_runtime::vcpu_sched::{UEFI_SLOT, YieldOutcome};
use cranos_runtime::uefi_mmio::{UefiMmioBus, UefiMmioContext, UefiMmioOp, emulate_uefi_mmio};
use cranos_runtime::virtual_e1000::{
    VIRTUAL_E1000_BAR0_SIZE, VIRTUAL_E1000_GSI, VIRTUAL_E1000_IO_SIZE, VirtualE1000,
};
use cranos_runtime::read_blocks::ReadBlocks;
use cranos_runtime::virtual_nvme::{
    CowBudget, CowReject, CowRejectReason, Doorbells, FrozenCowLayer, LayeredCowOverlay, NVME_SECTOR_BYTES,
    NvmeBackend, NvmeGuestMem, NvmeNamespaceSpec, VIRTUAL_NVME_BAR0_SIZE, VirtualNvme,
};
use cranos_runtime::virtual_pci::{BOCHS_MMIO_SIZE, VirtualPciBus};
use cranos_runtime::virtual_xhci::{VIRTUAL_XHCI_BAR0_SIZE, VirtualXhci};
use cranos_runtime::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, VcpuEntryAction, VcpuHltController, X2APIC_MSR_BASE, X2APIC_MSR_END,
};
use cranos_runtime::win_lifecycle::{
    ActiveWindowsBacking, TempDiskContainer, TempDiskOverlayId, TempDiskUsage, TempDiskWarning,
    TempDiskWarningTracker, classify_uefi_disk_spec_with_mode,
};
use cranos_runtime::win_snapshot::{BinReader, BinWriter};
use cranos_runtime::windows_container::{GiveWay, MOST_PROCESSORS, Next, Preparation, Work};
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_GPA, BOCHS_FB_SIZE, BochsFbBuffer, BochsVbe, DEFAULT_MAX_WARM_RESETS,
    FW_CFG_DATA_PORT, FW_CFG_DMA_HI_PORT, FW_CFG_DMA_LO_PORT, FW_CFG_SEL_PORT, FwCfg,
    CLOCK_PAGE, HPET_MMIO_BASE, HPET_MMIO_SIZE, HV_X64_MSR_EOI, HV_X64_MSR_HYPERCALL, HV_X64_MSR_ICR,
    CRASH_NOTIFY, HV_X64_MSR_CRASH_CTL, HV_X64_MSR_REFERENCE_TSC,
    HV_X64_MSR_TPR, HV_X64_MSR_VP_ASSIST_PAGE, HyperVState, Ps2Controller, RtcUtc,
    VBE_DISPI_DATA_PORT, VBE_DISPI_INDEX_PORT, VirtualCmos, VirtualHpet, WarmResetBudget,
    WarmResetOutcome, WarmResetSource, WinPointerRouter, clock_page, ovmf_varstore_header_len,
    ovmf_varstore_len,
};

use crate::ended_programs::MemoryQuestion;
use crate::npt::NptTable;
use crate::svm::{
    ControlPagesLease, EFER_LMA, EFER_SVME, GuestRegs, HostXsaveCaps, INTERCEPT_XSETBV, MSR_EFER,
    MSR_VM_HSAVE_PA, SAVE_CPL, SAVE_CR0, SAVE_CR3, SAVE_CR4, SAVE_CS, SAVE_DR6, SAVE_DR7,
    SAVE_DS, SAVE_EFER, SAVE_ES, SAVE_FS, SAVE_G_PAT, SAVE_GDTR, SAVE_GS, SAVE_IDTR, SAVE_LDTR,
    SAVE_RAX, SAVE_RFLAGS, SAVE_RIP, SAVE_RSP, SAVE_SS, SAVE_TR, SvmProbePages, Uart16550, V_INTR_MASKING,
    VMCB_CLEAN, VMCB_EVENTINJ, VMCB_EXITCODE, VMCB_EXITINFO1, VMCB_EXITINFO2, VMCB_EXITINTINFO,
    VMCB_GUEST_ASID, VMCB_INT_CTL, VMCB_INT_SHADOW, VMCB_INTERCEPT_EXCEPTIONS,
    VMCB_INTERCEPT_MISC1, VMCB_INTERCEPT_MISC2, VMCB_IOPM_BASE_PA, VMCB_MSRPM_BASE_PA, VMCB_N_CR3,
    VMCB_NEXT_RIP, VMCB_NP_ENABLE, VMCB_TLB_CONTROL, VMCB_TSC_OFFSET, VMEXIT_CPUID, VMEXIT_HLT,
    VMEXIT_INTR, VMEXIT_IOIO, VMEXIT_MSR, VMEXIT_NMI, VMEXIT_NPF, VMEXIT_PAUSE, VMEXIT_VMMCALL,
    VMEXIT_XSETBV, XsaveState, handle_guest_xsetbv, probe_host_xsave_avx, rd_u16, rd_u32, rd_u64,
    rdmsr, require_svm_caps, run_vmrun_with_state, wr_u8, wr_u32, wr_u64, write_seg, wrmsr,
};
use crate::svm_smp::{PooledGuest, Turn};
use crate::sync::SpinMutex;
use crate::vm_snapshot_store::system::Missing;
use crate::win_agent_host::{WinAgentHost, WinAgentTelemetry};
use crate::{cpu, kprintln, live_window, mem, own_core, svm_smp};
use device_events::*;
use processors::*;

mod device_events;
pub mod processors;
mod settings;
pub mod stored;
pub mod windows_base;

const MAX_OVMF_BYTES: usize = 8 << 20;
const LAPIC_BASE: u64 = 0xFEE0_0000;
const LAPIC_END: u64 = LAPIC_BASE + 0x1000;
/// A device writes the data of one request into this much new memory at most: 32 pages of 4 KiB, and each
/// of them can lie in its own piece of 2 MiB.
const ROOM_FOR_DEVICES: usize = 32 * PAGE_2M as usize;
const BOCHS_FB_FRAMES: usize = (BOCHS_FB_SIZE / PAGE_2M) as usize;
const MAX_DEBUG_LOG_BYTES: usize = 32 * 1024;
const VMEXIT_SHUTDOWN: u64 = 0x7F;
const VMEXIT_VINTR: u64 = 0x64;
const INTERCEPT_VINTR: u32 = 1 << 4;
const BASE_MISC1_INTERCEPTS: u32 =
    (1 << 0) | (1 << 1) | (1 << 18) | (1 << 24) | (1 << 27) | (1 << 28) | (1 << 31);
const SLICE_BUDGET_NS: u64 = 4_000_000; // 4 ms cooperative slice so desktop stays 60+ fps
/// Each event for a sleeping guest comes with [`wake`], so this is only a limit for a mistake. The status counts
/// the mistakes (`unseen_events`).
const LONGEST_REST_NS: u64 = 100_000_000;
/// The log shows so many mistakes of one guest.
const MOST_UNSEEN_LINES: u64 = 8;
/// The guest cannot take a waiting event yet, for example because its network card has no free buffer.
const LOOK_AGAIN_NS: u64 = 1_000_000;
/// A guest that stands still for memory looks for free memory so often.
const LOOK_FOR_MEMORY_NS: u64 = 10_000_000;
const SLICE_MAX_EXITS: u32 = 2048; // Hard exit cap per cooperative slice (never starve Core 0)
/// The guest waits long for a lock. The answer needs no work.
const HV_CALL_NOTIFY_LONG_SPIN_WAIT: u16 = 0x0008;
const HV_STATUS_INVALID_HYPERCALL_CODE: u64 = 2;
const X2APIC_MSR_ICR: u32 = 0x830;
/// An event of the type 2 with the number 2.
const INJECT_NMI: u64 = 1 << 31 | 2 << 8 | 2;
/// Windows knows fewer calls. A faulty guest could try all numbers.
const MOST_HYPERCALLS: usize = 32;
const FB_PRESENT_INTERVAL_NS: u64 = 16_666_667; // 60 Hz desktop window refresh
const NET_RX_POLL_INTERVAL_NS: u64 = 250_000; // 4 kHz active-loop RX poll; HLT/refill polls immediately
const NET_RX_BURST_MAX: usize = 16;
const DEBUG_SNAPSHOT_INTERVAL_NS: u64 = 250_000_000; // Throttle heavy guest-memory status snapshots
const DEFAULT_FIRMWARE_PATH: &str = "vol0:/cranos/OVMF.fd";
const ESP_FIRMWARE_PATH: &str = "/esp/EFI/cranos/OVMF.fd";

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

static UEFI_RUNNING: AtomicBool = AtomicBool::new(false);
/// The session of the guest that the cores of the pool run. Without one it is 0.
static UEFI_IN_POOL: AtomicU64 = AtomicU64::new(0);
/// All wakes of each processor: the calls of [`wake`] and the interrupts from the other processor.
static UEFI_WAKES: [AtomicU64; MOST_PROCESSORS] = [const { AtomicU64::new(0) }; MOST_PROCESSORS];
static UEFI_AGENT_MODE: AtomicBool = AtomicBool::new(false);
static UEFI_STOP_REQ: AtomicBool = AtomicBool::new(false);
static UEFI_GRACEFUL_SHUTDOWN_REQ: AtomicBool = AtomicBool::new(false);
static UEFI_STORE_REQ: AtomicBool = AtomicBool::new(false);
/// CranOS prepares Windows in the background.
static UEFI_NOBODY_WAITS: AtomicBool = AtomicBool::new(false);
/// This preparation ends, because a program of a person needs its memory.
static UEFI_GIVES_MEMORY: AtomicBool = AtomicBool::new(false);

const OTHERS_NEED_MEMORY: &str = "other programs use the memory";

/// Ends a preparation of Windows that nobody waits for. Returns false when none runs. CranOS prepares it
/// again later.
pub fn gives_memory() -> bool {
    let runs = UEFI_NOBODY_WAITS.load(Ordering::Acquire) && crate::win_agent_host::pending_launches().is_empty();
    if runs {
        UEFI_GIVES_MEMORY.store(true, Ordering::Release);
        wake();
    }
    runs
}
/// How often the guest asked for the time of CranOS since its start, see `win_platform::CLOCK_PAGE`.
static UEFI_CLOCK_READS: AtomicU64 = AtomicU64::new(0);
/// The time of the last read.
static UEFI_CLOCK_READ_NS: AtomicU64 = AtomicU64::new(0);
static UEFI_ROLE: SpinMutex<Role> = SpinMutex::new(Role::Desktop);
static UEFI_ACPI_POWER_BUTTON_READY: AtomicBool = AtomicBool::new(false);
static UEFI_ACTIVE_BACKING: SpinMutex<Option<ActiveWindowsBacking>> = SpinMutex::new(None);
static UEFI_BG_TASK: SpinMutex<Option<Pin<Box<dyn Future<Output = ()> + Send>>>> =
    SpinMutex::new(None);

static UEFI_PENDING_TOAST_ERR: SpinMutex<Option<String>> = SpinMutex::new(None);
static NEXT_TEMP_DISK_OVERLAY_ID: AtomicU64 = AtomicU64::new(1);
static TEMP_DISK_TRACKER: SpinMutex<TempDiskWarningTracker> =
    SpinMutex::new(TempDiskWarningTracker::new());

struct TempDiskOverlayGuard(TempDiskOverlayId);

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

fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn managed_image_rev_tag(file: &mut crate::ext4::OpenFile) -> String {
    let mut hdr = [0u8; 4096];
    let _ = read_ext4_range(file, 0, &mut hdr);
    let mut out = String::with_capacity(48);
    write_managed_image_rev_tag_into(&mut out, file.size(), fnv1a_64_bytes(&hdr));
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

/// Why a guest for programs did not start: the reason follows.
const NO_COPY: &str = "no stored Windows fits: ";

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
    pub fn programs(disk: String, backing: Option<ActiveWindowsBacking>, label: Option<String>) -> Self {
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
    let backing = cfg
        .backing_override
        .clone()
        .unwrap_or_else(|| classify_uefi_disk_spec_with_mode(cfg.disk_spec.as_deref(), cfg.agent_mode));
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
struct UefiStatus {
    running: bool,
    firmware: String,
    disk: String,
    mem_mib: usize,
    exits: u64,
    elapsed_ms: u64,
    vbe_enabled: bool,
    vbe_width: u16,
    vbe_height: u16,
    vbe_bpp: u16,
    bochs_fb_gpa: u64,
    nvme_bar_gpa: u64,
    xhci_bar_gpa: u64,
    tablet_active: bool,
    tablet_reports: u64,
    xhci_cmds: u64,
    xhci_ep0: u64,
    xhci_port_resets: u32,
    e1000_bar_gpa: u64,
    e1000_io_bar: u16,
    e1000_link_up: bool,
    e1000_tx_frames: u64,
    e1000_rx_frames: u64,
    e1000_irqs: u64,
    e1000_dhcp_acks: u64,
    e1000_arp_replies: u64,
    net_lease_active: bool,
    net_lease_recoveries: u64,
    agent: WinAgentTelemetry,
    nvme_reads: u64,
    nvme_writes: u64,
    nvme_read_us: u64,
    nvme_write_us: u64,
    /// The bytes that came from the image. The other ones were in the RAM.
    nvme_image_bytes: u64,
    /// The part of them that a guest of this stored system read before.
    nvme_image_bytes_again: u64,
    nvme_doorbells: Doorbells,
    cow_pages: usize,
    cow_cap_pages: usize,
    cow_allocated_bytes: usize,
    cow_overflows: u64,
    cow_first_reject: Option<CowReject>,
    frames_presented: u64,
    fb_blits_skipped: u64,
    halted: bool,
    hlt_count: u64,
    hlt_immediate_wakes: u64,
    yield_count: u64,
    yield_wait_us: u64,
    max_yield_gap_us: u64,
    warm_resets: u32,
    last_reset_source: String,
    /// "firmware" or "copy".
    started_from: &'static str,
    /// Why this start could not use the stored guest.
    copy_refused: String,
    /// Why CranOS could not store this guest.
    store_error: String,
    processors: usize,
    /// The guest stands still until another program gives memory back.
    waits_for_memory: bool,
    /// The last stop error of Windows. A restart of the guest keeps it.
    stop_error: String,
    /// The time from the call to the first instruction of the guest.
    start_us: u64,
    /// Pieces of 2 MiB that this container copied before its first write to them.
    memory_copies: u64,
    memory_copied_bytes: u64,
    shutdown_reason: String,
    last_error: String,
    last_exit_code: u64,
    last_rip: u64,
    last_rax: u64,
    last_rcx: u64,
    last_rdx: u64,
    last_rsp: u64,
    last_r8: u64,
    last_r9: u64,
    last_rflags: u64,
    last_cr0: u64,
    last_cr2: u64,
    last_cr3: u64,
    last_cr4: u64,
    last_pre_code_hex: String,
    last_code_hex: String,
    stack_top: Vec<u64>,
    bugcheck_data: Vec<u64>,
    nvme_pci_summary: String,
    nvme_trace_tail: Vec<String>,
    hypercalls: Vec<(u16, u64)>,
    unseen_events: u64,
    trace_tail: String,
    debug_tail: String,
    serial_tail: String,
}

static UEFI_STATUS: SpinMutex<UefiStatus> = SpinMutex::new(UefiStatus {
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
    nvme_doorbells: Doorbells { count: 0, requests: 0, most: 0 },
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

fn cow_reject_view(r: CowReject) -> UefiCowRejectView<'static> {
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
        )
    {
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
    let mut processors_buf = InlineFmtBuf::<384>::new();
    let _ = core::fmt::write(
        &mut processors_buf,
        format_args!("{}", processors::status_json(count)),
    );
    let processors = processors_buf.as_str();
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
            processors_json: &processors,
            trace_tail: &st.trace_tail,
            debug_tail: &st.debug_tail,
            serial_tail: &st.serial_tail,
        },
    );
    out
}

struct SparseVmFramesGuard(SparseVmId);

impl Drop for SparseVmFramesGuard {
    fn drop(&mut self) {
        let _ = mem::release_all_sparse_guest_frames(self.0);
    }
}

struct RunningFlagGuard;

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

struct SvmEferGuard {
    orig_efer: u64,
}

impl SvmEferGuard {
    unsafe fn enable(hsave_pa: u64) -> Self {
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

/// One start of a guest, from the firmware or from the copy until a reset or the end.
///
/// Rust drops the fields in this order. So the memory goes after its users. The copy goes last, because the
/// memory of the guest can still use it.
struct Boot {
    exec: Box<UefiExecBox>,
    guest_mem: Arc<GuestMemTable>,
    npt: NptTable,
    flash_frames: Vec<u64>,
    fb_frames: [u64; BOCHS_FB_FRAMES],
    bochs_fb_gpa: u64,
    vm_id: SparseVmId,
    boot_start_ns: u64,
    fb_buf: BochsFbBuffer,
    last_fb_present_ns: u64,
    /// The guest ran after the last picture, so its screen can be a different one.
    draws: bool,
    last_net_rx_poll_ns: u64,
    logged_vbe: bool,
    logged_nvme: bool,
    logged_tablet: bool,
    logged_e1000: bool,
    looks_at_start: bool,
    apics: Apics,
    /// Each processor stands still at its next step, because CranOS stores the guest.
    wants_still: bool,
    /// One bit for each other processor that rests between two instructions. The holder of the lock can read it.
    still: u32,
    /// One bit for each processor that did not run since its last `HLT`.
    halted: u32,
    /// See [`Work`].
    halts: u64,
    all_rest: u64,
    shutdown_reason: String,
    reset_req: Option<WarmResetSource>,
    _frames: SparseVmFramesGuard,
    copy: Option<Arc<stored::StoredGuest>>,
}

/// The part of a guest that stays over a reset.
struct Guest<'a> {
    cfg: &'a UefiVmLaunchConfig,
    fw_path: &'a str,
    fw_bytes: Vec<u8>,
    disk: UefiDiskSet,
    mem_mib: usize,
    ram_bytes: usize,
    ram_layout: GuestRamLayout,
    acpi_cfg: GuestAcpiConfig,
    pages: &'static SvmProbePages,
    base_int_ctl: u32,
    host_xsave: Option<HostXsaveCaps>,
    host_ucode_rev: u64,
    tsc_hz: u64,
    flash_gpa: u64,
    fw_frame_count: usize,
    fw_start_off: usize,
    fw_varstore_len: usize,
    fw_varstore: Vec<u8>,
    overlay_id: TempDiskOverlayId,
    session_id: u64,
    started_from: &'static str,
    copy_refused: String,
    called_ns: u64,
    start_ns: u64,
    deadline_ns: Option<u64>,
    win_title: String,
    window_sess: Option<live_window::Lease>,
    net_binding: Binding,
    win_binding: Option<Binding>,
    agent_host: WinAgentHost,
    preparation: Preparation,
    give_way: GiveWay,
    quiet: bool,
    has_memory: bool,
    may_leave: bool,
    net_lease: Option<crate::net::guest::Lease>,
    net_recovery: GuestNetRecovery,
    rx_ip_scratch: [u8; GUEST_NET_MTU],
    fb_publish_buf: Vec<u8>,
    serial_out: Vec<u8>,
    debug_out: Vec<u8>,
    trace_log: Vec<String>,
    nvme_trace: Vec<String>,
    /// The numbers of the calls to Hyper-V and how often the guest made each of them.
    hypercalls: Vec<(u16, u64)>,
    /// The last rest of the first processor began without a waiting event.
    rests_empty: bool,
    /// The first processor rests until this time. Another one that rests then looks for the devices.
    rests_until_ns: Option<u64>,
    /// The guest found an event after a rest, but nobody called [`wake`] for it.
    unseen_events: u64,
    frames_presented: u64,
    fb_blits_skipped: u64,
    exits: u64,
    /// The first processor stopped at this time, for a rest or for other work of the core.
    yielded_ns: Option<u64>,
    /// The preparation stands still since this time, because a program starts.
    stood_ns: Option<u64>,
    hlt_count_base: u64,
    hlt_imm_base: u64,
    yield_count: u64,
    yield_wait_ns: u64,
    max_yield_gap_ns: u64,
    last_debug_snap_ns: u64,
    last_error: String,
    last_exit_code: u64,
    last_rip: u64,
    /// The last places in the memory of devices that the guest used. A driver that waits forever shows its
    /// device here.
    device_places: [u64; 8],
    device_uses: usize,
    cow_budget_configured: bool,
    memory_question: Option<MemoryQuestion>,
    warm_resets: WarmResetBudget,
}

/// Why a processor gives its core back.
enum Slice {
    /// It can go on at once.
    Preempted,
    /// It needs no core before this time.
    Rest { until_ns: u64 },
    /// [`Boot::reset_req`] or [`Boot::shutdown_reason`] says why.
    Ended,
}

/// The guest or one of its devices can need new memory now. Without memory the guest stands still before this step,
/// so it loses nothing. The step runs again when another program gave memory back.
fn waits_for_memory(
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
            kprintln!("[uefi] the guest stands still: {} MiB are free", mem::free_guest_ram_bytes() >> 20);
            *question = Some(MemoryQuestion::new(guest, name));
            UEFI_STATUS.lock().waits_for_memory = true;
        }
        p.hlt.on_yield();
        return Ok(Some(Slice::Rest { until_ns: cpu::now_nanos() + LOOK_FOR_MEMORY_NS }));
    }
    if question.take().is_some() {
        kprintln!("[uefi] the guest has memory and goes on");
        UEFI_STATUS.lock().waits_for_memory = false;
    }
    Ok(None)
}

/// The emulated devices of a guest.
struct UefiExecBox {
    pci: VirtualPciBus,
    vbe: BochsVbe,
    nvme: VirtualNvme,
    xhci: VirtualXhci,
    e1000: VirtualE1000,
    eth_bridge: GuestEthBridge,
    pointer_route: WinPointerRouter,
    ioapic: VirtualIoapic,
    hpet: VirtualHpet,
    acpi_pm: AcpiPm,
    cmos: VirtualCmos,
    hyperv: HyperVState,
    legacy: LegacyPcState,
    uart: Uart16550,
    fw_cfg: FwCfg,
}

/// Where the unchanged blocks of a disk come from. CranOS never writes there.
#[derive(Clone)]
enum DiskSource {
    /// `vol0:/cranos/win11.img`
    File { path: String, file: crate::ext4::OpenFile },
    /// `disk:0`, a disk of the computer.
    Raw { disk_idx: usize, hw_identity: String },
    /// A small disk that CranOS makes itself.
    Memory { name: &'static str, bytes: Arc<Vec<u8>> },
}

impl DiskSource {
    fn read(&mut self, at: u64, to: &mut [u8]) -> bool {
        match self {
            // Only the desktop core uses the drives.
            Self::File { file, .. } => own_core::read_on_desktop(|| read_ext4_range(file, at, to)),
            Self::Raw { disk_idx, .. } => {
                own_core::read_on_desktop(|| crate::nvme::read_bytes(*disk_idx, at, to).is_ok())
            }
            Self::Memory { bytes, .. } => {
                let bytes = bytes.get(at as usize..).unwrap_or_default();
                let len = bytes.len().min(to.len());
                to[..len].copy_from_slice(&bytes[..len]);
                to[len..].fill(0);
                true
            }
        }
    }
}

/// Counts what a guest reads from the image. A second read of a block shows what CranOS could keep in the RAM.
#[derive(Default)]
struct ImageReads {
    /// All containers of a stored guest share it.
    blocks: Arc<SpinMutex<ReadBlocks>>,
    bytes: u64,
    again: u64,
    /// A second handle of the image. It is away while a processor reads with it.
    reader: Option<DiskSource>,
    away: bool,
    /// The next read for a command of the guest.
    wanted: Option<(u64, usize)>,
    /// The blocks that came for the waiting commands.
    here: Vec<Piece>,
    /// Recycled zeroable piece buffers to avoid per-fetch heap thrash.
    free_bufs: Vec<Vec<u8>>,
    /// The last command found no block.
    missing: bool,
}

/// Bytes of an image and their place in it.
struct Piece {
    at: u64,
    bytes: Vec<u8>,
    good: bool,
    /// The running command took bytes of it.
    used: bool,
}

/// How a reader of a disk gets blocks from the image.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Blocks {
    /// It waits for the disk.
    Now,
    /// A command of the guest ends without them. It runs again after a processor fetched them, see [`Fetch`].
    Later,
}

/// One read of an image for a command of the guest. A processor of the guest does it without the lock of the guest.
struct Fetch {
    /// The number of the disk.
    disk: usize,
    source: DiskSource,
    piece: Piece,
    took_ns: u64,
}

impl Fetch {
    fn read(&mut self) {
        let since = cpu::now_nanos();
        self.piece.good = self.source.read(self.piece.at, &mut self.piece.bytes);
        self.took_ns = cpu::now_nanos().saturating_sub(since);
    }
}

impl ImageReads {
    fn read(&mut self, source: &mut DiskSource, at: u64, to: &mut [u8], blocks: Blocks) -> bool {
        if matches!(source, DiskSource::Memory { .. }) {
            return source.read(at, to);
        }
        let end = at + to.len() as u64;
        if let Some(piece) = self.here.iter_mut().find(|piece| piece.at <= at && end <= piece.at + piece.bytes.len() as u64) {
            piece.used = true;
            to.copy_from_slice(&piece.bytes[(at - piece.at) as usize..][..to.len()]);
            return piece.good;
        }
        if blocks == Blocks::Later {
            self.missing = true;
            if !self.away {
                self.wanted.get_or_insert((at, to.len()));
            }
            return false;
        }
        self.count(at, to.len());
        source.read(at, to)
    }

    fn count(&mut self, at: u64, bytes: usize) {
        self.bytes += bytes as u64;
        self.again += self.blocks.lock().note(at, bytes);
    }

    /// A command with an answer needs its blocks no more. The blocks of a waiting command stay.
    fn command_ended(&mut self) {
        let waits = self.missing;
        let mut idx = 0;
        while idx < self.here.len() {
            if core::mem::take(&mut self.here[idx].used) && !waits {
                let piece = self.here.swap_remove(idx);
                recycle_piece_buf(&mut self.free_bufs, piece.bytes, 8, 512 * 1024);
            } else {
                idx += 1;
            }
        }
    }
}

/// One disk of the guest. Its changed blocks lie in the RAM above the source.
struct GuestDisk {
    source: DiskSource,
    image: ImageReads,
    total_sectors: u64,
    cow: LayeredCowOverlay,
    reads: u64,
    writes: u64,
    read_ns: u64,
    write_ns: u64,
}

/// Multi-namespace wrapper exposing 1..=N read-only CoW disks over one NVMe 1.4 controller
/// backed by a single shared VM-wide [`CowBudget`].
struct UefiDiskSet {
    /// Empty for a guest without a disk, such as the UEFI shell.
    namespaces: Vec<GuestDisk>,
    budget: CowBudget,
    /// Blocks of an image came. The commands can run again.
    arrived: bool,
}

impl UefiDiskSet {
    fn open(spec: Option<&str>) -> Result<Self, String> {
        let budget = CowBudget::for_host_heap(mem::heap_free_bytes());
        let Some(raw) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self {
                namespaces: Vec::new(),
                budget,
                arrived: false,
            });
        };
        if raw.eq_ignore_ascii_case("disk:auto") || raw.eq_ignore_ascii_case("auto") {
            let mut namespaces = Vec::new();
            // Prefer a dedicated Windows Boot Manager virtual ESP image on NSID 1 when staged
            // so OVMF always chainloads bootmgfw.efi rather than host GRUB/CranOS, followed by
            // all physical NVMe disks (CoW) so BCD locates the real Windows OS partition (`winsys`).
            for esp_cand in [
                "vol0:/cranos/win_boot_esp.img",
                "vol0:/cranos/win_esp_test.img",
            ] {
                if let Ok(esp) = GuestDisk::open(esp_cand) {
                    namespaces.push(esp);
                    break;
                }
            }
            let count = crate::nvme::disk_count();
            for idx in 0..count {
                let disk_spec = format_disk_idx_stack(idx);
                if let Ok(disk) = GuestDisk::open(disk_spec.as_str()) {
                    namespaces.push(disk);
                }
            }
            if namespaces.is_empty() {
                return Err(String::from("no NVMe disks or Windows image found for disk:auto"));
            }
            return Ok(Self { namespaces, budget, arrived: false });
        }
        // Accept comma-separated multi-disk specs (e.g. "vol0:/cranos/win_boot_esp.img,disk:0,disk:1").
        if raw.contains(',') {
            let mut namespaces = Vec::new();
            for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                namespaces.push(GuestDisk::open(part)?);
            }
            return Ok(Self { namespaces, budget, arrived: false });
        }
        Ok(Self {
            namespaces: alloc::vec![GuestDisk::open(raw)?],
            budget,
            arrived: false,
        })
    }

    /// A command waits for blocks and nobody reads them.
    fn wants_blocks(&self) -> bool {
        self.namespaces.iter().any(|disk| disk.image.wanted.is_some())
    }

    /// Takes the next read. The caller drops the lock of the guest, reads and brings the blocks back.
    fn take_fetch(&mut self) -> Option<Fetch> {
        let (at, disk) = self.namespaces.iter_mut().enumerate().find(|(_, disk)| disk.image.wanted.is_some())?;
        let (from, bytes) = disk.image.wanted.take()?;
        disk.image.count(from, bytes);
        disk.image.away = true;
        let source = disk.image.reader.take().unwrap_or_else(|| disk.source.clone());
        let piece_bytes = take_zeroed_piece_buf(&mut disk.image.free_bufs, bytes);
        Some(Fetch { disk: at, source, piece: Piece { at: from, bytes: piece_bytes, good: false, used: false }, took_ns: 0 })
    }

    /// The image never changes, so the blocks are right for each later command too.
    fn bring(&mut self, fetch: Fetch) {
        let disk = &mut self.namespaces[fetch.disk];
        disk.image.reader = Some(fetch.source);
        disk.image.away = false;
        disk.image.here.push(fetch.piece);
        disk.read_ns = disk.read_ns.saturating_add(fetch.took_ns);
        self.arrived = true;
    }

    /// Lets the disks begin with the changes of a stored guest. New changes go above them.
    fn begin_with(&mut self, changes: &[Arc<FrozenCowLayer>], read: Arc<SpinMutex<ReadBlocks>>) {
        // Only the first disk has an image.
        if let Some(disk) = self.namespaces.first_mut() {
            disk.image.blocks = read;
        }
        for (disk, changes) in self.namespaces.iter_mut().zip(changes) {
            disk.cow = LayeredCowOverlay::new_shared(changes.clone());
        }
    }

    /// Takes the changes out of the disks. The guest of these disks has ended.
    fn take_changes(&mut self) -> Vec<Arc<FrozenCowLayer>> {
        let take = |disk: &mut GuestDisk| core::mem::replace(&mut disk.cow, no_changes()).into_private().into_frozen();
        self.namespaces.iter_mut().map(|disk| Arc::new(take(disk))).collect()
    }

    fn configure_budget(&mut self, budget: CowBudget) {
        self.budget = budget;
    }

    fn namespace_specs(&mut self) -> Vec<NvmeNamespaceSpec> {
        if self.namespaces.is_empty() {
            return alloc::vec![NvmeNamespaceSpec::from_backing_and_gpt(0, b"cranos:uefi:empty", None)];
        }
        self.namespaces.iter_mut().map(GuestDisk::namespace_spec).collect()
    }

    fn stats(&self) -> (u64, u64) {
        self.namespaces.iter().fold((0u64, 0u64), |(r, w), ns| {
            (r.saturating_add(ns.reads), w.saturating_add(ns.writes))
        })
    }

    fn io_timing_us(&self) -> (u64, u64) {
        let (r_ns, w_ns) = self.namespaces.iter().fold((0u64, 0u64), |(r, w), ns| {
            (r.saturating_add(ns.read_ns), w.saturating_add(ns.write_ns))
        });
        (r_ns / 1000, w_ns / 1000)
    }

    /// The bytes from the images, and the part of them that a guest read before.
    fn image_bytes(&self) -> (u64, u64) {
        self.namespaces.iter().fold((0, 0), |(bytes, again), disk| (bytes + disk.image.bytes, again + disk.image.again))
    }

    fn cow_pages(&self) -> usize {
        self.budget.used_pages()
    }

    fn cow_cap_pages(&self) -> usize {
        self.budget.max_pages()
    }

    fn cow_allocated_bytes(&self) -> usize {
        self.budget.accounted_bytes()
    }

    fn cow_overflows(&self) -> u64 {
        self.budget.overflows()
    }

    fn cow_first_reject(&self) -> Option<CowReject> {
        self.budget.first_reject()
    }

    fn fatal_cow_reject(&self) -> Option<CowReject> {
        self.budget.fatal_reject()
    }

    /// Derives the exact reuse classification from the parsed and opened NVMe namespace set,
    /// including live image size + header revision fingerprint and agent capability.
    fn active_backing(&mut self, raw_spec: Option<&str>, agent_enabled: bool) -> ActiveWindowsBacking {
        if let Some(GuestDisk { source: DiskSource::File { path, file }, .. }) = self.namespaces.first_mut()
            && !raw_spec.is_some_and(|spec| spec.contains(','))
        {
            let rev_tag = managed_image_rev_tag(file);
            ActiveWindowsBacking::ManagedImage {
                profile_id: String::from("win11_shared"),
                image_path: path.clone(),
                overlay_id: String::from("win11_shared.overlay"),
                base_rev_tag: rev_tag,
                shared: true,
                agent_enabled,
            }
        } else {
            ActiveWindowsBacking::LegacyWholeDisk {
                disk_spec: String::from(raw_spec.unwrap_or("").trim()),
            }
        }
    }
}

impl NvmeBackend for UefiDiskSet {
    fn total_sectors(&self) -> u64 {
        self.namespaces.first().map_or(0, |disk| disk.total_sectors)
    }

    fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
        self.read_ns_sectors(1, lba, dst)
    }

    fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
        self.write_ns_sectors(1, lba, src)
    }

    fn namespace_count(&self) -> u32 {
        self.namespaces.len().max(1) as u32
    }

    fn namespace_sectors(&self, nsid: u32) -> u64 {
        if nsid >= 1 && (nsid as usize) <= self.namespaces.len() {
            self.namespaces[(nsid - 1) as usize].total_sectors
        } else {
            0
        }
    }

    fn read_ns_sectors(&mut self, nsid: u32, lba: u64, dst: &mut [u8]) -> bool {
        if nsid >= 1 && (nsid as usize) <= self.namespaces.len() {
            self.namespaces[(nsid - 1) as usize].read_sectors(lba, dst, Blocks::Later)
        } else {
            false
        }
    }

    fn write_ns_sectors(&mut self, nsid: u32, lba: u64, src: &[u8]) -> bool {
        if nsid >= 1 && (nsid as usize) <= self.namespaces.len() {
            let sectors = (src.len() as u64) / NVME_SECTOR_BYTES;
            match self.namespaces[(nsid - 1) as usize].write_sectors_budgeted(
                lba,
                src,
                &mut self.budget,
                Blocks::Later,
            ) {
                Ok(()) => true,
                Err(_) if self.namespaces[(nsid - 1) as usize].image.missing => false,
                Err(reason) => {
                    if self.budget.record_reject(nsid, lba, sectors, reason) {
                        kprintln!(
                            "[uefi] CoW write rejected (nsid={} lba={} sectors={} reason={} used={}/{} pages, slab={} MiB, heap_free={} MiB)",
                            nsid,
                            lba,
                            sectors,
                            reason.as_str(),
                            self.budget.used_pages(),
                            self.budget.max_pages(),
                            self.budget.slab_bytes() / (1024 * 1024),
                            mem::heap_free_bytes() / (1024 * 1024),
                        );
                    }
                    false
                }
            }
        } else {
            false
        }
    }

    fn take_missing(&mut self) -> bool {
        self.namespaces.iter_mut().any(|disk| core::mem::take(&mut disk.image.missing))
    }

    /// The guest dropped files. Their changed blocks go out of the memory of the computer.
    fn deallocate_ns_sectors(&mut self, nsid: u32, lba: u64, sector_count: u32) -> bool {
        let Some(disk) = (nsid as usize).checked_sub(1).and_then(|at| self.namespaces.get_mut(at)) else { return false };
        let bytes = u64::from(sector_count) * NVME_SECTOR_BYTES;
        disk.cow.drop_range(lba * NVME_SECTOR_BYTES, bytes, &mut self.budget);
        true
    }
}

impl GuestDisk {
    fn new(source: DiskSource, total_sectors: u64) -> Self {
        Self { source, image: ImageReads::default(), total_sectors, cow: no_changes(), reads: 0, writes: 0, read_ns: 0, write_ns: 0 }
    }

    fn open(raw: &str) -> Result<Self, String> {
        let disk_idx_str = raw
            .strip_prefix("disk:")
            .or_else(|| raw.strip_prefix("nvme").map(|s| s.strip_suffix(":cow").unwrap_or(s)));
        if let Some(idx_str) = disk_idx_str
            && idx_str.bytes().all(|b| b.is_ascii_digit())
            && !idx_str.is_empty()
        {
            let disk_idx = idx_str
                .parse::<usize>()
                .map_err(|_| format_joined_3("invalid disk index in '", raw, "'"))?;
            let info = crate::nvme::disk_info(disk_idx)
                .ok_or_else(|| format_uefi_nvme_not_found_err(disk_idx))?;
            let total_sectors = (info.total_sectors * (info.sector_size as u64)) / NVME_SECTOR_BYTES;
            let mut hw_identity = String::new();
            write_uefi_raw_hw_identity_into(
                &mut hw_identity,
                info.serial.trim(),
                info.model.trim(),
                info.nsid,
                total_sectors,
            );
            return Ok(Self::new(DiskSource::Raw { disk_idx, hw_identity }, total_sectors));
        }
        let file = crate::ext4::OpenFile::open(raw)
            .map_err(|e| format_joined_5("failed to open disk image '", raw, "': ", e, ""))?;
        let total_sectors = file.size() / NVME_SECTOR_BYTES;
        Ok(Self::new(DiskSource::File { path: String::from(raw), file }, total_sectors))
    }

    fn namespace_spec(&mut self) -> NvmeNamespaceSpec {
        let mut page0 = [0u8; 4096];
        let gpt_lba1 = (self.total_sectors >= 2 && self.source.read(0, &mut page0)).then_some(&page0[512..1024]);
        let (prefix, tail) = match &self.source {
            DiskSource::File { path, .. } => ("file:", path.as_str()),
            DiskSource::Raw { hw_identity, .. } => ("", hw_identity.as_str()),
            DiskSource::Memory { name, .. } => ("", *name),
        };
        with_uefi_namespace_backing_id(prefix, tail, |backing_id| {
            NvmeNamespaceSpec::from_backing_and_gpt(self.total_sectors, backing_id, gpt_lba1)
        })
    }

    fn write_sectors_budgeted(
        &mut self,
        lba: u64,
        src: &[u8],
        budget: &mut CowBudget,
        blocks: Blocks,
    ) -> Result<(), CowRejectReason> {
        let sectors = (src.len() as u64) / NVME_SECTOR_BYTES;
        if lba.saturating_add(sectors) > self.total_sectors {
            return Err(CowRejectReason::InvalidRange);
        }
        let t0 = cpu::now_nanos();
        let (source, image) = (&mut self.source, &mut self.image);
        let res = self.cow.write_range_budgeted(lba * NVME_SECTOR_BYTES, src, budget, mem::heap_free_bytes, |off, buf| {
            image.read(source, off, buf, blocks)
        });
        self.image.command_ended();
        self.write_ns = self.write_ns.saturating_add(cpu::now_nanos().saturating_sub(t0));
        self.writes = self.writes.saturating_add(u64::from(res.is_ok()));
        res
    }

    fn read_sectors(&mut self, lba: u64, dst: &mut [u8], blocks: Blocks) -> bool {
        let sectors = (dst.len() as u64) / NVME_SECTOR_BYTES;
        if lba.saturating_add(sectors) > self.total_sectors {
            return false;
        }
        let t0 = cpu::now_nanos();
        let (source, image) = (&mut self.source, &mut self.image);
        let ok = self.cow.read_range(lba * NVME_SECTOR_BYTES, dst, |off, buf| image.read(source, off, buf, blocks));
        self.image.command_ended();
        self.read_ns = self.read_ns.saturating_add(cpu::now_nanos().saturating_sub(t0));
        self.reads = self.reads.saturating_add(u64::from(ok));
        ok
    }
}

fn no_changes() -> LayeredCowOverlay {
    LayeredCowOverlay::new_shared(Arc::new(FrozenCowLayer::empty()))
}

fn read_ext4_range(file: &mut crate::ext4::OpenFile, byte_off: u64, dst: &mut [u8]) -> bool {
    dst.fill(0);
    let mut got = 0usize;
    while got < dst.len() {
        match file.read_at(byte_off + got as u64, &mut dst[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(_) => return false,
        }
    }
    true
}

/// Writes into the memory of the guest. A container of a stored guest first gets a private piece here.
/// Each write of CranOS into the RAM of a guest goes through this function. The loop flushes the TLB
/// before the next entry when a piece moved.
fn write_guest(
    npt: &mut NptTable,
    mem: &GuestMemTable,
    vm_id: SparseVmId,
    gpa: u64,
    bytes: &[u8],
) -> bool {
    let frame = || mem::alloc_sparse_guest_frame(vm_id);
    npt.ensure_ram_range_writable_with(gpa, bytes.len(), frame, || {}).is_ok()
        && unsafe { mem.write_bytes(gpa, bytes) }
}

/// Demand-paging wrapper around `NptTable` + `GuestMemTable` so `NvmeGuestMem`
/// can fault demand-zeroed guest RAM chunks cleanly during NVMe DMA completions.
struct SharedNvmeMem<'a> {
    npt: &'a mut NptTable,
    mem: &'a GuestMemTable,
    vm_id: SparseVmId,
}

impl NvmeGuestMem for SharedNvmeMem<'_> {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        if self.mem.layout().gpa_to_offset(gpa, dst.len()).is_none() {
            return false;
        }
        let mut pos = 0usize;
        while pos < dst.len() {
            let cur = gpa + pos as u64;
            let rem = dst.len() - pos;
            if let Some((hpa, avail)) = self.mem.translate_chunk(cur, rem) {
                let take = avail.min(rem);
                unsafe {
                    core::ptr::copy_nonoverlapping(hpa as *const u8, dst[pos..].as_mut_ptr(), take);
                }
                pos += take;
            } else {
                let page_rem = (PAGE_2M - (cur & (PAGE_2M - 1))) as usize;
                let take = rem.min(page_rem);
                dst[pos..pos + take].fill(0);
                pos += take;
            }
        }
        true
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        if self.mem.layout().gpa_to_offset(gpa, src.len()).is_none() {
            return false;
        }
        write_guest(self.npt, self.mem, self.vm_id, gpa, src)
    }
}

/// Minimal 8259 PIC + 8254 PIT + i8042 PS/2 keyboard & auxiliary mouse state for OVMF & Windows.
struct LegacyPcState {
    pic_imr_master: u8,
    pic_imr_slave: u8,
    port61: u8,
    a20_port92: u8,
    cf9: u8,
    pending_reset: Option<WarmResetSource>,
    pit_latch: [u16; 3],
    pit_toggle: [bool; 3],
    ps2: Ps2Controller,
    vga_misc: u8,
    vga_seq_idx: u8,
    vga_crtc_idx: u8,
    vga_attr_flip: bool,
}

impl LegacyPcState {
    fn new() -> Self {
        Self {
            pic_imr_master: 0xFF,
            pic_imr_slave: 0xFF,
            port61: 0x00,
            a20_port92: 0x02, // A20 enabled
            cf9: 0x00,
            pending_reset: None,
            pit_latch: [0xFFFF; 3],
            pit_toggle: [false; 3],
            ps2: Ps2Controller::new(),
            vga_misc: 0x67,
            vga_seq_idx: 0,
            vga_crtc_idx: 0,
            vga_attr_flip: false,
        }
    }

    /// Everything except the keyboard and the mouse.
    fn save(&self, out: &mut BinWriter) {
        out.put_raw(&[self.pic_imr_master, self.pic_imr_slave, self.port61, self.a20_port92, self.cf9]);
        out.put_raw(&[self.vga_misc, self.vga_seq_idx, self.vga_crtc_idx]);
        out.put_bool(self.vga_attr_flip);
        for (latch, toggle) in self.pit_latch.into_iter().zip(self.pit_toggle) {
            out.put_u16(latch);
            out.put_bool(toggle);
        }
    }

    fn load(&mut self, from: &mut BinReader<'_>) -> Result<(), &'static str> {
        [self.pic_imr_master, self.pic_imr_slave, self.port61, self.a20_port92, self.cf9] = from.take_array()?;
        [self.vga_misc, self.vga_seq_idx, self.vga_crtc_idx] = from.take_array()?;
        self.vga_attr_flip = from.take_bool()?;
        for (latch, toggle) in self.pit_latch.iter_mut().zip(&mut self.pit_toggle) {
            *latch = from.take_u16()?;
            *toggle = from.take_bool()?;
        }
        Ok(())
    }

    fn has_reset_request(&self) -> bool {
        self.pending_reset.is_some()
    }

    fn take_reset_request(&mut self) -> Option<WarmResetSource> {
        self.pending_reset.take()
    }

    fn read_port(&mut self, port: u16, now_ns: u64) -> u8 {
        match port {
            0x0021 => self.pic_imr_master,
            0x00A1 => self.pic_imr_slave,
            0x0040..=0x0042 => {
                let ch = (port - 0x40) as usize;
                // 1.193182 MHz PIT down-counter
                let ticks = ((u128::from(now_ns) * 1_193_182) / 1_000_000_000) as u16;
                let val = 0xFFFFu16.wrapping_sub(ticks);
                self.pit_toggle[ch] = !self.pit_toggle[ch];
                if self.pit_toggle[ch] {
                    (val & 0xFF) as u8
                } else {
                    (val >> 8) as u8
                }
            }
            0x0060 => self.ps2.read_data(),
            0x0061 => {
                // Bit 4 toggles every ~15.085 us (DRAM refresh); Bit 5 = PIT ch2 output.
                let toggle = ((now_ns / 15_085) & 1) as u8;
                (self.port61 & 0x0F) | (toggle << 4) | (1 << 5)
            }
            0x0064 => self.ps2.read_status(),
            0x0092 => self.a20_port92,
            p if p == ACPI_RESET_PORT => self.cf9,
            0x03CC => self.vga_misc,
            0x03DA => {
                self.vga_attr_flip = false;
                // Toggle retrace bits so VGA/OVMF waits never spin forever.
                if ((now_ns / 8_000_000) & 1) == 0 { 0x09 } else { 0x00 }
            }
            _ => 0x00,
        }
    }

    fn write_port(&mut self, port: u16, val: u8) {
        match port {
            0x0021 => self.pic_imr_master = val,
            0x00A1 => self.pic_imr_slave = val,
            0x0040..=0x0042 => {
                let ch = (port - 0x40) as usize;
                self.pit_latch[ch] = u16::from(val);
            }
            0x0043 => {
                let ch = ((val >> 6) & 3) as usize;
                if ch < 3 {
                    self.pit_toggle[ch] = false;
                }
            }
            0x0060 => self.ps2.write_data(val),
            0x0061 => self.port61 = val & 0x0F,
            0x0064 => {
                self.ps2.write_cmd(val);
                if self.ps2.take_reset_request() {
                    self.pending_reset = Some(WarmResetSource::Ps2Fe);
                }
            }
            0x0092 => {
                let rising_reset = (self.a20_port92 & 0x01) == 0 && (val & 0x01) != 0;
                self.a20_port92 = val | 0x02;
                if rising_reset {
                    self.pending_reset = Some(WarmResetSource::Port92);
                }
            }
            p if p == ACPI_RESET_PORT => {
                let v = val & 0x0E;
                self.cf9 = v;
                if (v & 0x04) != 0 {
                    self.pending_reset = Some(WarmResetSource::PciCf9);
                }
            }
            0x03C2 => self.vga_misc = val,
            0x03C4 => self.vga_seq_idx = val,
            0x03D4 => self.vga_crtc_idx = val,
            _ => {}
        }
    }
}

/// Shadow MTRR state so OVMF `MtrrLib` configures cache attributes cleanly without `#GP`.
struct ShadowMtrrs {
    def_type: u64,
    var_base: [u64; 8],
    var_mask: [u64; 8],
    fixed: [u64; 11],
}

impl ShadowMtrrs {
    fn new() -> Self {
        Self {
            def_type: 0xC06, // MTRR enabled + fixed enabled + default WB
            var_base: [0; 8],
            var_mask: [0; 8],
            fixed: [0x0606_0606_0606_0606; 11],
        }
    }

    fn save(&self, out: &mut BinWriter) {
        let ranges = self.var_base.iter().chain(&self.var_mask).chain(&self.fixed);
        for &value in core::iter::once(&self.def_type).chain(ranges) {
            out.put_u64(value);
        }
    }

    fn load(&mut self, from: &mut BinReader<'_>) -> Result<(), &'static str> {
        let ranges = self.var_base.iter_mut().chain(&mut self.var_mask).chain(&mut self.fixed);
        for value in core::iter::once(&mut self.def_type).chain(ranges) {
            *value = from.take_u64()?;
        }
        Ok(())
    }

    fn fixed_idx(msr: u32) -> Option<usize> {
        match msr {
            0x250 => Some(0),
            0x258 => Some(1),
            0x259 => Some(2),
            0x268..=0x26F => Some(3 + (msr - 0x268) as usize),
            _ => None,
        }
    }

    fn read(&self, msr: u32) -> Option<u64> {
        match msr {
            0x00FE => Some(0x0508), // 8 variable MTRRs, fixed supported, WC supported
            0x02FF => Some(self.def_type),
            0x0200..=0x020F => {
                let idx = ((msr - 0x0200) / 2) as usize;
                if (msr & 1) == 0 {
                    Some(self.var_base[idx])
                } else {
                    Some(self.var_mask[idx])
                }
            }
            _ => Self::fixed_idx(msr).map(|i| self.fixed[i]),
        }
    }

    fn write(&mut self, msr: u32, val: u64) -> bool {
        match msr {
            0x02FF => {
                self.def_type = val;
                true
            }
            0x0200..=0x020F => {
                let idx = ((msr - 0x0200) / 2) as usize;
                if (msr & 1) == 0 {
                    self.var_base[idx] = val;
                } else {
                    self.var_mask[idx] = val;
                }
                true
            }
            _ => {
                if let Some(i) = Self::fixed_idx(msr) {
                    self.fixed[i] = val;
                    true
                } else {
                    false
                }
            }
        }
    }
}

/// Reads guest physical bytes from either guest RAM (`GuestMemTable`) or the OVMF flash buffer.
unsafe fn read_phys_u8(
    mem: &GuestMemTable,
    flash_gpa: u64,
    flash_frames: &[u64],
    gpa: u64,
) -> Option<u8> {
    let flash_len = (flash_frames.len() as u64) * PAGE_2M;
    if gpa >= flash_gpa && gpa < flash_gpa + flash_len {
        let off = (gpa - flash_gpa) as usize;
        let hpa = flash_frames[off >> 21] + ((off as u64) & (PAGE_2M - 1));
        return Some(unsafe { core::ptr::read_volatile(hpa as *const u8) });
    }
    unsafe { mem.read_u8(gpa) }
}

/// Translates a guest linear address (`gva`) to GPA across ALL x86 execution modes:
/// - Real mode / 32-bit flat protected mode (`CR0.PG == 0`): identity `gva`
/// - 64-bit long mode (`EFER.LMA == 1`): 4-level page-table walk
/// - 32-bit PAE paging (`CR4.PAE == 1`): 3-level 64-bit PTE walk
/// - 32-bit legacy paging: 2-level 32-bit PDE/PTE walk
unsafe fn translate_any_mode(
    mem: &GuestMemTable,
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    gva: u64,
) -> Option<u64> {
    if (cr0 & 0x8000_0000) == 0 {
        return Some(gva & 0xFFFF_FFFF);
    }
    if (efer & EFER_LMA) != 0 {
        return unsafe { crate::svm_mmio::translate_gva(mem, cr3, gva) };
    }
    let va32 = gva & 0xFFFF_FFFF;
    if (cr4 & (1 << 5)) != 0 {
        // 32-bit PAE
        const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;
        let pdpt = cr3 & 0xFFFF_FFE0;
        let e3 = unsafe { mem.read_u64(pdpt + ((va32 >> 30) & 3) * 8)? };
        if (e3 & 1) == 0 {
            return None;
        }
        let e2 = unsafe { mem.read_u64((e3 & ADDR_MASK) + ((va32 >> 21) & 0x1FF) * 8)? };
        if (e2 & 1) == 0 {
            return None;
        }
        if (e2 & (1 << 7)) != 0 {
            return Some((e2 & 0x000F_FFFF_FFE0_0000) | (va32 & 0x001F_FFFF));
        }
        let e1 = unsafe { mem.read_u64((e2 & ADDR_MASK) + ((va32 >> 12) & 0x1FF) * 8)? };
        if (e1 & 1) == 0 {
            return None;
        }
        Some((e1 & ADDR_MASK) | (va32 & 0xFFF))
    } else {
        // Legacy 32-bit 2-level paging
        let pd = cr3 & 0xFFFF_F000;
        let pde = unsafe { mem.read_u32(pd + ((va32 >> 22) & 0x3FF) * 4)? } as u64;
        if (pde & 1) == 0 {
            return None;
        }
        if (pde & (1 << 7)) != 0 {
            return Some((pde & 0xFFC0_0000) | (va32 & 0x003F_FFFF));
        }
        let pte = unsafe { mem.read_u32((pde & 0xFFFF_F000) + ((va32 >> 12) & 0x3FF) * 4)? } as u64;
        if (pte & 1) == 0 {
            return None;
        }
        Some((pte & 0xFFFF_F000) | (va32 & 0xFFF))
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn fetch_uefi_insn(
    mem: &GuestMemTable,
    flash_gpa: u64,
    flash_frames: &[u64],
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    cs_base: u64,
    rip: u64,
) -> Option<[u8; 15]> {
    let linear = if (efer & EFER_LMA) != 0 {
        rip
    } else {
        cs_base.wrapping_add(rip)
    };
    let mut buf = [0u8; 15];
    for (i, slot) in buf.iter_mut().enumerate() {
        let gpa = unsafe { translate_any_mode(mem, cr0, cr3, cr4, efer, linear.wrapping_add(i as u64))? };
        *slot = unsafe { read_phys_u8(mem, flash_gpa, flash_frames, gpa)? };
    }
    Some(buf)
}

fn regs_to_array(rax: u64, rsp: u64, r: &GuestRegs) -> [u64; 16] {
    [
        rax, r.rcx, r.rdx, r.rbx, rsp, r.rbp, r.rsi, r.rdi, r.r8, r.r9, r.r10, r.r11, r.r12,
        r.r13, r.r14, r.r15,
    ]
}

fn array_to_regs(gprs: &[u64; 16], rax: &mut u64, rsp: &mut u64, r: &mut GuestRegs) {
    *rax = gprs[0];
    r.rcx = gprs[1];
    r.rdx = gprs[2];
    r.rbx = gprs[3];
    *rsp = gprs[4];
    r.rbp = gprs[5];
    r.rsi = gprs[6];
    r.rdi = gprs[7];
    r.r8 = gprs[8];
    r.r9 = gprs[9];
    r.r10 = gprs[10];
    r.r11 = gprs[11];
    r.r12 = gprs[12];
    r.r13 = gprs[13];
    r.r14 = gprs[14];
    r.r15 = gprs[15];
}

struct SvmUefiMmioBus<'a, F> {
    npt: &'a mut NptTable,
    guest_mem: &'a GuestMemTable,
    vm_id: SparseVmId,
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    ram_tlb_flush: bool,
    mmio_fn: F,
}

impl<F> UefiMmioBus for SvmUefiMmioBus<'_, F>
where
    F: FnMut(UefiMmioOp, &mut NptTable) -> Option<u64>,
{
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        (self.mmio_fn)(op, self.npt)
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        unsafe { translate_any_mode(self.guest_mem, self.cr0, self.cr3, self.cr4, self.efer, gva) }
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        let mut off = 0usize;
        while off < dst.len() {
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096usize - ((cur_va as usize) & 0xFFF)).min(dst.len() - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            let mem = SharedNvmeMem {
                npt: self.npt,
                mem: self.guest_mem,
                vm_id: self.vm_id,
            };
            if !mem.read_gpa(pa, &mut dst[off..off + chunk]) {
                return false;
            }
            off += chunk;
        }
        true
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        let mut off = 0usize;
        while off < len {
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096usize - ((cur_va as usize) & 0xFFF)).min(len - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            if self.guest_mem.layout().gpa_to_offset(pa, chunk).is_none() {
                return false;
            }
            off += chunk;
        }
        true
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        // Two-phase atomic page-straddling write: translate and ensure every spanned page is
        // backed in NPT before writing any byte to guest RAM.
        let mut segs: [(u64, usize, usize); 2] = [(0, 0, 0); 2];
        let mut n_segs = 0usize;
        let mut off = 0usize;
        while off < src.len() {
            if n_segs >= segs.len() {
                return false;
            }
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096usize - ((cur_va as usize) & 0xFFF)).min(src.len() - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            if self.guest_mem.layout().gpa_to_offset(pa, chunk).is_none() {
                return false;
            }
            if self
                .npt
                .ensure_ram_range_writable_with(
                    pa,
                    chunk,
                    || mem::alloc_sparse_guest_frame(self.vm_id),
                    || {},
                )
                .is_err()
            {
                return false;
            }
            segs[n_segs] = (pa, off, chunk);
            n_segs += 1;
            off += chunk;
        }
        for &(pa, seg_off, chunk) in &segs[..n_segs] {
            if !unsafe { self.guest_mem.write_bytes(pa, &src[seg_off..seg_off + chunk]) } {
                return false;
            }
        }
        self.ram_tlb_flush = true;
        true
    }
}

fn push_capped_log(buf: &mut Vec<u8>, byte: u8) {
    if buf.len() >= MAX_DEBUG_LOG_BYTES {
        let drop_n = MAX_DEBUG_LOG_BYTES / 4;
        buf.drain(..drop_n);
    }
    buf.push(byte);
}

fn tail_string(bytes: &[u8], max_chars: usize) -> String {
    let mut out = String::with_capacity(bytes.len().min(max_chars));
    write_utf8_lossy_tail_into(&mut out, bytes, max_chars);
    out
}

fn read_firmware_bytes(path: &str) -> Result<Vec<u8>, String> {
    let esp_path = path.strip_prefix("esp:").or_else(|| path.strip_prefix("esp0:"));
    if esp_path.is_some() || !path.contains(':') {
        crate::fat32::read_file(esp_path.unwrap_or(path), MAX_OVMF_BYTES)
            .map_err(|e| format_fs_read_err("fat32", path, e))
    } else {
        crate::ext4::read_file_all(path, MAX_OVMF_BYTES)
            .map_err(|e| format_fs_read_err("ext4", path, &e))
    }
}

/// Maps the 16 MiB Bochs linear framebuffer across `BOCHS_FB_FRAMES` sparse 2 MiB frames at `gpa`.
fn remap_bochs_fb(
    npt: &mut NptTable,
    old_gpa: u64,
    new_gpa: u64,
    fb_frames: &[u64; BOCHS_FB_FRAMES],
) -> Result<(), String> {
    if new_gpa == old_gpa || !new_gpa.is_multiple_of(PAGE_2M) {
        return Ok(());
    }
    let mut diff = NptDiff::default();
    if old_gpa != 0 {
        diff.unmap_guest_ranges.push(old_gpa..old_gpa + BOCHS_FB_SIZE);
    }
    for (i, &hpa) in fb_frames.iter().enumerate() {
        diff.map_spans.push(NptSpan {
            guest_gpa: new_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            page_size: NptPageSize::Page2M,
            page_count: 1,
            memory_type: NptMemoryType::WriteBack,
            writable: true,
        });
    }
    npt.apply_diff(&diff, || {})
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FbBlitOutcome {
    Disabled,
    Unchanged,
    Rejected,
    Presented,
}

/// Copies the guest's active 32bpp Bochs VBE framebuffer out of sparse 2 MiB frames into
/// `fb_buf` (converting BGRX -> RGBA opaque) and publishes to `live_window` only when pixels
/// or mode geometry changed (or `force_publish` is set).
fn blit_bochs_fb_to_window(
    id: cranos_runtime::surface::Binding,
    vbe: &BochsVbe,
    fb_frames: &[u64; BOCHS_FB_FRAMES],
    fb_buf: &mut BochsFbBuffer,
    publish_buf: &mut Vec<u8>,
    now_ns: u64,
    force_publish: bool,
) -> FbBlitOutcome {
    let Some((w, h, changed)) = fb_buf.update(vbe, |src_off, dst_row| {
        let mut copied = 0usize;
        while copied < dst_row.len() {
            let cur = src_off + copied;
            let frame_idx = cur >> 21;
            let frame_off = cur & ((PAGE_2M as usize) - 1);
            let take = (dst_row.len() - copied).min((PAGE_2M as usize) - frame_off);
            let src_ptr = (fb_frames[frame_idx] + frame_off as u64) as *const u8;
            unsafe {
                core::ptr::copy_nonoverlapping(src_ptr, dst_row[copied..].as_mut_ptr(), take);
            }
            copied += take;
        }
    }) else {
        return FbBlitOutcome::Disabled;
    };
    if !changed && !force_publish {
        return FbBlitOutcome::Unchanged;
    }
    // `publish_cpu_xrgb` swaps `publish_buf` with live_window's recycled slot buffer, so keep
    // `fb_buf`'s exact diff baseline untouched and copy only when a frame actually publishes.
    publish_buf.clear();
    publish_buf.extend_from_slice(fb_buf.rgba());
    if live_window::publish_cpu_xrgb(id, w, h, publish_buf, now_ns) {
        FbBlitOutcome::Presented
    } else {
        fb_buf.invalidate();
        FbBlitOutcome::Rejected
    }
}

fn write_nvme_pci_summary(out: &mut String, pci: &VirtualPciBus, nvme: &VirtualNvme) {
    let s = pci.nvme_pci_state();
    out.clear();
    write_nvme_pci_summary_into(
        out,
        &NvmePciSummaryFields {
            command: s.command,
            bar0: s.bar0,
            bar0_enabled: s.bar0_enabled,
            msi_enabled: s.msi_enabled,
            msi_masked: s.msi_masked,
            msi_pending: s.msi_pending,
            msi_addr: s.msi_addr,
            msi_data: s.msi_data,
            intx_disabled: s.intx_disabled,
            csts: nvme.read32(0x1C),
            intms: nvme.read32(0x0C),
            irq_asserted: nvme.irq_asserted(),
            posts: nvme.interrupting_cqe_posts(),
        },
    );
}

fn format_cow_full_error(reject: CowReject, disk: &UefiDiskSet) -> String {
    let mut out = String::with_capacity(128);
    write_cow_full_error_into(
        &mut out,
        &cow_reject_view(reject),
        disk.cow_pages(),
        disk.cow_cap_pages(),
        disk.cow_allocated_bytes(),
    );
    out
}

fn resolve_overlay_container(
    overlay_id: TempDiskOverlayId,
    backing: &ActiveWindowsBacking,
    explicit_label: Option<&str>,
) -> TempDiskContainer {
    let shared = matches!(
        backing,
        ActiveWindowsBacking::ManagedImage { shared: true, .. }
            | ActiveWindowsBacking::PhysicalPartitionEphemeral { shared: true, .. }
    );
    let container_name = explicit_label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| match backing {
            ActiveWindowsBacking::ManagedImage {
                profile_id,
                shared: true,
                ..
            }
            | ActiveWindowsBacking::PhysicalPartitionEphemeral {
                profile_id,
                shared: true,
                ..
            } => crate::app_registry::container_label(profile_id)
                .unwrap_or_else(|| String::from("Shared Windows")),
            ActiveWindowsBacking::ManagedImage { shared: false, .. }
            | ActiveWindowsBacking::PhysicalPartitionEphemeral { shared: false, .. } => {
                String::from("Dedicated Windows")
            }
            ActiveWindowsBacking::LegacyWholeDisk { .. } => String::from("Windows Desktop"),
        });
    TempDiskContainer {
        overlay_id,
        container_name,
        shared,
    }
}

fn sync_temp_disk_tracker(
    overlay_id: TempDiskOverlayId,
    agent_mode: bool,
    binding: Binding,
    disk: &UefiDiskSet,
) {
    let usage = TempDiskUsage {
        used_pages: disk.cow_pages(),
        cap_pages: disk.cow_cap_pages(),
    };
    let collect_labels = agent_mode
        && usage.is_low_space()
        && TEMP_DISK_TRACKER
            .lock()
            .needs_affected_apps(overlay_id, usage);
    if collect_labels {
        let active_ids = crate::live_window::v2_launch_ids_for_binding(binding);
        let apps = crate::win_agent_host::app_labels_for_binding(binding, &active_ids);
        TEMP_DISK_TRACKER
            .lock()
            .update_usage(overlay_id, usage, apps);
    } else {
        TEMP_DISK_TRACKER
            .lock()
            .update_usage_pages_only(overlay_id, usage);
    }
}

fn record_fatal_cow_stop(
    overlay_id: TempDiskOverlayId,
    reject: CowReject,
    disk: &UefiDiskSet,
) -> (String, String) {
    let shutdown_reason = match reject.reason {
        CowRejectReason::BudgetExceeded => String::from("cow_overlay_full"),
        CowRejectReason::HostMemoryLow => String::from("host_memory_low"),
        CowRejectReason::AllocFailed => String::from("alloc_failed"),
        CowRejectReason::BackingReadFailed | CowRejectReason::InvalidRange => {
            String::from("cow_write_failed")
        }
    };
    let diag_err = format_cow_full_error(reject, disk);
    TEMP_DISK_TRACKER
        .lock()
        .record_fatal_stop(overlay_id, reject.reason);
    (shutdown_reason, diag_err)
}

unsafe fn write_flash_slice(flash_frames: &[u64], start_off: usize, src: &[u8]) {
    let mut rem = src;
    let mut off = start_off;
    while !rem.is_empty() {
        let frame_idx = off >> 21;
        let in_frame = off & ((PAGE_2M as usize) - 1);
        let chunk = rem.len().min((PAGE_2M as usize) - in_frame);
        let dst = (flash_frames[frame_idx] + in_frame as u64) as *mut u8;
        unsafe {
            core::ptr::copy_nonoverlapping(rem.as_ptr(), dst, chunk);
        }
        rem = &rem[chunk..];
        off += chunk;
    }
}

unsafe fn read_flash_slice(flash_frames: &[u64], start_off: usize, dst: &mut [u8]) {
    let mut rem = dst;
    let mut off = start_off;
    while !rem.is_empty() {
        let frame_idx = off >> 21;
        let in_frame = off & ((PAGE_2M as usize) - 1);
        let chunk = rem.len().min((PAGE_2M as usize) - in_frame);
        let src = (flash_frames[frame_idx] + in_frame as u64) as *const u8;
        unsafe {
            core::ptr::copy_nonoverlapping(src, rem.as_mut_ptr(), chunk);
        }
        rem = &mut rem[chunk..];
        off += chunk;
    }
}

struct UefiScalarSnap {
    exits: u64,
    elapsed_ms: u64,
    bochs_fb_gpa: u64,
    frames_presented: u64,
    fb_blits_skipped: u64,
    halted: bool,
    hlt_count: u64,
    hlt_immediate_wakes: u64,
    yield_count: u64,
    yield_wait_us: u64,
    max_yield_gap_us: u64,
    warm_resets: u32,
    last_reset_source: Option<WarmResetSource>,
    memory_copies: u64,
    memory_copied_bytes: u64,
    last_exit_code: u64,
    last_rip: u64,
    net_lease_active: bool,
    net_lease_recoveries: u64,
    agent: WinAgentTelemetry,
}

struct UefiDebugView<'a> {
    vmcb: u64,
    regs: &'a GuestRegs,
    exec: &'a UefiExecBox,
    disk: &'a UefiDiskSet,
    guest_mem: &'a GuestMemTable,
    flash_gpa: u64,
    flash_frames: &'a [u64],
    nvme_trace: &'a [String],
    trace_log: &'a [String],
    debug_out: &'a [u8],
    serial_out: &'a [u8],
}

impl UefiDebugView<'_> {
    fn apply_scalars(&self, st: &mut UefiStatus, snap: &UefiScalarSnap) {
        let (nr, nw) = self.disk.stats();
        let (nr_us, nw_us) = self.disk.io_timing_us();
        st.exits = snap.exits;
        st.elapsed_ms = snap.elapsed_ms;
        st.vbe_enabled = (self.exec.vbe.enable & 1) != 0;
        st.vbe_width = self.exec.vbe.xres;
        st.vbe_height = self.exec.vbe.yres;
        st.vbe_bpp = self.exec.vbe.bpp;
        st.bochs_fb_gpa = snap.bochs_fb_gpa;
        st.nvme_bar_gpa = self.exec.pci.nvme_bar();
        st.xhci_bar_gpa = self.exec.pci.xhci_bar();
        st.tablet_active = self.exec.xhci.tablet_active();
        st.tablet_reports = self.exec.xhci.total_reports();
        st.xhci_cmds = self.exec.xhci.total_commands();
        st.xhci_ep0 = self.exec.xhci.total_ep0_transfers();
        st.xhci_port_resets = self.exec.xhci.port_reset_count();
        let eth_stats = self.exec.eth_bridge.stats();
        st.e1000_bar_gpa = self.exec.pci.e1000_bar();
        st.e1000_io_bar = self.exec.pci.e1000_io_bar();
        st.e1000_link_up = self.exec.e1000.link_up();
        st.e1000_tx_frames = self.exec.e1000.total_tx_frames();
        st.e1000_rx_frames = self.exec.e1000.total_rx_frames();
        st.e1000_irqs = self.exec.e1000.total_irqs();
        st.e1000_dhcp_acks = eth_stats.dhcp_acks;
        st.e1000_arp_replies = eth_stats.arp_replies;
        st.net_lease_active = snap.net_lease_active;
        st.net_lease_recoveries = snap.net_lease_recoveries;
        st.agent.agent_mode = snap.agent.agent_mode;
        st.agent.agent_connected = snap.agent.agent_connected;
        st.agent.agent_phase.clear();
        st.agent.agent_phase.push_str(&snap.agent.agent_phase);
        st.agent.input_owner.clear();
        st.agent.input_owner.push_str(&snap.agent.input_owner);
        st.agent.host_file_grants_enabled = snap.agent.host_file_grants_enabled;
        st.agent.agent_gen = snap.agent.agent_gen;
        st.agent.session_gen = snap.agent.session_gen;
        st.agent.mapped_windows = snap.agent.mapped_windows;
        st.agent.frames_decoded = snap.agent.frames_decoded;
        st.agent.events_sent = snap.agent.events_sent;
        st.agent.launches_sent = snap.agent.launches_sent;
        st.agent.launches_succeeded = snap.agent.launches_succeeded;
        st.agent.launches_failed = snap.agent.launches_failed;
        st.agent.clock_off_ms = snap.agent.clock_off_ms;
        st.agent.forced_resets = snap.agent.forced_resets;
        st.agent.concurrent_syn_resets = snap.agent.concurrent_syn_resets;
        st.agent.last_launch_error.clear();
        st.agent
            .last_launch_error
            .push_str(&snap.agent.last_launch_error);
        st.nvme_reads = nr;
        st.nvme_writes = nw;
        st.nvme_read_us = nr_us;
        st.nvme_write_us = nw_us;
        (st.nvme_image_bytes, st.nvme_image_bytes_again) = self.disk.image_bytes();
        st.nvme_doorbells = self.exec.nvme.doorbells();
        st.cow_pages = self.disk.cow_pages();
        st.cow_cap_pages = self.disk.cow_cap_pages();
        st.cow_allocated_bytes = self.disk.cow_allocated_bytes();
        st.cow_overflows = self.disk.cow_overflows();
        st.cow_first_reject = self.disk.cow_first_reject();
        st.frames_presented = snap.frames_presented;
        st.fb_blits_skipped = snap.fb_blits_skipped;
        st.halted = snap.halted;
        st.hlt_count = snap.hlt_count;
        st.hlt_immediate_wakes = snap.hlt_immediate_wakes;
        st.yield_count = snap.yield_count;
        st.yield_wait_us = snap.yield_wait_us;
        st.max_yield_gap_us = snap.max_yield_gap_us;
        st.warm_resets = snap.warm_resets;
        st.last_reset_source.clear();
        if let Some(src) = snap.last_reset_source {
            st.last_reset_source.push_str(src.as_str());
        }
        st.memory_copies = snap.memory_copies;
        st.memory_copied_bytes = snap.memory_copied_bytes;
        st.last_exit_code = snap.last_exit_code;
        st.last_rip = snap.last_rip;
    }

    fn apply_debug(&self, st: &mut UefiStatus, last_rip: u64) {
        let snap_rax = unsafe { rd_u64(self.vmcb, SAVE_RAX) };
        let snap_rsp = unsafe { rd_u64(self.vmcb, SAVE_RSP) };
        let snap_rflags = unsafe { rd_u64(self.vmcb, SAVE_RFLAGS) };
        let snap_cr0 = unsafe { rd_u64(self.vmcb, SAVE_CR0) };
        let snap_cr2 = unsafe { rd_u64(self.vmcb, crate::svm::SAVE_CR2) };
        let snap_cr3 = unsafe { rd_u64(self.vmcb, SAVE_CR3) };
        let snap_cr4 = unsafe { rd_u64(self.vmcb, SAVE_CR4) };
        let snap_efer = unsafe { rd_u64(self.vmcb, SAVE_EFER) };
        st.last_rax = snap_rax;
        st.last_rcx = self.regs.rcx;
        st.last_rdx = self.regs.rdx;
        st.last_rsp = snap_rsp;
        st.last_r8 = self.regs.r8;
        st.last_r9 = self.regs.r9;
        st.last_rflags = snap_rflags;
        st.last_cr0 = snap_cr0;
        st.last_cr2 = snap_cr2;
        st.last_cr3 = snap_cr3;
        st.last_cr4 = snap_cr4;
        st.last_pre_code_hex.clear();
        for bi in (1u64..=16).rev() {
            if let Some(gpa) = unsafe {
                translate_any_mode(
                    self.guest_mem,
                    snap_cr0,
                    snap_cr3,
                    snap_cr4,
                    snap_efer,
                    last_rip.wrapping_sub(bi),
                )
            } && let Some(byte) =
                unsafe { read_phys_u8(self.guest_mem, self.flash_gpa, self.flash_frames, gpa) }
            {
                push_hex_byte_lower(&mut st.last_pre_code_hex, byte);
            } else {
                break;
            }
        }
        st.last_code_hex.clear();
        for bi in 0u64..16 {
            if let Some(gpa) = unsafe {
                translate_any_mode(
                    self.guest_mem,
                    snap_cr0,
                    snap_cr3,
                    snap_cr4,
                    snap_efer,
                    last_rip.wrapping_add(bi),
                )
            } && let Some(byte) =
                unsafe { read_phys_u8(self.guest_mem, self.flash_gpa, self.flash_frames, gpa) }
            {
                push_hex_byte_lower(&mut st.last_code_hex, byte);
            } else {
                break;
            }
        }
        st.stack_top.clear();
        for si in 0u64..8 {
            let mut q = [0u8; 8];
            let mut ok = true;
            for b in 0u64..8 {
                if let Some(gpa) = unsafe {
                    translate_any_mode(
                        self.guest_mem,
                        snap_cr0,
                        snap_cr3,
                        snap_cr4,
                        snap_efer,
                        snap_rsp.wrapping_add(si * 8 + b),
                    )
                } && let Some(byte) =
                    unsafe { read_phys_u8(self.guest_mem, self.flash_gpa, self.flash_frames, gpa) }
                {
                    q[b as usize] = byte;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                st.stack_top.push(u64::from_le_bytes(q));
            } else {
                break;
            }
        }
        st.bugcheck_data.clear();
        if last_rip >= 0xFFFF_8000_0000_0000 {
            let mut ntos_base = None;
            let start_cand = last_rip & !0x1F_FFFF;
            for step in 0u64..16 {
                let cand = start_cand.wrapping_sub(step * 0x20_0000);
                let b0 = unsafe {
                    translate_any_mode(self.guest_mem, snap_cr0, snap_cr3, snap_cr4, snap_efer, cand)
                        .and_then(|g| read_phys_u8(self.guest_mem, self.flash_gpa, self.flash_frames, g))
                };
                let b1 = unsafe {
                    translate_any_mode(
                        self.guest_mem,
                        snap_cr0,
                        snap_cr3,
                        snap_cr4,
                        snap_efer,
                        cand + 1,
                    )
                    .and_then(|g| read_phys_u8(self.guest_mem, self.flash_gpa, self.flash_frames, g))
                };
                if b0 == Some(b'M') && b1 == Some(b'Z') {
                    ntos_base = Some(cand);
                    break;
                }
            }
            if let Some(base) = ntos_base {
                let bc_va = base.wrapping_add(0x00F4_6BE0);
                let mut tmp = [0u64; 5];
                let mut tmp_len = 0usize;
                for qi in 0u64..5 {
                    let mut q = [0u8; 8];
                    let mut ok = true;
                    for b in 0u64..8 {
                        if let Some(gpa) = unsafe {
                            translate_any_mode(
                                self.guest_mem,
                                snap_cr0,
                                snap_cr3,
                                snap_cr4,
                                snap_efer,
                                bc_va.wrapping_add(qi * 8 + b),
                            )
                        } && let Some(byte) = unsafe {
                            read_phys_u8(self.guest_mem, self.flash_gpa, self.flash_frames, gpa)
                        } {
                            q[b as usize] = byte;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        tmp[tmp_len] = u64::from_le_bytes(q);
                        tmp_len += 1;
                    } else {
                        break;
                    }
                }
                if tmp_len > 0 && tmp[0] != 0 {
                    st.bugcheck_data.extend_from_slice(&tmp[..tmp_len]);
                }
            }
        }
        write_nvme_pci_summary(&mut st.nvme_pci_summary, &self.exec.pci, &self.exec.nvme);
        sync_string_vec_in_place(&mut st.nvme_trace_tail, self.nvme_trace);
        join_lines_into(&mut st.trace_tail, self.trace_log);
        write_utf8_lossy_tail_into(&mut st.debug_tail, self.debug_out, 2048);
        write_utf8_lossy_tail_into(&mut st.serial_tail, self.serial_out, 1024);
    }
}

/// What the computer of a guest has before its start.
struct Machine<'a> {
    fw_path: &'a str,
    fw_bytes: Vec<u8>,
    disk: UefiDiskSet,
    mem_mib: usize,
    ram_bytes: usize,
}

impl<'a> Machine<'a> {
    fn open(cfg: &'a UefiVmLaunchConfig) -> Result<Self, String> {
        let fw_path = cfg
            .firmware_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| resolve_default_firmware_path().unwrap_or(DEFAULT_FIRMWARE_PATH));
        let fw_bytes = read_firmware_bytes(fw_path)?;
        if fw_bytes.len() < 0x20000 || !fw_bytes.len().is_multiple_of(4096) {
            return Err(format_uefi_ovmf_size_err(fw_bytes.len()));
        }
        let mut disk = UefiDiskSet::open(cfg.disk_spec.as_deref())?;
        if cfg.role != Role::Desktop {
            disk.add_agent_disk()?;
        }
        let mem_mib = cfg.mem_mib.clamp(512, MAX_GUEST_RAM_MIB);
        let ram_bytes = (mem_mib << 20).div_ceil(PAGE_2M as usize) * (PAGE_2M as usize);
        Ok(Self { fw_path, fw_bytes, disk, mem_mib, ram_bytes })
    }

    /// The memory beside the RAM of the guest.
    fn own_bytes(&self) -> usize {
        let firmware = self.fw_bytes.len().div_ceil(PAGE_2M as usize) * PAGE_2M as usize;
        firmware + BOCHS_FB_SIZE as usize + ROOM_FOR_DEVICES
    }

    /// A container shares the memory of the copy until it writes there.
    fn one_container(&self) -> usize {
        self.ram_bytes / 4 + self.own_bytes()
    }
}

/// Boots an x86-64 UEFI (`OVMF.fd`) / Windows 11 guest VM under bare-metal AMD SVM.
///
/// [`spawn_background`] starts it, and [`poll`] runs it beside the desktop.
async fn boot_uefi_vm_http(cfg: UefiVmLaunchConfig) -> Result<String, String> {
    let called_ns = cpu::now_nanos();
    let disk_spec = cfg.disk_spec.as_deref();
    let max_ms = cfg.max_ms;
    let open_window = cfg.open_window;
    let title = cfg.title.as_deref();
    let agent_mode = cfg.agent_mode;
    if agent_mode && cfg.network == GuestNetwork::NoCard {
        return Err(String::from("the agent of CranOS needs the network card of the guest"));
    }
    // Without a window the guest would run for nobody.
    if open_window {
        live_window::place_for_guest()?;
    }

    let _caps = require_svm_caps()?;
    if UEFI_RUNNING
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err(String::from("A UEFI / Windows VM is already running (POST /vm/uefi/stop first)."));
    }
    let _running_guard = RunningFlagGuard;
    UEFI_AGENT_MODE.store(agent_mode, Ordering::Release);
    *UEFI_ACTIVE_BACKING.lock() = Some(
        cfg.backing_override
            .clone()
            .unwrap_or_else(|| classify_uefi_disk_spec_with_mode(disk_spec, agent_mode)),
    );
    UEFI_STOP_REQ.store(false, Ordering::Release);
    UEFI_GRACEFUL_SHUTDOWN_REQ.store(false, Ordering::Release);
    UEFI_STORE_REQ.store(false, Ordering::Release);

    let machine = Machine::open(&cfg)?;
    let (one_container, own) = (machine.one_container(), machine.own_bytes());
    let Machine { fw_path, fw_bytes, mut disk, mem_mib, ram_bytes } = machine;
    let active_backing = cfg
        .backing_override
        .clone()
        .unwrap_or_else(|| disk.active_backing(disk_spec, agent_mode));
    // Live overlay lifetime ID stays fixed across warm resets (which retain dirty CoW pages)
    // and advances on every fresh overlay boot so a new VM warns independently.
    let overlay_id = TempDiskOverlayId(NEXT_TEMP_DISK_OVERLAY_ID.fetch_add(1, Ordering::Relaxed));
    let overlay_container = resolve_overlay_container(
        overlay_id,
        &active_backing,
        cfg.container_label.as_deref(),
    );
    *UEFI_ACTIVE_BACKING.lock() = Some(active_backing);
    if cfg.role != Role::Preparation {
        TEMP_DISK_TRACKER
            .lock()
            .begin_overlay(overlay_container, disk.cow_cap_pages());
    }
    let _overlay_guard = TempDiskOverlayGuard(overlay_id);
    // One stable number for launches with and without a window. The memory, the network and the window
    // of the guest have one owner, also after a restart of the guest.
    let session_id = cranos_runtime::lifecycle::allocate_id();
    let ram_layout = GuestRamLayout::new(ram_bytes);
    // The guest can use all its memory later. Then it would stand still in the middle of its work.
    let need = match cfg.role {
        Role::Desktop | Role::Container => ram_bytes + own,
        Role::Preparation => ram_bytes + own + one_container,
        Role::Programs => one_container,
    };
    // [`windows_base`] loads the copy for the programs of a person.
    let by_hand = matches!(cfg.role, Role::Desktop | Role::Container);
    if by_hand && !stored::is_there() && !windows_base::is_loading() {
        match stored::disk::load(cfg.clone()).await {
            Ok(()) | Err(Missing::NoCopy) => {}
            // The next stored guest takes the place of this copy.
            Err(why) => kprintln!("[uefi] no stored guest from the disk: {}", why.text()),
        }
    }
    // The copy for this guest does not leave the RAM.
    let uses_copy = !matches!(cfg.role, Role::Desktop | Role::Preparation);
    let _copy = uses_copy.then(stored::current).flatten();
    // Nobody waits for a preparation in the background, so other programs keep their copies.
    let _room = if cfg.role != Role::Preparation || !crate::win_agent_host::pending_launches().is_empty() {
        // A container holds the same reserve from its start until its end.
        let need = Need { start: (need - one_container) as u64, growth: one_container as u64 };
        let room = crate::guest_room::claim(session_id, need, &[], true).await?;
        crate::vm_snapshot_host::make_room(&[], room.room).await;
        Some(room)
    } else {
        crate::guest_room::check(Need { start: need as u64, growth: 0 })?;
        UEFI_NOBODY_WAITS.store(true, Ordering::Release);
        None
    };
    // A new copy comes from a start of its own, also when an early one is there.
    let found = if cfg.role == Role::Preparation { Ok(None) } else { stored::find(&fw_bytes, &disk, ram_bytes, &cfg) };
    let (copy, copy_refused) = match found {
        Ok(copy) => (copy, String::new()),
        Err(why) => {
            kprintln!("[uefi] starts the firmware, the stored guest does not fit: {why}");
            (None, why)
        }
    };
    if cfg.role == Role::Programs && copy.is_none() {
        return Err(format_joined_3(NO_COPY, &copy_refused, ""));
    }
    let started_from = if copy.is_some() { "copy" } else { "firmware" };
    if let Some(copy) = &copy {
        disk.begin_with(copy.disks(), copy.read_blocks());
    }

    let control = ControlPagesLease::acquire()?;
    let pages = control.pages;
    let host_xsave = probe_host_xsave_avx();
    let use_v_intr_masking = crate::smp::lapic_timer_ready();
    let base_int_ctl = if use_v_intr_masking { V_INTR_MASKING } else { 0 };
    let host_ucode_rev = unsafe { rdmsr(0x8B) };

    let fw_aligned_len = (fw_bytes.len() as u64).div_ceil(PAGE_2M) * PAGE_2M;
    let fw_frame_count = (fw_aligned_len / PAGE_2M) as usize;
    let flash_gpa = 0x1_0000_0000u64 - fw_aligned_len;
    let fw_start_off = (fw_aligned_len as usize) - fw_bytes.len();
    let fw_varstore_len = ovmf_varstore_len(&fw_bytes);
    let fw_varstore = match &copy {
        Some(copy) => copy.varstore().to_vec(),
        None => fw_bytes[..fw_varstore_len].to_vec(),
    };

    let start_ns = cpu::now_nanos();
    let tsc_hz = cpu::tsc_hz().max(1_000_000_000);
    // The copy of Windows knows its processors.
    let processors = copy.as_ref().map_or_else(|| count_for_firmware(cfg.processors), |copy| copy.processors());
    let processors = Processors::new(processors, pages.vmcb_pa)?;
    let acpi_cfg = GuestAcpiConfig::new(processors.count() as u8, ram_layout);
    let deadline_ns = if max_ms > 0 {
        Some(start_ns.saturating_add(max_ms.clamp(500, 600_000) * 1_000_000))
    } else {
        None
    };

    let win_title = String::from(
        title
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("UEFI / Windows 11"),
    );
    // Another program can have taken the last place since the first look.
    let window_sess = if open_window {
        Some(live_window::Lease::fixed_mode_group(session_id, win_title.clone(), cfg.role == Role::Programs)?)
    } else {
        None
    };
    let net_binding = window_sess.as_ref().map(|sess| sess.0).unwrap_or(Binding {
        instance: session_id,
        surface: 0,
    });
    let win_binding = window_sess.as_ref().map(|sess| sess.0);
    let mut agent_host = WinAgentHost::new(session_id, win_binding, agent_mode, cfg.role != Role::Preparation);
    UEFI_CLOCK_READS.store(0, Ordering::Relaxed);
    UEFI_CLOCK_READ_NS.store(0, Ordering::Relaxed);
    if let Some(tcp) = copy.as_ref().and_then(|copy| copy.agent()) {
        agent_host.start_from_copy(tcp);
    }
    let may_leave = cfg.network == GuestNetwork::Full;
    let net_lease = may_leave
        .then(|| crate::net::guest::Lease::open_with_grants(net_binding, true, None, None).ok())
        .flatten();
    let mut net_recovery = GuestNetRecovery::new(DEFAULT_NET_RECOVERY_INTERVAL_NS);
    net_recovery.note_initial(start_ns, net_lease.is_some());
    let guest = Guest {
        fw_path,
        fw_bytes,
        disk,
        mem_mib,
        ram_bytes,
        ram_layout,
        acpi_cfg,
        pages,
        base_int_ctl,
        host_xsave,
        host_ucode_rev,
        tsc_hz,
        flash_gpa,
        fw_frame_count,
        fw_start_off,
        fw_varstore_len,
        fw_varstore,
        overlay_id,
        session_id,
        started_from,
        copy_refused,
        called_ns,
        start_ns,
        deadline_ns,
        win_title,
        window_sess,
        net_binding,
        win_binding,
        agent_host,
        preparation: Preparation::new(start_ns),
        give_way: GiveWay::default(),
        quiet: true,
        has_memory: false,
        may_leave,
        net_lease,
        net_recovery,
        rx_ip_scratch: [0; GUEST_NET_MTU],
        fb_publish_buf: Vec::new(),
        serial_out: Vec::with_capacity(4096),
        debug_out: Vec::with_capacity(4096),
        trace_log: Vec::with_capacity(32),
        nvme_trace: Vec::with_capacity(64),
        hypercalls: Vec::with_capacity(32),
        rests_empty: false,
        rests_until_ns: None,
        unseen_events: 0,
        frames_presented: 0,
        fb_blits_skipped: 0,
        exits: 0,
        yielded_ns: None,
        stood_ns: None,
        hlt_count_base: 0,
        hlt_imm_base: 0,
        yield_count: 0,
        yield_wait_ns: 0,
        max_yield_gap_ns: 0,
        last_debug_snap_ns: start_ns,
        last_error: String::new(),
        last_exit_code: 0,
        last_rip: 0xFFF0,
        device_places: [0; 8],
        device_uses: 0,
        cow_budget_configured: false,
        memory_question: None,
        warm_resets: WarmResetBudget::new(DEFAULT_MAX_WARM_RESETS),
        cfg: &cfg,
    };

    let guest = PooledRun::new(Run { guest, copy, now: None, starts: 0, result: None }, processors);
    let in_pool = InPool::new(session_id);
    // The first processor starts the guest and wakes the other ones.
    let states = InlineUefiVcpuStates::<16>::new_first_runnable(guest.count());
    match svm_smp::Attached::new(UEFI_SLOT, states.as_slice(), &guest) {
        Ok(place) => {
            while !guest.ended.load(Ordering::Acquire) {
                let _ = svm_smp::reap_drained_workers();
                // Nobody sees the work of a preparation, so the programs go first.
                place.set_background(cfg.role == Role::Preparation && !crate::win_agent_host::is_waited_for());
                cranos_runtime::checkpoint().await;
            }
        }
        Err(why) => {
            drop(in_pool);
            kprintln!("[uefi] the desktop core runs the guest: {why}");
            let _efer_guard = unsafe { SvmEferGuard::enable(pages.hsave_pa) };
            let mut core = Turn {
                worker: None,
                apic_id: crate::smp::bsp_apic_id(),
                hsave_pa: pages.hsave_pa,
                host_vmcb_pa: pages.host_vmcb_pa,
                asid: 1,
                flush: true,
            };
            // One core runs all processors in turns. They share the number of the address space.
            for id in (0..guest.count()).cycle() {
                core.flush |= guest.count() > 1;
                if matches!(guest.step(id, &mut core), Slice::Ended) {
                    break;
                }
                if id + 1 == guest.count() {
                    cranos_runtime::checkpoint().await;
                }
            }
        }
    }
    guest.into_result()
}

/// The pool has the guest. `/vm/uefi/status` shows it.
struct InPool;

impl InPool {
    fn new(session_id: u64) -> Self {
        UEFI_IN_POOL.store(session_id, Ordering::Release);
        Self
    }
}

impl Drop for InPool {
    fn drop(&mut self) {
        UEFI_IN_POOL.store(0, Ordering::Release);
    }
}

impl Guest<'_> {
    /// The step of the processor `p` up to its entry into the guest. The processor holds the lock of the guest.
    /// `None`: it can enter.
    fn before(&mut self, b: &mut Boot, all: &Processors, p: &mut Processor, core: &mut Turn) -> Result<Option<Slice>, String> {
        let (s, me) = (self, p.id);
        let cfg = s.cfg;
        let (vmcb, vm_id, boot_start_ns) = (p.vmcb, b.vm_id, b.boot_start_ns);
        let base_int_ctl = s.base_int_ctl;
        let (fw_start_off, fw_varstore_len) = (s.fw_start_off, s.fw_varstore_len);
        let (net_binding, win_binding, agent_mode) = (s.net_binding, s.win_binding, cfg.agent_mode);
        let (overlay_id, ram_bytes, deadline_ns) = (s.overlay_id, s.ram_bytes, s.deadline_ns);
        match b.apics[me].start {
            Start::Runs => {}
            Start::At(page) => {
                // SAFETY: the processor is outside of the guest.
                unsafe { p.start_at(page, base_int_ctl) };
                b.apics[me].start = Start::Runs;
            }
            Start::Waits => {
                if b.wants_still {
                    b.apics.wake(0);
                }
                b.still |= 1 << me;
                b.halted |= 1 << me;
                return Ok(Some(Slice::Rest { until_ns: u64::MAX }));
            }
        }
        let exits = s.exits;
        p.wakes = UEFI_WAKES[me].load(Ordering::Acquire);
        // Each part has a name of its own, so the code can use several of them at a time.
        let Guest {
            ref mut agent_host,
            ref mut device_places,
            ref mut disk,
            ref mut fb_publish_buf,
            ref fw_bytes,
            ref mut give_way,
            ref mut last_error,
            ref mut net_lease,
            ref mut net_recovery,
            ref mut nvme_trace,
            ref mut preparation,
            ref mut rx_ip_scratch,
            ref window_sess,
            ..
        } = *s;
        let Boot { ref mut npt, ref guest_mem, ref mut exec, ref mut apics, ref flash_frames, ref fb_frames, ref mut fb_buf, .. } = *b;
        let exec = &mut **exec;
            if UEFI_STOP_REQ.load(Ordering::Acquire) {
                b.shutdown_reason = String::from("stopped by user");
                return Ok(Some(Slice::Ended));
            }
            if let Some(reject) = disk.fatal_cow_reject() {
                let (reason, diag) = record_fatal_cow_stop(overlay_id, reject, disk);
                b.shutdown_reason = reason;
                *last_error = diag;
                return Ok(Some(Slice::Ended));
            }
        // A program that starts needs this memory. It has no window yet, so the preparation would stand
        // still below and never see the request.
        if UEFI_GIVES_MEMORY.load(Ordering::Acquire) {
            return Err(String::from(OTHERS_NEED_MEMORY));
        }
        // A program of the person starts on the same processor, so the preparation stands still.
        if cfg.role == Role::Preparation
            && p.slice_exits == 0
            && crate::core_tls::is_bsp()
            && !crate::win_agent_host::is_waited_for()
            && give_way.waits(cpu::now_nanos(), live_window::is_starting())
        {
            s.stood_ns = Some(cpu::now_nanos());
            p.hlt.on_yield();
            return Ok(Some(Slice::Preempted));
        }
        if UEFI_GRACEFUL_SHUTDOWN_REQ.swap(false, Ordering::AcqRel)
            && exec.acpi_pm.press_power_button()
            && let Some(deliv) = exec.ioapic.pulse_irq(9)
        {
            apics.from_ioapic(deliv);
        }
        let now_ns = cpu::now_nanos();
        if deadline_ns.is_some_and(|dl| now_ns >= dl) {
            b.shutdown_reason = String::from("timeout");
            return Ok(Some(Slice::Ended));
        }
        if b.looks_at_start && now_ns.saturating_sub(boot_start_ns) >= StartPages::LOOK_NS {
            b.looks_at_start = false;
            if let Some(copy) = &b.copy {
                copy.learn(npt.changed_pages());
            }
        }
        // Advance the VM-private Windows multi-window agent (TCP framing, DesktopReady gating,
        // queued launches, and Wire ABI v2 window events).
        agent_host.poll(win_binding, &mut exec.eth_bridge, now_ns);
        if !s.has_memory && (agent_host.is_ready() || s.frames_presented > 0) {
            crate::guest_room::started(s.session_id);
            s.has_memory = true;
        }
        if cfg.role == Role::Preparation && me == 0 {
            let (reads, writes) = disk.stats();
            // With an early copy the programs do not wait for this one.
            let wanted = crate::win_agent_host::is_waited_for() && !stored::is_there();
            // No program is open, so only the clock service reads this page.
            let asked_ns = UEFI_CLOCK_READ_NS.load(Ordering::Relaxed);
            let work = Work { requests: reads + writes, halts: b.halts, all_rest: b.all_rest };
            match preparation.look(now_ns, agent_host.is_ready(), asked_ns, wanted, work) {
                Next::Wait => {}
                Next::Store { quiet: now_quiet } => {
                    s.quiet = now_quiet;
                    if !preparation.clock_works(now_ns, asked_ns) && !UEFI_STORE_REQ.load(Ordering::Acquire) {
                        kprintln!("[windows-base] Windows did not start the clock service");
                    }
                    UEFI_STORE_REQ.store(true, Ordering::Release);
                }
                Next::GiveUp => {
                    b.shutdown_reason = String::from("the sign-in of Windows did not end");
                    return Ok(Some(Slice::Ended));
                }
                Next::StandsStill => {
                    b.shutdown_reason = String::from(windows_base::STANDS_STILL);
                    let (last_exit_code, last_rip) = (s.last_exit_code, s.last_rip);
                    let (device_uses, lapic_irr) = (s.device_uses, apics[me].irr);
                    kprintln!(
                        "[windows-base] Windows stands still: exit {last_exit_code:#x} at {last_rip:#x}, halted: {}, {device_uses} uses of devices, the last ones at {device_places:x?}, interrupt in work: {:x?}, interrupts that wait: {lapic_irr:x?}",
                        p.hlt.is_halted(),
                        apics[me].lapic.highest_isr()
                    );
                    return Ok(Some(Slice::Ended));
                }
            }
        }
        for rel_key in agent_host.take_desktop_key_releases() {
            exec.legacy.ps2.push_evdev_key(rel_key, false);
            if let Some(gsi) = exec.legacy.ps2.take_pending_irq()
                && let Some(deliv) = exec.ioapic.pulse_irq(gsi)
            {
                apics.from_ioapic(deliv);
            }
        }

        if let Some(sess) = window_sess {
            // Keep pointer route synchronized (one-shot PS/2 mouse release on USB tablet handoff).
            let _ = exec.pointer_route.sync_route(&mut exec.legacy.ps2, &mut exec.xhci);
            if let Some(gsi) = exec.legacy.ps2.take_pending_irq()
                && let Some(deliv) = exec.ioapic.pulse_irq(gsi)
            {
                apics.from_ioapic(deliv);
            }
            let fb_w = u32::from(exec.vbe.xres).clamp(320, 1920);
            let fb_h = u32::from(exec.vbe.yres).clamp(200, 1080);
            let allow_desktop_input = !agent_host.agent_owns_input();
            // Drain keyboard and pointer events from the CranOS desktop window:
            // - Suppressed when MultiWindowAgent owns input so events never duplicate!
            // - Keyboard routes through i8042 PS/2 (IRQ 1); pointer through xHCI HID / PS/2.
            for _ in 0..16 {
                let Some(packed) = live_window::poll(sess.0) else {
                    break;
                };
                if packed == 0 {
                    break;
                }
                if !allow_desktop_input {
                    continue;
                }
                let kind = (packed >> 48) as u16;
                let a = ((packed >> 24) & 0x00FF_FFFF) as u32;
                let b = (packed & 0x00FF_FFFF) as u32;
                match kind {
                    KEY => {
                        agent_host.note_desktop_key(a, b != 0);
                        exec.legacy.ps2.push_evdev_key(a, b != 0);
                    }
                    MOTION => exec.pointer_route.push_motion(
                        a,
                        b,
                        fb_w,
                        fb_h,
                        &mut exec.legacy.ps2,
                        &mut exec.xhci,
                    ),
                    BUTTON => exec.pointer_route.push_button(
                        a,
                        b != 0,
                        &mut exec.legacy.ps2,
                        &mut exec.xhci,
                    ),
                    WHEEL => exec.pointer_route.push_wheel(
                        a,
                        b,
                        &mut exec.legacy.ps2,
                        &mut exec.xhci,
                    ),
                    FOCUS => exec.pointer_route.on_focus_change(
                        a != 0,
                        &mut exec.legacy.ps2,
                        &mut exec.xhci,
                    ),
                    _ => {}
                }
                if let Some(gsi) = exec.legacy.ps2.take_pending_irq()
                    && let Some(deliv) = exec.ioapic.pulse_irq(gsi)
                {
                    apics.from_ioapic(deliv);
                }
            }
            if exec.xhci.tablet_active() {
                let mut xhci_mem = SharedNvmeMem {
                    npt,
                    mem: guest_mem,
                    vm_id,
                };
                NvmeIrqCtx {
                    pci: &mut exec.pci,
                    nvme: &mut exec.nvme,
                    xhci: &mut exec.xhci,
                    ioapic: &mut exec.ioapic,
                    apics,
                    nvme_trace,
                    exits,
                }
                .flush_xhci_reports(&mut xhci_mem);
            }
            if agent_host.take_recovery_opened() {
                fb_buf.invalidate();
            }
            // A person sees only the windows of the programs, and the whole screen for a repair.
            let shows_screen = cfg.role != Role::Programs || agent_host.shows_desktop();
            if (exec.vbe.enable & 1) == 0 || !shows_screen {
                fb_buf.invalidate();
            } else if now_ns.saturating_sub(b.last_fb_present_ns) >= FB_PRESENT_INTERVAL_NS {
                match blit_bochs_fb_to_window(
                    sess.0,
                    &exec.vbe,
                    fb_frames,
                    fb_buf,
                    fb_publish_buf,
                    now_ns,
                    false,
                ) {
                    FbBlitOutcome::Presented => {
                        s.frames_presented = s.frames_presented.saturating_add(1);
                        crate::boot_trace::maybe_record_first_app_pixel(sess.0.surface);
                    }
                    FbBlitOutcome::Unchanged => {
                        s.fb_blits_skipped = s.fb_blits_skipped.saturating_add(1);
                    }
                    FbBlitOutcome::Disabled | FbBlitOutcome::Rejected => {}
                }
                b.last_fb_present_ns = now_ns;
                b.draws = false;
            }
        }

        // Bounded recovery of the session network lease after a cable change, airgap exit,
        // or late host network startup: re-acquires the same binding and raises `ICR_LSC`.
        if s.may_leave
            && net_lease.is_none()
            && net_recovery.should_retry(now_ns, false)
            && crate::net::guest::can_open(true, None)
            && let Ok(lease) = own_core::on_desktop(|| {
                crate::net::guest::Lease::open_with_grants(net_binding, true, None, None)
            })
        {
            *net_lease = Some(lease);
            net_recovery.note_recovered();
            if !exec.e1000.link_up() {
                exec.e1000.set_link_up(true);
            }
            apply_e1000_irq(&mut exec.pci, &mut exec.e1000, &mut exec.ioapic, apics);
            kprintln!(
                "[uefi] Virtual e1000 network lease recovered (#{} on binding {:?})",
                net_recovery.recoveries(),
                net_binding
            );
        }

        // Pump Intel 82540EM RX (local ARP/DHCP/ICMP/agent TCP + host `net::guest` lease)
        // independently of window/pointer activity so inbound traffic always wakes a halted vCPU.
        let e1000_rx_refilled = exec.e1000.take_rx_refilled();
        let poll_host_net = net_lease.is_some()
            && (p.hlt.is_halted()
                || p.slice_exits == 0
                || e1000_rx_refilled
                || now_ns.saturating_sub(b.last_net_rx_poll_ns) >= NET_RX_POLL_INTERVAL_NS);
        if poll_host_net {
            b.last_net_rx_poll_ns = now_ns;
        }
        if poll_host_net
            || exec.eth_bridge.has_local_rx()
            || agent_host.has_pending_work()
            || e1000_rx_refilled
        {
            if let Some(tcp) = agent_host.tcp_opt_mut() {
                exec.eth_bridge.drain_local_tcp(tcp);
            }
            let mut e1000_mem = SharedNvmeMem {
                npt,
                mem: guest_mem,
                vm_id,
            };
            pump_e1000_rx(
                &mut exec.pci,
                &mut exec.e1000,
                &mut exec.eth_bridge,
                agent_mode,
                net_lease,
                net_recovery,
                now_ns,
                rx_ip_scratch,
                poll_host_net,
                &mut e1000_mem,
                &mut exec.ioapic,
                apics,
            );
        }

        // An interrupt of the network card that had to wait for its turn.
        if exec.e1000.irq_due_ns().is_some_and(|due_ns| now_ns >= due_ns) {
            apply_e1000_irq(&mut exec.pci, &mut exec.e1000, &mut exec.ioapic, apics);
        }

        // Advance Virtual LAPIC + HPET timers, sync guest CR8 (V_TPR), and check pending interrupts.
        let now_tsc = unsafe { _rdtsc() };
        let v_tpr = unsafe { rd_u32(vmcb, VMCB_INT_CTL) } & 0xF;
        let _ = apics[me].lapic.write32(0x80, v_tpr << 4, now_tsc);
        if let Some(vec) = apics[me].lapic.poll_timer(now_tsc) {
            apics.raise(me, vec);
        }
        for gsi in exec.hpet.poll_irqs(now_ns).into_iter().flatten() {
            if let Some(deliv) = exec.ioapic.pulse_irq(gsi) {
                apics.from_ioapic(deliv);
            }
        }
        let rflags = unsafe { rd_u64(vmcb, SAVE_RFLAGS) };
        let shadow = unsafe { rd_u64(vmcb, VMCB_INT_SHADOW) };
        let mut eventinj_valid = (unsafe { rd_u64(vmcb, VMCB_EVENTINJ) } & (1 << 31)) != 0;
        if me != 0 && b.wants_still && shadow & 1 == 0 && !eventinj_valid {
            // The first processor stores the guest. When it cannot, this one goes on.
            b.still |= 1 << me;
            apics.wake(0);
            p.hlt.on_yield();
            return Ok(Some(Slice::Rest { until_ns: u64::MAX }));
        }
        let Apic { lapic, irr, nmi, .. } = &mut apics[me];
        if *nmi && !eventinj_valid && shadow & 1 == 0 {
            *nmi = false;
            unsafe { wr_u64(vmcb, VMCB_EVENTINJ, INJECT_NMI) };
            eventinj_valid = true;
        }
        let entry = p.hlt.prepare_entry(
            lapic,
            irr,
            rflags,
            shadow,
            eventinj_valid,
        );
        // A guest without an event on its way is between two instructions, so CranOS can store it now.
        let between = shadow & 1 == 0 && !eventinj_valid && !matches!(entry, VcpuEntryAction::Run { inject_vector: Some(_), .. });
        if me != 0 && between && entry == VcpuEntryAction::StayHalted {
            b.still |= 1 << me;
        }
        let wants_store = me == 0 && between && UEFI_STORE_REQ.load(Ordering::Acquire);
        let others_stand = b.still.count_ones() as usize + 1 == apics.count();
        if wants_store && !others_stand {
            // This processor goes on until the last one of the other ones wakes it.
            if !core::mem::replace(&mut b.wants_still, true) {
                apics.wake_all();
            }
        } else if wants_store {
            UEFI_STORE_REQ.store(false, Ordering::Release);
            let done = if s.started_from != "firmware" {
                Err(String::from("this guest came from a stored one"))
            } else {
                let mut varstore = Vec::new();
                let mut chunk_buf = [0u8; 4096];
                let mut flash_changed = false;
                let mut off = fw_varstore_len;
                let read_chunk = |at: usize, dst: &mut [u8]| {
                    unsafe { read_flash_slice(flash_frames, at, dst) };
                };
                while off < fw_bytes.len() {
                    let n = (fw_bytes.len() - off).min(chunk_buf.len());
                    read_chunk(fw_start_off + off, &mut chunk_buf[..n]);
                    if chunk_buf[..n] != fw_bytes[off..off + n] {
                        flash_changed = true;
                        break;
                    }
                    off += n;
                }
                if flash_changed {
                    Err(String::from("the guest changed its firmware"))
                } else {
                    varstore.resize(fw_varstore_len, 0);
                    read_chunk(fw_start_off, &mut varstore);
                    let quiet = s.quiet;
                    let stopped = stored::Stopped {
                        vm_id,
                        npt,
                        exec,
                        first: p,
                        all,
                        apics,
                        picture: fb_frames,
                        picture_gpa: b.bochs_fb_gpa,
                        varstore,
                        now: cpu::moment(),
                        agent: agent_host.tcp_opt_mut().map(|tcp| tcp.clone()),
                    };
                    own_core::on_desktop(|| {
                        stored::source_of(fw_bytes, disk, ram_bytes)
                            .and_then(|source| stored::keep(stopped, disk, source, quiet))
                    })
                }
            };
            match done {
                Ok(()) => {
                    b.shutdown_reason = String::from("stored");
                    return Ok(Some(Slice::Ended));
                }
                Err(why) => {
                    b.wants_still = false;
                    apics.wake_all();
                    kprintln!("[uefi] cannot store this guest: {why}");
                    // No later moment helps. The programs that wait get this answer.
                    if cfg.role == Role::Preparation {
                        b.shutdown_reason = format_uefi_cannot_store_reason(&why);
                        UEFI_STATUS.lock().store_error = why;
                        return Ok(Some(Slice::Ended));
                    }
                    UEFI_STATUS.lock().store_error = why;
                }
            }
        }
        match entry {
            VcpuEntryAction::StayHalted if me != 0 => {
                p.hlt.on_yield();
                let mut until_ns = s.timer_ns(b, p, now_ns).unwrap_or(u64::MAX);
                // The first processor does not know the work of the devices since its last look.
                let work_ns = s.device_work_ns(b, now_ns);
                if s.rests_until_ns.is_some_and(|known_ns| work_ns < known_ns) {
                    until_ns = until_ns.min(work_ns);
                }
                p.long_rest = Some(now_ns + LONGEST_REST_NS).filter(|&ends_ns| ends_ns < until_ns);
                p.overslept = false;
                return Ok(Some(Slice::Rest { until_ns }));
            }
            VcpuEntryAction::StayHalted => {
                s.report(b, p, now_ns, false);
                p.hlt.on_yield();
                let yield_t0 = cpu::now_nanos();
                s.yielded_ns = Some(yield_t0);
                s.rests_empty = !s.has_event();
                let until_ns = s.next_work_ns(b, p, yield_t0);
                p.long_rest = Some(yield_t0 + LONGEST_REST_NS).filter(|&ends_ns| ends_ns < until_ns);
                p.overslept = false;
                s.rests_until_ns = Some(until_ns);
                return Ok(Some(Slice::Rest { until_ns }));
            }
            VcpuEntryAction::Run {
                inject_vector,
                arm_vintr,
            } => {
                if core::mem::take(&mut p.overslept)
                    && let Some(vector) = inject_vector.or(arm_vintr.map(|(vector, _)| vector))
                {
                    s.unseen_events += 1;
                    if s.unseen_events <= MOST_UNSEEN_LINES {
                        kprintln!("[uefi] processor {me} slept over the interrupt {vector:#x}");
                    }
                }
                p.long_rest = None;
                if let Some(vec) = inject_vector {
                    unsafe {
                        wr_u64(vmcb, VMCB_EVENTINJ, (1u64 << 31) | u64::from(vec));
                        wr_u32(vmcb, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
                        wr_u32(vmcb, VMCB_INT_CTL, base_int_ctl | v_tpr);
                    }
                } else if let Some((vec, ignore_tpr)) = arm_vintr {
                    let ign = if ignore_tpr { 1 << 20 } else { 0 };
                    let arm =
                        base_int_ctl | (1 << 8) | (u32::from(vec >> 4) << 16) | ign | v_tpr;
                    unsafe {
                        wr_u32(vmcb, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS | INTERCEPT_VINTR);
                        wr_u32(vmcb, VMCB_INT_CTL, arm);
                    }
                } else {
                    unsafe {
                        wr_u32(vmcb, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
                        wr_u32(vmcb, VMCB_INT_CTL, base_int_ctl | v_tpr);
                    }
                }
            }
        }

        // Run one VMRUN hardware step (cooperative BSP VMs MUST keep VMCB_CLEAN=0 and SVME=1).
        unsafe {
            if core.worker.is_none() {
                // Another guest of the desktop core can have used its own page before this step.
                let cur_efer = rdmsr(MSR_EFER);
                if (cur_efer & EFER_SVME) == 0 {
                    wrmsr(MSR_EFER, cur_efer | EFER_SVME);
                }
                wrmsr(MSR_VM_HSAVE_PA, core.hsave_pa);
            }
            wr_u32(vmcb, VMCB_CLEAN, 0);
            // A piece of memory moved from the copy to this container. The old place must not stay in use.
            if npt.cow_fault_count() != p.flushed_moves {
                p.flushed_moves = npt.cow_fault_count();
                wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
            }
            if exits == 0 {
                UEFI_STATUS.lock().start_us = cpu::now_nanos().saturating_sub(s.called_ns) / 1000;
            }
            b.still &= !(1 << me);
            b.halted &= !(1 << me);
            // Another processor waits from here to the end of the run, so nothing between them takes the lock.
            if all.enters(p, core) {
                wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
            }
        }
        Ok(None)
    }

    /// The blocks of an image are there. The commands of the guest that waited for them go on.
    fn go_on_with_disk(&mut self, b: &mut Boot, p: &mut Processor) -> Result<Option<Slice>, String> {
        let question = &mut self.memory_question;
        if let Some(slice) = waits_for_memory(question, &b.npt, self.cfg.role, self.net_binding, &self.win_title, p)? {
            return Ok(Some(slice));
        }
        self.disk.arrived = false;
        let (vm_id, exec) = (b.vm_id, &mut *b.exec);
        NvmeIrqCtx {
            pci: &mut exec.pci,
            nvme: &mut exec.nvme,
            xhci: &mut exec.xhci,
            ioapic: &mut exec.ioapic,
            apics: &mut b.apics,
            nvme_trace: &mut self.nvme_trace,
            exits: self.exits,
        }
        .go_on_nvme(&mut SharedNvmeMem { npt: &mut b.npt, mem: &b.guest_mem, vm_id }, &mut self.disk);
        Ok(None)
    }

    /// What the guest wants after it ran. The processor holds the lock of the guest again. `None`: it goes on
    /// with [`Self::before`].
    fn after(&mut self, b: &mut Boot, p: &mut Processor, core: &mut Turn) -> Result<Option<Slice>, String> {
        let (s, me) = (self, p.id);
        let cfg = s.cfg;
        let (vmcb, vm_id) = (p.vmcb, b.vm_id);
        let base_int_ctl = s.base_int_ctl;
        let (host_xsave, host_ucode_rev, flash_gpa) = (s.host_xsave, s.host_ucode_rev, s.flash_gpa);
        let (net_binding, win_binding) = (s.net_binding, s.win_binding);
        let (overlay_id, deadline_ns) = (s.overlay_id, s.deadline_ns);
        let Guest {
            ref mut agent_host,
            ref mut debug_out,
            ref mut device_places,
            ref mut disk,
            ref mut last_error,
            ref mut memory_question,
            ref mut net_lease,
            ref mut net_recovery,
            ref mut nvme_trace,
            ref mut serial_out,
            ref mut trace_log,
            ref mut warm_resets,
            ref win_title,
            ..
        } = *s;
        let Boot { ref mut npt, ref guest_mem, ref mut exec, ref mut apics, ref flash_frames, ref fb_frames, .. } = *b;
        let exec = &mut **exec;
        b.draws = true;

        s.exits = s.exits.saturating_add(1);
        let exits = s.exits;
        p.slice_exits = p.slice_exits.saturating_add(1);
        let exit_code = unsafe { rd_u64(vmcb, VMCB_EXITCODE) };
        let exit_info1 = unsafe { rd_u64(vmcb, VMCB_EXITINFO1) };
        let exit_info2 = unsafe { rd_u64(vmcb, VMCB_EXITINFO2) };
        let exit_int_info = unsafe { rd_u64(vmcb, VMCB_EXITINTINFO) };
        if (exit_int_info & (1 << 31)) != 0 {
            unsafe { wr_u64(vmcb, VMCB_EVENTINJ, exit_int_info) };
        }
        let rip = unsafe { rd_u64(vmcb, SAVE_RIP) };
        let next_rip = unsafe { rd_u64(vmcb, VMCB_NEXT_RIP) };
        s.last_exit_code = exit_code;
        s.last_rip = rip;

        if matches!(exit_code, VMEXIT_NPF | VMEXIT_IOIO)
            && let Some(slice) = waits_for_memory(memory_question, npt, cfg.role, net_binding, win_title, p)?
        {
            return Ok(Some(slice));
        }

        match exit_code {
            VMEXIT_INTR | VMEXIT_NMI => {
                // Open a brief host interrupt window so physical LAPIC timer / IPI / NIC IRQs are
                // serviced and EOI'd instead of re-triggering VMEXIT_INTR forever.
                let host_if: u64;
                unsafe {
                    asm!("pushfq; pop {}", out(reg) host_if, options(nomem));
                    if (host_if & 0x200) == 0 {
                        asm!("sti; nop; nop; cli", options(nomem, nostack));
                    } else {
                        asm!("nop; nop", options(nomem, nostack));
                    }
                }
            }
            VMEXIT_PAUSE => {}
            VMEXIT_VINTR => unsafe {
                let v_tpr = rd_u32(vmcb, VMCB_INT_CTL) & 0xF;
                wr_u32(vmcb, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
                wr_u32(vmcb, VMCB_INT_CTL, base_int_ctl | v_tpr);
            },
            VMEXIT_HLT => {
                unsafe {
                    let adv = if next_rip != 0 && next_rip != rip {
                        next_rip
                    } else {
                        rip.wrapping_add(1)
                    };
                    // Retiring HLT ends any preceding STI/MOV-SS interrupt shadow (AMD APM §15.21.1).
                    wr_u64(vmcb, VMCB_INT_SHADOW, rd_u64(vmcb, VMCB_INT_SHADOW) & !1);
                    wr_u64(vmcb, SAVE_RIP, adv);
                }
                p.hlt.on_vmexit_hlt();
                b.halted |= 1 << p.id;
                b.halts += 1;
                b.all_rest += u64::from(b.halted.count_ones() as usize == b.apics.count());
            }
            0x48 | VMEXIT_SHUTDOWN => {
                // 0x48 = #DF intercept (vector 8), 0x7F = SHUTDOWN
                let cr0 = unsafe { rd_u64(vmcb, SAVE_CR0) };
                let efer = unsafe { rd_u64(vmcb, SAVE_EFER) };
                let cs_base = unsafe { rd_u64(vmcb, SAVE_CS + 8) };
                write_uefi_guest_fault_err_into(last_error, exit_code, rip, cs_base, cr0, efer);
                b.shutdown_reason = String::from("guest_fault");
                return Ok(Some(Slice::Ended));
            }
            VMEXIT_CPUID => {
                let leaf = unsafe { rd_u64(vmcb, SAVE_RAX) } as u32;
                let sub = p.regs.rcx as u32;
                let (eax, ebx, ecx, edx) = if let Some(hv) = exec.hyperv.cpuid(leaf) {
                    hv
                } else if leaf == CLOCK_PAGE {
                    UEFI_CLOCK_READS.fetch_add(1, Ordering::Relaxed);
                    UEFI_CLOCK_READ_NS.store(cpu::now_nanos(), Ordering::Relaxed);
                    clock_page(crate::local_time::guest_ns())
                } else {
                    let res = __cpuid_count(leaf, sub);
                    let (a, b, mut c, mut d) = (res.eax, res.ebx, res.ecx, res.edx);
                    match leaf {
                        0x0000_0001 => {
                            let g_cr4 = unsafe { rd_u64(vmcb, SAVE_CR4) };
                            // OSXSAVE synced to guest CR4,
                            // mask MONITOR/MWAIT (3), VMX (5), PDCM (15), PCID (17).
                            c = (c | (1 << 31) | (1 << 21))
                                & !((1 << 3) | (1 << 5) | (1 << 15) | (1 << 17) | (1 << 27));
                            if (g_cr4 & (1 << 18)) != 0 {
                                c |= 1 << 27;
                            }
                            d |= (1 << 9) | (1 << 12) | (1 << 16);
                        }
                        0x8000_0001 => {
                            // Clear SVM (bit 2) and TopologyExtensions (bit 22)
                            // so Windows does not hit BugCheck 0x3E (MULTIPROCESSOR_CONFIGURATION_NOT_SUPPORTED).
                            c &= !((1 << 2) | (1 << 22));
                        }
                        0x8000_0007 => {
                            d |= 1 << 8;
                        }
                        _ => {}
                    }
                    topology(leaf, sub, me, apics.count(), [a, b, c, d]).into()
                };
                unsafe {
                    wr_u64(vmcb, SAVE_RAX, u64::from(eax));
                    p.regs.rbx = u64::from(ebx);
                    p.regs.rcx = u64::from(ecx);
                    p.regs.rdx = u64::from(edx);
                    let adv = if next_rip != 0 && next_rip != rip {
                        next_rip
                    } else {
                        rip.wrapping_add(2)
                    };
                    wr_u64(vmcb, SAVE_RIP, adv);
                }
            }
            VMEXIT_XSETBV => unsafe {
                handle_guest_xsetbv(vmcb, &p.regs, host_xsave, &mut p.xcr0);
            },
            VMEXIT_VMMCALL => {
                let call = (p.regs.rcx & 0xFFFF) as u16;
                match s.hypercalls.iter().position(|(known, _)| *known == call) {
                    Some(at) => s.hypercalls[at].1 += 1,
                    None if s.hypercalls.len() < MOST_HYPERCALLS => s.hypercalls.push((call, 1)),
                    None => {}
                }
                // Another processor can hold the wanted lock and wait for a core. It gets this one.
                p.gives_way = call == HV_CALL_NOTIFY_LONG_SPIN_WAIT && apics.count() > 1;
                // CranOS offers the guest no other call. An answer "done" without the work would lose a flush
                // or an interrupt for another processor.
                let hv_status = if call == HV_CALL_NOTIFY_LONG_SPIN_WAIT { 0 } else { HV_STATUS_INVALID_HYPERCALL_CODE };
                if hv_status != 0 {
                    push_capped_trace_with(trace_log, 32, |line| {
                        write_vmmcall_trace_into(line, rip, p.regs.rcx, p.regs.rdx, p.regs.r8);
                    });
                }
                unsafe {
                    wr_u64(vmcb, SAVE_RAX, hv_status);
                    let adv = if next_rip != 0 && next_rip != rip {
                        next_rip
                    } else {
                        rip.wrapping_add(3)
                    };
                    wr_u64(vmcb, SAVE_RIP, adv);
                }
            }
            VMEXIT_MSR => {
                let is_write = (exit_info1 & 1) != 0;
                let msr = p.regs.rcx as u32;
                let now_msr = cpu::now_nanos();
                let now_tsc = unsafe { _rdtsc() };
                if is_write {
                    let eax = unsafe { rd_u64(vmcb, SAVE_RAX) } & 0xFFFF_FFFF;
                    let val = eax | ((p.regs.rdx & 0xFFFF_FFFF) << 32);
                    match msr {
                        0x0010 => unsafe {
                            // Virtualize guest IA32_TSC writes via VMCB_TSC_OFFSET so host physical
                            // TSC stays monotonic and cpu::now_nanos() is never corrupted.
                            let shown = crate::guest_clock::guest_tsc(vmcb, now_tsc);
                            let offset = rd_u64(vmcb, VMCB_TSC_OFFSET);
                            wr_u64(vmcb, VMCB_TSC_OFFSET, offset.wrapping_add(val.wrapping_sub(shown)));
                        },
                        0xC000_0103 => {
                            p.tsc_aux = val & 0xFFFF_FFFF;
                        }
                        0x1B => {
                            apics[me].base = (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD | (1 << 8)));
                            apics[me].lapic.set_x2apic((val & APIC_BASE_EXTD) != 0);
                        }
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                            if msr == 0x80B
                                && let Some(vec) = apics[me].lapic.highest_isr()
                                && let Some(deliv) = exec.ioapic.eoi(vec)
                            {
                                apics.from_ioapic(deliv);
                                push_capped_trace_with(nvme_trace, 64, |line| {
                                    write_eoi_retrigger_trace_into(line, exits, "x2", deliv.vector);
                                });
                            }
                            if let Some(act) = apics[me].lapic.x2apic_write_msr(msr, val, now_tsc) {
                                apics.send(act);
                            }
                            if msr == 0x808 {
                                unsafe {
                                    let cur = rd_u32(vmcb, VMCB_INT_CTL);
                                    wr_u32(vmcb, VMCB_INT_CTL, (cur & !0xFF) | (((val as u32) >> 4) & 0xF));
                                }
                            }
                        }
                        HV_X64_MSR_EOI => {
                            if let Some(vec) = apics[me].lapic.highest_isr()
                                && let Some(deliv) = exec.ioapic.eoi(vec)
                            {
                                apics.from_ioapic(deliv);
                                push_capped_trace_with(nvme_trace, 64, |line| {
                                    write_eoi_retrigger_trace_into(line, exits, "hv", deliv.vector);
                                });
                            }
                            let _ = apics[me].lapic.write32(0xB0, 0, now_tsc);
                        }
                        HV_X64_MSR_TPR => {
                            let _ = apics[me].lapic.write32(0x80, val as u32, now_tsc);
                            unsafe {
                                let cur = rd_u32(vmcb, VMCB_INT_CTL);
                                wr_u32(vmcb, VMCB_INT_CTL, (cur & !0xFF) | (((val as u32) >> 4) & 0xF));
                            }
                        }
                        HV_X64_MSR_ICR => {
                            let lapic = &mut apics[me].lapic;
                            let act = lapic.x2apic_write_msr(X2APIC_MSR_ICR, val, now_tsc).unwrap_or_else(|| {
                                let _ = lapic.write32(0x310, (val >> 32) as u32, now_tsc);
                                lapic.write32(0x300, val as u32, now_tsc)
                            });
                            apics.send(act);
                        }
                        HV_X64_MSR_HYPERCALL => {
                            let _ = exec.hyperv.write_msr(msr, val);
                            if (val & 1) != 0 {
                                let hc_gpa = val & !0xFFF;
                                // AMD SVM Hyper-V hypercall thunk: `vmmcall; ret` + INT3 padding.
                                let mut page = [0xCCu8; 4096];
                                page[..4].copy_from_slice(&[0x0F, 0x01, 0xD9, 0xC3]);
                                write_guest(npt, guest_mem, vm_id, hc_gpa, &page);
                            }
                        }
                        HV_X64_MSR_VP_ASSIST_PAGE => {
                            // Each processor has a page of its own.
                            match me {
                                0 => _ = exec.hyperv.write_msr(msr, val),
                                _ => p.assist_page = val,
                            }
                            if (val & 1) != 0 {
                                write_guest(npt, guest_mem, vm_id, val & !0xFFF, &[0u8; 4096]);
                            }
                        }
                        HV_X64_MSR_REFERENCE_TSC => {
                            let _ = exec.hyperv.write_msr(msr, val);
                            if (val & 1) != 0 {
                                let now = cpu::moment();
                                let guest_tsc = unsafe { crate::guest_clock::guest_tsc(vmcb, now.tsc) };
                                let page = exec.hyperv.reference_tsc_page(now.ns, guest_tsc);
                                write_guest(npt, guest_mem, vm_id, val & !0xFFF, &page);
                            }
                        }
                        HV_X64_MSR_CRASH_CTL if (val & CRASH_NOTIFY) != 0 => {
                            let mut stop_error = String::new();
                            write_uefi_stop_error_into(&mut stop_error, exec.hyperv.stop_error());
                            kprintln!("[uefi] the guest stopped with the error {stop_error}");
                            UEFI_STATUS.lock().stop_error = stop_error;
                            // A new start of Windows brings no program back. The next click gets a new container.
                            if cfg.role == Role::Programs {
                                b.shutdown_reason = String::from("stop_error");
                                return Ok(Some(Slice::Ended));
                            }
                        }
                        0x0048 => p.spec_ctrl = val & 0x7,
                        0x0049 => {}
                        0xC000_0080 => unsafe {
                            let cur_cr0 = rd_u64(vmcb, SAVE_CR0);
                            let lma = if (cur_cr0 & 0x8000_0000) != 0 && (val & (1 << 8)) != 0 {
                                EFER_LMA
                            } else {
                                0
                            };
                            wr_u64(vmcb, SAVE_EFER, val | EFER_SVME | lma);
                        },
                        _ => {
                            if !exec.hyperv.write_msr(msr, val) && !p.mtrrs.write(msr, val) {
                                push_capped_trace_with(trace_log, 32, |line| {
                                    write_wrmsr_trace_into(line, msr, val, rip);
                                });
                            }
                        }
                    }
                } else {
                    let val = match msr {
                        0x0010 => now_tsc.wrapping_add(unsafe { rd_u64(vmcb, VMCB_TSC_OFFSET) }),
                        0xC000_0103 => p.tsc_aux,
                        0x1B => apics[me].base,
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                            if msr == 0x808 {
                                let v_tpr = unsafe { rd_u32(vmcb, VMCB_INT_CTL) } & 0xF;
                                let _ = apics[me].lapic.write32(0x80, v_tpr << 4, now_tsc);
                            }
                            apics[me].lapic
                                .x2apic_read_msr(msr, now_tsc, &apics[me].irr)
                                .unwrap_or(0)
                        }
                        HV_X64_MSR_EOI => 0,
                        HV_X64_MSR_TPR => {
                            let v_tpr = unsafe { rd_u32(vmcb, VMCB_INT_CTL) } & 0xF;
                            let _ = apics[me].lapic.write32(0x80, v_tpr << 4, now_tsc);
                            u64::from(apics[me].lapic.read32(0x80, now_tsc, &apics[me].irr))
                        }
                        HV_X64_MSR_ICR => {
                            let lo = u64::from(apics[me].lapic.read32(0x300, now_tsc, &apics[me].irr));
                            let hi = u64::from(apics[me].lapic.read32(0x310, now_tsc, &apics[me].irr));
                            lo | (hi << 32)
                        }
                        0x0048 => p.spec_ctrl,
                        0x0049 => 0,
                        0xC000_0080 => unsafe { rd_u64(vmcb, SAVE_EFER) & !EFER_SVME },
                        0x008B => host_ucode_rev,
                        0xC001_0114 => 0x0000_0010,
                        0x01A0 => 0x0000_0001,
                        HV_X64_MSR_VP_ASSIST_PAGE if me != 0 => p.assist_page,
                        _ => match exec
                            .hyperv
                            .read_msr(msr, me as u32, now_msr)
                            .or_else(|| p.mtrrs.read(msr))
                        {
                            Some(v) => v,
                            None => {
                                push_capped_trace_with(trace_log, 32, |line| {
                                    write_rdmsr_trace_into(line, msr, rip);
                                });
                                0
                            }
                        },
                    };
                    unsafe {
                        wr_u64(vmcb, SAVE_RAX, val & 0xFFFF_FFFF);
                    }
                    p.regs.rdx = val >> 32;
                }
                unsafe {
                    let adv = if next_rip != 0 && next_rip != rip {
                        next_rip
                    } else {
                        rip.wrapping_add(2)
                    };
                    wr_u64(vmcb, SAVE_RIP, adv);
                }
            }
            VMEXIT_IOIO => {
                let is_in = (exit_info1 & 1) != 0;
                let is_str = (exit_info1 & (1 << 2)) != 0;
                let is_rep = (exit_info1 & (1 << 3)) != 0;
                let width: u8 = if (exit_info1 & (1 << 4)) != 0 {
                    1
                } else if (exit_info1 & (1 << 5)) != 0 {
                    2
                } else {
                    4
                };
                let port = ((exit_info1 >> 16) & 0xFFFF) as u16;
                let io_now = cpu::now_nanos();

                if is_str {
                    let cr0 = unsafe { rd_u64(vmcb, SAVE_CR0) };
                    let cr3 = unsafe { rd_u64(vmcb, SAVE_CR3) };
                    let cr4 = unsafe { rd_u64(vmcb, SAVE_CR4) };
                    let efer = unsafe { rd_u64(vmcb, SAVE_EFER) };
                    let rflags = unsafe { rd_u64(vmcb, SAVE_RFLAGS) };
                    let es_base = unsafe { rd_u64(vmcb, SAVE_ES + 8) };
                    let ds_base = unsafe { rd_u64(vmcb, SAVE_DS + 8) };
                    let dir_neg = (rflags & (1 << 10)) != 0;
                    let step = u64::from(width);
                    let addr_mask: u64 = if (exit_info1 & (1 << 7)) != 0 {
                        0xFFFF
                    } else if (exit_info1 & (1 << 8)) != 0 {
                        0xFFFF_FFFF
                    } else {
                        u64::MAX
                    };
                    let mut rem = if is_rep { p.regs.rcx & addr_mask } else { 1 };
                    let count = rem.min(4096);
                    let mut fb_remapped = false;
                    for _ in 0..count {
                        let e1000_io = exec.pci.e1000_io_bar();
                        if is_in {
                            let val = if e1000_io != 0
                                && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE))
                                    .contains(&port)
                            {
                                let off = port - e1000_io;
                                let shift = ((off & 3) * 8) as u32;
                                let v = exec.e1000.io_read32(off) >> shift;
                                apply_e1000_irq(
                                    &mut exec.pci,
                                    &mut exec.e1000,
                                    &mut exec.ioapic,
                                    apics,
                                );
                                v
                            } else {
                                uefi_io_read(
                                    port,
                                    width,
                                    io_now,
                                    clock_zone(cfg.role),
                                    &mut exec.uart,
                                    &mut exec.cmos,
                                    &mut exec.fw_cfg,
                                    &mut exec.pci,
                                    &mut exec.vbe,
                                    &exec.acpi_pm,
                                    &mut exec.legacy,
                                )
                            };
                            let idx = p.regs.rdi & addr_mask;
                            let gva = if (efer & EFER_LMA) != 0 {
                                idx
                            } else {
                                es_base.wrapping_add(idx)
                            };
                            if let Some(gpa) =
                                unsafe { translate_any_mode(guest_mem, cr0, cr3, cr4, efer, gva) }
                            {
                                let bytes = &val.to_le_bytes()[..usize::from(width)];
                                write_guest(npt, guest_mem, vm_id, gpa, bytes);
                            }
                            let next_idx = if dir_neg {
                                idx.wrapping_sub(step)
                            } else {
                                idx.wrapping_add(step)
                            } & addr_mask;
                            p.regs.rdi = (p.regs.rdi & !addr_mask) | next_idx;
                        } else {
                            let idx = p.regs.rsi & addr_mask;
                            let gva = if (efer & EFER_LMA) != 0 {
                                idx
                            } else {
                                ds_base.wrapping_add(idx)
                            };
                            let mut bytes = [0u8; 4];
                            if let Some(gpa) =
                                unsafe { translate_any_mode(guest_mem, cr0, cr3, cr4, efer, gva) }
                            {
                                let _ = unsafe {
                                    guest_mem.read_bytes(gpa, &mut bytes[..usize::from(width)])
                                };
                            }
                            let val = u32::from_le_bytes(bytes);
                            if e1000_io != 0
                                && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE))
                                    .contains(&port)
                            {
                                let mut e1000_mem = SharedNvmeMem {
                                    npt,
                                    mem: guest_mem,
                                    vm_id,
                                };
                                let mut lease_lost = false;
                                exec.e1000.io_write32(
                                    port - e1000_io,
                                    val,
                                    &mut e1000_mem,
                                    |frame| {
                                        if forward_e1000_tx_frame(
                                            frame,
                                            &mut exec.eth_bridge,
                                            agent_host,
                                            win_binding,
                                            net_lease,
                                            net_recovery,
                                            io_now,
                                        ) {
                                            lease_lost = true;
                                        }
                                    },
                                );
                                if lease_lost {
                                    exec.e1000.set_link_up(false);
                                }
                                apply_e1000_irq(
                                    &mut exec.pci,
                                    &mut exec.e1000,
                                    &mut exec.ioapic,
                                    apics,
                                );
                            } else {
                                if uefi_io_write(
                                    port,
                                    width,
                                    val,
                                    &mut exec.uart,
                                    serial_out,
                                    debug_out,
                                    &mut exec.cmos,
                                    &mut exec.fw_cfg,
                                    &mut exec.pci,
                                    &mut exec.vbe,
                                    &mut exec.acpi_pm,
                                    &mut exec.legacy,
                                    npt,
                                    guest_mem,
                                    vm_id,
                                    &mut b.bochs_fb_gpa,
                                    fb_frames,
                                ) {
                                    fb_remapped = true;
                                }
                                if is_cfc_e1000_write(&exec.pci, port) {
                                    let mut e1000_mem = SharedNvmeMem {
                                        npt,
                                        mem: guest_mem,
                                        vm_id,
                                    };
                                    sync_e1000_pci_write(
                                        &mut exec.pci,
                                        &mut exec.e1000,
                                        &mut exec.eth_bridge,
                                        agent_host,
                                        win_binding,
                                        net_lease,
                                        net_recovery,
                                        io_now,
                                        &mut e1000_mem,
                                        &mut exec.ioapic,
                                        apics,
                                    );
                                } else {
                                    NvmeIrqCtx {
                                        pci: &mut exec.pci,
                                        nvme: &mut exec.nvme,
                                        xhci: &mut exec.xhci,
                                        ioapic: &mut exec.ioapic,
                                        apics,
                                        nvme_trace,
                                        exits,
                                    }
                                    .after_cfc_write(port, width, val);
                                }
                            }
                            let next_idx = if dir_neg {
                                idx.wrapping_sub(step)
                            } else {
                                idx.wrapping_add(step)
                            } & addr_mask;
                            p.regs.rsi = (p.regs.rsi & !addr_mask) | next_idx;
                        }
                        if is_rep {
                            rem = rem.saturating_sub(1);
                            p.regs.rcx = (p.regs.rcx & !addr_mask) | rem;
                        }
                        if exec.legacy.has_reset_request() || exec.acpi_pm.shutdown_requested {
                            break;
                        }
                    }
                    if fb_remapped {
                        unsafe {
                            wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                        }
                    }
                    if !is_rep || rem == 0 {
                        unsafe {
                            wr_u64(vmcb, SAVE_RIP, exit_info2);
                        }
                    }
                } else if is_in {
                    let e1000_io = exec.pci.e1000_io_bar();
                    let val = if e1000_io != 0
                        && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE))
                            .contains(&port)
                    {
                        let off = port - e1000_io;
                        let shift = ((off & 3) * 8) as u32;
                        let v = exec.e1000.io_read32(off) >> shift;
                        apply_e1000_irq(
                            &mut exec.pci,
                            &mut exec.e1000,
                            &mut exec.ioapic,
                            apics,
                        );
                        v
                    } else {
                        uefi_io_read(
                            port,
                            width,
                            io_now,
                            clock_zone(cfg.role),
                            &mut exec.uart,
                            &mut exec.cmos,
                            &mut exec.fw_cfg,
                            &mut exec.pci,
                            &mut exec.vbe,
                            &exec.acpi_pm,
                            &mut exec.legacy,
                        )
                    };
                    unsafe {
                        let cur = rd_u64(vmcb, SAVE_RAX);
                        let next = match width {
                            1 => (cur & !0xFF) | u64::from(val & 0xFF),
                            2 => (cur & !0xFFFF) | u64::from(val & 0xFFFF),
                            _ => u64::from(val),
                        };
                        wr_u64(vmcb, SAVE_RAX, next);
                        wr_u64(vmcb, SAVE_RIP, exit_info2);
                    }
                } else {
                    let val = unsafe { rd_u64(vmcb, SAVE_RAX) } as u32;
                    let e1000_io = exec.pci.e1000_io_bar();
                    let fb_remapped = if e1000_io != 0
                        && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE))
                            .contains(&port)
                    {
                        let mut e1000_mem = SharedNvmeMem {
                            npt,
                            mem: guest_mem,
                            vm_id,
                        };
                        let mut lease_lost = false;
                        exec.e1000.io_write32(
                            port - e1000_io,
                            val,
                            &mut e1000_mem,
                            |frame| {
                                if forward_e1000_tx_frame(
                                    frame,
                                    &mut exec.eth_bridge,
                                    agent_host,
                                    win_binding,
                                    net_lease,
                                    net_recovery,
                                    io_now,
                                ) {
                                    lease_lost = true;
                                }
                            },
                        );
                        if lease_lost {
                            exec.e1000.set_link_up(false);
                        }
                        apply_e1000_irq(
                            &mut exec.pci,
                            &mut exec.e1000,
                            &mut exec.ioapic,
                            apics,
                        );
                        false
                    } else {
                        let remapped = uefi_io_write(
                            port,
                            width,
                            val,
                            &mut exec.uart,
                            serial_out,
                            debug_out,
                            &mut exec.cmos,
                            &mut exec.fw_cfg,
                            &mut exec.pci,
                            &mut exec.vbe,
                            &mut exec.acpi_pm,
                            &mut exec.legacy,
                            npt,
                            guest_mem,
                            vm_id,
                            &mut b.bochs_fb_gpa,
                            fb_frames,
                        );
                        if is_cfc_e1000_write(&exec.pci, port) {
                            let mut e1000_mem = SharedNvmeMem {
                                npt,
                                mem: guest_mem,
                                vm_id,
                            };
                            sync_e1000_pci_write(
                                &mut exec.pci,
                                &mut exec.e1000,
                                &mut exec.eth_bridge,
                                agent_host,
                                win_binding,
                                net_lease,
                                net_recovery,
                                io_now,
                                &mut e1000_mem,
                                &mut exec.ioapic,
                                apics,
                            );
                        } else {
                            NvmeIrqCtx {
                                pci: &mut exec.pci,
                                nvme: &mut exec.nvme,
                                xhci: &mut exec.xhci,
                                ioapic: &mut exec.ioapic,
                                apics,
                                nvme_trace,
                                exits,
                            }
                            .after_cfc_write(port, width, val);
                        }
                        remapped
                    };
                    unsafe {
                        if fb_remapped {
                            wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                        }
                        wr_u64(vmcb, SAVE_RIP, exit_info2);
                    }
                }
                if let Some(source) = exec.legacy.take_reset_request() {
                    let stop_req = UEFI_STOP_REQ.load(Ordering::Acquire);
                    let fatal_cow = disk.fatal_cow_reject();
                    let timed_out = deadline_ns.is_some_and(|dl| cpu::now_nanos() >= dl);
                    match warm_resets.decide(source, stop_req, fatal_cow.is_some(), timed_out) {
                        WarmResetOutcome::StopRequested => {
                            b.shutdown_reason = String::from("stopped by user");
                            return Ok(Some(Slice::Ended));
                        }
                        WarmResetOutcome::FatalCow => {
                            if let Some(reject) = fatal_cow {
                                let (reason, diag) =
                                    record_fatal_cow_stop(overlay_id, reject, disk);
                                b.shutdown_reason = reason;
                                *last_error = diag;
                            } else {
                                b.shutdown_reason = String::from("cow_overlay_full");
                            }
                            return Ok(Some(Slice::Ended));
                        }
                        WarmResetOutcome::TimedOut => {
                            b.shutdown_reason = String::from("timeout");
                            return Ok(Some(Slice::Ended));
                        }
                        WarmResetOutcome::ResetInPlace { .. } => {
                            b.reset_req = Some(source);
                            return Ok(Some(Slice::Ended));
                        }
                        WarmResetOutcome::LimitReached { limit, source } => {
                            write_uefi_warm_reset_limit_err_into(last_error, limit, source.as_str());
                            if cfg.role != Role::Programs {
                                *UEFI_PENDING_TOAST_ERR.lock() = Some(last_error.clone());
                            }
                            b.shutdown_reason = String::from("warm_reset_limit");
                            return Ok(Some(Slice::Ended));
                        }
                    }
                }
                if let Some(gsi) = exec.legacy.ps2.take_pending_irq()
                    && let Some(deliv) = exec.ioapic.pulse_irq(gsi)
                {
                    apics.from_ioapic(deliv);
                }
                if exec.acpi_pm.shutdown_requested {
                    b.shutdown_reason = String::from("ACPI S5 shutdown");
                    return Ok(Some(Slice::Ended));
                }
            }
            VMEXIT_NPF => {
                let gpa = exit_info2;
                let frame = || mem::alloc_sparse_guest_frame(vm_id);
                // Bit 0: the page is there. Bit 1: a write. The walk through the page tables of the
                // guest also writes, and then `gpa` is the place of the table.
                let handled = if (exit_info1 & 3) == 3 && npt.is_cow_gpa(gpa) {
                    npt.fault_cow_write_with(gpa, frame, || {})
                } else if (exit_info1 & 1) == 0 {
                    npt.fault_demand_ram_with(gpa, frame)
                } else {
                    // Another processor can have made the page private since the fault.
                    Ok(npt.is_private_ram(gpa))
                };
                if let Err(why) = &handled {
                    write_uefi_guest_mem_err_into(last_error, gpa, why);
                    b.shutdown_reason = String::from("guest_memory");
                    return Ok(Some(Slice::Ended));
                }
                if handled == Ok(true) {
                    unsafe {
                        wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                    }
                } else if (exit_info1 & (1 << 4)) != 0 {
                    // Instruction-fetch NPF to unmapped physical memory — fail closed cleanly!
                    let cs_base = unsafe { rd_u64(vmcb, SAVE_CS + 8) };
                    write_uefi_npf_exec_err_into(last_error, rip, cs_base, gpa, exit_info1);
                    b.shutdown_reason = String::from("npf_exec_fault");
                    return Ok(Some(Slice::Ended));
                } else {
                    device_places[s.device_uses % device_places.len()] = gpa;
                    s.device_uses += 1;
                    // Emulate MMIO trap across 16-bit Real, 32-bit PEI, and 64-bit DXE/Windows!
                    let cr0 = unsafe { rd_u64(vmcb, SAVE_CR0) };
                    let cr3 = unsafe { rd_u64(vmcb, SAVE_CR3) };
                    let cr4 = unsafe { rd_u64(vmcb, SAVE_CR4) };
                    let efer = unsafe { rd_u64(vmcb, SAVE_EFER) };
                    let cs_attrib = unsafe { rd_u16(vmcb, SAVE_CS + 2) };
                    let cs_base = unsafe { rd_u64(vmcb, SAVE_CS + 8) };
                    let rflags = unsafe { rd_u64(vmcb, SAVE_RFLAGS) };
                    let long_mode = (efer & EFER_LMA) != 0 && (cs_attrib & (1 << 9)) != 0;
                    let cs_default_32 = (cs_attrib & (1 << 10)) != 0;

                    let Some(code) = (unsafe {
                        fetch_uefi_insn(
                            guest_mem,
                            flash_gpa,
                            flash_frames,
                            cr0,
                            cr3,
                            cr4,
                            efer,
                            cs_base,
                            rip,
                        )
                    }) else {
                        write_uefi_npf_fetch_err_into(last_error, rip, cs_base, gpa, exit_info1);
                        b.shutdown_reason = String::from("npf_fetch_error");
                        return Ok(Some(Slice::Ended));
                    };

                    let mut rax = unsafe { rd_u64(vmcb, SAVE_RAX) };
                    let mut rsp = unsafe { rd_u64(vmcb, SAVE_RSP) };
                    let ds_base = unsafe { rd_u64(vmcb, SAVE_DS + 8) };
                    let es_base = unsafe { rd_u64(vmcb, SAVE_ES + 8) };
                    let ss_base = unsafe { rd_u64(vmcb, SAVE_SS + 8) };
                    let fs_base = unsafe { rd_u64(vmcb, SAVE_FS + 8) };
                    let gs_base = unsafe { rd_u64(vmcb, SAVE_GS + 8) };
                    let mmio_now = cpu::now_nanos();
                    let mmio_tsc = unsafe { _rdtsc() };
                    let nvme_bar = exec.pci.nvme_bar();
                    let xhci_bar = exec.pci.xhci_bar();
                    let e1000_bar = exec.pci.e1000_bar();
                    let bochs_mmio_bar = exec.pci.bochs_mmio_bar();
                    let (ecam_base, ecam_size) =
                        exec.pci.pciexbar().unwrap_or((ACPI_ECAM_BASE, ACPI_ECAM_SIZE));
                    let mut pci_bar_changed = false;
                    let mmio_ctx = UefiMmioContext {
                        long_mode,
                        cs_default_32,
                        gpa,
                        is_write: (exit_info1 & 2) != 0,
                        rflags,
                        cs_base,
                        ds_base,
                        es_base,
                        ss_base,
                        fs_base,
                        gs_base,
                    };
                    let mut gprs = regs_to_array(rax, rsp, &p.regs);
                    let (decoded_len, ram_tlb_flush) = {
                        let mut mmio_bus = SvmUefiMmioBus {
                            npt,
                            guest_mem,
                            vm_id,
                            cr0,
                            cr3,
                            cr4,
                            efer,
                            ram_tlb_flush: false,
                            mmio_fn: |op, npt: &mut NptTable| match op {
                            UefiMmioOp::Read64(addr) => {
                                if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE)
                                    .contains(&addr)
                                {
                                    Some(exec.hpet.read64((addr - HPET_MMIO_BASE) & !7, mmio_now))
                                } else if nvme_bar != 0
                                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE)
                                        .contains(&addr)
                                {
                                    let off = (addr - nvme_bar) & !3;
                                    let lo = u64::from(exec.nvme.read32(off));
                                    let hi = u64::from(exec.nvme.read32(off + 4));
                                    Some((hi << 32) | lo)
                                } else if xhci_bar != 0
                                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE)
                                        .contains(&addr)
                                {
                                    let off = (addr - xhci_bar) & !3;
                                    let lo = u64::from(exec.xhci.read32(off, mmio_now));
                                    let hi = u64::from(exec.xhci.read32(off + 4, mmio_now));
                                    Some((hi << 32) | lo)
                                } else if e1000_bar != 0
                                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE)
                                        .contains(&addr)
                                {
                                    let off = (addr - e1000_bar) & !3;
                                    let lo = u64::from(exec.e1000.read32(off));
                                    let hi = u64::from(exec.e1000.read32(off + 4));
                                    apply_e1000_irq(
                                        &mut exec.pci,
                                        &mut exec.e1000,
                                        &mut exec.ioapic,
                                        apics,
                                    );
                                    Some((hi << 32) | lo)
                                } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                                    let lo = u64::from(exec.pci.read_ecam(addr - ecam_base, 4));
                                    let hi = u64::from(exec.pci.read_ecam(addr + 4 - ecam_base, 4));
                                    Some((hi << 32) | lo)
                                } else {
                                    Some(0)
                                }
                            }
                            UefiMmioOp::Write64(addr, val64) => {
                                if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE)
                                    .contains(&addr)
                                {
                                    exec.hpet
                                        .write64((addr - HPET_MMIO_BASE) & !7, val64, mmio_now);
                                    Some(0)
                                } else if nvme_bar != 0
                                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE)
                                        .contains(&addr)
                                {
                                    let off = (addr - nvme_bar) & !3;
                                    let mut nvme_mem = SharedNvmeMem {
                                        npt,
                                        mem: guest_mem,
                                        vm_id,
                                    };
                                    NvmeIrqCtx {
                                        pci: &mut exec.pci,
                                        nvme: &mut exec.nvme,
                                        xhci: &mut exec.xhci,
                                        ioapic: &mut exec.ioapic,
                                        apics,
                                        nvme_trace,
                                        exits,
                                    }
                                    .write_nvme_qword(off, val64, &mut nvme_mem, &mut *disk);
                                    Some(0)
                                } else if xhci_bar != 0
                                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE)
                                        .contains(&addr)
                                {
                                    let off = (addr - xhci_bar) & !7;
                                    let mut xhci_mem = SharedNvmeMem {
                                        npt,
                                        mem: guest_mem,
                                        vm_id,
                                    };
                                    NvmeIrqCtx {
                                        pci: &mut exec.pci,
                                        nvme: &mut exec.nvme,
                                        xhci: &mut exec.xhci,
                                        ioapic: &mut exec.ioapic,
                                        apics,
                                        nvme_trace,
                                        exits,
                                    }
                                    .write_xhci_qword(off, val64, &mut xhci_mem);
                                    Some(0)
                                } else if e1000_bar != 0
                                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE)
                                        .contains(&addr)
                                {
                                    let off = (addr - e1000_bar) & !3;
                                    let mut e1000_mem = SharedNvmeMem {
                                        npt,
                                        mem: guest_mem,
                                        vm_id,
                                    };
                                    let mut lease_lost = false;
                                    let mut on_tx = |frame: &[u8]| {
                                        if forward_e1000_tx_frame(
                                            frame,
                                            &mut exec.eth_bridge,
                                            agent_host,
                                            win_binding,
                                            net_lease,
                                            net_recovery,
                                            mmio_now,
                                        ) {
                                            lease_lost = true;
                                        }
                                    };
                                    exec.e1000.write32(off, val64 as u32, &mut e1000_mem, &mut on_tx);
                                    exec.e1000.write32(
                                        off + 4,
                                        (val64 >> 32) as u32,
                                        &mut e1000_mem,
                                        &mut on_tx,
                                    );
                                    if lease_lost {
                                        exec.e1000.set_link_up(false);
                                    }
                                    apply_e1000_irq(
                                        &mut exec.pci,
                                        &mut exec.e1000,
                                        &mut exec.ioapic,
                                        apics,
                                    );
                                    Some(0)
                                } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                                    let eoff = addr - ecam_base;
                                    exec.pci.write_ecam(eoff, 4, val64 as u32);
                                    exec.pci.write_ecam(eoff + 4, 4, (val64 >> 32) as u32);
                                    pci_bar_changed = true;
                                    let bus = (eoff >> 20) & 0xFF;
                                    let dev = (eoff >> 15) & 0x1F;
                                    let func = (eoff >> 12) & 0x07;
                                    if bus == 0 && func == 0 && dev == 5 {
                                        let mut e1000_mem = SharedNvmeMem {
                                            npt,
                                            mem: guest_mem,
                                            vm_id,
                                        };
                                        sync_e1000_pci_write(
                                            &mut exec.pci,
                                            &mut exec.e1000,
                                            &mut exec.eth_bridge,
                                            agent_host,
                                            win_binding,
                                            net_lease,
                                            net_recovery,
                                            mmio_now,
                                            &mut e1000_mem,
                                            &mut exec.ioapic,
                                            apics,
                                        );
                                    } else if bus == 0 && func == 0 && (dev == 3 || dev == 4) {
                                        let mut ctx = NvmeIrqCtx {
                                            pci: &mut exec.pci,
                                            nvme: &mut exec.nvme,
                                            xhci: &mut exec.xhci,
                                            ioapic: &mut exec.ioapic,
                                            apics,
                                            nvme_trace,
                                            exits,
                                        };
                                        if dev == 3 {
                                            ctx.after_pci_write(
                                                "ecam64_nvme",
                                                (eoff & 0xFFF) as u16,
                                                8,
                                                val64,
                                            );
                                        } else {
                                            ctx.after_xhci_pci_write();
                                        }
                                    }
                                    Some(0)
                                } else {
                                    Some(0)
                                }
                            }
                            UefiMmioOp::Read(addr, width) => {
                                let w_bytes = match width {
                                    AccessWidth::Byte => 1,
                                    AccessWidth::Word => 2,
                                    AccessWidth::Dword => 4,
                                };
                                let v32 = if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                                    exec.pci.read_ecam(addr - ecam_base, w_bytes)
                                } else if nvme_bar != 0
                                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE)
                                        .contains(&addr)
                                {
                                    let off = (addr - nvme_bar) & !3;
                                    let shift = ((addr & 3) * 8) as u32;
                                    exec.nvme.read32(off) >> shift
                                } else if xhci_bar != 0
                                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE)
                                        .contains(&addr)
                                {
                                    let off = (addr - xhci_bar) & !3;
                                    let shift = ((addr & 3) * 8) as u32;
                                    exec.xhci.read32(off, mmio_now) >> shift
                                } else if e1000_bar != 0
                                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE)
                                        .contains(&addr)
                                {
                                    let off = (addr - e1000_bar) & !3;
                                    let shift = ((addr & 3) * 8) as u32;
                                    let v = exec.e1000.read32(off) >> shift;
                                    apply_e1000_irq(
                                        &mut exec.pci,
                                        &mut exec.e1000,
                                        &mut exec.ioapic,
                                        apics,
                                    );
                                    v
                                } else if bochs_mmio_bar != 0
                                    && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE)
                                        .contains(&addr)
                                {
                                    let off = addr - bochs_mmio_bar;
                                    if (0x0500..0x0520).contains(&off) {
                                        let reg = ((off - 0x0500) / 2) as u16;
                                        exec.vbe.write_index(reg);
                                        u32::from(exec.vbe.read_data())
                                    } else {
                                        0
                                    }
                                } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE)
                                    .contains(&addr)
                                {
                                    exec.ioapic.read32(addr - IOAPIC_MMIO_BASE)
                                } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE)
                                    .contains(&addr)
                                {
                                    let off = addr - HPET_MMIO_BASE;
                                    let val64 = exec.hpet.read64(off & !7, mmio_now);
                                    if (off & 4) != 0 {
                                        (val64 >> 32) as u32
                                    } else {
                                        val64 as u32
                                    }
                                } else if (LAPIC_BASE..LAPIC_END).contains(&addr) {
                                    let off = (addr - LAPIC_BASE) as u32;
                                    if off == 0x80 {
                                        let v_tpr = unsafe { rd_u32(vmcb, VMCB_INT_CTL) } & 0xF;
                                        let _ = apics[me].lapic.write32(0x80, v_tpr << 4, mmio_tsc);
                                    }
                                    apics[me].lapic.read32(off, mmio_tsc, &apics[me].irr)
                                } else if (0x000A_0000..0x000C_0000).contains(&addr) {
                                    0
                                } else {
                                    0xFFFF_FFFF
                                };
                                Some(u64::from(v32))
                            }
                            UefiMmioOp::Write(addr, width, val) => {
                                let w_bytes = match width {
                                    AccessWidth::Byte => 1,
                                    AccessWidth::Word => 2,
                                    AccessWidth::Dword => 4,
                                };
                                if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                                    let eoff = addr - ecam_base;
                                    exec.pci.write_ecam(eoff, w_bytes, val);
                                    pci_bar_changed = true;
                                    let bus = (eoff >> 20) & 0xFF;
                                    let dev = (eoff >> 15) & 0x1F;
                                    let func = (eoff >> 12) & 0x07;
                                    if bus == 0 && func == 0 && dev == 5 {
                                        let mut e1000_mem = SharedNvmeMem {
                                            npt,
                                            mem: guest_mem,
                                            vm_id,
                                        };
                                        sync_e1000_pci_write(
                                            &mut exec.pci,
                                            &mut exec.e1000,
                                            &mut exec.eth_bridge,
                                            agent_host,
                                            win_binding,
                                            net_lease,
                                            net_recovery,
                                            mmio_now,
                                            &mut e1000_mem,
                                            &mut exec.ioapic,
                                            apics,
                                        );
                                    } else if bus == 0 && func == 0 && (dev == 3 || dev == 4) {
                                        let mut ctx = NvmeIrqCtx {
                                            pci: &mut exec.pci,
                                            nvme: &mut exec.nvme,
                                            xhci: &mut exec.xhci,
                                            ioapic: &mut exec.ioapic,
                                            apics,
                                            nvme_trace,
                                            exits,
                                        };
                                        if dev == 3 {
                                            ctx.after_pci_write(
                                                "ecam_nvme",
                                                (eoff & 0xFFF) as u16,
                                                w_bytes,
                                                u64::from(val),
                                            );
                                        } else {
                                            ctx.after_xhci_pci_write();
                                        }
                                    }
                                    Some(0)
                                } else if nvme_bar != 0
                                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE)
                                        .contains(&addr)
                                {
                                    let off = (addr - nvme_bar) & !3;
                                    let mut nvme_mem = SharedNvmeMem {
                                        npt,
                                        mem: guest_mem,
                                        vm_id,
                                    };
                                    NvmeIrqCtx {
                                        pci: &mut exec.pci,
                                        nvme: &mut exec.nvme,
                                        xhci: &mut exec.xhci,
                                        ioapic: &mut exec.ioapic,
                                        apics,
                                        nvme_trace,
                                        exits,
                                    }
                                    .write_nvme_dword(off, val, &mut nvme_mem, &mut *disk);
                                    Some(0)
                                } else if xhci_bar != 0
                                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE)
                                        .contains(&addr)
                                {
                                    let off = (addr - xhci_bar) & !3;
                                    let mut xhci_mem = SharedNvmeMem {
                                        npt,
                                        mem: guest_mem,
                                        vm_id,
                                    };
                                    NvmeIrqCtx {
                                        pci: &mut exec.pci,
                                        nvme: &mut exec.nvme,
                                        xhci: &mut exec.xhci,
                                        ioapic: &mut exec.ioapic,
                                        apics,
                                        nvme_trace,
                                        exits,
                                    }
                                    .write_xhci_dword(off, val, &mut xhci_mem);
                                    Some(0)
                                } else if e1000_bar != 0
                                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE)
                                        .contains(&addr)
                                {
                                    let off = (addr - e1000_bar) & !3;
                                    let shift = ((addr & 3) * 8) as u32;
                                    let wval = match width {
                                        AccessWidth::Dword => val,
                                        AccessWidth::Byte | AccessWidth::Word => {
                                            let mask = if width == AccessWidth::Byte {
                                                0xFFu32 << shift
                                            } else {
                                                0xFFFFu32 << shift
                                            };
                                            if matches!(
                                                off,
                                                0x0014
                                                    | 0x0020
                                                    | 0x00C0
                                                    | 0x00C8
                                                    | 0x00D0
                                                    | 0x00D8
                                                    | 0x2818
                                                    | 0x3818
                                            ) {
                                                (val << shift) & mask
                                            } else {
                                                (exec.e1000.read32(off) & !mask)
                                                    | ((val << shift) & mask)
                                            }
                                        }
                                    };
                                    let mut e1000_mem = SharedNvmeMem {
                                        npt,
                                        mem: guest_mem,
                                        vm_id,
                                    };
                                    let mut lease_lost = false;
                                    exec.e1000.write32(off, wval, &mut e1000_mem, |frame| {
                                        if forward_e1000_tx_frame(
                                            frame,
                                            &mut exec.eth_bridge,
                                            agent_host,
                                            win_binding,
                                            net_lease,
                                            net_recovery,
                                            mmio_now,
                                        ) {
                                            lease_lost = true;
                                        }
                                    });
                                    if lease_lost {
                                        exec.e1000.set_link_up(false);
                                    }
                                    apply_e1000_irq(
                                        &mut exec.pci,
                                        &mut exec.e1000,
                                        &mut exec.ioapic,
                                        apics,
                                    );
                                    Some(0)
                                } else if bochs_mmio_bar != 0
                                    && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE)
                                        .contains(&addr)
                                {
                                    let off = addr - bochs_mmio_bar;
                                    if (0x0500..0x0520).contains(&off) {
                                        let reg = ((off - 0x0500) / 2) as u16;
                                        exec.vbe.write_index(reg);
                                        exec.vbe.write_data(val as u16);
                                    }
                                    Some(0)
                                } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE)
                                    .contains(&addr)
                                {
                                    if let Some(deliv) =
                                        exec.ioapic.write32(addr - IOAPIC_MMIO_BASE, val)
                                    {
                                        apics.from_ioapic(deliv);
                                    }
                                    Some(0)
                                } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE)
                                    .contains(&addr)
                                {
                                    let off = addr - HPET_MMIO_BASE;
                                    exec.hpet.write32(off, val, mmio_now);
                                    Some(0)
                                } else if (LAPIC_BASE..LAPIC_END).contains(&addr) {
                                    let off = (addr - LAPIC_BASE) as u32;
                                    if off == 0xB0
                                        && let Some(vec) = apics[me].lapic.highest_isr()
                                        && let Some(deliv) = exec.ioapic.eoi(vec)
                                    {
                                        apics.from_ioapic(deliv);
                                        push_capped_trace_with(nvme_trace, 64, |line| {
                                            write_eoi_retrigger_trace_into(
                                                line,
                                                exits,
                                                "mmio",
                                                deliv.vector,
                                            );
                                        });
                                    }
                                    let act = apics[me].lapic.write32(off, val, mmio_tsc);
                                    apics.send(act);
                                    if off == 0x80 {
                                        unsafe {
                                            let cur = rd_u32(vmcb, VMCB_INT_CTL);
                                            wr_u32(
                                                vmcb,
                                                VMCB_INT_CTL,
                                                (cur & !0xFF) | ((val >> 4) & 0xF),
                                            );
                                        }
                                    }
                                    Some(0)
                                } else {
                                    Some(0)
                                }
                            }
                            },
                        };
                        let len = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut mmio_bus);
                        (len, mmio_bus.ram_tlb_flush)
                    };
                    array_to_regs(&gprs, &mut rax, &mut rsp, &mut p.regs);
                    if ram_tlb_flush {
                        unsafe {
                            wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                        }
                    }

                    if pci_bar_changed {
                        let new_fb = exec.pci.bochs_fb_bar();
                        let ecam_hit = exec
                            .pci
                            .pciexbar()
                            .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + BOCHS_FB_SIZE > eb);
                        if !ecam_hit
                            && new_fb != b.bochs_fb_gpa
                            && new_fb != 0
                            && new_fb.is_multiple_of(PAGE_2M)
                        {
                            if remap_bochs_fb(npt, b.bochs_fb_gpa, new_fb, fb_frames).is_ok() {
                                kprintln!("[uefi] Bochs FB BAR0 remapped {:#x} -> {:#x}", b.bochs_fb_gpa, new_fb);
                                b.bochs_fb_gpa = new_fb;
                                unsafe {
                                    wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                                }
                            }
                        }
                    }

                    if let Some(ilen) = decoded_len {
                        unsafe {
                            wr_u64(vmcb, SAVE_RAX, rax);
                            wr_u64(vmcb, SAVE_RSP, rsp);
                            wr_u64(vmcb, SAVE_RIP, rip.wrapping_add(ilen));
                        }
                    } else {
                        write_uefi_mmio_insn_err_into(
                            last_error,
                            [code[0], code[1], code[2], code[3]],
                            rip,
                            gpa,
                            long_mode,
                            cs_default_32,
                        );
                        b.shutdown_reason = String::from("unsupported_mmio_insn");
                        return Ok(Some(Slice::Ended));
                    }
                }
            }
            other => {
                write_uefi_unexpected_vmexit_err_into(
                    last_error,
                    other,
                    exit_info1,
                    exit_info2,
                    rip,
                );
                write_uefi_vmexit_shutdown_reason_into(&mut b.shutdown_reason, other);
                return Ok(Some(Slice::Ended));
            }
        }

        if !b.logged_vbe && (exec.vbe.enable & 1) != 0 {
            b.logged_vbe = true;
            kprintln!(
                "[uefi] Bochs VBE GOP enabled: {}x{}x{} @ {:#x} (exit #{})",
                exec.vbe.xres,
                exec.vbe.yres,
                exec.vbe.bpp,
                b.bochs_fb_gpa,
                exits
            );
        }
        if !b.logged_nvme && disk.stats().0 > 0 {
            b.logged_nvme = true;
            kprintln!(
                "[uefi] Virtual NVMe active: reads={} writes={} bar0={:#x} (exit #{})",
                disk.stats().0,
                disk.stats().1,
                exec.pci.nvme_bar(),
                exits
            );
        }
        if !b.logged_tablet && exec.xhci.tablet_active() {
            b.logged_tablet = true;
            kprintln!(
                "[uefi] Virtual xHCI USB HID Absolute Tablet active: bar0={:#x} cmds={} ep0={} resets={} (exit #{})",
                exec.pci.xhci_bar(),
                exec.xhci.total_commands(),
                exec.xhci.total_ep0_transfers(),
                exec.xhci.port_reset_count(),
                exits
            );
        }
        if !b.logged_e1000 && exec.eth_bridge.stats().dhcp_acks > 0 {
            b.logged_e1000 = true;
            kprintln!(
                "[uefi] Virtual e1000 active: bar0={:#x} io={:#x} link={} tx={} rx={} dhcp_acks={} arp={} (exit #{})",
                exec.pci.e1000_bar(),
                exec.pci.e1000_io_bar(),
                exec.e1000.link_up(),
                exec.e1000.total_tx_frames(),
                exec.e1000.total_rx_frames(),
                exec.eth_bridge.stats().dhcp_acks,
                exec.eth_bridge.stats().arp_replies,
                exits
            );
        }
        // Cooperative yield every 4 ms OR 2,048 exits so CranOS UI, networking, audio, and CranVR
        // stay responsive even under tight guest spin/MMIO loops.
        let post_ns = cpu::now_nanos();
        let ran_ns = post_ns.saturating_sub(p.slice_start_ns);
        if p.slice_exits >= SLICE_MAX_EXITS || ran_ns >= SLICE_BUDGET_NS || core.must_leave(ran_ns) || p.gives_way {
            p.gives_way = false;
            if me != 0 {
                p.hlt.on_yield();
                return Ok(Some(Slice::Preempted));
            }
            s.report(b, p, post_ns, false);
            if p.slice_exits > 0 {
                crate::power::note_guest_activity(false);
            }
            p.hlt.on_yield();
            s.yielded_ns = Some(cpu::now_nanos());
            return Ok(Some(Slice::Preempted));
        }
        Ok(None)
    }

    /// Builds the computer of the guest. With a copy the guest goes on where the copy stopped. Without one its
    /// first processor stands at the reset vector, and the other ones wait for a message.
    fn start(&mut self, copy: Option<Arc<stored::StoredGuest>>, all: &Processors) -> Result<Boot, String> {
        // Fresh sparse VM ID per boot generation. An error below frees the frames last, because the guard is
        // the first one here.
        let vm_id = mem::next_sparse_vm_id();
        let frames_guard = SparseVmFramesGuard(vm_id);
        let pages = self.pages;
        let (host_vmcb, hsave) = (pages.host_vmcb_pa, pages.hsave_pa);
        let (cfg, flash_gpa, fw_start_off, started_from) =
            (self.cfg, self.flash_gpa, self.fw_start_off, self.started_from);

        // 1. Build sparse 2 MiB demand-paged NPT (only 16 MiB pre-mapped upfront).
        let mut npt = match &copy {
            Some(copy) => copy.memory(vm_id)?,
            None => NptTable::new_guest_ram_sparse(self.ram_bytes, 16 << 20, || {
                mem::alloc_sparse_guest_frame(vm_id)
            })?,
        };
        let guest_mem: Arc<GuestMemTable> = npt.mem_table();

        // 2. Allocate 2 MiB-aligned frames for OVMF firmware flash aligned to end at 4 GiB.
        //    Preserves same-session OVMF NVRAM (`0..fw_varstore_len`) across warm resets while
        //    reloading immutable `OVMF_CODE` + reset vector `0xFFFF_FFF0` pristine.
        let mut flash_frames = Vec::with_capacity(self.fw_frame_count);
        for _ in 0..self.fw_frame_count {
            let hpa = mem::alloc_sparse_guest_frame(vm_id)
                .ok_or_else(|| String::from("out of 2 MiB frames for OVMF firmware"))?;
            unsafe {
                crate::mem::zero_bytes_fast(hpa as *mut u8, PAGE_2M as usize);
            }
            flash_frames.push(hpa);
        }
        unsafe {
            if !self.fw_varstore.is_empty() {
                write_flash_slice(&flash_frames, fw_start_off, &self.fw_varstore);
            }
            write_flash_slice(
                &flash_frames,
                fw_start_off + self.fw_varstore.len(),
                &self.fw_bytes[self.fw_varstore.len()..],
            );
        }

        // 3. Allocate 16 MiB (8 x 2 MiB frames) for Bochs VBE linear GOP framebuffer.
        let mut fb_frames = [0u64; BOCHS_FB_FRAMES];
        for slot in &mut fb_frames {
            let hpa = mem::alloc_sparse_guest_frame(vm_id)
                .ok_or_else(|| String::from("out of 2 MiB frames for Bochs VBE framebuffer"))?;
            if copy.is_none() {
                unsafe { crate::mem::zero_bytes_fast(hpa as *mut u8, PAGE_2M as usize) };
            }
            *slot = hpa;
        }
        if let Some(copy) = &copy {
            unsafe { copy.draw_picture(&fb_frames) };
        }
        let bochs_fb_gpa = copy.as_ref().map_or(BOCHS_FB_GPA, |copy| copy.picture_gpa());

        // Install OVMF flash + the Bochs FB into NPT.
        {
            let mut diff = NptDiff::default();
            for (i, &hpa) in flash_frames.iter().enumerate() {
                diff.map_spans.push(NptSpan {
                    guest_gpa: flash_gpa + (i as u64) * PAGE_2M,
                    host_hpa: hpa,
                    page_size: NptPageSize::Page2M,
                    page_count: 1,
                    memory_type: NptMemoryType::WriteBack,
                    writable: true,
                });
            }
            for (i, &hpa) in fb_frames.iter().enumerate() {
                diff.map_spans.push(NptSpan {
                    guest_gpa: bochs_fb_gpa + (i as u64) * PAGE_2M,
                    host_hpa: hpa,
                    page_size: NptPageSize::Page2M,
                    page_count: 1,
                    memory_type: NptMemoryType::WriteBack,
                    writable: true,
                });
            }
            npt.apply_diff(&diff, || {})?;
        }

        // Compute the shared VM CoW budget ONCE after initial guest RAM, OVMF flash, and Bochs FB
        // setup so it accounts for post-allocation host heap free space and stays consistent across
        // in-place guest warm resets.
        if !self.cow_budget_configured {
            self.disk.configure_budget(CowBudget::for_host_heap(mem::heap_free_bytes()));
            self.cow_budget_configured = true;
            // The disk of a stored container has these settings already.
            if cfg.role != Role::Desktop && copy.is_none() {
                self.disk.write_settings()?;
            }
        }

        // 4. Construct fresh virtual UEFI/Windows 11 platform devices & 64-byte-aligned XSAVE
        //    buffers on the heap (never on the kernel stack inside an `async fn` polled via `pin!`).
        // The building of the devices takes a while, so it does not lie between two readings.
        let start = cpu::moment();
        let boot_start_ns = start.ns;
        let mut fw_cfg_init = FwCfg::new(&self.acpi_cfg);
        // Tell OVMF to reserve a 64-bit PCI MMIO window without colliding with our RAM.
        fw_cfg_init.add_file("opt/ovmf/X-PciMmio64Mb", b"2048\0".to_vec());
        // SAFETY: this processor holds the lock of the guest, and no processor is inside of it.
        unsafe { all.power_on() };
        let mut apics = Apics::new(all.count(), self.tsc_hz);
        let mut exec = Box::new(UefiExecBox {
            pci: VirtualPciBus::new(),
            vbe: BochsVbe::new(),
            nvme: VirtualNvme::new_namespace_specs(self.disk.namespace_specs()),
            xhci: VirtualXhci::new(),
            e1000: VirtualE1000::new(self.net_lease.is_some() || cfg.agent_mode),
            eth_bridge: GuestEthBridge::new(GUEST_MAC),
            pointer_route: WinPointerRouter::new(),
            ioapic: VirtualIoapic::new(0),
            hpet: VirtualHpet::new(boot_start_ns),
            acpi_pm: AcpiPm::new(boot_start_ns),
            cmos: VirtualCmos::new(self.ram_layout, all.count() as u8),
            hyperv: HyperVState::new(boot_start_ns, self.tsc_hz),
            legacy: LegacyPcState::new(),
            uart: Uart16550::default(),
            fw_cfg: fw_cfg_init,
        });
        if cfg.network == GuestNetwork::NoCard {
            exec.pci.remove_network_card();
        }
        if let Some(copy) = &copy {
            copy.load_devices(&mut exec, start)?;
        }
        UEFI_ACPI_POWER_BUTTON_READY.store(exec.acpi_pm.power_button_enabled(), Ordering::Release);
        if self.warm_resets.count() == 0 {
            {
                let mut st = UEFI_STATUS.lock();
                *st = UefiStatus {
                    running: true,
                    firmware: String::from(self.fw_path),
                    disk: String::from(cfg.disk_spec.as_deref().unwrap_or("")),
                    mem_mib: self.mem_mib,
                    bochs_fb_gpa,
                    nvme_bar_gpa: exec.pci.nvme_bar(),
                    xhci_bar_gpa: exec.pci.xhci_bar(),
                    e1000_bar_gpa: exec.pci.e1000_bar(),
                    e1000_io_bar: exec.pci.e1000_io_bar(),
                    e1000_link_up: exec.e1000.link_up(),
                    net_lease_active: self.net_lease.is_some(),
                    net_lease_recoveries: self.net_recovery.recoveries(),
                    cow_cap_pages: self.disk.cow_cap_pages(),
                    started_from,
                    processors: all.count(),
                    copy_refused: self.copy_refused.clone(),
                    ..UefiStatus::default()
                };
            }
            kprintln!(
                "[uefi] starting AMD SVM UEFI VM from the {started_from} (fw='{}' {} KiB [nvram={} KiB], disk='{}' {} sectors, ram={} MiB, cow_cap={} pages / {} MiB, net_lease={})",
                self.fw_path,
                self.fw_bytes.len() / 1024,
                self.fw_varstore_len / 1024,
                cfg.disk_spec.as_deref().unwrap_or("none"),
                self.disk.total_sectors(),
                self.mem_mib,
                self.disk.cow_cap_pages(),
                (self.disk.cow_cap_pages() * 4) / 1024,
                self.net_lease.is_some()
            );
        } else {
            let mut st = UEFI_STATUS.lock();
            st.bochs_fb_gpa = bochs_fb_gpa;
            st.nvme_bar_gpa = exec.pci.nvme_bar();
            st.xhci_bar_gpa = exec.pci.xhci_bar();
            st.e1000_bar_gpa = exec.pci.e1000_bar();
            st.e1000_io_bar = exec.pci.e1000_io_bar();
            st.e1000_link_up = exec.e1000.link_up();
            st.e1000_tx_frames = 0;
            st.e1000_rx_frames = 0;
            st.e1000_irqs = 0;
            st.e1000_dhcp_acks = 0;
            st.e1000_arp_replies = 0;
            st.net_lease_active = self.net_lease.is_some();
            st.net_lease_recoveries = self.net_recovery.recoveries();
            st.tablet_active = false;
            st.tablet_reports = 0;
            st.xhci_cmds = 0;
            st.xhci_ep0 = 0;
            st.xhci_port_resets = 0;
            st.vbe_enabled = false;
            st.halted = false;
            st.warm_resets = self.warm_resets.count();
            st.last_reset_source.clear();
            if let Some(src) = self.warm_resets.last_source() {
                st.last_reset_source.push_str(src.as_str());
            }
        }

        // 5. Initialize IOPM (intercept all ports), MSRPM (intercept everything except fast syscall/FS/GS),
        //    and VMCB at x86 16-bit hardware reset vector (`VMCB_CLEAN=0`, `VMCB_TLB_CONTROL=1`).
        unsafe {
            core::ptr::write_bytes(host_vmcb as *mut u8, 0, 4096);
            core::ptr::write_bytes(hsave as *mut u8, 0, 4096);
            core::ptr::write_bytes(pages.iopm_pa as *mut u8, 0xFF, 3 * 4096);
            // Use the shared fail-closed MSRPM builder: allows read-only IA32_TSC and VMLOAD/VMSAVE
            // isolated MSRs, while strictly intercepting IA32_TSC writes and TSC_AUX so a guest can
            // NEVER overwrite the physical host Ryzen TSC!
            let msrpm = &mut *(pages.msrpm_pa as *mut [u8; cranos_runtime::svm_msrpm::MSRPM_BYTES]);
            cranos_runtime::svm_msrpm::init_guest_msrpm(msrpm);

        }
        // All processors have the same clock.
        let tsc_offset = 0u64.wrapping_sub(unsafe { _rdtsc() });
        for id in 0..all.count() {
            // SAFETY: see above.
            let p = unsafe { all.at(id) };
            let vmcb = p.vmcb;
            unsafe {
                core::ptr::write_bytes(vmcb as *mut u8, 0, 4096);
                // Control Area (match svm.rs: intercept #DF, ASID=1, 1-byte TLB_CONTROL, VMCB_CLEAN=0).
                wr_u32(vmcb, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
                wr_u32(vmcb, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
                wr_u32(
                    vmcb,
                    VMCB_INTERCEPT_MISC2,
                    (1 << 0) | (1 << 1) | if self.host_xsave.is_some() { INTERCEPT_XSETBV } else { 0 },
                );
                wr_u64(vmcb, VMCB_IOPM_BASE_PA, pages.iopm_pa);
                wr_u64(vmcb, VMCB_MSRPM_BASE_PA, pages.msrpm_pa);
                wr_u64(vmcb, VMCB_TSC_OFFSET, tsc_offset);
                wr_u32(vmcb, VMCB_GUEST_ASID, 1);
                wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                wr_u32(vmcb, VMCB_INT_CTL, self.base_int_ctl);
                wr_u64(vmcb, VMCB_NP_ENABLE, 1);
                wr_u64(vmcb, VMCB_N_CR3, npt.root_pa());
                // x86 16-bit Hardware Reset Vector -> OVMF SEC at 0xFFFF_FFF0
                p.stand_at(0xF000, 0xFFFF_0000, 0xFFF0);
                wr_u64(vmcb, SAVE_G_PAT, 0x0007_0406_0007_0406);
            }
            if let Some(copy) = &copy {
                unsafe { copy.load_processor(p, &mut apics[id], start)? };
                if apics[id].start != Start::Waits {
                    apics.wake(id);
                }
            }
        }
        Ok(Boot {
            exec,
            npt: all.guard(npt),
            apics,
            wants_still: false,
            still: (1 << all.count()) - 2,
            halted: (1 << all.count()) - 2,
            halts: 0,
            all_rest: 0,
            guest_mem,
            flash_frames,
            fb_frames,
            bochs_fb_gpa,
            vm_id,
            boot_start_ns,
            fb_buf: BochsFbBuffer::new(),
            last_fb_present_ns: 0,
            draws: false,
            last_net_rx_poll_ns: 0,
            logged_vbe: false,
            logged_nvme: false,
            logged_tablet: false,
            logged_e1000: false,
            looks_at_start: copy.is_some(),
            shutdown_reason: String::new(),
            reset_req: None,
            _frames: frames_guard,
            copy,
        })
    }

    /// The processor goes on after a rest or after other work of the core.
    fn go_on(&mut self, p: &mut Processor) {
        let now_ns = cpu::now_nanos();
        (p.slice_start_ns, p.slice_exits) = (now_ns, 0);
        let woken = UEFI_WAKES[p.id].load(Ordering::Acquire) != p.wakes;
        let has_event = p.id == 0 && self.has_event();
        // Many wakes come for an interrupt that the processor found itself before. Such a rest ends early.
        p.overslept = p.long_rest.is_some_and(|ends_ns| now_ns >= ends_ns) && !woken && !has_event;
        if p.id != 0 {
            return;
        }
        self.unseen_events += u64::from(core::mem::take(&mut self.rests_empty) && !woken && has_event);
        self.rests_until_ns = None;
        if let Some(since) = self.yielded_ns.take() {
            let gap_ns = now_ns.saturating_sub(since);
            self.yield_count = self.yield_count.saturating_add(1);
            self.yield_wait_ns = self.yield_wait_ns.saturating_add(gap_ns);
            self.max_yield_gap_ns = self.max_yield_gap_ns.max(gap_ns);
        }
        if let Some(since) = self.stood_ns.take() {
            self.preparation.stood_still(now_ns.saturating_sub(since));
        }
    }

    fn has_event(&self) -> bool {
        self.window_sess.as_ref().is_some_and(|sess| live_window::has_events(sess.0))
            || self.net_lease.as_ref().is_some_and(|lease| crate::net::guest::readable(lease.binding()))
    }

    /// The time at which a halted guest or one of its devices has work without a [`wake`].
    fn next_work_ns(&self, b: &Boot, p: &Processor, now_ns: u64) -> u64 {
        self.timer_ns(b, p, now_ns).unwrap_or(u64::MAX).min(self.device_work_ns(b, now_ns))
    }

    /// The timer of one processor.
    fn timer_ns(&self, b: &Boot, p: &Processor, now_ns: u64) -> Option<u64> {
        b.apics[p.id].lapic.next_timer_deadline().map(|tsc| {
            let ticks = u128::from(tsc.saturating_sub(unsafe { _rdtsc() }));
            now_ns.saturating_add((ticks * 1_000_000_000 / u128::from(self.tsc_hz)) as u64)
        })
    }

    fn device_work_ns(&self, b: &Boot, now_ns: u64) -> u64 {
        let waits = b.exec.eth_bridge.has_local_rx() || self.agent_host.has_pending_work() || !self.rests_empty;
        let shows_screen = self.window_sess.is_some()
            && (b.exec.vbe.enable & 1) != 0
            && (self.cfg.role != Role::Programs || self.agent_host.shows_desktop());
        let network = match &self.net_lease {
            Some(lease) => crate::net::guest::next_look_ns(lease.binding(), now_ns),
            None => self.may_leave.then(|| self.net_recovery.next_retry_ns()),
        };
        let times = [
            b.exec.hpet.next_irq_ns(),
            b.exec.e1000.irq_due_ns(),
            network,
            self.agent_host.next_work_ns(),
            self.deadline_ns,
            waits.then(|| now_ns + LOOK_AGAIN_NS),
            (shows_screen && b.draws).then(|| b.last_fb_present_ns + FB_PRESENT_INTERVAL_NS),
            b.looks_at_start.then(|| b.boot_start_ns + StartPages::LOOK_NS),
            (self.cfg.role == Role::Preparation).then(|| self.preparation.next_look_ns()),
        ];
        times.into_iter().flatten().min().unwrap_or(u64::MAX)
    }

    /// Writes the state of the guest for `/vm/uefi/status`. The parts from the memory of the guest take
    /// longer, so without `all` they come only from time to time.
    fn report(&mut self, b: &Boot, p: &Processor, now_ns: u64, all: bool) {
        let snap = UefiScalarSnap {
            exits: self.exits,
            elapsed_ms: now_ns.saturating_sub(self.start_ns) / 1_000_000,
            bochs_fb_gpa: b.bochs_fb_gpa,
            frames_presented: self.frames_presented,
            fb_blits_skipped: self.fb_blits_skipped,
            halted: p.hlt.is_halted(),
            hlt_count: self.hlt_count_base.saturating_add(p.hlt.hlt_count()),
            hlt_immediate_wakes: self.hlt_imm_base.saturating_add(p.hlt.hlt_immediate_wakes()),
            yield_count: self.yield_count,
            yield_wait_us: self.yield_wait_ns / 1000,
            max_yield_gap_us: self.max_yield_gap_ns / 1000,
            warm_resets: self.warm_resets.count(),
            last_reset_source: self.warm_resets.last_source(),
            memory_copies: b.npt.cow_fault_count(),
            memory_copied_bytes: b.npt.copied_bytes(),
            last_exit_code: self.last_exit_code,
            last_rip: self.last_rip,
            net_lease_active: self.net_lease.is_some(),
            net_lease_recoveries: self.net_recovery.recoveries(),
            agent: self.agent_host.telemetry(),
        };
        let view = UefiDebugView {
            vmcb: p.vmcb,
            regs: &p.regs,
            exec: &b.exec,
            disk: &self.disk,
            guest_mem: &b.guest_mem,
            flash_gpa: self.flash_gpa,
            flash_frames: &b.flash_frames,
            nvme_trace: &self.nvme_trace,
            trace_log: &self.trace_log,
            debug_out: &self.debug_out,
            serial_out: &self.serial_out,
        };
        {
            let mut st = UEFI_STATUS.lock();
            view.apply_scalars(&mut st, &snap);
            if all || now_ns.saturating_sub(self.last_debug_snap_ns) >= DEBUG_SNAPSHOT_INTERVAL_NS {
                view.apply_debug(&mut st, self.last_rip);
                st.hypercalls.clone_from(&self.hypercalls);
                st.unseen_events = self.unseen_events;
                self.last_debug_snap_ns = now_ns;
            }
        }
        if !all {
            sync_temp_disk_tracker(self.overlay_id, self.cfg.agent_mode, self.net_binding, &self.disk);
        }
    }

    /// Ends one start of the guest before the next one. The disk, the settings of the firmware and the place in
    /// the network stay.
    fn reset(&mut self, b: &Boot, p: &Processor, source: WarmResetSource) {
        let exits = self.exits;
        let mut preserved_nvram_len = 0usize;
        if !self.fw_varstore.is_empty() {
            let mut hdr = [0u8; 256];
            unsafe {
                read_flash_slice(&b.flash_frames, self.fw_start_off, &mut hdr);
            }
            if ovmf_varstore_header_len(&hdr) == Some(self.fw_varstore_len) {
                unsafe {
                    read_flash_slice(&b.flash_frames, self.fw_start_off, &mut self.fw_varstore);
                }
                preserved_nvram_len = self.fw_varstore_len;
            }
        }
        if self.serial_out.len() > MAX_DEBUG_LOG_BYTES {
            let keep = self.serial_out.len() - MAX_DEBUG_LOG_BYTES;
            self.serial_out.drain(..keep);
        }
        self.hlt_count_base = self.hlt_count_base.saturating_add(p.hlt.hlt_count());
        self.hlt_imm_base = self.hlt_imm_base.saturating_add(p.hlt.hlt_immediate_wakes());
        let reset_ns = cpu::now_nanos();
        let (nr, nw) = self.disk.stats();
        kprintln!(
            "[uefi] guest warm reset #{}/{} (source={}, preserving {} CoW pages / {} MiB, {} KiB OVMF NVRAM, nvme r={} w={}, elapsed={} ms)",
            self.warm_resets.count(),
            self.warm_resets.max_resets(),
            source.as_str(),
            self.disk.cow_pages(),
            self.disk.cow_allocated_bytes() / (1024 * 1024),
            preserved_nvram_len / 1024,
            nr,
            nw,
            reset_ns.saturating_sub(self.start_ns) / 1_000_000
        );
        let mut reset_line = String::with_capacity(48);
        write_warm_reset_trace_into(&mut reset_line, self.warm_resets.count(), source.as_str());
        push_trace(&mut self.trace_log, reset_line);
        push_capped_trace_with(&mut self.nvme_trace, 64, |line| {
            write_warm_reset_nvme_trace_into(line, exits, self.warm_resets.count(), source.as_str());
        });
        {
            let mut st = UEFI_STATUS.lock();
            st.warm_resets = self.warm_resets.count();
            st.last_reset_source.clear();
            st.last_reset_source.push_str(source.as_str());
            st.bochs_fb_gpa = BOCHS_FB_GPA;
            st.vbe_enabled = false;
            st.halted = false;
        }
        // Keep the host `net::guest::Lease` slot reserved across the warm reset, but clear
        // all pre-reset NAT flows and queued RX replies so nothing leaks into the next boot.
        if let Some(lease) = &self.net_lease {
            lease.reset_session();
        }
        self.agent_host.on_warm_reset(self.win_binding);
    }

    /// Closes the windows of the guest and returns its last state as JSON.
    fn end(&mut self, b: &mut Boot, p: &Processor) -> String {
        // Final framebuffer blit before teardown if VBE was enabled.
        let end_ns = cpu::now_nanos();
        if let Some(sess) = &self.window_sess
            && (b.exec.vbe.enable & 1) != 0
            && self.cfg.role != Role::Programs
            && blit_bochs_fb_to_window(
                sess.0,
                &b.exec.vbe,
                &b.fb_frames,
                &mut b.fb_buf,
                &mut self.fb_publish_buf,
                end_ns,
                true,
            ) == FbBlitOutcome::Presented
        {
            self.frames_presented = self.frames_presented.saturating_add(1);
        }
        // Unmap only this departing Windows VM binding's v2 windows & labels before dropping
        // the window lease and reporting final telemetry so `cow_overlay_full`, stop, timeout,
        // or error exits leave zero stale floating windows or Dock tasks while preserving any
        // sibling guest's windows intact.
        own_core::on_desktop(|| {
            self.agent_host.shutdown_cleanup();
            let _ = self.window_sess.take();
            let _ = self.net_lease.take();
        });

        let (nr, nw) = self.disk.stats();
        let (nr_us, nw_us) = self.disk.io_timing_us();
        let elapsed_ms = end_ns.saturating_sub(self.start_ns) / 1_000_000;
        let total_hlt_count = self.hlt_count_base.saturating_add(p.hlt.hlt_count());
        let total_hlt_imm = self.hlt_imm_base.saturating_add(p.hlt.hlt_immediate_wakes());
        let debug_tail = tail_string(&self.debug_out, 4096);
        let serial_tail = tail_string(&self.serial_out, 2048);
        self.report(b, p, end_ns, true);
        {
            let mut st = UEFI_STATUS.lock();
            st.running = false;
            st.shutdown_reason.clear();
            st.shutdown_reason.push_str(&b.shutdown_reason);
            st.last_error.clear();
            st.last_error.push_str(&self.last_error);
            st.debug_tail.clear();
            st.debug_tail.push_str(&debug_tail);
            st.serial_tail.clear();
            st.serial_tail.push_str(&serial_tail);
        }

        kprintln!(
            "[uefi] exited after {} ms ({} exits, resets={}, hlt={}/imm={}, yields={}/{}ms, vbe={}x{}x{} en={}, nvme r={}/{}ms w={}/{}ms, reason='{}')",
            elapsed_ms,
            self.exits,
            self.warm_resets.count(),
            total_hlt_count,
            total_hlt_imm,
            self.yield_count,
            self.yield_wait_ns / 1_000_000,
            b.exec.vbe.xres,
            b.exec.vbe.yres,
            b.exec.vbe.bpp,
            (b.exec.vbe.enable & 1) != 0,
            nr,
            nr_us / 1000,
            nw,
            nw_us / 1000,
            b.shutdown_reason
        );

        let eth_stats = b.exec.eth_bridge.stats();
        let mut out = String::with_capacity(1536 + debug_tail.len() + serial_tail.len());
        write_uefi_result_json_into(
            &mut out,
            &UefiResultJsonView {
                ok: self.last_error.is_empty(),
                firmware: self.fw_path,
                disk: self.cfg.disk_spec.as_deref().unwrap_or(""),
                mem_mib: self.mem_mib,
                elapsed_ms,
                exits: self.exits,
                vbe: UefiVbeView {
                    enabled: (b.exec.vbe.enable & 1) != 0,
                    width: b.exec.vbe.xres,
                    height: b.exec.vbe.yres,
                    bpp: b.exec.vbe.bpp,
                },
                bochs_fb_gpa: b.bochs_fb_gpa,
                nvme_bar_gpa: b.exec.pci.nvme_bar(),
                nvme_reads: nr,
                nvme_writes: nw,
                nvme_read_us: nr_us,
                nvme_write_us: nw_us,
                cow_pages: self.disk.cow_pages(),
                cow_cap_pages: self.disk.cow_cap_pages(),
                cow_allocated_bytes: self.disk.cow_allocated_bytes(),
                cow_overflows: self.disk.cow_overflows(),
                cow_first_reject: self.disk.cow_first_reject().map(cow_reject_view),
                frames_presented: self.frames_presented,
                fb_blits_skipped: self.fb_blits_skipped,
                halted: p.hlt.is_halted(),
                hlt_count: total_hlt_count,
                hlt_immediate_wakes: total_hlt_imm,
                yield_count: self.yield_count,
                yield_wait_us: self.yield_wait_ns / 1000,
                max_yield_gap_us: self.max_yield_gap_ns / 1000,
                warm_resets: self.warm_resets.count(),
                last_reset_source: self
                    .warm_resets
                    .last_source()
                    .map(WarmResetSource::as_str)
                    .unwrap_or(""),
                shutdown_reason: &b.shutdown_reason,
                last_error: &self.last_error,
                last_exit_code: self.last_exit_code,
                last_rip: self.last_rip,
                xhci_bar_gpa: b.exec.pci.xhci_bar(),
                tablet_active: b.exec.xhci.tablet_active(),
                tablet_reports: b.exec.xhci.total_reports(),
                xhci_cmds: b.exec.xhci.total_commands(),
                xhci_ep0: b.exec.xhci.total_ep0_transfers(),
                xhci_port_resets: u64::from(b.exec.xhci.port_reset_count()),
                e1000_bar_gpa: b.exec.pci.e1000_bar(),
                e1000_io_bar: u32::from(b.exec.pci.e1000_io_bar()),
                e1000_link_up: b.exec.e1000.link_up(),
                e1000_tx_frames: b.exec.e1000.total_tx_frames(),
                e1000_rx_frames: b.exec.e1000.total_rx_frames(),
                e1000_dhcp_acks: eth_stats.dhcp_acks,
                e1000_arp_replies: eth_stats.arp_replies,
                net_lease_active: self.net_lease.is_some(),
                net_lease_recoveries: self.net_recovery.recoveries(),
                debug_tail: &debug_tail,
                serial_tail: &serial_tail,
            },
        );
        out
    }
}

/// The zone of the clock of the computer. Windows reads this clock as local time in its normal settings, and
/// as UTC with the settings of a container (`windows_container::set_clock`).
fn clock_zone(role: Role) -> Zone {
    if role == Role::Desktop { crate::local_time::zone() } else { Zone::UTC }
}

#[allow(clippy::too_many_arguments)]
fn uefi_io_read(
    port: u16,
    width: u8,
    now_ns: u64,
    clock_zone: Zone,
    uart: &mut Uart16550,
    cmos: &mut VirtualCmos,
    fw_cfg: &mut FwCfg,
    pci: &mut VirtualPciBus,
    vbe: &mut BochsVbe,
    acpi_pm: &AcpiPm,
    legacy: &mut LegacyPcState,
) -> u32 {
    match port {
        0x03F8..=0x03FF => uart.read_port(port) as u32,
        0x0402 => 0xE9, // QEMU/OVMF debugcon presence probe!
        0x0071 => u32::from(
            cmos.answer(crate::local_time::unix_now().map(|unix| RtcUtc::from_local(unix, clock_zone))),
        ),
        0x0CF8 => pci.read_cf8(),
        0x0CFC..=0x0CFF => pci.read_cfc(port - 0x0CFC, width),
        p if p == VBE_DISPI_DATA_PORT => u32::from(vbe.read_data()),
        p if p == FW_CFG_DATA_PORT => u32::from(fw_cfg.read_data_byte()),
        p if p == FW_CFG_DMA_HI_PORT || p == FW_CFG_DMA_LO_PORT => fw_cfg.read_dma_sig(port),
        p if {
            let pm = pci.pmbase();
            (pm..pm.saturating_add(0x40)).contains(&p)
        } =>
        {
            acpi_pm.read_offset(port - pci.pmbase(), now_ns)
        }
        0x0020..=0x0021
        | 0x0040..=0x0043
        | 0x0060..=0x0064
        | 0x0092
        | 0x00A0..=0x00A1
        | 0x03B0..=0x03DF => u32::from(legacy.read_port(port, now_ns)),
        p if p == ACPI_RESET_PORT => u32::from(legacy.read_port(p, now_ns)),
        _ => 0xFFFF_FFFF,
    }
}

#[allow(clippy::too_many_arguments)]
fn uefi_io_write(
    port: u16,
    width: u8,
    val: u32,
    uart: &mut Uart16550,
    serial_out: &mut Vec<u8>,
    debug_out: &mut Vec<u8>,
    cmos: &mut VirtualCmos,
    fw_cfg: &mut FwCfg,
    pci: &mut VirtualPciBus,
    vbe: &mut BochsVbe,
    acpi_pm: &mut AcpiPm,
    legacy: &mut LegacyPcState,
    npt: &mut NptTable,
    guest_mem: &GuestMemTable,
    vm_id: SparseVmId,
    bochs_fb_gpa: &mut u64,
    fb_frames: &[u64; BOCHS_FB_FRAMES],
) -> bool {
    let mut fb_remapped = false;
    match port {
        0x03F8..=0x03FF => uart.write_port(port, val as u8, serial_out),
        0x0402 => push_capped_log(debug_out, val as u8),
        0x0070 => cmos.write_index(val as u8),
        0x0071 => cmos.write_data(val as u8),
        0x0CF8 => pci.write_cf8(val),
        0x0CFC..=0x0CFF => {
            pci.write_cfc(port - 0x0CFC, width, val);
            let new_fb = pci.bochs_fb_bar();
            let ecam_hit = pci
                .pciexbar()
                .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + BOCHS_FB_SIZE > eb);
            if !ecam_hit && new_fb != *bochs_fb_gpa && new_fb != 0 && new_fb.is_multiple_of(PAGE_2M) {
                if remap_bochs_fb(npt, *bochs_fb_gpa, new_fb, fb_frames).is_ok() {
                    *bochs_fb_gpa = new_fb;
                    fb_remapped = true;
                }
            }
        }
        p if p == VBE_DISPI_INDEX_PORT => vbe.write_index(val as u16),
        p if p == VBE_DISPI_DATA_PORT => vbe.write_data(val as u16),
        p if p == FW_CFG_SEL_PORT => fw_cfg.write_selector(val as u16),
        p if p == FW_CFG_DMA_HI_PORT => fw_cfg.write_dma_hi(val),
        p if p == FW_CFG_DMA_LO_PORT => {
            let npt_cell = core::cell::RefCell::new(npt);
            fw_cfg.execute_dma(
                val,
                |gpa, dst| {
                    let _ = npt_cell.borrow_mut().ensure_ram_range_mapped_with(
                        gpa,
                        dst.len(),
                        || mem::alloc_sparse_guest_frame(vm_id),
                    );
                    unsafe { guest_mem.read_bytes(gpa, dst) }
                },
                |gpa, src| write_guest(&mut npt_cell.borrow_mut(), guest_mem, vm_id, gpa, src),
            );
        }
        p if {
            let pm = pci.pmbase();
            (pm..pm.saturating_add(0x40)).contains(&p)
        } =>
        {
            acpi_pm.write_offset(port - pci.pmbase(), val);
            UEFI_ACPI_POWER_BUTTON_READY.store(acpi_pm.power_button_enabled(), Ordering::Release);
        }
        0x0020..=0x0021
        | 0x0040..=0x0043
        | 0x0060..=0x0064
        | 0x0092
        | 0x00A0..=0x00A1
        | 0x03B0..=0x03DF => legacy.write_port(port, val as u8),
        p if p == ACPI_RESET_PORT => legacy.write_port(p, val as u8),
        _ => {}
    }
    fb_remapped
}
