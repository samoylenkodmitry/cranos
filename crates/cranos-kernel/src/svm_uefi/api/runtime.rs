use super::super::disks::UefiDiskSet;
use super::super::platform::LegacyPcState;
use super::super::processors::Processor;
use super::super::stored;
use super::config::{Role, UefiVmLaunchConfig};
use super::consts::{
    BOCHS_FB_FRAMES, LOOK_FOR_MEMORY_NS, OTHERS_NEED_MEMORY, UEFI_ACPI_POWER_BUTTON_READY,
    UEFI_ACTIVE_BACKING, UEFI_AGENT_MODE, UEFI_GIVES_MEMORY, UEFI_GRACEFUL_SHUTDOWN_REQ,
    UEFI_NOBODY_WAITS, UEFI_RUNNING, UEFI_STOP_REQ, UEFI_STORE_REQ,
};
use super::status_state::UEFI_STATUS;
use crate::cpu;
use crate::ended_programs::MemoryQuestion;
use crate::kprintln;
use crate::live_window;
use crate::mem;
use crate::npt::NptTable;
use crate::svm::{
    EFER_SVME, HostXsaveCaps, MSR_EFER, MSR_VM_HSAVE_PA, SvmProbePages, Uart16550, rdmsr, wrmsr,
};
use crate::win_agent_host::WinAgentHost;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::global_timer_owner::GlobalTimerOwner;
use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_apics::Apics;
use cranos_runtime::guest_eth::{GuestEthBridge, GuestNetRecovery};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::guest_memory_wait::ROOM_FOR_DEVICES;
use cranos_runtime::guest_net::MTU as GUEST_NET_MTU;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::page_copies::PageSet;
use cranos_runtime::surface::Binding;
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::VirtualNvme;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::win_lifecycle::TempDiskOverlayId;
use cranos_runtime::win_platform::{
    AcpiPm, BochsFbBuffer, BochsVbe, FwCfg, HyperVState, VirtualCmos, VirtualHpet, WarmResetBudget,
    WarmResetSource, WinPointerRouter,
};
use cranos_runtime::windows_container::{GiveWay, Preparation};

pub(in crate::svm_uefi) struct SparseVmFramesGuard(pub(in crate::svm_uefi) SparseVmId);

impl Drop for SparseVmFramesGuard {
    fn drop(&mut self) {
        let _ = mem::release_all_sparse_guest_frames(self.0);
    }
}

#[derive(Clone, Copy, Default)]
pub(in crate::svm_uefi) struct PrebuiltStats {
    pub(in crate::svm_uefi) prep_us: u64,
    pub(in crate::svm_uefi) copy_us: u64,
    pub(in crate::svm_uefi) yield_us: u64,
    pub(in crate::svm_uefi) yields: u32,
    pub(in crate::svm_uefi) runs: u32,
    pub(in crate::svm_uefi) copy_bytes: u64,
    pub(in crate::svm_uefi) known_pages: u32,
}

#[derive(Clone, Copy, Default)]
pub(in crate::svm_uefi) struct MmioCounts {
    pub(in crate::svm_uefi) lapic_timer: u64,
    pub(in crate::svm_uefi) lapic_eoi: u64,
    pub(in crate::svm_uefi) lapic_tpr: u64,
    pub(in crate::svm_uefi) lapic_icr: u64,
    pub(in crate::svm_uefi) lapic_other: u64,
    pub(in crate::svm_uefi) hpet_cnt: u64,
    pub(in crate::svm_uefi) hpet_other: u64,
    pub(in crate::svm_uefi) ioapic: u64,
    pub(in crate::svm_uefi) e1000: u64,
    pub(in crate::svm_uefi) nvme: u64,
    pub(in crate::svm_uefi) xhci: u64,
    pub(in crate::svm_uefi) ecam: u64,
    pub(in crate::svm_uefi) other: u64,
}

impl MmioCounts {
    #[inline]
    pub(in crate::svm_uefi) fn record_lapic(&mut self, off: u32) {
        match off {
            0x320 | 0x380 | 0x390 | 0x3E0 => self.lapic_timer += 1,
            0x0B0 => self.lapic_eoi += 1,
            0x080 => self.lapic_tpr += 1,
            0x300 | 0x310 => self.lapic_icr += 1,
            _ => self.lapic_other += 1,
        }
    }

    #[inline]
    pub(in crate::svm_uefi) fn record_hpet(&mut self, off: u64) {
        if (off & !7) == 0xF0 {
            self.hpet_cnt += 1;
        } else {
            self.hpet_other += 1;
        }
    }
}

// Field drop order: `npt` frees 4 KiB PT slab pages before `frames` releases sparse 2 MiB frames.
pub(in crate::svm_uefi) struct PrebuiltMemory {
    pub(in crate::svm_uefi) vm_id: SparseVmId,
    pub(in crate::svm_uefi) npt: NptTable,
    pub(in crate::svm_uefi) fb_frames: [u64; BOCHS_FB_FRAMES],
    pub(in crate::svm_uefi) stats: PrebuiltStats,
    pub(in crate::svm_uefi) frames: SparseVmFramesGuard,
}

pub(in crate::svm_uefi) struct RunningFlagGuard;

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

pub(in crate::svm_uefi) struct SvmEferGuard {
    pub(in crate::svm_uefi) orig_efer: u64,
}

impl SvmEferGuard {
    pub(in crate::svm_uefi) unsafe fn enable(hsave_pa: u64) -> Self {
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

pub(in crate::svm_uefi) struct Boot {
    pub(in crate::svm_uefi) exec: Box<UefiExecBox>,
    pub(in crate::svm_uefi) guest_mem: Arc<GuestMemTable>,
    pub(in crate::svm_uefi) npt: NptTable,
    pub(in crate::svm_uefi) flash_frames: Vec<u64>,
    pub(in crate::svm_uefi) fb_frames: [u64; BOCHS_FB_FRAMES],
    pub(in crate::svm_uefi) bochs_fb_gpa: u64,
    pub(in crate::svm_uefi) vm_id: SparseVmId,
    pub(in crate::svm_uefi) boot_start_ns: u64,
    pub(in crate::svm_uefi) boot_start_tsc: u64,
    pub(in crate::svm_uefi) fb_buf: BochsFbBuffer,
    pub(in crate::svm_uefi) last_fb_present_ns: u64,
    pub(in crate::svm_uefi) draws: bool,
    pub(in crate::svm_uefi) last_periph_poll_ns: u64,
    pub(in crate::svm_uefi) periph_dirty: bool,
    pub(in crate::svm_uefi) host_wakes: u64,
    pub(in crate::svm_uefi) last_net_rx_poll_ns: u64,
    pub(in crate::svm_uefi) logged_vbe: bool,
    pub(in crate::svm_uefi) logged_nvme: bool,
    pub(in crate::svm_uefi) logged_tablet: bool,
    pub(in crate::svm_uefi) logged_e1000: bool,
    pub(in crate::svm_uefi) logged_mmio: bool,
    pub(in crate::svm_uefi) looks_at_start: bool,
    pub(in crate::svm_uefi) mmio_counts: MmioCounts,
    pub(in crate::svm_uefi) start_prebuilt: Option<PrebuiltStats>,
    pub(in crate::svm_uefi) start_flash_us: u64,
    pub(in crate::svm_uefi) start_devices_us: u64,
    pub(in crate::svm_uefi) apics: Apics,
    pub(in crate::svm_uefi) wants_still: bool,
    pub(in crate::svm_uefi) still: u32,
    pub(in crate::svm_uefi) halted: u32,
    pub(in crate::svm_uefi) global_timer: GlobalTimerOwner,
    pub(in crate::svm_uefi) halts: u64,
    pub(in crate::svm_uefi) all_rest: u64,
    pub(in crate::svm_uefi) shutdown_reason: String,
    pub(in crate::svm_uefi) reset_req: Option<WarmResetSource>,
    pub(in crate::svm_uefi) _frames: SparseVmFramesGuard,
    pub(in crate::svm_uefi) copy: Option<Arc<stored::StoredGuest>>,
    pub(in crate::svm_uefi) pending_learn: Option<(Arc<stored::StoredGuest>, PageSet)>,
}

pub(in crate::svm_uefi) struct Guest<'a> {
    pub(in crate::svm_uefi) cfg: &'a UefiVmLaunchConfig,
    pub(in crate::svm_uefi) fw_path: &'a str,
    pub(in crate::svm_uefi) fw_bytes: Arc<Vec<u8>>,
    pub(in crate::svm_uefi) fw_sha256: [u8; 32],
    pub(in crate::svm_uefi) disk: UefiDiskSet,
    pub(in crate::svm_uefi) mem_mib: usize,
    pub(in crate::svm_uefi) ram_bytes: usize,
    pub(in crate::svm_uefi) ram_layout: GuestRamLayout,
    pub(in crate::svm_uefi) acpi_cfg: GuestAcpiConfig,
    pub(in crate::svm_uefi) pages: &'static SvmProbePages,
    pub(in crate::svm_uefi) base_int_ctl: u32,
    pub(in crate::svm_uefi) vmcb_clean_supported: bool,
    pub(in crate::svm_uefi) flush_tlb_ctrl: u8,
    pub(in crate::svm_uefi) v_spec_ctrl: bool,
    pub(in crate::svm_uefi) host_xsave: Option<HostXsaveCaps>,
    pub(in crate::svm_uefi) host_ucode_rev: u64,
    pub(in crate::svm_uefi) tsc_hz: u64,
    pub(in crate::svm_uefi) flash_gpa: u64,
    pub(in crate::svm_uefi) fw_frame_count: usize,
    pub(in crate::svm_uefi) fw_start_off: usize,
    pub(in crate::svm_uefi) fw_varstore_len: usize,
    pub(in crate::svm_uefi) fw_varstore: Vec<u8>,
    pub(in crate::svm_uefi) overlay_id: TempDiskOverlayId,
    pub(in crate::svm_uefi) session_id: u64,
    pub(in crate::svm_uefi) started_from: &'static str,
    pub(in crate::svm_uefi) copy_refused: String,
    pub(in crate::svm_uefi) called_ns: u64,
    pub(in crate::svm_uefi) start_ns: u64,
    pub(in crate::svm_uefi) deadline_ns: Option<u64>,
    pub(in crate::svm_uefi) win_title: String,
    pub(in crate::svm_uefi) window_sess: Option<live_window::Lease>,
    pub(in crate::svm_uefi) net_binding: Binding,
    pub(in crate::svm_uefi) win_binding: Option<Binding>,
    pub(in crate::svm_uefi) agent_host: WinAgentHost,
    pub(in crate::svm_uefi) preparation: Preparation,
    pub(in crate::svm_uefi) give_way: GiveWay,
    pub(in crate::svm_uefi) quiet: bool,
    pub(in crate::svm_uefi) has_memory: bool,
    pub(in crate::svm_uefi) may_leave: bool,
    pub(in crate::svm_uefi) net_lease: Option<crate::net::guest::Lease>,
    pub(in crate::svm_uefi) net_recovery: GuestNetRecovery,
    pub(in crate::svm_uefi) rx_ip_scratch: [u8; GUEST_NET_MTU],
    pub(in crate::svm_uefi) fb_publish_buf: Vec<u8>,
    pub(in crate::svm_uefi) serial_out: Vec<u8>,
    pub(in crate::svm_uefi) debug_out: Vec<u8>,
    pub(in crate::svm_uefi) trace_log: Vec<String>,
    pub(in crate::svm_uefi) nvme_trace: Vec<String>,
    pub(in crate::svm_uefi) hypercalls: Vec<(u16, u64)>,
    pub(in crate::svm_uefi) rests_empty: bool,
    pub(in crate::svm_uefi) rests_until_ns: Option<u64>,
    pub(in crate::svm_uefi) unseen_events: u64,
    pub(in crate::svm_uefi) frames_presented: u64,
    pub(in crate::svm_uefi) fb_blits_skipped: u64,
    pub(in crate::svm_uefi) exits: u64,
    pub(in crate::svm_uefi) yielded_ns: Option<u64>,
    pub(in crate::svm_uefi) stood_ns: Option<u64>,
    pub(in crate::svm_uefi) hlt_count_base: u64,
    pub(in crate::svm_uefi) hlt_imm_base: u64,
    pub(in crate::svm_uefi) yield_count: u64,
    pub(in crate::svm_uefi) yield_wait_ns: u64,
    pub(in crate::svm_uefi) max_yield_gap_ns: u64,
    pub(in crate::svm_uefi) last_debug_snap_ns: u64,
    pub(in crate::svm_uefi) last_error: String,
    pub(in crate::svm_uefi) last_exit_code: u64,
    pub(in crate::svm_uefi) last_rip: u64,
    pub(in crate::svm_uefi) device_places: [u64; 8],
    pub(in crate::svm_uefi) device_uses: usize,
    pub(in crate::svm_uefi) cow_budget_configured: bool,
    pub(in crate::svm_uefi) memory_question: Option<MemoryQuestion>,
    pub(in crate::svm_uefi) warm_resets: WarmResetBudget,
}

pub(in crate::svm_uefi) enum Slice {
    Preempted,
    Rest { until_ns: u64 },
    Ended,
}

pub(in crate::svm_uefi) fn waits_for_memory(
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

pub(in crate::svm_uefi) struct UefiExecBox {
    pub(in crate::svm_uefi) pci: VirtualPciBus,
    pub(in crate::svm_uefi) vbe: BochsVbe,
    pub(in crate::svm_uefi) nvme: VirtualNvme,
    pub(in crate::svm_uefi) xhci: VirtualXhci,
    pub(in crate::svm_uefi) e1000: VirtualE1000,
    pub(in crate::svm_uefi) eth_bridge: GuestEthBridge,
    pub(in crate::svm_uefi) pointer_route: WinPointerRouter,
    pub(in crate::svm_uefi) ioapic: VirtualIoapic,
    pub(in crate::svm_uefi) hpet: VirtualHpet,
    pub(in crate::svm_uefi) acpi_pm: AcpiPm,
    pub(in crate::svm_uefi) cmos: VirtualCmos,
    pub(in crate::svm_uefi) hyperv: HyperVState,
    pub(in crate::svm_uefi) legacy: LegacyPcState,
    pub(in crate::svm_uefi) uart: Uart16550,
    pub(in crate::svm_uefi) fw_cfg: FwCfg,
}
