use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_eth::{DEFAULT_NET_RECOVERY_INTERVAL_NS, GuestNetRecovery};
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::guest_net::MTU as GUEST_NET_MTU;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::start_record::StartRecord;
use cranos_runtime::surface::Binding;
use cranos_runtime::win_lifecycle::TempDiskOverlayId;
use cranos_runtime::win_platform::{DEFAULT_MAX_WARM_RESETS, WarmResetBudget, ovmf_varstore_len};
use cranos_runtime::windows_container::{GiveWay, Preparation};

use crate::cpu;
use crate::live_window;
use crate::svm::{SvmProbePages, V_INTR_MASKING, probe_host_xsave_avx, rdmsr};
use crate::svm_uefi::api::{
    Guest, GuestNetwork, Role, UEFI_CLOCK_READ_NS, UEFI_CLOCK_READS, UefiVmLaunchConfig,
};
use crate::svm_uefi::disks::UefiDiskSet;
use crate::svm_uefi::processors::{Processors, count_for_firmware};
use crate::svm_uefi::stored::StoredGuest;
use crate::win_agent_host::WinAgentHost;

pub(super) struct GuestBuildParams<'a, 'b> {
    pub(super) cfg: &'a UefiVmLaunchConfig,
    pub(super) fw_path: &'a str,
    pub(super) fw_bytes: Arc<Vec<u8>>,
    pub(super) fw_sha256: [u8; 32],
    pub(super) disk: UefiDiskSet,
    pub(super) mem_mib: usize,
    pub(super) ram_bytes: usize,
    pub(super) ram_layout: GuestRamLayout,
    pub(super) pages: &'static SvmProbePages,
    pub(super) copy: Option<&'b StoredGuest>,
    pub(super) started_from: &'static str,
    pub(super) copy_refused: String,
    pub(super) overlay_id: TempDiskOverlayId,
    pub(super) session_id: u64,
    pub(super) called_ns: u64,
}

pub(super) fn build_guest<'a>(
    params: GuestBuildParams<'a, '_>,
) -> Result<(Guest<'a>, Processors, Arc<StartRecord>), String> {
    let GuestBuildParams {
        cfg,
        fw_path,
        fw_bytes,
        fw_sha256,
        disk,
        mem_mib,
        ram_bytes,
        ram_layout,
        pages,
        copy,
        started_from,
        copy_refused,
        overlay_id,
        session_id,
        called_ns,
    } = params;

    let host_xsave = probe_host_xsave_avx();
    let svm_feat_edx = core::arch::x86_64::__cpuid(0x8000_000A).edx;
    let vmcb_clean_supported = (svm_feat_edx & (1 << 5)) != 0;
    let flush_tlb_ctrl = if (svm_feat_edx & (1 << 6)) != 0 { 3 } else { 1 };
    let v_spec_ctrl = (svm_feat_edx & (1 << 20)) != 0;
    let use_v_intr_masking = crate::smp::lapic_timer_ready();
    let base_int_ctl = if use_v_intr_masking {
        V_INTR_MASKING
    } else {
        0
    };
    let host_ucode_rev = unsafe { rdmsr(0x8B) };

    let fw_aligned_len = (fw_bytes.len() as u64).div_ceil(PAGE_2M) * PAGE_2M;
    let fw_frame_count = (fw_aligned_len / PAGE_2M) as usize;
    let flash_gpa = 0x1_0000_0000u64 - fw_aligned_len;
    let fw_start_off = (fw_aligned_len as usize) - fw_bytes.len();
    let fw_varstore_len = ovmf_varstore_len(&fw_bytes);
    let fw_varstore = match copy {
        Some(copy) => copy.varstore().to_vec(),
        None => fw_bytes[..fw_varstore_len].to_vec(),
    };

    let start_ns = cpu::now_nanos();
    let tsc_hz = cpu::tsc_hz().max(1_000_000_000);
    // The copy of Windows knows its processors.
    let processors = copy.map_or_else(
        || count_for_firmware(cfg.processors),
        |copy| copy.processors(),
    );
    let processors = Processors::new(processors, pages.vmcb_pa)?;
    let acpi_cfg = GuestAcpiConfig::new(processors.count() as u8, ram_layout);
    let max_ms = cfg.max_ms;
    let deadline_ns = if max_ms > 0 {
        Some(start_ns.saturating_add(max_ms.clamp(500, 600_000) * 1_000_000))
    } else {
        None
    };

    let win_title = String::from(
        cfg.title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("UEFI / Windows 11"),
    );
    // Another program can have taken the last place since the first look.
    let window_sess = if cfg.open_window {
        Some(live_window::Lease::fixed_mode_group(
            session_id,
            win_title.clone(),
            cfg.role == Role::Programs,
        )?)
    } else {
        None
    };
    let net_binding = window_sess.as_ref().map(|sess| sess.0).unwrap_or(Binding {
        instance: session_id,
        surface: 0,
    });
    let win_binding = window_sess.as_ref().map(|sess| sess.0);
    // Nobody waits for a preparation, also when a program is in the queue.
    let start = Arc::new(StartRecord::of_other_system(
        crate::win_agent_host::asked_ns()
            .filter(|_| cfg.role == Role::Programs)
            .unwrap_or(0),
    ));
    let mut agent_host = WinAgentHost::new(
        session_id,
        win_binding,
        cfg.agent_mode,
        cfg.role != Role::Preparation,
        start.clone(),
    );
    UEFI_CLOCK_READS.store(0, Ordering::Relaxed);
    UEFI_CLOCK_READ_NS.store(0, Ordering::Relaxed);
    if let Some(tcp) = copy.and_then(|copy| copy.agent()) {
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
        fw_sha256,
        disk,
        mem_mib,
        ram_bytes,
        ram_layout,
        acpi_cfg,
        pages,
        base_int_ctl,
        vmcb_clean_supported,
        flush_tlb_ctrl,
        v_spec_ctrl,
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
        cfg,
    };
    Ok((guest, processors, start))
}
