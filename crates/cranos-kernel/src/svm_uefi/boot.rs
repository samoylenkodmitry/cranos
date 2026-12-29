use crate::cpu;
use crate::kprintln;
use crate::live_window;
use crate::svm::ControlPagesLease;
use crate::svm::V_INTR_MASKING;
use crate::svm::probe_host_xsave_avx;
use crate::svm::rdmsr;
use crate::svm::require_svm_caps;
use crate::svm_smp;
use crate::svm_smp::Turn;
use crate::vm_snapshot_store::system::Missing;
use crate::win_agent_host::WinAgentHost;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_eth::DEFAULT_NET_RECOVERY_INTERVAL_NS;
use cranos_runtime::guest_eth::GuestNetRecovery;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB;
use cranos_runtime::guest_net::MTU as GUEST_NET_MTU;
use cranos_runtime::guest_room::Need;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_joined_3;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_uefi_ovmf_size_err;
use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::InlineUefiVcpuStates;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::start_record::StartRecord;
use cranos_runtime::surface::Binding;
use cranos_runtime::vcpu_sched::UEFI_SLOT;
use cranos_runtime::win_lifecycle::TempDiskOverlayId;
use cranos_runtime::win_lifecycle::classify_uefi_disk_spec_with_mode;
use cranos_runtime::win_platform::BOCHS_FB_SIZE;
use cranos_runtime::win_platform::DEFAULT_MAX_WARM_RESETS;
use cranos_runtime::win_platform::WarmResetBudget;
use cranos_runtime::win_platform::ovmf_varstore_len;
use cranos_runtime::windows_container::GiveWay;
use cranos_runtime::windows_container::Preparation;

use super::api::*;
use super::disks::*;
use super::platform::*;
use super::processors::*;
use super::stored;
use super::windows_base;

pub(super) struct Machine<'a> {
    pub(super) fw_path: &'a str,
    pub(super) fw_bytes: Arc<Vec<u8>>,
    pub(super) fw_sha256: [u8; 32],
    pub(super) disk: UefiDiskSet,
    pub(super) mem_mib: usize,
    pub(super) ram_bytes: usize,
}

impl<'a> Machine<'a> {
    pub(super) fn open(cfg: &'a UefiVmLaunchConfig) -> Result<Self, String> {
        let fw_path = cfg
            .firmware_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| resolve_default_firmware_path().unwrap_or(DEFAULT_FIRMWARE_PATH));
        let LoadedFirmware {
            bytes: fw_bytes,
            sha256: fw_sha256,
        } = read_firmware(fw_path)?;
        if fw_bytes.len() < 0x20000 || !fw_bytes.len().is_multiple_of(4096) {
            return Err(format_uefi_ovmf_size_err(fw_bytes.len()));
        }
        let mut disk = UefiDiskSet::open(cfg.disk_spec.as_deref())?;
        if cfg.role != Role::Desktop {
            disk.add_agent_disk()?;
        }
        let mem_mib = cfg.mem_mib.clamp(512, MAX_GUEST_RAM_MIB);
        let ram_bytes = (mem_mib << 20).div_ceil(PAGE_2M as usize) * (PAGE_2M as usize);
        Ok(Self {
            fw_path,
            fw_bytes,
            fw_sha256,
            disk,
            mem_mib,
            ram_bytes,
        })
    }

    pub(super) fn own_bytes(&self) -> usize {
        let firmware = self.fw_bytes.len().div_ceil(PAGE_2M as usize) * PAGE_2M as usize;
        firmware + BOCHS_FB_SIZE as usize + ROOM_FOR_DEVICES
    }

    pub(super) fn one_container(&self) -> usize {
        self.ram_bytes / 4 + self.own_bytes()
    }
}

pub(super) async fn boot_uefi_vm_http(cfg: UefiVmLaunchConfig) -> Result<String, String> {
    let called_ns = cpu::now_nanos();
    let disk_spec = cfg.disk_spec.as_deref();
    let max_ms = cfg.max_ms;
    let open_window = cfg.open_window;
    let title = cfg.title.as_deref();
    let agent_mode = cfg.agent_mode;
    if agent_mode && cfg.network == GuestNetwork::NoCard {
        return Err(String::from(
            "the agent of CranOS needs the network card of the guest",
        ));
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
        return Err(String::from(
            "A UEFI / Windows VM is already running (POST /vm/uefi/stop first).",
        ));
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
    let Machine {
        fw_path,
        fw_bytes,
        fw_sha256,
        mut disk,
        mem_mib,
        ram_bytes,
    } = machine;
    // Live overlay lifetime ID stays fixed across warm resets (which retain dirty CoW pages)
    // and advances on every fresh overlay boot so a new VM warns independently.
    let overlay_id = TempDiskOverlayId(NEXT_TEMP_DISK_OVERLAY_ID.fetch_add(1, Ordering::Relaxed));
    let overlay_container = if let Some(ov) = cfg.backing_override.as_ref() {
        resolve_overlay_container(overlay_id, ov, cfg.container_label.as_deref())
    } else {
        let active_backing = disk.active_backing(disk_spec, agent_mode);
        let container =
            resolve_overlay_container(overlay_id, &active_backing, cfg.container_label.as_deref());
        *UEFI_ACTIVE_BACKING.lock() = Some(active_backing);
        container
    };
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
    let _room =
        if cfg.role != Role::Preparation || !crate::win_agent_host::pending_launches().is_empty() {
            // A container holds the same reserve from its start until its end.
            let need = Need {
                start: (need - one_container) as u64,
                growth: one_container as u64,
            };
            let room = crate::guest_room::claim(session_id, need, &[], true).await?;
            crate::vm_snapshot_host::make_room(&[], room.room).await;
            Some(room)
        } else {
            crate::guest_room::check(Need {
                start: need as u64,
                growth: 0,
            })?;
            UEFI_NOBODY_WAITS.store(true, Ordering::Release);
            None
        };
    // A new copy comes from a start of its own, also when an early one is there.
    let found = if cfg.role == Role::Preparation {
        Ok(None)
    } else {
        stored::find(fw_sha256, &disk, ram_bytes, &cfg)
    };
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
    let start_reads = if let Some(copy) = &copy {
        disk.begin_with(copy.disks(), copy.read_blocks());
        let program_label = crate::win_agent_host::pending_launches()
            .into_iter()
            .next()
            .map(|(_, label)| label)
            .or_else(|| cfg.container_label.clone())
            .or_else(|| cfg.title.clone());
        let key = cranos_runtime::start_reads::key(program_label.as_deref().unwrap_or("windows"));
        disk.begin_start_reads(key).await
    } else {
        None
    };

    let control = ControlPagesLease::acquire()?;
    let pages = control.pages;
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
    let fw_varstore = match &copy {
        Some(copy) => copy.varstore().to_vec(),
        None => fw_bytes[..fw_varstore_len].to_vec(),
    };

    let start_ns = cpu::now_nanos();
    let tsc_hz = cpu::tsc_hz().max(1_000_000_000);
    // The copy of Windows knows its processors.
    let processors = copy.as_ref().map_or_else(
        || count_for_firmware(cfg.processors),
        |copy| copy.processors(),
    );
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
        agent_mode,
        cfg.role != Role::Preparation,
        start.clone(),
    );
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
        cfg: &cfg,
    };

    let prebuilt = if let Some(copy_ref) = &copy
        && crate::core_tls::is_bsp()
    {
        let vm_id = crate::mem::next_sparse_vm_id();
        let frames = SparseVmFramesGuard(vm_id);
        let (npt, fb_frames, stats) = copy_ref.memory_parallel(vm_id).await?;
        Some(PrebuiltMemory {
            vm_id,
            npt,
            fb_frames,
            stats,
            frames,
        })
    } else {
        None
    };
    let guest = PooledRun::new(
        Run {
            guest,
            copy,
            prebuilt,
            now: None,
            starts: 0,
            result: None,
        },
        processors,
        start.clone(),
    );
    let in_pool = InPool::new(session_id);
    // The first processor starts the guest and wakes the other ones.
    let states = InlineUefiVcpuStates::<16>::new_first_runnable(guest.count());
    match svm_smp::Attached::new(UEFI_SLOT, states.as_slice(), &guest) {
        Ok(place) => {
            while !guest.ended.load(Ordering::Acquire) {
                let _ = svm_smp::reap_drained_workers();
                if let Some(sr) = &start_reads {
                    sr.step(start.picture());
                }
                // Nobody sees the work of a preparation, so the programs go first.
                place.set_background(
                    cfg.role == Role::Preparation && !crate::win_agent_host::is_waited_for(),
                );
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
                policy_epoch: 0,
                host_timer: svm_smp::ApHostTimer::Periodic1ms,
                host_ticks_per_ms: 0,
            };
            // One core runs all processors in turns. They share the number of the address space.
            for id in (0..guest.count()).cycle() {
                core.flush |= guest.count() > 1;
                if let Some(sr) = &start_reads {
                    sr.step(start.picture());
                }
                if matches!(guest.step(id, &mut core), Slice::Ended) {
                    break;
                }
                if id + 1 == guest.count() {
                    cranos_runtime::checkpoint().await;
                }
            }
        }
    }
    let result = guest.into_result();
    if let Some(sr) = &start_reads
        && start.picture().is_some()
    {
        sr.finish().await;
    }
    result
}

pub(super) struct InPool;

impl InPool {
    pub(super) fn new(session_id: u64) -> Self {
        UEFI_IN_POOL.store(session_id, Ordering::Release);
        Self
    }
}

impl Drop for InPool {
    fn drop(&mut self) {
        UEFI_IN_POOL.store(0, Ordering::Release);
    }
}
