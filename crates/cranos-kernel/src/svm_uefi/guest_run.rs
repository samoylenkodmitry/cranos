use crate::cpu;
use crate::kprintln;
use crate::live_window;
use crate::mem;
use crate::npt::NptTable;
use crate::own_core;
use crate::svm::EFER_SVME;
use crate::svm::INTERCEPT_XSETBV;
use crate::svm::MSR_EFER;
use crate::svm::MSR_VM_HSAVE_PA;
use crate::svm::SAVE_G_PAT;
use crate::svm::SAVE_RFLAGS;
use crate::svm::Uart16550;
use crate::svm::VMCB_CLEAN;
use crate::svm::VMCB_EVENTINJ;
use crate::svm::VMCB_GUEST_ASID;
use crate::svm::VMCB_INT_CTL;
use crate::svm::VMCB_INT_SHADOW;
use crate::svm::VMCB_INTERCEPT_EXCEPTIONS;
use crate::svm::VMCB_INTERCEPT_MISC1;
use crate::svm::VMCB_INTERCEPT_MISC2;
use crate::svm::VMCB_IOPM_BASE_PA;
use crate::svm::VMCB_MSRPM_BASE_PA;
use crate::svm::VMCB_N_CR3;
use crate::svm::VMCB_NP_ENABLE;
use crate::svm::VMCB_TLB_CONTROL;
use crate::svm::VMCB_TSC_OFFSET;
use crate::svm::rd_u32;
use crate::svm::rd_u64;
use crate::svm::rdmsr;
use crate::svm::wr_u8;
use crate::svm::wr_u32;
use crate::svm::wr_u64;
use crate::svm::wrmsr;
use crate::svm_smp::Turn;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::arch::x86_64::_rdtsc;
use core::sync::atomic::Ordering;
use cranos_runtime::guest_apics::Apic;
use cranos_runtime::guest_apics::Apics;
use cranos_runtime::guest_apics::Start;
use cranos_runtime::guest_eth::GUEST_MAC;
use cranos_runtime::guest_eth::GuestEthBridge;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::UefiResultJsonView;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::UefiVbeView;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::push_capped_trace_with;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_uefi_result_json_into;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_warm_reset_nvme_trace_into;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_warm_reset_trace_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_uefi_cannot_store_reason;
use cranos_runtime::npt_plan::NptDiff;
use cranos_runtime::npt_plan::NptMemoryType;
use cranos_runtime::npt_plan::NptPageSize;
use cranos_runtime::npt_plan::NptSpan;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::start_reads::end_of_start;
use cranos_runtime::surface::BUTTON;
use cranos_runtime::surface::FOCUS;
use cranos_runtime::surface::KEY;
use cranos_runtime::surface::MOTION;
use cranos_runtime::surface::WHEEL;
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::CowBudget;
use cranos_runtime::virtual_nvme::NvmeBackend;
use cranos_runtime::virtual_nvme::VirtualNvme;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::vlapic::VcpuEntryAction;
use cranos_runtime::win_platform::AcpiPm;
use cranos_runtime::win_platform::BOCHS_FB_GPA;
use cranos_runtime::win_platform::BochsFbBuffer;
use cranos_runtime::win_platform::BochsVbe;
use cranos_runtime::win_platform::FwCfg;
use cranos_runtime::win_platform::HyperVState;
use cranos_runtime::win_platform::VirtualCmos;
use cranos_runtime::win_platform::VirtualHpet;
use cranos_runtime::win_platform::WarmResetSource;
use cranos_runtime::win_platform::WinPointerRouter;
use cranos_runtime::win_platform::ovmf_varstore_header_len;
use cranos_runtime::windows_container::Next;
use cranos_runtime::windows_container::Work;

use super::api::*;
use super::device_events::*;
use super::disks::*;
use super::platform::*;
use super::processors::*;
use super::stored;
use super::windows_base;

impl Guest<'_> {
    pub(super) fn before(
        &mut self,
        b: &mut Boot,
        all: &Processors,
        p: &mut Processor,
        core: &mut Turn,
    ) -> Result<Option<Slice>, String> {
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
        let Boot {
            ref mut npt,
            ref guest_mem,
            ref mut exec,
            ref mut apics,
            ref flash_frames,
            ref fb_frames,
            ref mut fb_buf,
            ..
        } = *b;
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
        if b.looks_at_start && now_ns >= end_of_start(boot_start_ns, agent_host.first_picture_ns())
        {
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
            let work = Work {
                requests: reads + writes,
                halts: b.halts,
                all_rest: b.all_rest,
            };
            match preparation.look(now_ns, agent_host.is_ready(), asked_ns, wanted, work) {
                Next::Wait => {}
                Next::Store { quiet: now_quiet } => {
                    s.quiet = now_quiet;
                    if !preparation.clock_works(now_ns, asked_ns)
                        && !UEFI_STORE_REQ.load(Ordering::Acquire)
                    {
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
            let _ = exec
                .pointer_route
                .sync_route(&mut exec.legacy.ps2, &mut exec.xhci);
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
                    WHEEL => {
                        exec.pointer_route
                            .push_wheel(a, b, &mut exec.legacy.ps2, &mut exec.xhci)
                    }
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
        if exec
            .e1000
            .irq_due_ns()
            .is_some_and(|due_ns| now_ns >= due_ns)
        {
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
        let Apic {
            lapic, irr, nmi, ..
        } = &mut apics[me];
        if *nmi && !eventinj_valid && shadow & 1 == 0 {
            *nmi = false;
            unsafe { wr_u64(vmcb, VMCB_EVENTINJ, INJECT_NMI) };
            eventinj_valid = true;
        }
        let entry = p
            .hlt
            .prepare_entry(lapic, irr, rflags, shadow, eventinj_valid);
        // A guest without an event on its way is between two instructions, so CranOS can store it now.
        let between = shadow & 1 == 0
            && !eventinj_valid
            && !matches!(
                entry,
                VcpuEntryAction::Run {
                    inject_vector: Some(_),
                    ..
                }
            );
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
                    let mut varstore = vec![0u8; fw_varstore_len];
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
                p.long_rest =
                    Some(yield_t0 + LONGEST_REST_NS).filter(|&ends_ns| ends_ns < until_ns);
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
                    let arm = base_int_ctl | (1 << 8) | (u32::from(vec >> 4) << 16) | ign | v_tpr;
                    unsafe {
                        wr_u32(
                            vmcb,
                            VMCB_INTERCEPT_MISC1,
                            BASE_MISC1_INTERCEPTS | INTERCEPT_VINTR,
                        );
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

    pub(super) fn go_on_with_disk(
        &mut self,
        b: &mut Boot,
        p: &mut Processor,
    ) -> Result<Option<Slice>, String> {
        let question = &mut self.memory_question;
        if let Some(slice) = waits_for_memory(
            question,
            &b.npt,
            self.cfg.role,
            self.net_binding,
            &self.win_title,
            p,
        )? {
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
        .go_on_nvme(
            &mut SharedNvmeMem {
                npt: &mut b.npt,
                mem: &b.guest_mem,
                vm_id,
            },
            &mut self.disk,
        );
        Ok(None)
    }

    pub(super) fn start(
        &mut self,
        copy: Option<Arc<stored::StoredGuest>>,
        all: &Processors,
    ) -> Result<Boot, String> {
        // Fresh sparse VM ID per boot generation. An error below frees the frames last, because the guard is
        // the first one here.
        let vm_id = mem::next_sparse_vm_id();
        let frames_guard = SparseVmFramesGuard(vm_id);
        let pages = self.pages;
        let (host_vmcb, hsave) = (pages.host_vmcb_pa, pages.hsave_pa);
        let (cfg, flash_gpa, fw_start_off, started_from) = (
            self.cfg,
            self.flash_gpa,
            self.fw_start_off,
            self.started_from,
        );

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
        let bochs_fb_gpa = copy
            .as_ref()
            .map_or(BOCHS_FB_GPA, |copy| copy.picture_gpa());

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
            self.disk
                .configure_budget(CowBudget::for_host_heap(mem::heap_free_bytes()));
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
                    (1 << 0)
                        | (1 << 1)
                        | if self.host_xsave.is_some() {
                            INTERCEPT_XSETBV
                        } else {
                            0
                        },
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

    pub(super) fn go_on(&mut self, p: &mut Processor) {
        let now_ns = cpu::now_nanos();
        (p.slice_start_ns, p.slice_exits) = (now_ns, 0);
        let woken = UEFI_WAKES[p.id].load(Ordering::Acquire) != p.wakes;
        let has_event = p.id == 0 && self.has_event();
        // Many wakes come for an interrupt that the processor found itself before. Such a rest ends early.
        p.overslept = p.long_rest.is_some_and(|ends_ns| now_ns >= ends_ns) && !woken && !has_event;
        if p.id != 0 {
            return;
        }
        self.unseen_events +=
            u64::from(core::mem::take(&mut self.rests_empty) && !woken && has_event);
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

    pub(super) fn has_event(&self) -> bool {
        self.window_sess
            .as_ref()
            .is_some_and(|sess| live_window::has_events(sess.0))
            || self
                .net_lease
                .as_ref()
                .is_some_and(|lease| crate::net::guest::readable(lease.binding()))
    }

    pub(super) fn next_work_ns(&self, b: &Boot, p: &Processor, now_ns: u64) -> u64 {
        self.timer_ns(b, p, now_ns)
            .unwrap_or(u64::MAX)
            .min(self.device_work_ns(b, now_ns))
    }

    pub(super) fn timer_ns(&self, b: &Boot, p: &Processor, now_ns: u64) -> Option<u64> {
        b.apics[p.id].lapic.next_timer_deadline().map(|tsc| {
            let ticks = u128::from(tsc.saturating_sub(unsafe { _rdtsc() }));
            now_ns.saturating_add((ticks * 1_000_000_000 / u128::from(self.tsc_hz)) as u64)
        })
    }

    pub(super) fn device_work_ns(&self, b: &Boot, now_ns: u64) -> u64 {
        let waits = b.exec.eth_bridge.has_local_rx()
            || self.agent_host.has_pending_work()
            || !self.rests_empty;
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
            b.looks_at_start
                .then(|| end_of_start(b.boot_start_ns, self.agent_host.first_picture_ns())),
            (self.cfg.role == Role::Preparation).then(|| self.preparation.next_look_ns()),
        ];
        times.into_iter().flatten().min().unwrap_or(u64::MAX)
    }

    pub(super) fn report(&mut self, b: &Boot, p: &Processor, now_ns: u64, all: bool) {
        let snap = UefiScalarSnap {
            exits: self.exits,
            elapsed_ms: now_ns.saturating_sub(self.start_ns) / 1_000_000,
            bochs_fb_gpa: b.bochs_fb_gpa,
            frames_presented: self.frames_presented,
            fb_blits_skipped: self.fb_blits_skipped,
            halted: p.hlt.is_halted(),
            hlt_count: self.hlt_count_base.saturating_add(p.hlt.hlt_count()),
            hlt_immediate_wakes: self
                .hlt_imm_base
                .saturating_add(p.hlt.hlt_immediate_wakes()),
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
            sync_temp_disk_tracker(
                self.overlay_id,
                self.cfg.agent_mode,
                self.net_binding,
                &self.disk,
            );
        }
    }

    pub(super) fn reset(&mut self, b: &Boot, p: &Processor, source: WarmResetSource) {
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
        self.hlt_imm_base = self
            .hlt_imm_base
            .saturating_add(p.hlt.hlt_immediate_wakes());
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
            write_warm_reset_nvme_trace_into(
                line,
                exits,
                self.warm_resets.count(),
                source.as_str(),
            );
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

    pub(super) fn end(&mut self, b: &mut Boot, p: &Processor) -> String {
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
        // A person can close a program soon after its first picture. Such a container teaches the next one too.
        if let Some(copy) = b
            .copy
            .as_ref()
            .filter(|_| b.looks_at_start && self.agent_host.first_picture_ns().is_some())
        {
            copy.learn(b.npt.changed_pages());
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
        let total_hlt_imm = self
            .hlt_imm_base
            .saturating_add(p.hlt.hlt_immediate_wakes());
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
