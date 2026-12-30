use alloc::string::String;
use core::arch::x86_64::_rdtsc;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    UefiResultJsonView, UefiVbeView, push_capped_trace_with, write_uefi_result_json_into,
    write_warm_reset_nvme_trace_into, write_warm_reset_trace_into,
};
use cranos_runtime::start_reads::end_of_start;
use cranos_runtime::win_platform::{BOCHS_FB_GPA, WarmResetSource, ovmf_varstore_header_len};

use crate::cpu;
use crate::kprintln;
use crate::live_window;
use crate::own_core;

use super::super::api::*;
use super::super::device_events::push_trace;
use super::super::platform::*;
use super::super::processors::*;

impl Guest<'_> {
    pub(in crate::svm_uefi) fn go_on(&mut self, p: &mut Processor) {
        let now_ns = cpu::now_nanos();
        let now_tsc = unsafe { _rdtsc() };
        let slice_ticks =
            (u128::from(SLICE_BUDGET_NS) * u128::from(self.tsc_hz) / 1_000_000_000) as u64;
        (p.slice_start_ns, p.slice_deadline_tsc, p.slice_exits) =
            (now_ns, now_tsc.saturating_add(slice_ticks), 0);
        // An event is there shortly before its wake. The processor can come at this moment for its own work, so it reads
        // the wakes last.
        let has_event = p.id == 0 && self.has_event();
        let woken = UEFI_WAKES[p.id].load(Ordering::Acquire) != p.wakes;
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

    pub(in crate::svm_uefi) fn has_event(&self) -> bool {
        self.window_sess
            .as_ref()
            .is_some_and(|sess| live_window::has_events(sess.0))
            || self
                .net_lease
                .as_ref()
                .is_some_and(|lease| crate::net::guest::readable(lease.binding()))
    }

    pub(in crate::svm_uefi) fn next_work_ns(&self, b: &Boot, p: &Processor, now_ns: u64) -> u64 {
        self.timer_ns(b, p, now_ns)
            .unwrap_or(u64::MAX)
            .min(self.device_work_ns(b, now_ns))
    }

    pub(in crate::svm_uefi) fn timer_ns(
        &self,
        b: &Boot,
        p: &Processor,
        now_ns: u64,
    ) -> Option<u64> {
        b.apics[p.id].lapic.next_timer_deadline().map(|tsc| {
            let ticks = u128::from(tsc.saturating_sub(unsafe { _rdtsc() }));
            now_ns.saturating_add((ticks * 1_000_000_000 / u128::from(self.tsc_hz)) as u64)
        })
    }

    pub(in crate::svm_uefi) fn device_work_ns(&self, b: &Boot, now_ns: u64) -> u64 {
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
            b.looks_at_start.then(|| {
                self.agent_host
                    .first_picture_ns()
                    .unwrap_or_else(|| end_of_start(b.boot_start_ns, None))
            }),
            (self.cfg.role == Role::Preparation).then(|| self.preparation.next_look_ns()),
        ];
        times.into_iter().flatten().min().unwrap_or(u64::MAX)
    }

    pub(in crate::svm_uefi) fn report(&mut self, b: &Boot, p: &Processor, now_ns: u64, all: bool) {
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

    pub(in crate::svm_uefi) fn reset(&mut self, b: &Boot, p: &Processor, source: WarmResetSource) {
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

    pub(in crate::svm_uefi) fn end(&mut self, b: &mut Boot, p: &Processor) -> String {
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
        // Flush any deferred start-page learning or learn from a quick close after first picture.
        if let Some((copy, changed)) = b.pending_learn.take() {
            copy.learn(changed);
        } else if let Some(copy) = b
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
