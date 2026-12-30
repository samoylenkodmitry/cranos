use alloc::string::String;

use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    UefiResultJsonView, UefiVbeView, write_uefi_result_json_into,
};
use cranos_runtime::win_platform::WarmResetSource;

use crate::cpu;
use crate::kprintln;
use crate::own_core;

use super::super::super::api::{Boot, Guest, Role, UEFI_STATUS, cow_reject_view};
use super::super::super::platform::{FbBlitOutcome, blit_bochs_fb_to_window, tail_string};
use super::super::super::processors::Processor;

impl Guest<'_> {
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
