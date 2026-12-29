use alloc::string::String;

use cranos_runtime::surface::{BUTTON, FOCUS, KEY, MOTION, WHEEL};

use crate::kprintln;
use crate::live_window;
use crate::own_core;

use super::super::api::*;
use super::super::device_events::*;
use super::super::disks::*;
use super::super::platform::*;
use super::super::processors::*;

impl Guest<'_> {
    pub(super) fn poll_window_and_present(&mut self, b: &mut Boot, now_ns: u64) {
        let Some(sess) = &self.window_sess else {
            return;
        };
        let exec = &mut *b.exec;
        // Keep pointer route synchronized (one-shot PS/2 mouse release on USB tablet handoff).
        let _ = exec
            .pointer_route
            .sync_route(&mut exec.legacy.ps2, &mut exec.xhci);
        if let Some(gsi) = exec.legacy.ps2.take_pending_irq()
            && let Some(deliv) = exec.ioapic.pulse_irq(gsi)
        {
            b.apics.from_ioapic(deliv);
        }
        let fb_w = u32::from(exec.vbe.xres).clamp(320, 1920);
        let fb_h = u32::from(exec.vbe.yres).clamp(200, 1080);
        let allow_desktop_input = !self.agent_host.agent_owns_input();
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
            let b_val = (packed & 0x00FF_FFFF) as u32;
            match kind {
                KEY => {
                    self.agent_host.note_desktop_key(a, b_val != 0);
                    exec.legacy.ps2.push_evdev_key(a, b_val != 0);
                }
                MOTION => exec.pointer_route.push_motion(
                    a,
                    b_val,
                    fb_w,
                    fb_h,
                    &mut exec.legacy.ps2,
                    &mut exec.xhci,
                ),
                BUTTON => exec.pointer_route.push_button(
                    a,
                    b_val != 0,
                    &mut exec.legacy.ps2,
                    &mut exec.xhci,
                ),
                WHEEL => {
                    exec.pointer_route
                        .push_wheel(a, b_val, &mut exec.legacy.ps2, &mut exec.xhci)
                }
                FOCUS => {
                    exec.pointer_route
                        .on_focus_change(a != 0, &mut exec.legacy.ps2, &mut exec.xhci)
                }
                _ => {}
            }
            if let Some(gsi) = exec.legacy.ps2.take_pending_irq()
                && let Some(deliv) = exec.ioapic.pulse_irq(gsi)
            {
                b.apics.from_ioapic(deliv);
            }
        }
        if exec.xhci.tablet_active() {
            let mut xhci_mem = SharedNvmeMem {
                npt: &mut b.npt,
                mem: &b.guest_mem,
                vm_id: b.vm_id,
            };
            NvmeIrqCtx {
                pci: &mut exec.pci,
                nvme: &mut exec.nvme,
                xhci: &mut exec.xhci,
                ioapic: &mut exec.ioapic,
                apics: &mut b.apics,
                nvme_trace: &mut self.nvme_trace,
                exits: self.exits,
            }
            .flush_xhci_reports(&mut xhci_mem);
        }
        if self.agent_host.take_recovery_opened() {
            b.fb_buf.invalidate();
        }
        // A person sees only the windows of the programs, and the whole screen for a repair.
        let shows_screen = self.cfg.role != Role::Programs || self.agent_host.shows_desktop();
        if (exec.vbe.enable & 1) == 0 || !shows_screen {
            b.fb_buf.invalidate();
        } else if now_ns.saturating_sub(b.last_fb_present_ns) >= FB_PRESENT_INTERVAL_NS {
            match blit_bochs_fb_to_window(
                sess.0,
                &exec.vbe,
                &b.fb_frames,
                &mut b.fb_buf,
                &mut self.fb_publish_buf,
                now_ns,
                false,
            ) {
                FbBlitOutcome::Presented => {
                    self.frames_presented = self.frames_presented.saturating_add(1);
                    crate::boot_trace::maybe_record_first_app_pixel(sess.0.surface);
                }
                FbBlitOutcome::Unchanged => {
                    self.fb_blits_skipped = self.fb_blits_skipped.saturating_add(1);
                }
                FbBlitOutcome::Disabled | FbBlitOutcome::Rejected => {}
            }
            b.last_fb_present_ns = now_ns;
            b.draws = false;
        }
    }

    pub(super) fn poll_network(&mut self, b: &mut Boot, p: &Processor, now_ns: u64) {
        let exec = &mut *b.exec;
        let net_binding = self.net_binding;
        // Bounded recovery of the session network lease after a cable change, airgap exit,
        // or late host network startup: re-acquires the same binding and raises `ICR_LSC`.
        if self.may_leave
            && self.net_lease.is_none()
            && self.net_recovery.should_retry(now_ns, false)
            && crate::net::guest::can_open(true, None)
            && let Ok(lease) = own_core::on_desktop(|| {
                crate::net::guest::Lease::open_with_grants(net_binding, true, None, None)
            })
        {
            self.net_lease = Some(lease);
            self.net_recovery.note_recovered();
            if !exec.e1000.link_up() {
                exec.e1000.set_link_up(true);
            }
            apply_e1000_irq(
                &mut exec.pci,
                &mut exec.e1000,
                &mut exec.ioapic,
                &mut b.apics,
            );
            kprintln!(
                "[uefi] Virtual e1000 network lease recovered (#{} on binding {:?})",
                self.net_recovery.recoveries(),
                net_binding
            );
        }

        // Pump Intel 82540EM RX (local ARP/DHCP/ICMP/agent TCP + host `net::guest` lease)
        // independently of window/pointer activity so inbound traffic always wakes a halted vCPU.
        let e1000_rx_refilled = exec.e1000.take_rx_refilled();
        let host_net_bound = crate::net::guest::has_bound_slots();
        let poll_host_net = self.net_lease.is_some()
            && (p.hlt.is_halted()
                || p.slice_exits == 0
                || (host_net_bound && e1000_rx_refilled)
                || now_ns.saturating_sub(b.last_net_rx_poll_ns) >= NET_RX_POLL_INTERVAL_NS);
        if poll_host_net {
            b.last_net_rx_poll_ns = now_ns;
        }
        if poll_host_net
            || exec.eth_bridge.has_local_rx()
            || self.agent_host.has_pending_work()
            || e1000_rx_refilled
        {
            if let Some(tcp) = self.agent_host.tcp_opt_mut() {
                exec.eth_bridge.drain_local_tcp(tcp);
            }
            let mut e1000_mem = SharedNvmeMem {
                npt: &mut b.npt,
                mem: &b.guest_mem,
                vm_id: b.vm_id,
            };
            pump_e1000_rx(
                &mut exec.pci,
                &mut exec.e1000,
                &mut exec.eth_bridge,
                self.cfg.agent_mode,
                &mut self.net_lease,
                &mut self.net_recovery,
                now_ns,
                &mut self.rx_ip_scratch,
                poll_host_net,
                &mut e1000_mem,
                &mut exec.ioapic,
                &mut b.apics,
            );
        }

        // An interrupt of the network card that had to wait for its turn.
        if exec
            .e1000
            .irq_due_ns()
            .is_some_and(|due_ns| now_ns >= due_ns)
        {
            apply_e1000_irq(
                &mut exec.pci,
                &mut exec.e1000,
                &mut exec.ioapic,
                &mut b.apics,
            );
        }
    }

    pub(in crate::svm_uefi) fn go_on_with_disk(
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
}
