use crate::cpu;

use super::super::types::*;

impl XhciController {
    pub(in crate::xhci) fn scan_hotplug_ports(&mut self, now_ns: u64, force_mask: u64) {
        let do_full_scan = now_ns.saturating_sub(self.last_port_scan_ns) >= 250_000_000;
        if !do_full_scan && force_mask == 0 {
            return;
        }
        if do_full_scan {
            self.last_port_scan_ns = now_ns;
        }
        let max_p = self.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
        for port in 1..=max_p {
            if !do_full_scan && (force_mask & (1u64 << port)) == 0 {
                continue;
            }
            let idx = port as usize;
            let paddr = self.portsc_addr(port);
            let sc = self.rd32(paddr);
            let connected = (sc & 1) != 0;
            let csc = (sc & (1 << 17)) != 0;

            if !connected {
                if csc {
                    self.wr32(paddr, (sc & 0x0E01_C3E0) | (sc & 0x00FE_0000));
                }
                if self.port_bound_slot[idx] != 0
                    || self.hid_devices.iter().any(|d| d.port == port)
                    || self.ncm_device.as_ref().is_some_and(|d| d.port == port)
                    || self.adb_device.as_ref().is_some_and(|d| d.port == port)
                {
                    self.detach_port(port);
                }
                self.port_probe_attempts[idx] = 0;
                self.port_next_retry_ns[idx] = 0;
                continue;
            }

            // Connected: if CSC fired, detach any prior device and reset probe state so a
            // device that soft-reenumerated (e.g. Quest 3 switching 2833:5013 -> 2833:5018 NCM)
            // is re-probed immediately.
            if csc {
                self.wr32(paddr, (sc & 0x0E01_C3E0) | (sc & 0x00FE_0000));
                if self.port_bound_slot[idx] != 0
                    || self.hid_devices.iter().any(|d| d.port == port)
                    || self.ncm_device.as_ref().is_some_and(|d| d.port == port)
                    || self.adb_device.as_ref().is_some_and(|d| d.port == port)
                {
                    self.detach_port(port);
                }
                self.port_probe_attempts[idx] = 0;
                self.port_next_retry_ns[idx] = now_ns + 150_000_000;
                continue;
            }

            if self.port_bound_slot[idx] != 0 {
                continue;
            }
            let attempts = self.port_probe_attempts[idx];
            if attempts == 255 || attempts >= 4 {
                continue;
            }
            if attempts == 0 {
                // Non-blocking 150ms physical contact debounce on newly inserted device.
                self.port_probe_attempts[idx] = 1;
                self.port_next_retry_ns[idx] = now_ns + 150_000_000;
                continue;
            }
            if now_ns < self.port_next_retry_ns[idx] {
                continue;
            }

            match self.probe_port(port) {
                ProbeOutcome::Bound(_) => {}
                ProbeOutcome::NonHid => {
                    self.port_probe_attempts[idx] = 255;
                }
                ProbeOutcome::Retryable => {
                    self.port_probe_attempts[idx] = attempts.saturating_add(1);
                    self.port_next_retry_ns[idx] = now_ns + 350_000_000;
                }
                ProbeOutcome::Empty => {
                    self.port_probe_attempts[idx] = 0;
                    self.port_next_retry_ns[idx] = 0;
                }
            }
        }
    }

    pub(in crate::xhci) fn poll_events_inner(&mut self, scan_hotplug: bool) {
        let mut popped = 0usize;
        for _ in 0..64 {
            let Some(ev) = self.pop_event_no_erdp() else {
                break;
            };
            popped += 1;
            self.pass_on(ev);
        }
        if popped > 0 {
            self.commit_erdp();
        }
        self.pump_ncm_tx();
        self.pump_lights();
        self.step_sticks();
        if scan_hotplug {
            self.recover_halted_hid();
            self.recover_halted_ncm();
            let hotplug_mask = core::mem::take(&mut self.pending_hotplug_mask);
            self.scan_hotplug_ports(cpu::now_nanos(), hotplug_mask);
            if !self.hubs.is_empty() {
                self.step_hubs(cpu::now_nanos());
            }
        }
    }

    pub(in crate::xhci) fn poll(&mut self) {
        self.poll_events_inner(true);
    }

    pub(in crate::xhci) fn poll_transfers_only(&mut self) {
        self.poll_events_inner(false);
    }
}
