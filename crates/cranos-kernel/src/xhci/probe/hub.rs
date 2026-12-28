use alloc::vec::Vec;

use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::parse_usb_hub_descriptor;
use cranos_runtime::kernel_io_drivers_hotpath::UsbPortDisplay;
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::xhci_intr_interval;
use cranos_runtime::usb_hub::{self, Port, Started, Step};

use crate::cpu;
use crate::kprintln;
use crate::mem;

use super::super::types::*;

impl XhciController {
    pub(in crate::xhci) fn bind_hub(
        &mut self,
        hub: HubTarget,
        mut ep0_ring: TrbRing,
    ) -> ProbeOutcome {
        let HubTarget {
            route,
            speed,
            slot_id,
            dev_ctx,
            in_ctx,
            desc_buf,
            intr_ep,
        } = hub;
        if speed >= 4 {
            let _ = self.control_transfer(
                slot_id,
                &mut ep0_ring,
                make_setup(0x20, 12, route.depth as u16, 0, 0),
                None,
            );
        }
        let (desc_val, desc_len): (u16, u16) = if speed >= 4 {
            (0x2A00, 12)
        } else {
            (0x2900, 9)
        };
        if !self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0xA0, 6, desc_val, 0, desc_len),
            Some((desc_buf, desc_len, true)),
        ) {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }
        let hd = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, desc_len as usize) };
        let Some(hub_desc) = parse_usb_hub_descriptor(hd, speed) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        };
        let num_ports = hub_desc.num_ports;
        let ttt = hub_desc.ttt;
        let pwr_on_us = hub_desc.pwr_on_us;

        let intr_cfg = intr_ep.and_then(|(ep_addr, mps, interval)| {
            let dci = (ep_addr & 0x0F) * 2 + 1;
            if !(2..32).contains(&dci) {
                return None;
            }
            Some((
                dci,
                mps.max(1) as u32,
                xhci_intr_interval(speed, interval),
                TrbRing::new()?,
            ))
        });

        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::copy_nonoverlapping(
                dev_ctx as *const u8,
                (in_ctx + self.ctx_size as u64) as *mut u8,
                self.ctx_size,
            );
            let mut add_flags = 1u32;
            let mut max_entries = 1u32;
            if let Some((dci, mps, iv, ref ring)) = intr_cfg {
                add_flags |= 1u32 << dci;
                max_entries = dci as u32;
                let ep_c = self.ctx_ptr(in_ctx, dci as usize + 1);
                ep_c.add(0).write_volatile(iv << 16);
                ep_c.add(1)
                    .write_volatile((3 << 1) | (7 << 3) | (mps << 16));
                let deq = ring.phys | 1;
                ep_c.add(2).write_volatile(deq as u32);
                ep_c.add(3).write_volatile((deq >> 32) as u32);
                ep_c.add(4).write_volatile(mps | (mps << 16));
            }
            self.ctx_ptr(in_ctx, 0).add(1).write_volatile(add_flags);
            let slot_c = self.ctx_ptr(in_ctx, 1);
            let d0 = slot_c.add(0).read_volatile();
            let entries = ((d0 >> 27) & 0x1F).max(max_entries);
            slot_c
                .add(0)
                .write_volatile((d0 & !(0x1F << 27)) | (entries << 27) | (1 << 26));
            let d1 = slot_c.add(1).read_volatile();
            slot_c
                .add(1)
                .write_volatile((d1 & 0x00FF_FFFF) | ((num_ports as u32) << 24));
            let d2 = slot_c.add(2).read_volatile();
            slot_c
                .add(2)
                .write_volatile((d2 & !(0x3 << 16)) | (ttt << 16));
        }
        if self
            .send_command(
                in_ctx,
                (TRB_TYPE_CONFIGURE_EP << 10) | ((slot_id as u32) << 24),
            )
            .is_none()
        {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }

        for hp in 1..=num_ports {
            let _ = self.control_transfer(
                slot_id,
                &mut ep0_ring,
                make_setup(0x23, 3, 8, hp as u16, 0),
                None,
            );
        }
        kprintln!(
            "[xhci] Watching USB hub on {:02x}:{:02x}.{} port={} (slot={} speed={} ports={})",
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            UsbPortDisplay::new(route.root_port, route.route_string),
            slot_id,
            speed,
            num_ports,
        );
        let powered = cpu::now_nanos().saturating_add((pwr_on_us + 50_000) * 1000);
        let mut ports = Vec::with_capacity(usize::from(num_ports));
        for _ in 0..num_ports {
            ports.push(Port::new(powered));
        }
        self.hubs.push(Hub {
            route,
            speed,
            slot_id,
            ep0_ring: Some(ep0_ring),
            buf: desc_buf,
            changes: intr_cfg.map(|(dci, mps, _, ring)| HubChanges {
                dci,
                len: mps.min(64),
                ring,
                listens: false,
            }),
            ports,
            has_news: false,
            next_look: powered,
            faults: 0,
        });
        self.rebuild_slot_dispatch();
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    pub(in crate::xhci) fn ask_hub(
        &mut self,
        slot_id: u8,
        ring: &mut TrbRing,
        setup: u64,
        data: Option<(u64, u16, bool)>,
    ) -> bool {
        self.control_transfer_len_timeout(slot_id, ring, setup, data, 50, 50, None, &mut |_| false)
            .is_some()
    }

    pub(in crate::xhci) fn step_hubs(&mut self, now: u64) {
        for index in 0..self.hubs.len() {
            let hub = &mut self.hubs[index];
            if hub.faults > 0 && now < hub.next_look {
                continue;
            }
            // A hub that cannot report its changes needs a look at each port.
            if hub.changes.is_none() && now >= hub.next_look {
                hub.next_look = now.saturating_add(1_000_000_000);
                hub.ports.iter_mut().for_each(Port::has_news);
            }
            let due = hub.ports.iter().position(|port| port.is_due(now));
            if due.is_some() || hub.has_news {
                self.look_at_hub(index, due, now);
                return;
            }
            if let Some(changes) = hub.changes.as_mut().filter(|changes| !changes.listens) {
                changes.listens = true;
                changes.ring.push(
                    hub.buf + HUB_CHANGES_AT,
                    changes.len,
                    (TRB_TYPE_NORMAL << 10) | (1 << 5),
                );
                let (slot, dci) = (hub.slot_id, changes.dci);
                self.ring_doorbell(slot, u32::from(dci));
            }
        }
    }

    pub(in crate::xhci) fn look_at_hub(&mut self, index: usize, due: Option<usize>, now: u64) {
        let hub = &mut self.hubs[index];
        let Some(mut ring) = hub.ep0_ring.take() else {
            return;
        };
        let (slot, buf, speed, route) = (hub.slot_id, hub.buf, hub.speed, hub.route);
        let mut works = true;
        if core::mem::take(&mut hub.has_news) {
            // The power of the hub changed. The hub reports it until the driver clears it.
            for feature in [0, 1] {
                works &= self.ask_hub(slot, &mut ring, make_setup(0x20, 1, feature, 0, 0), None);
            }
        }
        if let Some(port) = due {
            works = self.look_at_hub_port(index, port, &mut ring, (slot, buf, speed, route), now);
        }
        // Only a hub behind this one can be gone now, and it stands later in the list.
        let hub = &mut self.hubs[index];
        hub.ep0_ring = Some(ring);
        if works {
            hub.faults = 0;
            return;
        }
        hub.faults = hub.faults.saturating_add(1);
        hub.next_look = if hub.faults < 5 {
            now.saturating_add(500_000_000)
        } else {
            u64::MAX
        };
        if hub.faults == 5 {
            kprintln!(
                "[xhci] The USB hub on port {} does not answer",
                UsbPortDisplay::new(route.root_port, route.route_string)
            );
        }
    }

    pub(in crate::xhci) fn look_at_hub_port(
        &mut self,
        index: usize,
        port: usize,
        ring: &mut TrbRing,
        (slot, buf, speed, route): (u8, u64, u32, UsbRoute),
        now: u64,
    ) -> bool {
        let number = port as u8 + 1;
        if !self.ask_hub(
            slot,
            ring,
            make_setup(0xA3, 0, 0, u16::from(number), 4),
            Some((buf, 4, true)),
        ) {
            return false;
        }
        let status =
            usb_hub::Status::from_bytes(unsafe { (buf as *const [u8; 4]).read_volatile() });
        for feature in status.features() {
            let _ = self.ask_hub(
                slot,
                ring,
                make_setup(0x23, 1, feature, u16::from(number), 0),
                None,
            );
        }
        match self.hubs[index].ports[port].look(status, speed, now) {
            Step::Nothing => {}
            Step::Reset => {
                return self.ask_hub(
                    slot,
                    ring,
                    make_setup(0x23, 3, 4, u16::from(number), 0),
                    None,
                );
            }
            Step::Forget => self.detach(route.child(number, slot, speed, speed).position()),
            Step::Start(child_speed) => {
                let result = match self
                    .probe_behind_hub(route.child(number, slot, speed, child_speed), child_speed)
                {
                    ProbeOutcome::Bound(_) => Started::Yes,
                    ProbeOutcome::NonHid => Started::Never,
                    ProbeOutcome::Retryable | ProbeOutcome::Empty => Started::NotYet,
                };
                self.hubs[index].ports[port].started(result, cpu::now_nanos());
            }
        }
        true
    }

    pub(in crate::xhci) fn probe_behind_hub(
        &mut self,
        route: UsbRoute,
        speed: u32,
    ) -> ProbeOutcome {
        let (Some(dev_ctx), Some(in_ctx), Some(ep0_phys)) = (
            mem::alloc_dma_zeroed(32 * self.ctx_size, 4096),
            mem::alloc_dma_zeroed(33 * self.ctx_size, 4096),
            mem::alloc_dma_zeroed(RING_LEN * 16, 4096),
        ) else {
            return ProbeOutcome::Retryable;
        };
        match self.address_slot(route, speed, dev_ctx, in_ctx, ep0_phys) {
            Ok((slot_id, ep0_ring)) => {
                self.probe_addressed(route, speed, dev_ctx, in_ctx, slot_id, ep0_ring)
            }
            Err(_) => ProbeOutcome::Retryable,
        }
    }
}
