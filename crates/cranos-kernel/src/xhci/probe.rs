use alloc::vec::Vec;

use cranos_runtime::hid_mouse::MouseReport;
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::{
    XhciConfigDescriptorIter, XhciInlineVec, parse_usb_config_header, parse_usb_device_descriptor,
    parse_usb_hub_descriptor,
};
use cranos_runtime::kernel_io_drivers_hotpath::UsbPortDisplay;
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{XhciPortSlotList, XhciSlotStopLog};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::xhci_intr_interval;
use cranos_runtime::usb_generic::{
    GENERIC_USB_DMA_BYTES, GENERIC_USB_MAX_CONFIG_BYTES, MAX_GENERIC_USB_DEVICES,
    parse_generic_usb_config,
};
use cranos_runtime::usb_hub::{self, Port, Position, Started, Step};
use cranos_runtime::xhci_init::{
    DeviceDescriptorFollowup, PORTSC_CCS, PORTSC_CSC, PORTSC_PED, full_speed_ep0_mps_update,
    initial_ep0_mps, plan_device_descriptor_followup,
};

use crate::cpu;
use crate::kprintln;
use crate::mem;

use super::storage::{FoundMsc, Place, Stick};
use super::types::*;

#[derive(Clone, Copy, Default)]
pub(super) struct ProbeStageTimings {
    pub(super) addr_ms: u64,
    pub(super) dev_ms: u64,
    pub(super) cfg_ms: u64,
    pub(super) setcfg_ms: u64,
    pub(super) bind_ms: u64,
}

struct FoundHid {
    kind: HidKind,
    iface_num: u8,
    boot_proto: bool,
    descriptor_len: u16,
    ep_addr: u8,
    mps: u16,
    interval: u8,
}

impl XhciController {
    pub(super) fn record_bound_slot(&mut self, route: UsbRoute, slot_id: u8) {
        if route.depth == 0 {
            let idx = (route.root_port as usize).min(MAX_PORTS_TRACKED - 1);
            self.port_bound_slot[idx] = slot_id;
            self.port_probe_attempts[idx] = 0;
            self.port_next_retry_ns[idx] = 0;
        } else {
            self.port_child_slots.push((route.position(), slot_id));
        }
    }

    pub(super) fn ctx_ptr(&self, base: u64, index: usize) -> *mut u32 {
        (base + (index * self.ctx_size) as u64) as *mut u32
    }

    pub(super) fn disable_slot_confirmed(&mut self, slot_id: u8) -> bool {
        if slot_id == 0 {
            return true;
        }
        let res = self.send_command_cc(0, (TRB_TYPE_DISABLE_SLOT << 10) | ((slot_id as u32) << 24));
        // cc == 1 (Success) or cc == 11 (Slot Not Enabled) confirms hardware no longer owns slot DMA.
        let stopped = matches!(res, Ok(_) | Err(11));
        if stopped {
            unsafe {
                ((self.dcbaa + (slot_id as u64) * 8) as *mut u64).write_volatile(0);
            }
        }
        stopped
    }

    pub(super) fn disable_slot(&mut self, slot_id: u8) {
        let _ = self.disable_slot_confirmed(slot_id);
    }

    pub(super) fn alloc_generic_dma_page(&mut self) -> Option<u64> {
        self.generic_dma_pool.alloc_with(
            || mem::alloc_dma_zeroed(GENERIC_USB_DMA_BYTES, 4096),
            |pa| unsafe {
                core::ptr::write_bytes(pa as *mut u8, 0, GENERIC_USB_DMA_BYTES);
            },
        )
    }

    pub(super) fn detach_port(&mut self, port: u8) {
        self.detach(Position {
            root_port: port,
            route: 0,
        });
    }

    pub(super) fn detach(&mut self, gone: Position) {
        let holds = |root_port: u8, route: u32| gone.holds(Position { root_port, route });
        let name = UsbPortDisplay::new(gone.root_port, gone.route);
        let prev_count = self.hid_devices.len();
        self.hid_devices
            .iter()
            .filter(|d| holds(d.port, d.route))
            .for_each(HidDevice::release_keys);
        self.hid_devices.retain(|d| !holds(d.port, d.route));
        self.hubs.retain(|hub| !gone.holds(hub.route.position()));
        let mut gone_sticks_inline = XhciInlineVec::<Stick, 8>::new();
        let mut gone_sticks_overflow: Vec<Stick> = Vec::new();
        for stick in self
            .sticks
            .extract_if(.., |stick| gone.holds(stick.position()))
        {
            if let Err(stick) = gone_sticks_inline.push(stick) {
                gone_sticks_overflow.push(stick);
            }
        }
        if let Some(ncm) = self.ncm_device.take_if(|d| holds(d.port, d.route)) {
            crate::net::usb::detach_device();
            kprintln!(
                "[xhci] Unplugged USB CDC-NCM device on port {}",
                UsbPortDisplay::new(ncm.port, ncm.route)
            );
        }
        if let Some(adb) = self.adb_device.take_if(|d| holds(d.port, d.route)) {
            crate::adb::on_usb_detached();
            kprintln!(
                "[xhci] Unplugged USB ADB device on port {}",
                UsbPortDisplay::new(adb.port, adb.route)
            );
        }
        let mut detached_generic =
            XhciInlineVec::<GenericUsbDevice, MAX_GENERIC_USB_DEVICES>::new();
        let mut detached_generic_overflow: Vec<GenericUsbDevice> = Vec::new();
        for slot_opt in &mut self.generic_usb_devices {
            if let Some(dev) = slot_opt.take_if(|d| holds(d.port, d.route)) {
                kprintln!(
                    "[xhci] Unplugged mediated USB {:04x}:{:04x} (instance={}) on port {}",
                    dev.vendor_id,
                    dev.product_id,
                    dev.instance_id,
                    UsbPortDisplay::new(dev.port, dev.route)
                );
                if let Err(dev) = detached_generic.push(dev) {
                    detached_generic_overflow.push(dev);
                }
            }
        }
        self.usb_devices.retain(|d| !holds(d.port, d.route));
        self.rebuild_slot_dispatch();
        let mut child_slots = XhciPortSlotList::new();
        self.port_child_slots.retain(|&(position, slot)| {
            if gone.holds(position) {
                child_slots.push(slot);
                false
            } else {
                true
            }
        });
        let mut disabled_slots = XhciSlotStopLog::new();
        for &child_slot in child_slots.as_slice().iter().rev() {
            let stopped = self.disable_slot_confirmed(child_slot);
            disabled_slots.record(child_slot, stopped);
        }
        if gone.route == 0 {
            let idx = (gone.root_port as usize).min(MAX_PORTS_TRACKED - 1);
            let slot = core::mem::take(&mut self.port_bound_slot[idx]);
            if slot != 0 {
                let stopped = self.disable_slot_confirmed(slot);
                disabled_slots.record(slot, stopped);
            }
        }
        for dev in detached_generic
            .into_iter()
            .chain(detached_generic_overflow)
        {
            let hw_stopped = match disabled_slots.lookup(dev.slot_id) {
                Some(stopped) => stopped,
                None => self.disable_slot_confirmed(dev.slot_id),
            };
            self.generic_dma_pool
                .release(dev.dma_pages().as_slice(), hw_stopped);
        }
        for stick in gone_sticks_inline.into_iter().chain(gone_sticks_overflow) {
            kprintln!("[xhci] Unplugged USB Mass Storage on port {name}");
            // The controller can still write into the memory of a slot that did not stop.
            if disabled_slots.was_stopped(stick.slot()) {
                self.stick_memory.push(stick.into_memory());
            }
        }
        if self.hid_devices.len() != prev_count {
            kprintln!("[xhci] Unplugged USB HID device(s) on port {name}");
        }
    }

    pub(super) fn setup_port_ep0(
        &mut self,
        port: u8,
        force_reset: bool,
        dev_ctx: u64,
        in_ctx: u64,
        ep0_phys: u64,
    ) -> Result<(u8, u32, TrbRing), (ProbeOutcome, &'static str, u32)> {
        let paddr = self.portsc_addr(port);
        let sc = self.rd32(paddr);
        if (sc & 1) == 0 {
            return Err((ProbeOutcome::Empty, "disconnected", sc));
        }
        if force_reset || (sc & (1 << 1)) == 0 {
            let reset_val = (sc & 0x0E00_C200) | (1 << 4) | (1 << 21);
            self.wr32(paddr, reset_val);
            if force_reset {
                self.wait_us_draining(15_000);
            }
            let deadline = cpu::now_nanos() + 300_000_000;
            while cpu::now_nanos() < deadline {
                let cur = self.rd32(paddr);
                let pr_done = (cur & (1 << 4)) == 0 && (cur & (1 << 1)) != 0;
                let prc_seen = !force_reset || (cur & (1 << 21)) != 0;
                if pr_done && prc_seen {
                    break;
                }
                self.wait_us_draining(1000);
            }
        }
        let sc = self.rd32(paddr);
        if (sc & 1) == 0 {
            return Err((ProbeOutcome::Empty, "disconnected_post_reset", sc));
        }
        if (sc & (1 << 1)) == 0 {
            return Err((ProbeOutcome::Retryable, "not_enabled", sc));
        }
        self.wr32(paddr, (sc & 0x0E00_C200) | (sc & 0x00FE_0000));
        self.wait_us_draining(if force_reset { 50_000 } else { 20_000 });

        let speed = (sc >> 10) & 0xF;
        match self.address_slot(UsbRoute::root(port), speed, dev_ctx, in_ctx, ep0_phys) {
            Ok((slot_id, ep0_ring)) => Ok((slot_id, speed, ep0_ring)),
            Err((step, detail)) => Err((ProbeOutcome::Retryable, step, detail)),
        }
    }

    pub(super) fn prepare_address_device_contexts(
        &self,
        route: UsbRoute,
        speed: u32,
        slot_id: u8,
        dev_ctx: u64,
        in_ctx: u64,
        ep0_phys: u64,
    ) -> TrbRing {
        let ep0_mps = initial_ep0_mps(speed);
        let ep0_ring = TrbRing {
            phys: ep0_phys,
            enq: 0,
            cycle: true,
        };
        unsafe {
            core::ptr::write_bytes(dev_ctx as *mut u8, 0, 32 * self.ctx_size);
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::write_bytes(ep0_phys as *mut u8, 0, RING_LEN * 16);
            ((self.dcbaa + (slot_id as u64) * 8) as *mut u64).write_volatile(dev_ctx);
            let icc = self.ctx_ptr(in_ctx, 0);
            icc.add(1).write_volatile(0x3);
            let slot_c = self.ctx_ptr(in_ctx, 1);
            slot_c
                .add(0)
                .write_volatile((1 << 27) | (speed << 20) | (route.route_string & 0x000F_FFFF));
            slot_c.add(1).write_volatile((route.root_port as u32) << 16);
            slot_c
                .add(2)
                .write_volatile((route.tt_slot as u32) | ((route.tt_port as u32) << 8));
            let ep0_c = self.ctx_ptr(in_ctx, 2);
            ep0_c
                .add(1)
                .write_volatile((3 << 1) | (4 << 3) | (ep0_mps << 16));
            let deq = ep0_ring.phys | 1;
            ep0_c.add(2).write_volatile(deq as u32);
            ep0_c.add(3).write_volatile((deq >> 32) as u32);
            ep0_c.add(4).write_volatile(8);
        }
        ep0_ring
    }

    pub(super) fn address_slot(
        &mut self,
        route: UsbRoute,
        speed: u32,
        dev_ctx: u64,
        in_ctx: u64,
        ep0_phys: u64,
    ) -> Result<(u8, TrbRing), (&'static str, u32)> {
        let Some(ev) = self.send_command(0, TRB_TYPE_ENABLE_SLOT << 10) else {
            return Err(("enable_slot", 0));
        };
        let slot_id = ((ev.control >> 24) & 0xFF) as u8;
        if slot_id == 0 {
            return Err(("slot_zero", 0));
        }

        let ep0_ring =
            self.prepare_address_device_contexts(route, speed, slot_id, dev_ctx, in_ctx, ep0_phys);

        let address = (TRB_TYPE_ADDRESS_DEVICE << 10) | ((slot_id as u32) << 24);
        if let Err(code) = self.send_command_cc(in_ctx, address) {
            self.disable_slot(slot_id);
            return Err(("address_device", code));
        }
        // USB 2.0 §9.2.6.3 SetAddress recovery interval is 2 ms.
        self.wait_us_draining(2_000);
        Ok((slot_id, ep0_ring))
    }

    pub(super) fn prepare_eval_ep0_mps_context(&self, dev_ctx: u64, in_ctx: u64, mps: u32) {
        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            self.ctx_ptr(in_ctx, 0).add(1).write_volatile(1 << 1);
            core::ptr::copy_nonoverlapping(
                (dev_ctx + self.ctx_size as u64) as *const u8,
                (in_ctx + (2 * self.ctx_size) as u64) as *mut u8,
                self.ctx_size,
            );
            let ep0_c = self.ctx_ptr(in_ctx, 2);
            let d1 = ep0_c.add(1).read_volatile();
            ep0_c
                .add(1)
                .write_volatile((d1 & 0x0000_FFFF) | (mps << 16));
        }
    }

    pub(super) fn update_ep0_mps(&mut self, slot_id: u8, dev_ctx: u64, in_ctx: u64, mps: u32) {
        self.prepare_eval_ep0_mps_context(dev_ctx, in_ctx, mps);
        let _ = self.send_command(
            in_ctx,
            (TRB_TYPE_EVALUATE_CONTEXT << 10) | ((slot_id as u32) << 24),
        );
    }

    pub(super) fn bind_hub(&mut self, hub: HubTarget, mut ep0_ring: TrbRing) -> ProbeOutcome {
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

    pub(super) fn ask_hub(
        &mut self,
        slot_id: u8,
        ring: &mut TrbRing,
        setup: u64,
        data: Option<(u64, u16, bool)>,
    ) -> bool {
        self.control_transfer_len_timeout(slot_id, ring, setup, data, 50, 50, None, &mut |_| false)
            .is_some()
    }

    pub(super) fn step_hubs(&mut self, now: u64) {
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

    pub(super) fn look_at_hub(&mut self, index: usize, due: Option<usize>, now: u64) {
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

    pub(super) fn look_at_hub_port(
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

    pub(super) fn probe_behind_hub(&mut self, route: UsbRoute, speed: u32) -> ProbeOutcome {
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

    pub(super) fn ensure_raw_buffers(&mut self) -> Result<(), String> {
        if self.raw_dev_ctx == 0 {
            self.raw_dev_ctx = mem::alloc_dma_zeroed(32 * self.ctx_size, 4096)
                .ok_or_else(|| String::from("xHCI DMA alloc failed (dev_ctx)"))?;
        }
        if self.raw_in_ctx == 0 {
            self.raw_in_ctx = mem::alloc_dma_zeroed(33 * self.ctx_size, 4096)
                .ok_or_else(|| String::from("xHCI DMA alloc failed (in_ctx)"))?;
        }
        if self.raw_ep0_phys == 0 {
            self.raw_ep0_phys = mem::alloc_dma_zeroed(RING_LEN * 16, 4096)
                .ok_or_else(|| String::from("xHCI DMA alloc failed (ep0_ring)"))?;
        }
        if self.raw_buf == 0 {
            self.raw_buf = mem::alloc_dma_zeroed(4096, 4096)
                .ok_or_else(|| String::from("xHCI DMA alloc failed (data_buf)"))?;
        }
        Ok(())
    }

    pub(super) fn probe_enabled_port_timed(
        &mut self,
        port: u8,
    ) -> (ProbeOutcome, ProbeStageTimings) {
        let mut timing = ProbeStageTimings::default();
        let sc = self.rd32(self.portsc_addr(port));
        if (sc & PORTSC_CCS) == 0 {
            return (ProbeOutcome::Empty, timing);
        }
        if (sc & PORTSC_PED) == 0 || (sc & PORTSC_CSC) != 0 {
            return (ProbeOutcome::Retryable, timing);
        }
        let Some(dev_ctx) = mem::alloc_dma_zeroed(32 * self.ctx_size, 4096) else {
            return (ProbeOutcome::Retryable, timing);
        };
        let Some(in_ctx) = mem::alloc_dma_zeroed(33 * self.ctx_size, 4096) else {
            return (ProbeOutcome::Retryable, timing);
        };
        let Some(ep0_phys) = mem::alloc_dma_zeroed(RING_LEN * 16, 4096) else {
            return (ProbeOutcome::Retryable, timing);
        };
        let speed = (sc >> 10) & 0xF;
        let t_addr = cpu::now_nanos();
        let Ok((slot_id, ep0_ring)) =
            self.address_slot(UsbRoute::root(port), speed, dev_ctx, in_ctx, ep0_phys)
        else {
            timing.addr_ms = cpu::now_nanos().saturating_sub(t_addr) / 1_000_000;
            return (ProbeOutcome::Retryable, timing);
        };
        timing.addr_ms = cpu::now_nanos().saturating_sub(t_addr) / 1_000_000;
        let outcome = self.probe_addressed_timed(
            UsbRoute::root(port),
            speed,
            dev_ctx,
            in_ctx,
            slot_id,
            ep0_ring,
            &mut timing,
        );
        (outcome, timing)
    }

    pub(super) fn probe_port(&mut self, port: u8) -> ProbeOutcome {
        let sc = self.rd32(self.portsc_addr(port));
        if (sc & 1) == 0 {
            return ProbeOutcome::Empty;
        }
        let Some(dev_ctx) = mem::alloc_dma_zeroed(32 * self.ctx_size, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let Some(in_ctx) = mem::alloc_dma_zeroed(33 * self.ctx_size, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let Some(ep0_phys) = mem::alloc_dma_zeroed(RING_LEN * 16, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let (slot_id, speed, ep0_ring) =
            match self.setup_port_ep0(port, false, dev_ctx, in_ctx, ep0_phys) {
                Ok(v) => v,
                Err((outcome, _, _)) => return outcome,
            };
        self.probe_addressed(
            UsbRoute::root(port),
            speed,
            dev_ctx,
            in_ctx,
            slot_id,
            ep0_ring,
        )
    }

    pub(super) fn probe_addressed(
        &mut self,
        route: UsbRoute,
        speed: u32,
        dev_ctx: u64,
        in_ctx: u64,
        slot_id: u8,
        ep0_ring: TrbRing,
    ) -> ProbeOutcome {
        let mut timing = ProbeStageTimings::default();
        self.probe_addressed_timed(
            route,
            speed,
            dev_ctx,
            in_ctx,
            slot_id,
            ep0_ring,
            &mut timing,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_addressed_timed(
        &mut self,
        route: UsbRoute,
        speed: u32,
        dev_ctx: u64,
        in_ctx: u64,
        slot_id: u8,
        mut ep0_ring: TrbRing,
        timing: &mut ProbeStageTimings,
    ) -> ProbeOutcome {
        let Some(desc_buf) = mem::alloc_dma_zeroed(4096, 4096) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };
        let t_dev = cpu::now_nanos();

        let copy_desc = |len: usize| {
            let mut buf = [0u8; 18];
            let n = len.min(buf.len());
            buf[..n]
                .copy_from_slice(unsafe { core::slice::from_raw_parts(desc_buf as *const u8, n) });
            buf
        };

        // Best-effort GET_DESCRIPTOR(Device=1, index=0), 18 bytes in one transfer.
        // Full-Speed (speed == 1) starts at EP0 MPS = 64 (xHCI §4.3.3), so 64B and 32B
        // devices return all 18 bytes immediately while 8B/16B devices return a short
        // packet or fail and trigger an Evaluate Context + re-read.
        let mut usb_info = UsbDeviceInfo {
            controller_pci: self.pci_loc,
            port: route.root_port,
            route: route.route_string,
            speed: speed as u8,
            vendor: 0,
            product: 0,
            bcd_usb: 0,
            dev_class: 0,
            dev_subclass: 0,
            dev_proto: 0,
            interfaces: Vec::new(),
            endpoints: Vec::new(),
        };
        let mut serial_str_idx = 0u8;
        let got_initial = self.control_transfer_len(
            slot_id,
            &mut ep0_ring,
            make_setup(0x80, 6, 0x0100, 0, 18),
            Some((desc_buf, 18, true)),
        );
        let initial_bytes = got_initial.map(|got| (copy_desc(got), got.min(18)));
        let followup = plan_device_descriptor_followup(
            speed,
            initial_bytes.as_ref().map(|(buf, len)| &buf[..*len]),
        );
        let dev_desc = match followup {
            DeviceDescriptorFollowup::Complete { update_ep0_mps } => {
                if let Some(new_mps) = update_ep0_mps {
                    self.update_ep0_mps(slot_id, dev_ctx, in_ctx, new_mps);
                }
                initial_bytes.map(|(buf, _)| buf)
            }
            DeviceDescriptorFollowup::UpdateMpsAndReread { update_ep0_mps } => {
                self.update_ep0_mps(slot_id, dev_ctx, in_ctx, update_ep0_mps);
                self.control_transfer_len(
                    slot_id,
                    &mut ep0_ring,
                    make_setup(0x80, 6, 0x0100, 0, 18),
                    Some((desc_buf, 18, true)),
                )
                .filter(|&got| got >= 18)
                .map(|_| copy_desc(18))
            }
            DeviceDescriptorFollowup::FallbackShortProbe => {
                if let Some(got8) = self
                    .control_transfer_len(
                        slot_id,
                        &mut ep0_ring,
                        make_setup(0x80, 6, 0x0100, 0, 8),
                        Some((desc_buf, 8, true)),
                    )
                    .filter(|&got| got >= 8)
                {
                    let dd8 = copy_desc(got8);
                    if let Some(new_mps) = full_speed_ep0_mps_update(speed, &dd8[..8]) {
                        self.update_ep0_mps(slot_id, dev_ctx, in_ctx, new_mps);
                    }
                }
                self.control_transfer_len(
                    slot_id,
                    &mut ep0_ring,
                    make_setup(0x80, 6, 0x0100, 0, 18),
                    Some((desc_buf, 18, true)),
                )
                .filter(|&got| got >= 18)
                .map(|_| copy_desc(18))
            }
            DeviceDescriptorFollowup::Unavailable => None,
        };
        if let Some(dd) = dev_desc
            && let Some(hdr) = parse_usb_device_descriptor(&dd)
        {
            usb_info.bcd_usb = hdr.bcd_usb;
            usb_info.dev_class = hdr.dev_class;
            usb_info.dev_subclass = hdr.dev_subclass;
            usb_info.dev_proto = hdr.dev_proto;
            usb_info.vendor = hdr.vendor;
            usb_info.product = hdr.product;
            serial_str_idx = hdr.serial_str_idx;
        }

        // GET_DESCRIPTOR(Configuration=2, index=0), 9 bytes
        let t_cfg = cpu::now_nanos();
        timing.dev_ms = t_cfg.saturating_sub(t_dev) / 1_000_000;
        let Some(got_hdr) = self.control_transfer_len(
            slot_id,
            &mut ep0_ring,
            make_setup(0x80, 6, 0x0200, 0, 9),
            Some((desc_buf, 9, true)),
        ) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };
        if got_hdr < 9 {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }
        let cfg_hdr = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, 9) };
        let Some(parsed_cfg_hdr) = parse_usb_config_header(cfg_hdr, GENERIC_USB_MAX_CONFIG_BYTES)
        else {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        };
        let raw_total_len = parsed_cfg_hdr.raw_total_len;
        let fetch_len = parsed_cfg_hdr.fetch_len;
        let cfg_val = parsed_cfg_hdr.cfg_val;
        let Some(got_cfg_len) = self.control_transfer_len(
            slot_id,
            &mut ep0_ring,
            make_setup(0x80, 6, 0x0200, 0, fetch_len),
            Some((desc_buf, fetch_len, true)),
        ) else {
            timing.cfg_ms = cpu::now_nanos().saturating_sub(t_cfg) / 1_000_000;
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };
        timing.cfg_ms = cpu::now_nanos().saturating_sub(t_cfg) / 1_000_000;

        self.finalize_probed_device(
            route,
            speed,
            dev_ctx,
            in_ctx,
            slot_id,
            ep0_ring,
            desc_buf,
            usb_info,
            serial_str_idx,
            raw_total_len,
            fetch_len,
            cfg_val,
            got_cfg_len,
            timing,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_probed_device(
        &mut self,
        route: UsbRoute,
        speed: u32,
        dev_ctx: u64,
        in_ctx: u64,
        slot_id: u8,
        mut ep0_ring: TrbRing,
        desc_buf: u64,
        mut usb_info: UsbDeviceInfo,
        serial_str_idx: u8,
        raw_total_len: usize,
        fetch_len: u16,
        cfg_val: u8,
        got_cfg_len: usize,
        timing: &mut ProbeStageTimings,
    ) -> ProbeOutcome {
        let cfg = unsafe {
            core::slice::from_raw_parts(desc_buf as *const u8, got_cfg_len.min(fetch_len as usize))
        };
        let mut found = XhciInlineVec::<FoundHid, 8>::new();
        let mut descriptor_len = 0;
        let mut cur_hid: Option<(HidKind, u8, bool)> = None;
        let mut cur_msc: Option<FoundMsc> = None;
        let mut found_msc: Option<FoundMsc> = None;
        let mut last_msc_dir = 0u8;
        let mut in_hub_iface = false;
        let mut found_hub_ep: Option<(u8, u16, u8)> = None;
        let mut is_hub = usb_info.dev_class == 9;
        for desc in XhciConfigDescriptorIter::new(cfg) {
            let d = desc.raw;
            let len = d.len();
            let dtype = desc.dtype;
            if dtype == 4 && len >= 9 {
                let iface_num = d[2];
                let alt_setting = d[3];
                let cls = d[5];
                let sub = d[6];
                let proto = d[7];
                if usb_info.interfaces.len() < 16 {
                    usb_info.interfaces.push((iface_num, cls, sub, proto));
                }
                cur_hid = None;
                descriptor_len = 0;
                cur_msc = None;
                last_msc_dir = 0;
                in_hub_iface = false;
                if alt_setting == 0 {
                    if cls == 9 {
                        is_hub = true;
                        in_hub_iface = true;
                    } else if cls == 3 && sub == 1 && proto == 1 {
                        cur_hid = Some((HidKind::Keyboard, iface_num, true));
                    } else if cls == 3 && (sub == 1 || sub == 0) && proto == 2 {
                        cur_hid = Some((HidKind::Mouse, iface_num, sub == 1));
                    } else if cls == 3 && usb_info.vendor != 0 && usb_info.product != 0 {
                        cur_hid = Some((
                            HidKind::Generic {
                                vendor_id: usb_info.vendor,
                                product_id: usb_info.product,
                                interface: iface_num,
                            },
                            iface_num,
                            false,
                        ));
                    } else if cls == 8
                        && (sub == 6 || sub == 5)
                        && proto == 0x50
                        && found_msc.is_none()
                    {
                        cur_msc = Some(FoundMsc {
                            iface_num,
                            bulk_in_ep: 0,
                            bulk_in_mps: 0,
                            bulk_in_burst: 0,
                            bulk_out_ep: 0,
                            bulk_out_mps: 0,
                            bulk_out_burst: 0,
                        });
                    }
                }
            } else if dtype == 0x21 && len >= 9 && cur_hid.is_some() && d[6] == 0x22 {
                descriptor_len = u16::from_le_bytes([d[7], d[8]]);
            } else if dtype == 0x30 && len >= 6 && last_msc_dir != 0 {
                let burst = d[2].min(15);
                if let Some(m) = cur_msc.as_mut().or(found_msc.as_mut()) {
                    if last_msc_dir == 1 {
                        m.bulk_in_burst = burst;
                    } else if last_msc_dir == 2 {
                        m.bulk_out_burst = burst;
                    }
                }
                last_msc_dir = 0;
            } else if dtype == 5 && len >= 7 {
                last_msc_dir = 0;
                let ep_addr_raw = d[2];
                let attrs_raw = d[3];
                let mps_raw = u16::from_le_bytes([d[4], d[5]]) & 0x7FF;
                let interval_raw = d[6];
                if usb_info.endpoints.len() < 24 {
                    usb_info
                        .endpoints
                        .push((ep_addr_raw, attrs_raw, mps_raw, interval_raw));
                }
                if in_hub_iface
                    && found_hub_ep.is_none()
                    && (ep_addr_raw & 0x80) != 0
                    && (attrs_raw & 0x3) == 3
                {
                    found_hub_ep = Some((ep_addr_raw, mps_raw, interval_raw));
                }
                if let Some(ref mut m) = cur_msc
                    && (attrs_raw & 0x3) == 2
                {
                    let mps = mps_raw.clamp(64, 1024);
                    if (ep_addr_raw & 0x80) != 0 && m.bulk_in_ep == 0 {
                        m.bulk_in_ep = ep_addr_raw;
                        m.bulk_in_mps = mps;
                        last_msc_dir = 1;
                    } else if (ep_addr_raw & 0x80) == 0 && m.bulk_out_ep == 0 {
                        m.bulk_out_ep = ep_addr_raw;
                        m.bulk_out_mps = mps;
                        last_msc_dir = 2;
                    }
                    if m.bulk_in_ep != 0 && m.bulk_out_ep != 0 {
                        found_msc = cur_msc.take();
                    }
                }
                if let Some((kind, iface_num, boot_proto)) = cur_hid {
                    // Interrupt IN endpoint
                    if (ep_addr_raw & 0x80) != 0 && (attrs_raw & 0x3) == 3 {
                        // A 5-byte Mouse HID interface (e.g. DMXT KVM gadget) carries
                        // [buttons, abs_x(u16 LE), abs_y(u16 LE)] in 0..=32767.
                        let resolved_kind = if kind == HidKind::Mouse && mps_raw == 5 && !boot_proto
                        {
                            HidKind::AbsMouse
                        } else {
                            kind
                        };
                        let _ = found.push(FoundHid {
                            kind: resolved_kind,
                            iface_num,
                            boot_proto,
                            descriptor_len,
                            ep_addr: ep_addr_raw,
                            mps: mps_raw.max(4),
                            interval: interval_raw,
                        });
                        cur_hid = None;
                    }
                }
            }
        }

        let (dev_vendor, dev_product, dev_class) =
            (usb_info.vendor, usb_info.product, usb_info.dev_class);
        self.usb_devices
            .retain(|d| !(d.port == route.root_port && d.route == route.route_string));
        if usb_info.vendor != 0 || !usb_info.interfaces.is_empty() {
            self.usb_devices.push(usb_info);
        }

        let found_ncm = if self.ncm_device.is_none() && !crate::net::usb::is_attached() {
            cranos_runtime::usb_ncm::parse_ncm_config(cfg)
        } else {
            None
        };
        let found_adb = if self.adb_device.is_none() {
            cranos_runtime::usb_adb::parse_adb_config(cfg)
        } else {
            None
        };
        if is_hub || found_msc.is_some() || found_ncm.is_some() || found_adb.is_some() {
            found.retain(|h| !matches!(h.kind, HidKind::Generic { .. }));
        }
        let probe_hub = is_hub
            && found.is_empty()
            && found_msc.is_none()
            && found_ncm.is_none()
            && found_adb.is_none()
            && route.depth < MAX_HUB_DEPTH;
        let parsed_generic = if found.is_empty()
            && found_msc.is_none()
            && found_ncm.is_none()
            && found_adb.is_none()
            && !is_hub
            && self.generic_usb_devices.iter().flatten().count() < MAX_GENERIC_USB_DEVICES
        {
            parse_generic_usb_config(cfg, raw_total_len, dev_class, dev_vendor, dev_product)
        } else {
            None
        };
        let bind_generic = parsed_generic.is_some();
        if found.is_empty()
            && found_msc.is_none()
            && found_ncm.is_none()
            && found_adb.is_none()
            && !probe_hub
            && !bind_generic
        {
            if is_hub {
                kprintln!(
                    "[xhci] Skipping USB hub beyond max depth {} on port {}",
                    MAX_HUB_DEPTH,
                    UsbPortDisplay::new(route.root_port, route.route_string),
                );
            }
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }

        // 5. SET_CONFIGURATION
        let t_setcfg = cpu::now_nanos();
        if !self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x00, 9, cfg_val as u16, 0, 0),
            None,
        ) {
            timing.setcfg_ms = cpu::now_nanos().saturating_sub(t_setcfg) / 1_000_000;
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }
        let t_bind = cpu::now_nanos();
        timing.setcfg_ms = t_bind.saturating_sub(t_setcfg) / 1_000_000;

        let bind_outcome = if probe_hub {
            self.bind_hub(
                HubTarget {
                    route,
                    speed,
                    slot_id,
                    dev_ctx,
                    in_ctx,
                    desc_buf,
                    intr_ep: found_hub_ep,
                },
                ep0_ring,
            )
        } else if found.is_empty()
            && let Some(msc) = found_msc
        {
            let place = Place {
                slot: slot_id,
                speed,
                dev_ctx,
                in_ctx,
            };
            self.bind_msc(route, place, ep0_ring, msc)
        } else if found.is_empty()
            && let Some(ncm) = found_ncm
        {
            let dev_meta = UsbDeviceMeta {
                vendor: dev_vendor,
                product: dev_product,
                serial_str_idx,
            };
            self.bind_ncm(
                UsbDeviceBindCtx {
                    route,
                    speed,
                    slot_id,
                    dev_ctx,
                    in_ctx,
                    desc_buf,
                    ep0_ring,
                    meta: dev_meta,
                },
                ncm,
                found_adb,
            )
        } else if found.is_empty()
            && let Some(adb) = found_adb
        {
            let dev_meta = UsbDeviceMeta {
                vendor: dev_vendor,
                product: dev_product,
                serial_str_idx,
            };
            self.bind_adb(
                UsbDeviceBindCtx {
                    route,
                    speed,
                    slot_id,
                    dev_ctx,
                    in_ctx,
                    desc_buf,
                    ep0_ring,
                    meta: dev_meta,
                },
                adb,
            )
        } else if found.is_empty()
            && let Some(parsed) = parsed_generic
        {
            self.bind_generic_usb(
                route,
                speed,
                slot_id,
                dev_ctx,
                in_ctx,
                ep0_ring,
                dev_vendor,
                dev_product,
                parsed,
                cfg,
            )
        } else {
            self.bind_hid_device(
                route, speed, slot_id, dev_ctx, in_ctx, desc_buf, ep0_ring, found,
            )
        };
        timing.bind_ms = cpu::now_nanos().saturating_sub(t_bind) / 1_000_000;
        bind_outcome
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_hid_device(
        &mut self,
        route: UsbRoute,
        speed: u32,
        slot_id: u8,
        dev_ctx: u64,
        in_ctx: u64,
        desc_buf: u64,
        mut ep0_ring: TrbRing,
        found: XhciInlineVec<FoundHid, 8>,
    ) -> ProbeOutcome {
        // 6. Configure ALL HID Interrupt IN endpoints of this (possibly composite)
        // device in a single xHCI Configure Endpoint command.
        struct PendingEp {
            kind: HidKind,
            dci: u8,
            mps: u16,
            report_len: u16,
            ring: TrbRing,
            buf_phys: u64,
            xhci_interval: u32,
            interface: u8,
        }
        let mut pending = XhciInlineVec::<PendingEp, 8>::new();

        for mut hid in found {
            // Boot mouse reports can omit the wheel. Select report protocol
            // only after validating the actual layout for this interface.
            let len = hid.descriptor_len;
            let iface = hid.iface_num as u16;
            if hid.kind == HidKind::Mouse
                && (1..=1024).contains(&len)
                && self.control_transfer_len(
                    slot_id,
                    &mut ep0_ring,
                    make_setup(0x81, 6, 0x2200, iface, len),
                    Some((desc_buf, len, true)),
                ) == Some(len as usize)
                && let Some(layout) = MouseReport::from_descriptor(unsafe {
                    core::slice::from_raw_parts(desc_buf as *const u8, len as usize)
                })
                && (!hid.boot_proto
                    || self.control_transfer(
                        slot_id,
                        &mut ep0_ring,
                        make_setup(0x21, 0x0B, 1, iface, 0),
                        None,
                    ))
            {
                hid.kind = HidKind::Wheel(layout);
            } else if hid.kind == HidKind::Mouse && hid.mps == 5 {
                hid.kind = HidKind::AbsMouse;
            } else if hid.kind != HidKind::AbsMouse && hid.boot_proto {
                let _ = self.control_transfer(
                    slot_id,
                    &mut ep0_ring,
                    make_setup(0x21, 0x0B, 0, iface, 0),
                    None,
                );
            }
            let _ = self.control_transfer(
                slot_id,
                &mut ep0_ring,
                make_setup(0x21, 0x0A, 0, hid.iface_num as u16, 0),
                None,
            );

            let ep_num = hid.ep_addr & 0x0F;
            let dci = ep_num * 2 + 1; // IN endpoint DCI
            if !(2..32).contains(&dci) {
                continue;
            }
            let Some(ep_ring) = TrbRing::new() else {
                continue;
            };
            let Some(report_buf) = mem::alloc_dma_zeroed(4096, 4096) else {
                continue;
            };
            let xhci_interval = xhci_intr_interval(speed, hid.interval);
            // Request the full endpoint MPS (up to the 64-byte DMA slot) so devices sending
            // extra trailing report bytes complete cleanly instead of halting with Babble (cc=3).
            let report_len = hid.mps.clamp(4, 64);
            let _ = pending.push(PendingEp {
                kind: hid.kind,
                dci,
                mps: hid.mps,
                report_len,
                ring: ep_ring,
                buf_phys: report_buf,
                xhci_interval,
                interface: hid.iface_num,
            });
        }

        if pending.is_empty() {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }

        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::copy_nonoverlapping(
                dev_ctx as *const u8,
                (in_ctx + self.ctx_size as u64) as *mut u8,
                self.ctx_size,
            );
            let mut add_flags = 1u32; // Slot Context
            let mut max_entries = 1u32;
            for ep in pending.iter() {
                add_flags |= 1u32 << ep.dci;
                max_entries = max_entries.max(ep.dci as u32);
                let ep_c = self.ctx_ptr(in_ctx, ep.dci as usize + 1);
                ep_c.add(0).write_volatile(ep.xhci_interval << 16);
                // CErr=3, EPType=7 (Interrupt IN), MaxPacketSize
                ep_c.add(1)
                    .write_volatile((3 << 1) | (7 << 3) | ((ep.mps as u32) << 16));
                let deq = ep.ring.phys | 1;
                ep_c.add(2).write_volatile(deq as u32);
                ep_c.add(3).write_volatile((deq >> 32) as u32);
                // Avg TRB len + Max ESIT Payload Lo
                ep_c.add(4)
                    .write_volatile((ep.mps as u32) | ((ep.mps as u32) << 16));
            }
            let icc = self.ctx_ptr(in_ctx, 0);
            icc.add(1).write_volatile(add_flags);

            let slot_c = self.ctx_ptr(in_ctx, 1);
            let cur_d0 = slot_c.add(0).read_volatile();
            let cur_entries = (cur_d0 >> 27) & 0x1F;
            let new_entries = cur_entries.max(max_entries);
            slot_c
                .add(0)
                .write_volatile((cur_d0 & !(0x1F << 27)) | (new_entries << 27));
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

        let mut ep0_ring = Some(ep0_ring);
        for mut ep in pending {
            // Pipeline HID_IN_SLOTS Interrupt IN Normal TRBs (IOC | ISP) using 64-byte slots
            // in the 4 KiB DMA buffer so rapid mouse movement never drops packets between polls.
            for slot_idx in 0..HID_IN_SLOTS {
                let slot_buf = ep.buf_phys + (slot_idx as u64) * 64;
                ep.ring.push(
                    slot_buf,
                    ep.report_len as u32,
                    (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
                );
            }
            self.ring_doorbell(slot_id, ep.dci as u32);

            let label = match ep.kind {
                HidKind::Keyboard => "USB HID Keyboard",
                HidKind::Mouse => "USB HID Mouse",
                HidKind::Wheel(_) => "USB HID Wheel Mouse",
                HidKind::AbsMouse => "USB HID AbsPointer",
                HidKind::Generic { .. } => "USB HID Generic",
            };
            kprintln!(
                "[xhci] Bound {} on port {} (slot={} dci={} speed={} mps={})",
                label,
                UsbPortDisplay::new(route.root_port, route.route_string),
                slot_id,
                ep.dci,
                speed,
                ep.mps
            );

            // The reports use the first part of their page.
            let report = ep.buf_phys + HID_IN_SLOTS as u64 * 64;
            let lights = ep0_ring
                .take_if(|_| ep.kind == HidKind::Keyboard)
                .map(|ep0_ring| Lights {
                    ep0_ring,
                    interface: ep.interface,
                    report,
                    shown: None,
                    sending: None,
                    refused: false,
                });
            self.hid_devices.push(HidDevice {
                port: route.root_port,
                route: route.route_string,
                slot_id,
                dci: ep.dci,
                kind: ep.kind,
                mps: ep.mps,
                report_len: ep.report_len,
                ring: ep.ring,
                buf_phys: ep.buf_phys,
                rx_head: 0,
                rx_tail: 0,
                prev_keys: [0; 6],
                prev_mods: 0,
                prev_mouse_btns: 0,
                events: 0,
                errors: 0,
                halted: false,
                lights,
            });
        }

        self.rebuild_slot_dispatch();
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    pub(super) fn scan_hotplug_ports(&mut self, now_ns: u64, force_mask: u64) {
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

    pub(super) fn poll_events_inner(&mut self, scan_hotplug: bool) {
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

    pub(super) fn poll(&mut self) {
        self.poll_events_inner(true);
    }

    pub(super) fn poll_transfers_only(&mut self) {
        self.poll_events_inner(false);
    }
}
