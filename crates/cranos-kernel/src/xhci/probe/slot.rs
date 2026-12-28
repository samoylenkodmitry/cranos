use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::XhciInlineVec;
use cranos_runtime::kernel_io_drivers_hotpath::UsbPortDisplay;
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{XhciPortSlotList, XhciSlotStopLog};
use cranos_runtime::usb_generic::{GENERIC_USB_DMA_BYTES, MAX_GENERIC_USB_DEVICES};
use cranos_runtime::usb_hub::Position;
use cranos_runtime::xhci_init::initial_ep0_mps;

use crate::cpu;
use crate::kprintln;
use crate::mem;

use super::super::storage::Stick;
use super::super::types::*;

impl XhciController {
    pub(in crate::xhci) fn record_bound_slot(&mut self, route: UsbRoute, slot_id: u8) {
        if route.depth == 0 {
            let idx = (route.root_port as usize).min(MAX_PORTS_TRACKED - 1);
            self.port_bound_slot[idx] = slot_id;
            self.port_probe_attempts[idx] = 0;
            self.port_next_retry_ns[idx] = 0;
        } else {
            self.port_child_slots.push((route.position(), slot_id));
        }
    }

    pub(in crate::xhci) fn ctx_ptr(&self, base: u64, index: usize) -> *mut u32 {
        (base + (index * self.ctx_size) as u64) as *mut u32
    }

    pub(in crate::xhci) fn disable_slot_confirmed(&mut self, slot_id: u8) -> bool {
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

    pub(in crate::xhci) fn disable_slot(&mut self, slot_id: u8) {
        let _ = self.disable_slot_confirmed(slot_id);
    }

    pub(in crate::xhci) fn alloc_generic_dma_page(&mut self) -> Option<u64> {
        self.generic_dma_pool.alloc_with(
            || mem::alloc_dma_zeroed(GENERIC_USB_DMA_BYTES, 4096),
            |pa| unsafe {
                core::ptr::write_bytes(pa as *mut u8, 0, GENERIC_USB_DMA_BYTES);
            },
        )
    }

    pub(in crate::xhci) fn detach_port(&mut self, port: u8) {
        self.detach(Position {
            root_port: port,
            route: 0,
        });
    }

    pub(in crate::xhci) fn detach(&mut self, gone: Position) {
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

    pub(in crate::xhci) fn setup_port_ep0(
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

    pub(in crate::xhci) fn prepare_address_device_contexts(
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

    pub(in crate::xhci) fn address_slot(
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

    pub(in crate::xhci) fn prepare_eval_ep0_mps_context(
        &self,
        dev_ctx: u64,
        in_ctx: u64,
        mps: u32,
    ) {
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

    pub(in crate::xhci) fn update_ep0_mps(
        &mut self,
        slot_id: u8,
        dev_ctx: u64,
        in_ctx: u64,
        mps: u32,
    ) {
        self.prepare_eval_ep0_mps_context(dev_ctx, in_ctx, mps);
        let _ = self.send_command(
            in_ctx,
            (TRB_TYPE_EVALUATE_CONTEXT << 10) | ((slot_id as u32) << 24),
        );
    }

    pub(in crate::xhci) fn ensure_raw_buffers(&mut self) -> Result<(), String> {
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
}
