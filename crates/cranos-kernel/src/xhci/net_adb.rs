use alloc::vec::Vec;

use cranos_runtime::kernel_io_drivers_hotpath::UsbPortDisplay;
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::write_xhci_adb_err_into;

use crate::cpu;
use crate::kprintln;
use crate::mem;

use super::trb::Trb;
use super::types::*;

impl XhciController {
    pub(super) fn bind_ncm(
        &mut self,
        ctx: UsbDeviceBindCtx,
        ncm: cranos_runtime::usb_ncm::NcmConfig,
        adb_opt: Option<cranos_runtime::usb_adb::AdbConfig>,
    ) -> ProbeOutcome {
        let UsbDeviceBindCtx {
            route,
            speed,
            slot_id,
            dev_ctx,
            in_ctx,
            desc_buf,
            mut ep0_ring,
            meta,
        } = ctx;
        let (vendor, product) = (meta.vendor, meta.product);
        let in_dci = (ncm.bulk_in_ep & 0x0F) * 2 + 1;
        let out_dci = (ncm.bulk_out_ep & 0x0F) * 2;
        if !(2..32).contains(&in_dci) || !(2..32).contains(&out_dci) {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }

        // CDC-NCM 1.0 §7.2: put Data interface into alt 0 before querying/setting NTB parameters.
        if ncm.data_alt != 0 {
            let _ = self.control_transfer(
                slot_id,
                &mut ep0_ring,
                make_setup(0x01, 0x0B, 0, ncm.data_iface as u16, 0),
                None,
            );
        }

        let params = if self.control_transfer_len(
            slot_id,
            &mut ep0_ring,
            make_setup(0xA1, 0x80, 0, ncm.comm_iface as u16, 28),
            Some((desc_buf, 28, true)),
        ) == Some(28)
        {
            let raw = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, 28) };
            cranos_runtime::usb_ncm::NtbParams::parse(raw).unwrap_or_default()
        } else {
            cranos_runtime::usb_ncm::NtbParams::default()
        };

        // CDC-NCM 1.0 §6.2.4: only issue SET_NTB_FORMAT(NTB16 = 0) when NTB32 is also supported.
        if params.supports_ntb32 {
            let _ = self.control_transfer(
                slot_id,
                &mut ep0_ring,
                make_setup(0x21, 0x84, 0, ncm.comm_iface as u16, 0),
                None,
            );
        }
        let in_ntb_size = params.negotiated_in_size(NCM_SLOT_BYTES);
        unsafe {
            core::ptr::copy_nonoverlapping(
                in_ntb_size.to_le_bytes().as_ptr(),
                desc_buf as *mut u8,
                4,
            );
        }
        let _ = self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x21, 0x86, 0, ncm.comm_iface as u16, 4),
            Some((desc_buf, 4, false)),
        );

        // Activate CDC Data alternate setting carrying the Bulk IN/OUT endpoints.
        if !self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x01, 0x0B, ncm.data_alt as u16, ncm.data_iface as u16, 0),
            None,
        ) && ncm.data_alt != 0
        {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }

        // Enable promiscuous + all-multicast + directed + broadcast + multicast so IPv6 NDP
        // and ff02::1 link-local discovery flow transparently to the VR guest TAP interface.
        let _ = self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x21, 0x43, 0x001F, ncm.comm_iface as u16, 0),
            None,
        );

        let mut mac = [
            0x02,
            0x43,
            0x52,
            0x4E,
            (vendor & 0xFF) as u8,
            (product & 0xFF) as u8,
        ];
        if ncm.mac_string_idx != 0
            && let Some(got) = self.control_transfer_len(
                slot_id,
                &mut ep0_ring,
                make_setup(0x80, 6, 0x0300 | (ncm.mac_string_idx as u16), 0x0409, 64),
                Some((desc_buf, 64, true)),
            )
            && got >= 26
        {
            let s = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, got) };
            if let Some(parsed) = cranos_runtime::usb_ncm::parse_mac_utf16le(s) {
                mac = parsed;
            }
        }

        let (Some(mut in_ring), Some(out_ring), Some(rx_buf_phys), Some(tx_buf_phys)) = (
            TrbRing::new(),
            TrbRing::new(),
            mem::alloc_dma_zeroed(NCM_RX_SLOTS * NCM_SLOT_BYTES, 65_536),
            mem::alloc_dma_zeroed(NCM_TX_SLOTS * NCM_SLOT_BYTES, 65_536),
        ) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };

        let composite_adb = adb_opt.and_then(|adb| {
            let adb_in_dci = (adb.bulk_in_ep & 0x0F) * 2 + 1;
            let adb_out_dci = (adb.bulk_out_ep & 0x0F) * 2;
            if !(2..32).contains(&adb_in_dci)
                || !(2..32).contains(&adb_out_dci)
                || adb_in_dci == in_dci
                || adb_out_dci == out_dci
            {
                return None;
            }
            let adb_in_ring = TrbRing::new()?;
            let adb_out_ring = TrbRing::new()?;
            let adb_dma = mem::alloc_dma_zeroed(ADB_BOUNCE_BYTES, 65_536)?;
            Some((
                adb,
                adb_in_dci,
                adb_out_dci,
                adb_in_ring,
                adb_out_ring,
                adb_dma,
            ))
        });

        let serial = if composite_adb.is_some() {
            self.read_usb_string_utf16(slot_id, &mut ep0_ring, desc_buf, meta.serial_str_idx)
        } else {
            String::new()
        };

        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::copy_nonoverlapping(
                dev_ctx as *const u8,
                (in_ctx + self.ctx_size as u64) as *mut u8,
                self.ctx_size,
            );
            let mut add_flags = 1u32 | (1u32 << in_dci) | (1u32 << out_dci);
            let mut max_entries = in_dci.max(out_dci) as u32;
            if let Some((_, adb_in_dci, adb_out_dci, _, _, _)) = composite_adb.as_ref() {
                add_flags |= (1u32 << *adb_in_dci) | (1u32 << *adb_out_dci);
                max_entries = max_entries.max((*adb_in_dci).max(*adb_out_dci) as u32);
            }
            self.ctx_ptr(in_ctx, 0).add(1).write_volatile(add_flags);
            let slot_c = self.ctx_ptr(in_ctx, 1);
            let cur_d0 = slot_c.add(0).read_volatile();
            let new_entries = ((cur_d0 >> 27) & 0x1F).max(max_entries);
            slot_c
                .add(0)
                .write_volatile((cur_d0 & !(0x1F << 27)) | (new_entries << 27));
            self.write_bulk_ep_ctx(
                in_ctx,
                in_dci,
                true,
                ncm.bulk_in_mps,
                ncm.bulk_in_burst,
                in_ring.phys,
            );
            self.write_bulk_ep_ctx(
                in_ctx,
                out_dci,
                false,
                ncm.bulk_out_mps,
                ncm.bulk_out_burst,
                out_ring.phys,
            );
            if let Some((adb, adb_in_dci, adb_out_dci, adb_in_ring, adb_out_ring, _)) =
                composite_adb.as_ref()
            {
                self.write_bulk_ep_ctx(
                    in_ctx,
                    *adb_in_dci,
                    true,
                    adb.bulk_in_mps,
                    adb.bulk_in_burst,
                    adb_in_ring.phys,
                );
                self.write_bulk_ep_ctx(
                    in_ctx,
                    *adb_out_dci,
                    false,
                    adb.bulk_out_mps,
                    adb.bulk_out_burst,
                    adb_out_ring.phys,
                );
            }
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

        for slot_idx in 0..NCM_RX_SLOTS {
            let slot_buf = rx_buf_phys + (slot_idx as u64) * NCM_SLOT_BYTES as u64;
            in_ring.push(
                slot_buf,
                in_ntb_size,
                (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
            );
        }
        self.ring_doorbell(slot_id, in_dci as u32);

        kprintln!(
            "[xhci] Bound USB CDC-NCM {:04x}:{:04x} on {:02x}:{:02x}.{} port={} (slot={} speed={} mps={}/{} burst={}/{} ntb={}/{} mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x})",
            vendor,
            product,
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            UsbPortDisplay::new(route.root_port, route.route_string),
            slot_id,
            speed,
            ncm.bulk_in_mps,
            ncm.bulk_out_mps,
            ncm.bulk_in_burst,
            ncm.bulk_out_burst,
            in_ntb_size,
            params.out_max_size,
            mac[0],
            mac[1],
            mac[2],
            mac[3],
            mac[4],
            mac[5],
        );

        crate::net::usb::attach_device(vendor, product, mac);
        self.ncm_device = Some(NcmDevice {
            port: route.root_port,
            route: route.route_string,
            slot_id,
            in_ep: ncm.bulk_in_ep,
            in_dci,
            out_ep: ncm.bulk_out_ep,
            out_dci,
            out_mps: ncm.bulk_out_mps,
            in_ntb_size,
            params,
            ep0_ring,
            in_ring,
            out_ring,
            rx_buf_phys,
            tx_buf_phys,
            rx_head: 0,
            rx_tail: 0,
            tx_tail: 0,
            tx_in_flight: 0,
            tx_seq: 0,
            rx_errors: 0,
            tx_errors: 0,
            in_halted: false,
            out_halted: false,
        });
        if let Some((adb, adb_in_dci, adb_out_dci, adb_in_ring, adb_out_ring, adb_dma)) =
            composite_adb
        {
            kprintln!(
                "[xhci] Bound composite USB ADB {:04x}:{:04x} on port={} (slot={} in_ep={:#x}/{} out_ep={:#x}/{} serial='{}')",
                vendor,
                product,
                UsbPortDisplay::new(route.root_port, route.route_string),
                slot_id,
                adb.bulk_in_ep,
                adb.bulk_in_mps,
                adb.bulk_out_ep,
                adb.bulk_out_mps,
                serial,
            );
            self.adb_device = Some(AdbDevice {
                port: route.root_port,
                route: route.route_string,
                slot_id,
                vendor,
                product,
                serial,
                in_ep: adb.bulk_in_ep,
                in_dci: adb_in_dci,
                in_mps: adb.bulk_in_mps,
                out_ep: adb.bulk_out_ep,
                out_dci: adb_out_dci,
                out_mps: adb.bulk_out_mps,
                ep0_ring: None,
                in_ring: adb_in_ring,
                out_ring: adb_out_ring,
                in_dma_phys: adb_dma,
                out_dma_phys: adb_dma + ADB_OUT_DMA_OFFSET,
                in_pending: false,
                in_halted: false,
                in_last_err: 0,
                in_zlp_seen: false,
                rx_buf: Vec::with_capacity(8192),
                rx_pos: 0,
                composite_ncm: true,
            });
        }
        self.rebuild_slot_dispatch();
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    pub(super) fn bind_adb(
        &mut self,
        ctx: UsbDeviceBindCtx,
        adb: cranos_runtime::usb_adb::AdbConfig,
    ) -> ProbeOutcome {
        let UsbDeviceBindCtx {
            route,
            speed,
            slot_id,
            dev_ctx,
            in_ctx,
            desc_buf,
            mut ep0_ring,
            meta,
        } = ctx;
        let in_dci = (adb.bulk_in_ep & 0x0F) * 2 + 1;
        let out_dci = (adb.bulk_out_ep & 0x0F) * 2;
        if !(2..32).contains(&in_dci) || !(2..32).contains(&out_dci) {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }
        let (Some(in_ring), Some(out_ring), Some(dma_phys)) = (
            TrbRing::new(),
            TrbRing::new(),
            mem::alloc_dma_zeroed(ADB_BOUNCE_BYTES, 65_536),
        ) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };

        let serial =
            self.read_usb_string_utf16(slot_id, &mut ep0_ring, desc_buf, meta.serial_str_idx);

        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::copy_nonoverlapping(
                dev_ctx as *const u8,
                (in_ctx + self.ctx_size as u64) as *mut u8,
                self.ctx_size,
            );
            let add_flags = 1u32 | (1u32 << in_dci) | (1u32 << out_dci);
            let max_entries = in_dci.max(out_dci) as u32;
            self.ctx_ptr(in_ctx, 0).add(1).write_volatile(add_flags);
            let slot_c = self.ctx_ptr(in_ctx, 1);
            let cur_d0 = slot_c.add(0).read_volatile();
            let new_entries = ((cur_d0 >> 27) & 0x1F).max(max_entries);
            slot_c
                .add(0)
                .write_volatile((cur_d0 & !(0x1F << 27)) | (new_entries << 27));
            self.write_bulk_ep_ctx(
                in_ctx,
                in_dci,
                true,
                adb.bulk_in_mps,
                adb.bulk_in_burst,
                in_ring.phys,
            );
            self.write_bulk_ep_ctx(
                in_ctx,
                out_dci,
                false,
                adb.bulk_out_mps,
                adb.bulk_out_burst,
                out_ring.phys,
            );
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

        kprintln!(
            "[xhci] Bound USB ADB {:04x}:{:04x} on {:02x}:{:02x}.{} port={} (slot={} speed={} in_ep={:#x}/{} out_ep={:#x}/{} serial='{}')",
            meta.vendor,
            meta.product,
            self.pci_loc.0,
            self.pci_loc.1,
            self.pci_loc.2,
            UsbPortDisplay::new(route.root_port, route.route_string),
            slot_id,
            speed,
            adb.bulk_in_ep,
            adb.bulk_in_mps,
            adb.bulk_out_ep,
            adb.bulk_out_mps,
            serial,
        );

        self.adb_device = Some(AdbDevice {
            port: route.root_port,
            route: route.route_string,
            slot_id,
            vendor: meta.vendor,
            product: meta.product,
            serial,
            in_ep: adb.bulk_in_ep,
            in_dci,
            in_mps: adb.bulk_in_mps,
            out_ep: adb.bulk_out_ep,
            out_dci,
            out_mps: adb.bulk_out_mps,
            ep0_ring: Some(ep0_ring),
            in_ring,
            out_ring,
            in_dma_phys: dma_phys,
            out_dma_phys: dma_phys + ADB_OUT_DMA_OFFSET,
            in_pending: false,
            in_halted: false,
            in_last_err: 0,
            in_zlp_seen: false,
            rx_buf: Vec::with_capacity(8192),
            rx_pos: 0,
            composite_ncm: false,
        });
        self.rebuild_slot_dispatch();
        self.record_bound_slot(route, slot_id);
        ProbeOutcome::Bound(slot_id)
    }

    pub(super) fn stop_and_reset_ep_ring_with(
        &mut self,
        slot_id: u8,
        dci: u8,
        ring: &TrbRing,
        cmd_timeout_ms: u64,
        extra_transfer: &mut impl FnMut(Trb) -> bool,
    ) -> bool {
        let ep_ctrl = ((dci as u32) << 16) | ((slot_id as u32) << 24);
        let stop_res = self.send_command_cc_timeout_with(
            0,
            (TRB_TYPE_STOP_EP << 10) | ep_ctrl,
            cmd_timeout_ms,
            extra_transfer,
        );
        if let Err(cc) = stop_res {
            kprintln!(
                "[xhci] STOP_EP slot={} dci={} failed cc={}",
                slot_id,
                dci,
                cc
            );
        }
        // Drain any stopped transfer event emitted by STOP_EP while forwarding sibling completions.
        let drain_ns = cmd_timeout_ms.min(2).saturating_mul(1_000_000);
        let dl = cpu::now_nanos().saturating_add(drain_ns);
        while cpu::now_nanos() < dl {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                    let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                    if ev_slot == slot_id && ev_dci == dci {
                        break;
                    }
                    if !extra_transfer(ev) {
                        self.dispatch_transfer_event(ev);
                    }
                } else {
                    self.pass_on(ev);
                }
            } else {
                core::hint::spin_loop();
            }
        }
        let deq = (ring.phys + (ring.enq as u64) * 16) | u64::from(ring.cycle);
        if matches!(stop_res, Ok(_) | Err(19)) {
            if self
                .send_command_cc_timeout_with(
                    deq,
                    (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl,
                    cmd_timeout_ms,
                    extra_transfer,
                )
                .is_ok()
            {
                return true;
            }
            if self
                .send_command_cc_timeout_with(
                    0,
                    (TRB_TYPE_RESET_EP << 10) | ep_ctrl,
                    cmd_timeout_ms,
                    extra_transfer,
                )
                .is_ok()
                && self
                    .send_command_cc_timeout_with(
                        deq,
                        (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl,
                        cmd_timeout_ms,
                        extra_transfer,
                    )
                    .is_ok()
            {
                return true;
            }
        }
        false
    }

    pub(super) fn reset_halted_ep_ring_with(
        &mut self,
        slot_id: u8,
        dci: u8,
        ring: &TrbRing,
        cmd_timeout_ms: u64,
        extra_transfer: &mut impl FnMut(Trb) -> bool,
    ) -> bool {
        let ep_ctrl = ((dci as u32) << 16) | ((slot_id as u32) << 24);
        let deq = (ring.phys + (ring.enq as u64) * 16) | u64::from(ring.cycle);
        match self.send_command_cc_timeout_with(
            0,
            (TRB_TYPE_RESET_EP << 10) | ep_ctrl,
            cmd_timeout_ms,
            extra_transfer,
        ) {
            Ok(_) => self
                .send_command_cc_timeout_with(
                    deq,
                    (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl,
                    cmd_timeout_ms,
                    extra_transfer,
                )
                .is_ok(),
            Err(19) => {
                self.stop_and_reset_ep_ring_with(slot_id, dci, ring, cmd_timeout_ms, extra_transfer)
            }
            Err(_) => false,
        }
    }

    pub(super) fn stop_and_reset_ep_ring(&mut self, slot_id: u8, dci: u8, ring: &TrbRing) {
        let _ = self.stop_and_reset_ep_ring_with(slot_id, dci, ring, 500, &mut |_| false);
    }

    pub(super) fn clear_adb_ep_halt(&mut self, adb: &mut AdbDevice, is_in: bool) {
        let (dci, ep_addr) = if is_in {
            adb.in_pending = false;
            adb.in_halted = false;
            (adb.in_dci, adb.in_ep)
        } else {
            (adb.out_dci, adb.out_ep)
        };
        let ring = if is_in {
            &mut adb.in_ring
        } else {
            &mut adb.out_ring
        };
        if let Some(ref mut ep0) = adb.ep0_ring {
            self.clear_ep_halt(adb.slot_id, ep0, dci, ep_addr, ring);
        } else if let Some(mut ncm) = self.ncm_device.take() {
            if ncm.slot_id == adb.slot_id {
                self.clear_ep_halt(adb.slot_id, &mut ncm.ep0_ring, dci, ep_addr, ring);
            }
            self.ncm_device = Some(ncm);
        } else {
            let ep_ctrl = ((dci as u32) << 16) | ((adb.slot_id as u32) << 24);
            let _ = self.send_command(0, (TRB_TYPE_RESET_EP << 10) | ep_ctrl);
            let deq = (ring.phys + (ring.enq as u64) * 16) | u64::from(ring.cycle);
            let _ = self.send_command(deq, (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl);
        }
    }

    pub(super) fn adb_arm_in(&mut self, adb: &mut AdbDevice) {
        if adb.in_halted {
            self.clear_adb_ep_halt(adb, true);
        }
        if !adb.in_pending {
            adb.in_ring.push(
                adb.in_dma_phys,
                ADB_IN_XFER_BYTES,
                (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2), // IOC | ISP
            );
            adb.in_pending = true;
            self.ring_doorbell(adb.slot_id, adb.in_dci as u32);
        }
    }

    pub(super) fn adb_bulk_in_once(
        &mut self,
        adb: &mut AdbDevice,
        dst: &mut [u8],
        timeout_ms: u64,
    ) -> Result<usize, String> {
        if dst.is_empty() {
            return Ok(0);
        }
        let buffered = adb.take_buffered(dst);
        if buffered > 0 {
            return Ok(buffered);
        }
        if adb.in_zlp_seen {
            adb.in_zlp_seen = false;
            return Ok(0);
        }
        if adb.in_halted {
            self.clear_adb_ep_halt(adb, true);
        }
        if adb.in_last_err != 0 {
            let cc = core::mem::take(&mut adb.in_last_err);
            let mut msg = String::with_capacity(48);
            write_xhci_adb_err_into(true, cc, &mut msg);
            return Err(msg);
        }
        self.adb_arm_in(adb);
        let deadline = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                    let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                    if ev_slot == adb.slot_id && ev_dci == adb.in_dci {
                        adb.complete_in_event(ev);
                        if adb.in_halted {
                            self.clear_adb_ep_halt(adb, true);
                        }
                        if adb.in_last_err != 0 {
                            let cc = core::mem::take(&mut adb.in_last_err);
                            let mut msg = String::with_capacity(48);
                            write_xhci_adb_err_into(true, cc, &mut msg);
                            return Err(msg);
                        }
                        let got = adb.take_buffered(dst);
                        if got > 0 {
                            return Ok(got);
                        }
                        if adb.in_zlp_seen {
                            adb.in_zlp_seen = false;
                            return Ok(0);
                        }
                        // Stopped transfer event (cc 26..=28): re-arm immediately.
                        self.adb_arm_in(adb);
                        continue;
                    }
                    self.dispatch_transfer_event(ev);
                } else {
                    self.pass_on(ev);
                }
            } else {
                self.pump_ncm_tx();
                core::hint::spin_loop();
            }
        }
        // Leave the Bulk IN TRB armed so late packets arrive without STOP_EP disruption.
        Err(String::from("USB ADB IN timed out"))
    }

    pub(super) fn adb_bulk_out_chunk(
        &mut self,
        adb: &mut AdbDevice,
        chunk: &[u8],
        timeout_ms: u64,
    ) -> Result<(), String> {
        let len = chunk.len();
        if len > 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(chunk.as_ptr(), adb.out_dma_phys as *mut u8, len);
            }
        }
        let _ = adb.out_ring.push(
            adb.out_dma_phys,
            len as u32,
            (TRB_TYPE_NORMAL << 10) | (1 << 5), // IOC
        );
        self.ring_doorbell(adb.slot_id, adb.out_dci as u32);
        let deadline = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                    let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                    if ev_slot == adb.slot_id && ev_dci == adb.out_dci {
                        let cc = (ev.status >> 24) & 0xFF;
                        if cc == 1 || cc == 13 {
                            return Ok(());
                        }
                        if cc == 6 {
                            self.clear_adb_ep_halt(adb, false);
                        } else if matches!(cc, 3 | 4) {
                            self.stop_and_reset_ep_ring(adb.slot_id, adb.out_dci, &adb.out_ring);
                        }
                        let mut msg = String::with_capacity(48);
                        write_xhci_adb_err_into(false, cc, &mut msg);
                        return Err(msg);
                    }
                    if ev_slot == adb.slot_id && ev_dci == adb.in_dci {
                        adb.complete_in_event(ev);
                        continue;
                    }
                    self.dispatch_transfer_event(ev);
                } else {
                    self.pass_on(ev);
                }
            } else {
                self.pump_ncm_tx();
                core::hint::spin_loop();
            }
        }
        self.stop_and_reset_ep_ring(adb.slot_id, adb.out_dci, &adb.out_ring);
        Err(String::from("USB ADB OUT timed out"))
    }
}
