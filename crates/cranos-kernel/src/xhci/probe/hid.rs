use cranos_runtime::hid_mouse::MouseReport;
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::XhciInlineVec;
use cranos_runtime::kernel_io_drivers_hotpath::UsbPortDisplay;
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::xhci_intr_interval;

use crate::kprintln;
use crate::mem;

use super::super::types::*;
use super::bind::FoundHid;

impl XhciController {
    #[expect(clippy::too_many_arguments)]
    pub(super) fn bind_hid_device(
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
}
