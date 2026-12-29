use alloc::vec::Vec;

use cranos_runtime::kernel_io_drivers_hotpath::UsbPortDisplay;

use crate::kprintln;
use crate::mem;

use super::super::types::*;
use super::ncm_control::NcmNegotiated;

struct CompositeAdbAlloc {
    adb: cranos_runtime::usb_adb::AdbConfig,
    in_dci: u8,
    out_dci: u8,
    in_ring: TrbRing,
    out_ring: TrbRing,
    dma: u64,
}

impl XhciController {
    pub(in super::super) fn bind_ncm(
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

        let Some(NcmNegotiated {
            params,
            in_ntb_size,
            mac,
        }) = self.negotiate_ncm_control(slot_id, &mut ep0_ring, desc_buf, &ncm, (vendor, product))
        else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };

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
            Some(CompositeAdbAlloc {
                adb,
                in_dci: adb_in_dci,
                out_dci: adb_out_dci,
                in_ring: adb_in_ring,
                out_ring: adb_out_ring,
                dma: adb_dma,
            })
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
            if let Some(comp) = composite_adb.as_ref() {
                add_flags |= (1u32 << comp.in_dci) | (1u32 << comp.out_dci);
                max_entries = max_entries.max(comp.in_dci.max(comp.out_dci) as u32);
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
            if let Some(comp) = composite_adb.as_ref() {
                self.write_bulk_ep_ctx(
                    in_ctx,
                    comp.in_dci,
                    true,
                    comp.adb.bulk_in_mps,
                    comp.adb.bulk_in_burst,
                    comp.in_ring.phys,
                );
                self.write_bulk_ep_ctx(
                    in_ctx,
                    comp.out_dci,
                    false,
                    comp.adb.bulk_out_mps,
                    comp.adb.bulk_out_burst,
                    comp.out_ring.phys,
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
        if let Some(comp) = composite_adb {
            kprintln!(
                "[xhci] Bound composite USB ADB {:04x}:{:04x} on port={} (slot={} in_ep={:#x}/{} out_ep={:#x}/{} serial='{}')",
                vendor,
                product,
                UsbPortDisplay::new(route.root_port, route.route_string),
                slot_id,
                comp.adb.bulk_in_ep,
                comp.adb.bulk_in_mps,
                comp.adb.bulk_out_ep,
                comp.adb.bulk_out_mps,
                serial,
            );
            self.adb_device = Some(AdbDevice {
                port: route.root_port,
                route: route.route_string,
                slot_id,
                vendor,
                product,
                serial,
                in_ep: comp.adb.bulk_in_ep,
                in_dci: comp.in_dci,
                in_mps: comp.adb.bulk_in_mps,
                out_ep: comp.adb.bulk_out_ep,
                out_dci: comp.out_dci,
                out_mps: comp.adb.bulk_out_mps,
                ep0_ring: None,
                in_ring: comp.in_ring,
                out_ring: comp.out_ring,
                in_dma_phys: comp.dma,
                out_dma_phys: comp.dma + ADB_OUT_DMA_OFFSET,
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
}
