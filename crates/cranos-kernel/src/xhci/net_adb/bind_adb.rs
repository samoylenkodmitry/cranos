use alloc::vec::Vec;

use cranos_runtime::kernel_io_drivers_hotpath::UsbPortDisplay;

use crate::kprintln;
use crate::mem;

use super::super::types::*;

impl XhciController {
    pub(in super::super) fn bind_adb(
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
}
