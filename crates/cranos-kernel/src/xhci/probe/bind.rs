use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::{
    XhciConfigDescriptorIter, XhciInlineVec,
};
use cranos_runtime::kernel_io_drivers_hotpath::UsbPortDisplay;
use cranos_runtime::usb_generic::{MAX_GENERIC_USB_DEVICES, parse_generic_usb_config};

use crate::cpu;
use crate::kprintln;

use super::super::storage::{FoundMsc, Place};
use super::super::types::*;
use super::enumerate::ProbeStageTimings;

pub(super) struct FoundHid {
    pub(super) kind: HidKind,
    pub(super) iface_num: u8,
    pub(super) boot_proto: bool,
    pub(super) descriptor_len: u16,
    pub(super) ep_addr: u8,
    pub(super) mps: u16,
    pub(super) interval: u8,
}

impl XhciController {
    #[expect(clippy::too_many_arguments)]
    pub(in crate::xhci) fn finalize_probed_device(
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
}
