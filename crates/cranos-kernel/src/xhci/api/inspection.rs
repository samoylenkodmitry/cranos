use alloc::vec::Vec;

use cranos_runtime::kernel_io_drivers_hotpath::{
    XhciHidStatusView, write_xhci_hid_status_line_into,
};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    write_xhci_ctrl_index_err_into, write_xhci_port_bound_err_into, write_xhci_port_range_err_into,
    write_xhci_setup_err_into, write_xhci_xfer_err_into,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::xhci_collect_connected_ports;

use super::super::types::{HidKind, MAX_PORTS_TRACKED, UsbDeviceInfo, make_setup};
use super::state::{xhci_controllers, xhci_controllers_mut};

pub fn controller_count() -> usize {
    xhci_controllers().len()
}

pub fn hid_device_count() -> usize {
    xhci_controllers().iter().map(|c| c.hid_devices.len()).sum()
}

/// Returns descriptor summaries for all USB devices enumerated across active xHCI root ports.
pub fn list_devices() -> Vec<UsbDeviceInfo> {
    let ctrls = xhci_controllers();
    if ctrls.is_empty() {
        return Vec::new();
    }
    let total: usize = ctrls.iter().map(|c| c.usb_devices.len()).sum();
    let mut out = Vec::with_capacity(total);
    for ctrl in ctrls {
        out.extend(ctrl.usb_devices.iter().cloned());
    }
    out
}

/// Returns `(vendor_id, product_id, interface, events)` for bound nonessential USB HID interfaces
/// mediated to isolated Ring-3 drivers (excluding boot-critical keyboard and mouse interfaces).
pub fn generic_hid_devices() -> Vec<(u16, u16, u8, u64)> {
    let ctrls = xhci_controllers();
    if ctrls.is_empty() {
        return Vec::new();
    }
    let total: usize = ctrls
        .iter()
        .flat_map(|c| c.hid_devices.iter())
        .filter(|d| matches!(d.kind, HidKind::Generic { .. }))
        .count();
    let mut out = Vec::with_capacity(total);
    for ctrl in ctrls {
        for dev in &ctrl.hid_devices {
            if let HidKind::Generic {
                vendor_id,
                product_id,
                interface,
            } = dev.kind
            {
                out.push((vendor_id, product_id, interface, dev.events));
            }
        }
    }
    out
}

/// Returns `(bus, dev, func, cap_base, max_ports, connected_ports)` for each initialized xHCI controller.
pub fn controllers_info() -> Vec<(u8, u8, u8, u64, u8, Vec<u8>)> {
    let ctrls = xhci_controllers();
    if ctrls.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(ctrls.len());
    for ctrl in ctrls {
        let limit = ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
        let mut connected_mask = 0u64;
        for port in 1..=limit {
            if (ctrl.rd32(ctrl.portsc_addr(port)) & 1) != 0 {
                connected_mask |= 1u64 << port;
            }
        }
        let mut connected = Vec::with_capacity(connected_mask.count_ones() as usize);
        xhci_collect_connected_ports(connected_mask, &mut connected);
        out.push((
            ctrl.pci_loc.0,
            ctrl.pci_loc.1,
            ctrl.pci_loc.2,
            ctrl.cap_base,
            ctrl.max_ports,
            connected,
        ));
    }
    out
}

/// Executes a raw USB EP0 control transfer against an unbound connected root port.
#[expect(clippy::too_many_arguments)]
pub fn raw_control_transfer(
    ctrl_idx: usize,
    port: u8,
    bm_req: u8,
    b_req: u8,
    w_val: u16,
    w_idx: u16,
    data_out: &[u8],
    in_len: u16,
) -> Result<Vec<u8>, String> {
    let dir_in = (bm_req & 0x80) != 0;
    if !dir_in && !crate::ring0::is_write_unlocked() {
        return Err(String::from(
            "USB OUT control transfer locked (press F8 to unlock Ring-0 writes)",
        ));
    }
    let xfer_len = if dir_in {
        in_len as usize
    } else {
        data_out.len()
    };
    if xfer_len > 1024 {
        return Err(String::from("USB control transfer exceeds 1024 bytes"));
    }
    let ctrl = xhci_controllers_mut().get_mut(ctrl_idx).ok_or_else(|| {
        let mut msg = String::with_capacity(48);
        write_xhci_ctrl_index_err_into(ctrl_idx, &mut msg);
        msg
    })?;
    let limit = ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
    if port == 0 || port > limit {
        let mut msg = String::with_capacity(56);
        write_xhci_port_range_err_into(port, limit, &mut msg);
        return Err(msg);
    }
    if ctrl.port_bound_slot[port as usize] != 0 {
        let mut msg = String::with_capacity(64);
        write_xhci_port_bound_err_into(port, &mut msg);
        return Err(msg);
    }
    ctrl.ensure_raw_buffers()?;
    let (dev_ctx, in_ctx, ep0_phys, raw_buf) = (
        ctrl.raw_dev_ctx,
        ctrl.raw_in_ctx,
        ctrl.raw_ep0_phys,
        ctrl.raw_buf,
    );
    let (slot_id, _speed, mut ep0_ring) = ctrl
        .setup_port_ep0(port, true, dev_ctx, in_ctx, ep0_phys)
        .map_err(|(_, step, detail)| {
            let mut msg = String::with_capacity(64);
            write_xhci_setup_err_into(port, step, detail, &mut msg);
            msg
        })?;
    if xfer_len > 0 {
        unsafe {
            if dir_in {
                core::ptr::write_bytes(raw_buf as *mut u8, 0, xfer_len);
            } else {
                core::ptr::copy_nonoverlapping(data_out.as_ptr(), raw_buf as *mut u8, xfer_len);
            }
        }
    }
    let data_arg = if xfer_len > 0 {
        Some((raw_buf, xfer_len as u16, dir_in))
    } else {
        None
    };
    let setup = make_setup(bm_req, b_req, w_val, w_idx, xfer_len as u16);
    let res = ctrl.control_transfer_len(slot_id, &mut ep0_ring, setup, data_arg);
    let out = if let Some(got) = res {
        if dir_in {
            let n = got.min(xfer_len);
            Ok(unsafe { core::slice::from_raw_parts(raw_buf as *const u8, n) }.to_vec())
        } else {
            Ok(Vec::new())
        }
    } else {
        let mut msg = String::with_capacity(64);
        write_xhci_xfer_err_into(ctrl_idx, port, &mut msg);
        Err(msg)
    };
    ctrl.disable_slot(slot_id);
    out
}

/// Returns live Interrupt IN ring diagnostics for every bound USB HID endpoint.
pub fn hid_status_lines() -> Vec<String> {
    let ctrls = xhci_controllers();
    if ctrls.is_empty() {
        return Vec::new();
    }
    let total: usize = ctrls.iter().map(|c| c.hid_devices.len()).sum();
    let mut out = Vec::with_capacity(total);
    for ctrl in ctrls {
        for dev in &ctrl.hid_devices {
            let kind = match dev.kind {
                HidKind::Keyboard => "keyboard",
                HidKind::Mouse => "mouse",
                HidKind::Wheel(_) => "wheel_mouse",
                HidKind::AbsMouse => "abs_mouse",
                HidKind::Generic { .. } => "generic_hid",
            };
            let view = XhciHidStatusView {
                pci_loc: ctrl.pci_loc,
                port: dev.port,
                route: dev.route,
                slot_id: dev.slot_id,
                dci: dev.dci,
                kind,
                mps: dev.mps,
                report_len: usize::from(dev.report_len),
                events: dev.events,
                errors: u64::from(dev.errors),
                halted: dev.halted,
            };
            let mut line = String::with_capacity(112);
            let _ = write_xhci_hid_status_line_into(&mut line, &view);
            out.push(line);
        }
    }
    out
}
