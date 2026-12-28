use alloc::vec::Vec;

use cranos_runtime::driver_sdk::UsbInterfaceDesc;
use cranos_runtime::usb_generic::resolve_unique_usb_instance;
use cranos_runtime::worker::ENOENT;

use super::super::generic_usb::UVC_REPLAY_DEVICES;
use super::super::types::{
    GenericUsbDevice, GenericUsbSummary, GenericUvcCameraSummary, XhciController,
};
use super::state::{xhci_controllers, xhci_controllers_mut};

/// Returns unclaimed nonessential USB interfaces with configured Bulk endpoints mediated for
/// isolated Ring-3 drivers (never includes boot keyboard/mouse, hubs, MSC, NCM, or ADB).
pub fn generic_usb_devices() -> Vec<GenericUsbSummary> {
    let ctrls = xhci_controllers();
    let total: usize = ctrls
        .iter()
        .flat_map(|c| c.generic_usb_devices.iter().flatten())
        .map(|d| d.interfaces.len())
        .sum();
    let mut out = Vec::with_capacity(total + 2);
    for ctrl in ctrls {
        for dev in ctrl.generic_usb_devices.iter().flatten() {
            let device_interface_count = dev.total_alt0_ifaces;
            for iface in &dev.interfaces {
                let ep_count = iface.endpoints.iter().flatten().count();
                let mut endpoints = Vec::with_capacity(ep_count);
                for ep in iface.endpoints.iter().flatten() {
                    endpoints.push(ep.descriptor());
                }
                out.push(GenericUsbSummary {
                    instance_id: dev.instance_id,
                    vendor_id: dev.vendor_id,
                    product_id: dev.product_id,
                    interface: iface.iface_num,
                    class: iface.class,
                    subclass: iface.subclass,
                    protocol: iface.protocol,
                    speed: dev.speed,
                    device_interface_count,
                    endpoints,
                });
            }
        }
    }
    for dev in UVC_REPLAY_DEVICES.lock().iter() {
        if let Ok(desc) = dev.desc_for_iface(dev.parsed_uvc.vs_interface) {
            out.push(GenericUsbSummary {
                instance_id: dev.instance_id,
                vendor_id: desc.vendor_id,
                product_id: desc.product_id,
                interface: desc.interface,
                class: desc.class,
                subclass: desc.subclass,
                protocol: desc.protocol,
                speed: desc.speed,
                device_interface_count: desc.device_interface_count,
                endpoints: desc.endpoints,
            });
        }
    }
    out
}

/// Returns attached USB-UVC cameras mediated behind trusted `xhci` for isolated Ring-3 drivers.
pub fn generic_uvc_cameras() -> Vec<GenericUvcCameraSummary> {
    let ctrls = xhci_controllers();
    let total: usize = ctrls
        .iter()
        .flat_map(|c| c.generic_usb_devices.iter().flatten())
        .filter(|d| d.uvc_camera.is_some())
        .count();
    let mut out = Vec::with_capacity(total + 2);
    for ctrl in ctrls {
        for dev in ctrl.generic_usb_devices.iter().flatten() {
            if let Some(ref uvc) = dev.uvc_camera {
                out.push(GenericUvcCameraSummary {
                    instance_id: dev.instance_id,
                    vendor_id: dev.vendor_id,
                    product_id: dev.product_id,
                    speed: dev.speed,
                    uvc: uvc.clone(),
                });
            }
        }
    }
    for dev in UVC_REPLAY_DEVICES.lock().iter() {
        if dev.connected {
            out.push(GenericUvcCameraSummary {
                instance_id: dev.instance_id,
                vendor_id: dev.vendor_id,
                product_id: dev.product_id,
                speed: 3,
                uvc: dev.parsed_uvc.clone(),
            });
        }
    }
    out
}

/// Resolves a `(vid, pid, iface_num)` grant to a unique live mediated USB `instance_id`.
///
/// Returns `Ok(None)` when absent, `Ok(Some(id))` when uniquely identified, and fails closed
/// with an error when multiple identical matching devices are simultaneously attached.
pub fn resolve_unique_generic_usb(
    vid: u16,
    pid: u16,
    iface_num: u8,
) -> Result<Option<u64>, alloc::string::String> {
    let mut matches = [0u64; 2];
    let mut count = 0usize;
    'outer: for ctrl in xhci_controllers() {
        for dev in ctrl.generic_usb_devices.iter().flatten() {
            if dev.vendor_id == vid
                && dev.product_id == pid
                && dev.interfaces.iter().any(|i| i.iface_num == iface_num)
            {
                matches[count] = dev.instance_id;
                count += 1;
                if count == matches.len() {
                    break 'outer;
                }
            }
        }
    }
    if count < matches.len() {
        for dev in UVC_REPLAY_DEVICES.lock().iter() {
            if dev.connected
                && dev.vendor_id == vid
                && dev.product_id == pid
                && dev.parsed_uvc.vs_interface == iface_num
            {
                matches[count] = dev.instance_id;
                count += 1;
                if count == matches.len() {
                    break;
                }
            }
        }
    }
    resolve_unique_usb_instance(matches[..count].iter().copied())
        .map_err(alloc::string::String::from)
}

/// Returns the mediated [`UsbInterfaceDesc`] for a pinned live `(instance_id, iface_num)`.
pub fn generic_usb_desc(instance_id: u64, iface_num: u8) -> Option<UsbInterfaceDesc> {
    for ctrl in xhci_controllers() {
        for dev in ctrl.generic_usb_devices.iter().flatten() {
            if dev.instance_id == instance_id {
                let device_interface_count = dev.total_alt0_ifaces;
                if let Some(iface) = dev.interfaces.iter().find(|i| i.iface_num == iface_num) {
                    let ep_count = iface.endpoints.iter().flatten().count();
                    let mut endpoints = Vec::with_capacity(ep_count);
                    for ep in iface.endpoints.iter().flatten() {
                        endpoints.push(ep.descriptor());
                    }
                    return Some(UsbInterfaceDesc {
                        vendor_id: dev.vendor_id,
                        product_id: dev.product_id,
                        interface: iface.iface_num,
                        class: iface.class,
                        subclass: iface.subclass,
                        protocol: iface.protocol,
                        speed: dev.speed,
                        device_interface_count,
                        endpoints,
                    });
                }
            }
        }
    }
    for dev in UVC_REPLAY_DEVICES.lock().iter() {
        if dev.instance_id == instance_id {
            return dev.desc_for_iface(iface_num).ok();
        }
    }
    None
}

fn with_generic_usb<R>(
    instance_id: u64,
    iface_num: u8,
    f: impl FnOnce(&mut XhciController, &mut GenericUsbDevice) -> Result<R, i64>,
) -> Result<R, i64> {
    for ctrl in xhci_controllers_mut().iter_mut() {
        let pos = ctrl.generic_usb_devices.iter().position(|slot| {
            slot.as_ref().is_some_and(|d| {
                d.instance_id == instance_id
                    && d.interfaces.iter().any(|i| i.iface_num == iface_num)
            })
        });
        if let Some(idx) = pos
            && let Some(mut dev) = ctrl.generic_usb_devices[idx].take()
        {
            let res = f(ctrl, &mut dev);
            ctrl.generic_usb_devices[idx] = Some(dev);
            return res;
        }
    }
    Err(ENOENT)
}

/// Executes a scope-validated mediated EP0 control transfer on a pinned nonessential USB device.
pub fn generic_usb_control(
    instance_id: u64,
    iface_num: u8,
    setup: [u8; 8],
    data_out: &[u8],
    data_in: &mut [u8],
    timeout_ms: u64,
) -> Result<usize, i64> {
    let hw = with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_control_op(dev, iface_num, setup, data_out, data_in, timeout_ms)
    });
    if hw != Err(ENOENT) {
        return hw;
    }
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(dev) = slots.iter_mut().find(|d| d.instance_id == instance_id) {
        return dev.control_for_iface(iface_num, setup, data_out, data_in);
    }
    Err(ENOENT)
}

/// Executes a mediated Bulk OUT transfer on an endpoint belonging to a pinned `(instance_id, iface)`.
pub fn generic_usb_bulk_out(
    instance_id: u64,
    iface_num: u8,
    ep_addr: u8,
    data: &[u8],
    timeout_ms: u64,
) -> Result<usize, i64> {
    with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_bulk_out_op(dev, iface_num, ep_addr, data, timeout_ms)
    })
}

/// Executes a mediated Bulk IN transfer on an endpoint belonging to a pinned `(instance_id, iface)`.
pub fn generic_usb_bulk_in(
    instance_id: u64,
    iface_num: u8,
    ep_addr: u8,
    dst: &mut [u8],
    timeout_ms: u64,
) -> Result<usize, i64> {
    let hw = with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_bulk_in_op(dev, iface_num, ep_addr, dst, timeout_ms)
    });
    if hw != Err(ENOENT) {
        return hw;
    }
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(dev) = slots.iter_mut().find(|d| d.instance_id == instance_id) {
        return dev.bulk_in_for_iface(iface_num, ep_addr, dst);
    }
    Err(ENOENT)
}

/// Resets and clears halt state on a Bulk endpoint belonging to a pinned `(instance_id, iface)`.
pub fn generic_usb_reset_ep(instance_id: u64, iface_num: u8, ep_addr: u8) -> Result<(), i64> {
    let hw = with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_reset_ep_op(dev, iface_num, ep_addr)
    });
    if hw != Err(ENOENT) {
        return hw;
    }
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(dev) = slots.iter_mut().find(|d| d.instance_id == instance_id) {
        return dev.reset_ep_for_iface(iface_num, ep_addr);
    }
    Err(ENOENT)
}

/// Stops any in-flight Bulk IN TRBs and clears buffered RX bytes on a pinned `(instance_id, iface)`
/// when an isolated Ring-3 driver exits, faults, or is cancelled.
pub fn generic_usb_quiesce_interface(instance_id: u64, iface_num: u8) {
    if with_generic_usb(instance_id, iface_num, |ctrl, dev| {
        ctrl.generic_usb_quiesce_iface_op(dev, iface_num);
        Ok(())
    })
    .is_ok()
    {
        return;
    }
    let mut slots = UVC_REPLAY_DEVICES.lock();
    if let Some(dev) = slots.iter_mut().find(|d| d.instance_id == instance_id) {
        dev.quiesce_endpoint();
    }
}
