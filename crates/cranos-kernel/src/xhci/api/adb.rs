use super::super::types::{AdbDevice, AdbDeviceInfo, XhciController};
use super::state::{xhci_controllers, xhci_controllers_mut};

/// Returns metadata for the currently attached USB ADB interface, if any.
pub fn adb_info() -> Option<AdbDeviceInfo> {
    for ctrl in xhci_controllers() {
        if let Some(ref adb) = ctrl.adb_device {
            return Some(AdbDeviceInfo {
                controller_pci: ctrl.pci_loc,
                port: adb.port,
                route: adb.route,
                vendor: adb.vendor,
                product: adb.product,
                serial: adb.serial.clone(),
                in_mps: adb.in_mps,
                out_mps: adb.out_mps,
                composite_ncm: adb.composite_ncm,
            });
        }
    }
    None
}

fn with_usb_adb<R>(
    f: impl FnOnce(&mut XhciController, &mut AdbDevice) -> Result<R, String>,
) -> Result<R, String> {
    for ctrl in xhci_controllers_mut().iter_mut() {
        if let Some(mut adb) = ctrl.adb_device.take() {
            let res = f(ctrl, &mut adb);
            ctrl.adb_device = Some(adb);
            return res;
        }
    }
    Err(String::from("no USB ADB device attached"))
}

/// Reads up to `dst.len()` bytes from the attached USB ADB Bulk IN endpoint.
pub fn adb_read(dst: &mut [u8], timeout_ms: u64) -> Result<usize, String> {
    with_usb_adb(|ctrl, adb| ctrl.adb_bulk_in_once(adb, dst, timeout_ms))
}

/// Discards buffered and already-queued USB ADB Bulk IN packets until `quiet_ms` elapses quietly.
pub fn adb_drain_rx(quiet_ms: u64) {
    let _ = with_usb_adb(|ctrl, adb| {
        adb.clear_rx();
        let mut scratch = [0u8; 4096];
        for _ in 0..16 {
            if ctrl.adb_bulk_in_once(adb, &mut scratch, quiet_ms).is_err() {
                break;
            }
        }
        adb.clear_rx();
        Ok(())
    });
}

/// Writes `data` (and an optional USB zero-length packet) to the attached USB ADB Bulk OUT endpoint.
pub fn adb_write(data: &[u8], send_zlp: bool, timeout_ms: u64) -> Result<(), String> {
    with_usb_adb(|ctrl, adb| {
        let mut off = 0usize;
        while off < data.len() {
            let end = (off + 16_384).min(data.len());
            ctrl.adb_bulk_out_chunk(adb, &data[off..end], timeout_ms)?;
            off = end;
        }
        if send_zlp {
            ctrl.adb_bulk_out_chunk(adb, &[], timeout_ms)?;
        }
        Ok(())
    })
}
