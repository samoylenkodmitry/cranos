use alloc::string::String;

use cranos_runtime::driver_sdk::DeviceMatch;
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::driver_camera_matches_usb_interface;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    CameraDriverJsonView, push_camera_driver_json_into, push_uvc_camera_json_into,
    write_camera_status_header_into,
};

use crate::driver_host::state::HOST;
use crate::xhci;

/// Read-only status snapshot of mediated USB-UVC cameras discovered behind trusted `xhci`,
/// matching isolated Ring-3 `usb_interface` drivers, and camera frame lease pool bounds.
pub fn camera_status_json() -> String {
    let cameras_raw = xhci::generic_uvc_cameras();
    let services_running = crate::driver_service::running_count_snapshot();
    let mut out = String::with_capacity(512 + cameras_raw.len() * 384);
    write_camera_status_header_into(&mut out, services_running);
    for (i, cam) in cameras_raw.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_uvc_camera_json_into(
            &mut out,
            cam.instance_id,
            cam.vendor_id,
            cam.product_id,
            cam.speed,
            &cam.uvc,
        );
    }
    out.push_str("],\"drivers\":[");
    let host = HOST.lock();
    let mut written_drivers = 0usize;
    for (cur, prev) in host.registry.iter_installed() {
        let DeviceMatch::UsbInterface {
            vendor_id,
            product_id,
            interface,
        } = cur.device
        else {
            continue;
        };
        let matched = cameras_raw.iter().any(|c| {
            driver_camera_matches_usb_interface(
                c.vendor_id,
                c.product_id,
                c.uvc.vs_interface,
                c.uvc.vc_interface,
                vendor_id,
                product_id,
                interface,
            )
        });
        if !matched {
            continue;
        }
        if written_drivers > 0 {
            out.push(',');
        }
        written_drivers += 1;
        push_camera_driver_json_into(
            &mut out,
            &CameraDriverJsonView {
                name: &cur.name,
                revision: cur.revision,
                previous_revision: prev.map(|p| p.revision),
                launch_mode: cur.launch_mode.as_str(),
                vendor_id,
                product_id,
                interface,
            },
        );
    }
    drop(host);
    out.push_str("]}\n");
    out
}
