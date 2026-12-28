use alloc::{string::String, vec::Vec};

use cranos_runtime::driver_sdk::{DRIVER_ABI_VERSION, DeviceMatch};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    encode_hex32_lower_stack, format_prefixed_debug,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    driver_camera_matches_usb_interface, driver_status_json_capacity,
};
use cranos_runtime::ui_apps_drvhost_hotpath::{
    BootRestoredDriverJsonView, CameraDriverJsonView, DriverJobDoneView, DriverStatusHeaderView,
    InstalledDriverJsonView, UsbInterfaceDeviceJsonView, push_boot_restored_json_into,
    push_camera_driver_json_into, push_driver_receipt_json_into, push_installed_driver_json_into,
    push_sim_device_json_into, push_usb_hid_device_json_into, push_usb_interface_device_json_into,
    push_uvc_camera_json_into, write_camera_status_header_into, write_driver_job_done_json_into,
    write_driver_job_running_json_into, write_driver_job_unknown_json_into,
    write_driver_status_footer_into, write_driver_status_header_into,
};

use crate::process::{self};
use crate::xhci;

use super::state::*;

pub fn job_status_json(id: u64) -> String {
    let slot = driver_slot();
    let Some(ticket) = slot.lookup(id) else {
        let mut out = String::with_capacity(96);
        write_driver_job_unknown_json_into(&mut out, process::allocated());
        return out;
    };
    let Some(report) = ticket.result() else {
        let mut out = String::with_capacity(112);
        write_driver_job_running_json_into(
            &mut out,
            id,
            slot.polls,
            slot.longest_ns / 1000,
            process::allocated(),
        );
        return out;
    };
    let mut out = String::with_capacity(
        768 + report.name.len()
            + report.elf_sha256.len()
            + report.stdout.len()
            + report.stderr.len()
            + report.error.as_deref().map_or(0, str::len),
    );
    write_driver_job_done_json_into(
        &mut out,
        &DriverJobDoneView {
            id,
            cancelled: report.cancelled,
            passed: report.passed,
            name: &report.name,
            revision: report.revision,
            elf_sha256: &report.elf_sha256,
            exit_code: report.exit_code,
            fault_vector: report.fault_vector,
            fault_rip: report.fault_rip,
            granted_ops: report.granted_ops,
            unauthorized_attempts: report.unauthorized_attempts,
            total_revoked: report.total_revoked,
            active_grants_after: report.active_grants_after,
            leaked_bytes: report.leaked_bytes,
            fault_rounds_completed: report.fault_rounds_completed,
            crash_recoveries: report.crash_recoveries,
            sim_resets: report.sim_resets,
            iommu_had_domain: report.iommu_had_domain,
            iommu_evt_count: report.iommu_evt_count,
            iommu_io_page_fault: report.iommu_io_page_fault,
            iommu_quarantined: report.iommu_quarantined,
            iommu_ram_reusable: report.iommu_ram_reusable,
            iommu_cmd_restored: report.iommu_cmd_restored,
            iommu_flr_attempted: report.iommu_flr_attempted,
            iommu_flr_ok: report.iommu_flr_ok,
            stdout: &report.stdout,
            stderr: &report.stderr,
            error: report.error.as_deref(),
            cpu_ns: report.cpu_ns,
            syscalls: report.syscalls,
            peak_bytes: report.peak_bytes,
            allocated_bytes: process::allocated(),
        },
    );
    out
}

pub fn receipts_json() -> String {
    let host = HOST.lock();
    let receipts = host.registry.receipts();
    let mut out = String::with_capacity(32 + receipts.len() * 192);
    out.push_str("{\"ok\":true,\"receipts\":[");
    for (i, r) in receipts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_driver_receipt_json_into(&mut out, r);
    }
    out.push_str("]}\n");
    out
}

pub fn status_json() -> String {
    let slot = driver_slot();
    let busy = slot.busy();
    let running_id = slot.running_id();
    drop(slot);
    let mut services_json = String::with_capacity(256);
    let (services_running, service_autostart_pending) =
        crate::driver_service::status_snapshot_into(&mut services_json);
    let usb_hids = xhci::generic_hid_devices();
    let usb_interfaces = xhci::generic_usb_devices();
    let iommu_hw = iommu_hw_present();
    let iommu_iso = iommu_pci_isolatable();
    let iommu_dom = iommu_driver_domain_active();
    let allocated_bytes = process::allocated();

    let mut host = HOST.lock();
    host.ensure_default_sim();
    let hid_queue_len = host.hid_queue.len();
    let hid_queue_dropped = host.hid_queue.dropped;
    let autostart_pending = host.boot_probe_queue.len();
    let receipts_count = host.registry.receipts().len();
    let store_generation = host.registry.generation();
    let active_bank = host.active_bank;

    let mut out = String::with_capacity(driver_status_json_capacity(
        services_json.len(),
        host.sim_devices.len(),
        usb_hids.len(),
        usb_interfaces.len(),
        host.registry.iter_installed().count(),
        host.boot_restored.len(),
    ));
    write_driver_status_header_into(
        &mut out,
        &DriverStatusHeaderView {
            abi_version: DRIVER_ABI_VERSION,
            iommu_hw_present: iommu_hw,
            iommu_pci_isolatable: iommu_iso,
            iommu_driver_domain_active: iommu_dom,
            busy,
            running_id,
            autostart_pending,
            service_autostart_pending,
            services_running,
            allocated_bytes,
            store_generation,
            active_bank,
            hid_queue_len,
            hid_queue_dropped,
        },
    );
    for (i, d) in host.sim_devices.values().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_sim_device_json_into(
            &mut out,
            d.device_id,
            d.fault_mode(),
            d.resets,
            d.reads,
            d.writes,
        );
    }
    out.push_str("],\"usb_hid_devices\":[");
    for (i, &(vid, pid, iface, events)) in usb_hids.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_usb_hid_device_json_into(&mut out, vid, pid, iface, events);
    }
    out.push_str("],\"usb_interface_devices\":[");
    for (i, u) in usb_interfaces.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_usb_interface_device_json_into(
            &mut out,
            &UsbInterfaceDeviceJsonView {
                instance_id: u.instance_id,
                vendor_id: u.vendor_id,
                product_id: u.product_id,
                interface: u.interface,
                class: u.class,
                subclass: u.subclass,
                protocol: u.protocol,
                speed: u.speed,
                device_interface_count: u.device_interface_count,
                endpoints: &u.endpoints,
            },
        );
    }
    out.push_str("],\"installed\":[");
    for (i, (cur, prev)) in host.registry.iter_installed().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_installed_driver_json_into(
            &mut out,
            &InstalledDriverJsonView {
                name: &cur.name,
                revision: cur.revision,
                previous_revision: prev.map(|p| p.revision),
                launch_mode: cur.launch_mode.as_str(),
                device: cur.device,
                elf_sha256: &cur.elf_sha256,
                source_sha256: cur.source_sha256.as_ref(),
            },
        );
    }
    out.push_str("],\"services\":[");
    out.push_str(&services_json);
    out.push_str("],\"boot_restored\":[");
    let mut boot_sha_stack = [0u8; 64];
    for (i, b) in host.boot_restored.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let elf_sha256 = encode_hex32_lower_stack(&b.elf_sha256, &mut boot_sha_stack);
        push_boot_restored_json_into(
            &mut out,
            &BootRestoredDriverJsonView {
                name: &b.name,
                revision: b.revision,
                elf_sha256,
                ok: b.ok,
                exit_code: b.exit_code,
                fault_vector: b.fault_vector,
                granted_ops: b.granted_ops,
                active_grants_after: b.active_grants_after,
                detail: &b.detail,
            },
        );
    }
    drop(host);
    write_driver_status_footer_into(&mut out, receipts_count);
    out
}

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

pub(super) fn decode_uvc_replay_body(
    body: &str,
) -> Result<cranos_runtime::usb_uvc::UvcReplayRecording, String> {
    let hex = cranos_runtime::tool_json_hotpath::extract_json_str_cow(body, "recording_hex")
        .ok_or_else(|| String::from("missing 'recording_hex' string field"))?;
    let mut raw = Vec::new();
    cranos_runtime::driver_service::decode_hex_bytes_into(
        &hex,
        cranos_runtime::usb_uvc::UVC_REPLAY_MAX_BYTES,
        &mut raw,
    )?;
    cranos_runtime::usb_uvc::UvcReplayRecording::decode(&raw)
        .map_err(|e| format_prefixed_debug("invalid CRNUVC01 recording: ", &e))
}

pub(super) fn push_u64_dec(out: &mut String, mut value: u64) {
    let mut buf = [0u8; 20];
    let mut idx = buf.len();
    if value == 0 {
        out.push('0');
        return;
    }
    while value > 0 {
        idx -= 1;
        buf[idx] = b'0' + (value % 10) as u8;
        value /= 10;
    }
    if let Ok(s) = core::str::from_utf8(&buf[idx..]) {
        out.push_str(s);
    }
}

pub(super) fn format_uvc_replay_summary(summary: (u64, u16, u16, u8, usize)) -> String {
    let (instance_id, vid, pid, vs_iface, steps) = summary;
    let mut out = String::with_capacity(128);
    out.push_str("{\"ok\":true,\"instance_id\":");
    push_u64_dec(&mut out, instance_id);
    out.push_str(",\"vendor_id\":");
    push_u64_dec(&mut out, u64::from(vid));
    out.push_str(",\"product_id\":");
    push_u64_dec(&mut out, u64::from(pid));
    out.push_str(",\"vs_interface\":");
    push_u64_dec(&mut out, u64::from(vs_iface));
    out.push_str(",\"steps\":");
    push_u64_dec(&mut out, steps as u64);
    out.push_str("}\n");
    out
}

/// Attaches a CRC32-verified `CRNUVC01` recorded-transfer UVC replay camera behind trusted `xhci`.
pub fn camera_replay_attach_json(body: &str) -> Result<String, String> {
    let rec = decode_uvc_replay_body(body)?;
    xhci::attach_uvc_replay(rec).map(format_uvc_replay_summary)
}

/// Injects a mid-stream USB disconnect on an attached `CRNUVC01` replay camera.
pub fn camera_replay_disconnect_json(body: &str) -> Result<String, String> {
    let id = cranos_runtime::tool_json_hotpath::extract_json_u64(body, "instance_id");
    let disc_id = xhci::disconnect_uvc_replay(id)?;
    let mut out = String::with_capacity(64);
    out.push_str("{\"ok\":true,\"disconnected_instance_id\":");
    push_u64_dec(&mut out, disc_id);
    out.push_str("}\n");
    Ok(out)
}

/// Reconnects a `CRNUVC01` replay camera on a fresh monotonic `instance_id` with fresh steps.
pub fn camera_replay_reconnect_json(body: &str) -> Result<String, String> {
    let rec = decode_uvc_replay_body(body)?;
    xhci::reconnect_uvc_replay(rec).map(format_uvc_replay_summary)
}

/// Detaches all `CRNUVC01` replay cameras behind trusted `xhci`.
pub fn camera_replay_detach_json() -> String {
    let count = xhci::detach_uvc_replay_all();
    let mut out = String::with_capacity(48);
    out.push_str("{\"ok\":true,\"detached\":");
    push_u64_dec(&mut out, count as u64);
    out.push_str("}\n");
    out
}
