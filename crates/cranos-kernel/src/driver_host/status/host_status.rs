use alloc::string::String;

use cranos_runtime::driver_sdk::DRIVER_ABI_VERSION;
use cranos_runtime::kernel_driver_build_intents_hotpath::encode_hex32_lower_stack;
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::driver_status_json_capacity;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    BootRestoredDriverJsonView, DriverStatusHeaderView, InstalledDriverJsonView,
    UsbInterfaceDeviceJsonView, push_boot_restored_json_into, push_installed_driver_json_into,
    push_sim_device_json_into, push_usb_hid_device_json_into, push_usb_interface_device_json_into,
    write_driver_status_footer_into, write_driver_status_header_into,
};

use crate::driver_host::state::{
    HOST, driver_slot, iommu_driver_domain_active, iommu_hw_present, iommu_pci_isolatable,
};
use crate::{process, xhci};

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
