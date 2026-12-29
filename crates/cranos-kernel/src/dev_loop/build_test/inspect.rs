use alloc::string::String;

use cranos_runtime::dev_loop::{DevCaller, DevOp, NewReceipt};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    DevHardwareInspectHeader, DevMediatedUsbView, DevPciDeviceView, DevUsbDeviceView,
    write_dev_hardware_inspect_json_into,
};
use cranos_runtime::tools_script_mload_hotpath::write_hardware_inspect_detail_into;

use crate::boot_slots;
use crate::cpu;
use crate::driver_host;
use crate::pci;
use crate::xhci;

use super::super::store::commit_new_receipt;

pub(in crate::dev_loop) fn handle_hardware_inspect(
    caller: DevCaller,
) -> Result<String, (u16, String)> {
    let pci_list = pci::devices();
    let usb_list = xhci::list_devices();
    let generic_list = xhci::generic_usb_devices();
    let iommu_hw = driver_host::iommu_hw_present();
    let iommu_iso = driver_host::iommu_pci_isolatable();
    let active_slot = boot_slots::active_slot_label();
    let mut detail = String::with_capacity(80 + active_slot.len());
    write_hardware_inspect_detail_into(
        &mut detail,
        pci_list.len(),
        usb_list.len(),
        generic_list.len(),
        iommu_iso,
        active_slot,
    );
    let receipt_id = commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::HardwareInspect,
        caller,
        ok: true,
        policy_denied: false,
        subject: "hardware",
        input_sha256: None,
        artifact_sha256: None,
        parent_receipt_id: None,
        detail: &detail,
    })?;
    let mut out = String::new();
    write_dev_hardware_inspect_json_into(
        &mut out,
        &DevHardwareInspectHeader {
            receipt_id,
            iommu_hw_present: iommu_hw,
            iommu_pci_isolatable: iommu_iso,
            active_boot_slot: active_slot,
        },
        pci_list.iter().map(|d| DevPciDeviceView {
            bus: d.bus,
            dev: d.dev,
            func: d.func,
            vendor: d.vendor,
            device: d.device,
            class: d.class,
            subclass: d.subclass,
            prog_if: d.prog_if,
            class_name: d.class_name(),
        }),
        usb_list.iter().map(|u| DevUsbDeviceView {
            vendor: u.vendor,
            product: u.product,
            port: u.port,
            speed: u.speed,
            dev_class: u.dev_class,
            dev_subclass: u.dev_subclass,
            dev_proto: u.dev_proto,
        }),
        generic_list.iter().map(|g| DevMediatedUsbView {
            instance_id: g.instance_id,
            vendor_id: g.vendor_id,
            product_id: g.product_id,
            interface: g.interface,
            class: g.class,
            subclass: g.subclass,
            protocol: g.protocol,
        }),
    );
    Ok(out)
}
