use alloc::borrow::Cow;
use alloc::string::String;

use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_acpi_found_display_into, write_acpi_missing_into, write_pci_bdf_display_into,
    write_pci_list_display_into, write_prefixed_str_into, write_tool_u64_suffix_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    UsbDiskLineView, write_error_prefixed_into, write_usb_disk_line_into,
};
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::tool_json_hotpath::{
    extract_json_str_cow, parse_hex16_trimmed, parse_subsys_hex,
};
use cranos_runtime::tools_script_mload_hotpath::{
    write_hex_dump_rows_into, write_pci_device_line_into, write_usb_device_line_into,
    write_usb_endpoints_line_into, write_usb_interfaces_line_into,
};

use crate::ring0;
use crate::tools::schema::{
    ToolOutcome, extract_json_bool, extract_json_u64, extract_json_usize, outcome_arg_ok,
    outcome_pair, outcome_with_display,
};

pub(super) fn gpu_info(resolved: String) -> ToolOutcome {
    let report = ring0::gpu_report();
    let count = ring0::gpu_devices().len() as u64;
    outcome_with_display(resolved, report, 44, |display| {
        write_tool_u64_suffix_into(display, "gpu_info", "", count, " GPU(s) probed");
    })
}

pub(super) fn pci_list(resolved: String, json_payload: &str) -> ToolOutcome {
    if let Some(bdf) = extract_json_str_cow(json_payload, "bdf").filter(|s| !s.trim().is_empty()) {
        return match crate::hwids::inspect_pci_bdf(&bdf) {
            Ok(report) => outcome_with_display(resolved, report, 32 + bdf.len(), |display| {
                write_pci_bdf_display_into(display, bdf.trim(), true);
            }),
            Err(err) => outcome_pair(resolved, 32 + bdf.len(), 8 + err.len(), |display, body| {
                write_pci_bdf_display_into(display, bdf.trim(), false);
                write_error_prefixed_into(body, &err);
            }),
        };
    }
    let show_all = extract_json_bool(json_payload, "all").unwrap_or(false);
    let devs = crate::pci::devices();
    let filtered_len = devs.iter().filter(|d| show_all || d.class != 0x06).count();
    let db_src = crate::hwids::pci_db_source()
        .unwrap_or_else(|| String::from("none (place pci.ids in /cranos/refs/pci.ids)"));
    let mut out = String::with_capacity(64 + db_src.len() + filtered_len.min(48) * 76);
    out.push_str("PCI/PCIe (");
    push_u64_dec(&mut out, filtered_len as u64);
    out.push('/');
    push_u64_dec(&mut out, devs.len() as u64);
    out.push_str(" shown, db: ");
    out.push_str(&db_src);
    out.push_str("):\n");
    for d in devs.iter().filter(|d| show_all || d.class != 0x06).take(48) {
        let hdr = ((crate::ring0::pci_read32(d.bus, d.dev, d.func, 0x0C) >> 16) & 0x7F) as u8;
        let subsys = if hdr == 0 {
            let s = crate::ring0::pci_read32(d.bus, d.dev, d.func, 0x2C);
            Some(((s & 0xFFFF) as u16, (s >> 16) as u16))
        } else {
            None
        };
        let label = crate::hwids::lookup_pci(d.vendor, d.device, subsys);
        let cls_owned = crate::hwids::lookup_pci_class(d.class, d.subclass);
        let cls = cls_owned.as_deref().unwrap_or(d.class_name());
        write_pci_device_line_into(
            &mut out,
            d.bus,
            d.dev,
            d.func,
            d.vendor,
            d.device,
            label.as_deref(),
            cls,
            d.bar0,
        );
    }
    outcome_with_display(resolved, out, 44, |display| {
        write_pci_list_display_into(display, filtered_len.min(48), devs.len());
    })
}

pub(super) fn usb_list(resolved: String) -> ToolOutcome {
    let devs = crate::xhci::list_devices();
    let db_src = crate::hwids::usb_db_source()
        .unwrap_or_else(|| String::from("none (place usb.ids in /cranos/refs/usb.ids)"));
    let mut out = String::with_capacity(80 + db_src.len() + devs.len() * 192);
    out.push_str("USB (");
    push_u64_dec(&mut out, devs.len() as u64);
    out.push_str(" device(s) across ");
    push_u64_dec(&mut out, crate::xhci::controller_count() as u64);
    out.push_str(" xHCI controller(s), db: ");
    out.push_str(&db_src);
    out.push_str("):\n");
    let mut iface_scratch = String::new();
    for d in &devs {
        let port_str = crate::xhci::format_port(d.port, d.route);
        let name = crate::hwids::lookup_usb(d.vendor, d.product);
        let dcls = crate::hwids::lookup_usb_class(d.dev_class, d.dev_subclass);
        write_usb_device_line_into(
            &mut out,
            d.controller_pci.0,
            d.controller_pci.1,
            d.controller_pci.2,
            &port_str,
            d.speed,
            d.bcd_usb,
            d.vendor,
            d.product,
            name.as_deref(),
            dcls.as_deref(),
            d.dev_class,
            d.dev_subclass,
            d.dev_proto,
        );
        write_usb_interfaces_line_into(
            &mut out,
            &d.interfaces,
            |c, s, dst| {
                if let Some(t) = crate::hwids::lookup_usb_class(c, s) {
                    dst.push_str(&t);
                    true
                } else {
                    false
                }
            },
            &mut iface_scratch,
        );
        write_usb_endpoints_line_into(&mut out, &d.endpoints);
    }
    let hid_lines = crate::xhci::hid_status_lines();
    if !hid_lines.is_empty() {
        out.push_str("HID rings:\n");
        for line in hid_lines {
            out.push_str(&line);
            out.push('\n');
        }
    }
    if crate::xhci::attached_count() > 0 {
        out.push_str("USB disks:\n");
        for ui in 0..crate::xhci::disk_count() {
            if let Some(d) = crate::xhci::disk_info(ui) {
                let gib =
                    d.total_sectors.saturating_mul(d.sector_size as u64) / (1024 * 1024 * 1024);
                let port_str = crate::xhci::format_port(d.port, d.route);
                write_usb_disk_line_into(
                    &mut out,
                    &UsbDiskLineView {
                        idx: ui,
                        bus: d.controller_pci.0,
                        dev: d.controller_pci.1,
                        func: d.controller_pci.2,
                        port: &port_str,
                        vendor_product: &d.vendor_product,
                        gib,
                        total_sectors: d.total_sectors,
                        sector_size: d.sector_size as u32,
                    },
                );
            }
        }
    }
    let count = devs.len() as u64;
    outcome_with_display(resolved, out, 44, |display| {
        write_tool_u64_suffix_into(display, "usb_list", "", count, " USB device(s)");
    })
}

pub(super) fn adb_status(resolved: String) -> ToolOutcome {
    let status = crate::adb::status_json();
    ToolOutcome::plain(resolved, String::from("[tool adb_status -> ok]"), status)
}

pub(super) fn adb_shell(resolved: String, json_payload: &str) -> ToolOutcome {
    let timeout_ms = extract_json_u64(json_payload, "timeout_ms")
        .unwrap_or(15_000)
        .clamp(500, 120_000);
    let res = if let Some(args) =
        extract_json_str_cow(json_payload, "args").filter(|s| !s.trim().is_empty())
    {
        crate::adb::exec_cli(args.trim())
    } else if let Some(cmd) =
        extract_json_str_cow(json_payload, "cmd").filter(|s| !s.trim().is_empty())
    {
        crate::adb::shell(cmd.trim(), timeout_ms)
    } else {
        Err(String::from("provide `cmd` or `args`"))
    };
    match res {
        Ok(out) => {
            let len = out.len() as u64;
            outcome_with_display(resolved, out, 44, |display| {
                write_tool_u64_suffix_into(display, "adb_shell", "", len, " bytes");
            })
        }
        Err(err) => {
            let mut body = String::with_capacity(11 + err.len());
            write_prefixed_str_into(&mut body, "ADB error: ", &err);
            ToolOutcome::plain(resolved, String::from("[tool adb_shell -> error]"), body)
        }
    }
}

pub(super) fn acpi_tables(resolved: String, json_payload: &str) -> ToolOutcome {
    if let Some(sig) = extract_json_str_cow(json_payload, "sig").filter(|s| s.trim().len() == 4) {
        let s = sig.trim().as_bytes();
        let tag = [s[0], s[1], s[2], s[3]];
        let index = extract_json_usize(json_payload, "index").unwrap_or(0);
        let offset = extract_json_usize(json_payload, "offset").unwrap_or(0);
        return match crate::acpi::find_table_bytes_nth(&tag, index) {
            Some(bytes) => {
                let start = offset.min(bytes.len());
                let end = start.saturating_add(2048).min(bytes.len());
                let span = end.saturating_sub(start);
                let rows = span.div_ceil(16);
                let mut out = String::with_capacity(64 + rows * 56);
                out.push_str("ACPI '");
                out.push_str(sig.trim());
                out.push_str("'[");
                push_u64_dec(&mut out, index as u64);
                out.push_str("] (");
                push_u64_dec(&mut out, bytes.len() as u64);
                out.push_str(" bytes, showing ");
                push_u64_dec(&mut out, start as u64);
                out.push_str("..");
                push_u64_dec(&mut out, end as u64);
                out.push_str("):\n");
                write_hex_dump_rows_into(&mut out, &bytes[start..end], start);
                outcome_with_display(resolved, out, 56, |display| {
                    write_acpi_found_display_into(display, sig.trim(), index, bytes.len());
                })
            }
            None => outcome_pair(resolved, 44, 44, |display, body| {
                write_acpi_missing_into(display, body, sig.trim());
            }),
        };
    }
    let report = crate::acpi::audit_tables_report();
    ToolOutcome::plain(resolved, String::from("[tool acpi_tables -> ok]"), report)
}

pub(super) fn hw_lookup(resolved: String, json_payload: &str) -> ToolOutcome {
    let bus = extract_json_str_cow(json_payload, "bus").unwrap_or(Cow::Borrowed("pci"));
    let vendor = extract_json_str_cow(json_payload, "vendor")
        .as_deref()
        .and_then(parse_hex16_trimmed);
    let device = extract_json_str_cow(json_payload, "device")
        .as_deref()
        .and_then(parse_hex16_trimmed);
    let subsys = extract_json_str_cow(json_payload, "subsys")
        .as_deref()
        .and_then(parse_subsys_hex);
    let query = extract_json_str_cow(json_payload, "query");
    let limit = extract_json_usize(json_payload, "limit").unwrap_or(15);
    let text = crate::hwids::query_ids(&bus, vendor, device, subsys, query.as_deref(), limit);
    outcome_arg_ok(resolved, "hw_lookup", &bus, text)
}
