//! Kernel-mediated USB serial registry (`CDC-ACM`, `FTDI`, `CP210x`) behind trusted xHCI.
//!
//! Discovers serial devices from `xhci::generic_usb_devices()`, validates configuration descriptors
//! once via mediated EP0 `GET_DESCRIPTOR(CONFIGURATION)` when attached, manages bounded RX/TX ring
//! leases with zero-leak detach cleanup, and serves `/drivers/serial/status` and
//! `/drivers/serial/selftest`.

use alloc::{string::String, vec::Vec};

use cranos_runtime::driver_sdk::{USB_MAX_CONTROL_LEN, UsbInterfaceDesc};
use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    StackU64Set, write_json_error_debug_strict_into,
};
use cranos_runtime::kernel_io_drivers_hotpath::{
    UsbSerialDeviceView, UsbSerialLeasePoolView, UsbSerialLeaseView,
    write_usb_serial_selftest_json_into, write_usb_serial_status_json_into,
};
use cranos_runtime::usb_serial::{
    LineCoding, SERIAL_DEFAULT_LEASE_SLOTS, SERIAL_DEFAULT_RING_BYTES, SERIAL_DESC_CONFIG,
    SERIAL_MAX_CONFIG_BYTES, SERIAL_MAX_LEASE_SLOTS, SerialLeaseId, SerialLeasePool,
    SerialSelftestReport, UsbSerialPortDesc, discover_serial_ports_from_interfaces,
    parse_usb_serial_config, run_serial_selftest,
};

use crate::sync::SpinMutex;
use crate::{kprintln, xhci};

const KERNEL_SERIAL_DRIVER_ID: u64 = 1;
const KERNEL_SERIAL_CLIENT_ID: u64 = 1;

#[derive(Clone, Debug)]
struct BoundSerialPort {
    instance_id: u64,
    vendor_id: u16,
    product_id: u16,
    speed: u8,
    port: UsbSerialPortDesc,
    line_coding: LineCoding,
    lease_id: Option<SerialLeaseId>,
}

struct SerialKernelState {
    inspected_instances: Vec<u64>,
    bindings: Vec<BoundSerialPort>,
    leases: SerialLeasePool,
    last_selftest: Option<SerialSelftestReport>,
}

impl SerialKernelState {
    fn new() -> Self {
        Self {
            inspected_instances: Vec::new(),
            bindings: Vec::new(),
            leases: SerialLeasePool::new(SERIAL_DEFAULT_LEASE_SLOTS)
                .expect("default serial lease slot count must be valid"),
            last_selftest: None,
        }
    }
}

static SERIAL_STATE: SpinMutex<Option<SerialKernelState>> = SpinMutex::new(None);

const SERIAL_CONFIG_STACK_CAP: usize = if SERIAL_MAX_CONFIG_BYTES < USB_MAX_CONTROL_LEN {
    SERIAL_MAX_CONFIG_BYTES
} else {
    USB_MAX_CONTROL_LEN
};

fn fetch_config_descriptor_via_xhci(
    instance_id: u64,
    iface: u8,
    cfg_buf: &mut [u8; SERIAL_CONFIG_STACK_CAP],
) -> Option<usize> {
    let mut hdr = [0u8; 9];
    let hdr_setup = [0x80, 6, 0, SERIAL_DESC_CONFIG, 0, 0, 9, 0];
    let got_hdr =
        xhci::generic_usb_control(instance_id, iface, hdr_setup, &[], &mut hdr, 5).ok()?;
    if got_hdr != 9 || hdr[0] != 9 || hdr[1] != SERIAL_DESC_CONFIG {
        return None;
    }
    let total_len = usize::from(u16::from_le_bytes([hdr[2], hdr[3]]));
    if !(9..=SERIAL_CONFIG_STACK_CAP).contains(&total_len) {
        return None;
    }
    let len_le = (total_len as u16).to_le_bytes();
    let full_setup = [0x80, 6, 0, SERIAL_DESC_CONFIG, 0, 0, len_le[0], len_le[1]];
    let got = xhci::generic_usb_control(
        instance_id,
        iface,
        full_setup,
        &[],
        &mut cfg_buf[..total_len],
        5,
    )
    .ok()?;
    (got == total_len).then_some(total_len)
}

/// Synchronizes kernel serial port bindings and leases against live `xhci::generic_usb_devices()`.
pub fn sync_from_xhci() {
    let generic = xhci::generic_usb_devices();
    if generic.is_empty() {
        let mut guard = SERIAL_STATE.lock();
        let Some(st) = guard.as_mut() else {
            return;
        };
        if st.bindings.is_empty() && st.inspected_instances.is_empty() {
            return;
        }
        let mut detached = StackU64Set::<32>::new();
        for b in st.bindings.drain(..) {
            detached.insert_unique(b.instance_id);
        }
        for id in detached.iter() {
            let revoked = st.leases.revoke_instance(id);
            kprintln!(
                "[usb-serial] Detached instance={} revoked_leases={}",
                id,
                revoked
            );
        }
        st.inspected_instances.clear();
        return;
    }

    let mut grouped: Vec<(u64, u16, u16, u8, Vec<UsbInterfaceDesc>)> =
        Vec::with_capacity(generic.len().min(8));
    for g in generic {
        let desc = UsbInterfaceDesc {
            vendor_id: g.vendor_id,
            product_id: g.product_id,
            interface: g.interface,
            class: g.class,
            subclass: g.subclass,
            protocol: g.protocol,
            speed: g.speed,
            device_interface_count: g.device_interface_count,
            endpoints: g.endpoints,
        };
        if let Some(entry) = grouped.iter_mut().find(|e| e.0 == g.instance_id) {
            entry.4.push(desc);
        } else {
            let mut ifaces = Vec::with_capacity(2);
            ifaces.push(desc);
            grouped.push((g.instance_id, g.vendor_id, g.product_id, g.speed, ifaces));
        }
    }
    if grouped.len() > 1 {
        grouped.sort_unstable_by_key(|e| e.0);
    }

    let candidate_ids: Vec<(u64, u16, u16, u8, Vec<UsbInterfaceDesc>)> = {
        let mut guard = SERIAL_STATE.lock();
        let st = guard.get_or_insert_with(SerialKernelState::new);

        // Unconditionally revoke leases and drop bindings for detached USB instances first.
        let mut detached = StackU64Set::<32>::new();
        st.bindings.retain(|b| {
            let alive = grouped.iter().any(|e| e.0 == b.instance_id);
            if !alive {
                detached.insert_unique(b.instance_id);
            }
            alive
        });
        for id in detached.iter() {
            let revoked = st.leases.revoke_instance(id);
            kprintln!(
                "[usb-serial] Detached instance={} revoked_leases={}",
                id,
                revoked
            );
        }
        st.inspected_instances
            .retain(|id| grouped.iter().any(|e| e.0 == *id));

        grouped.retain(|(id, ..)| !st.inspected_instances.contains(id));
        grouped
    };

    let mut cfg_buf = [0u8; SERIAL_CONFIG_STACK_CAP];
    for (instance_id, vendor_id, product_id, speed, ifaces) in candidate_ids {
        // Avoid issuing EP0 descriptor reads to non-serial USB devices.
        let summary_probe = discover_serial_ports_from_interfaces(vendor_id, product_id, &ifaces);
        let resolved = if summary_probe.is_ok() {
            let first_iface = ifaces[0].interface;
            if let Some(cfg_len) =
                fetch_config_descriptor_via_xhci(instance_id, first_iface, &mut cfg_buf)
            {
                parse_usb_serial_config(vendor_id, product_id, &cfg_buf[..cfg_len])
                    .or(summary_probe)
            } else {
                summary_probe
            }
        } else {
            summary_probe
        };

        let mut guard = SERIAL_STATE.lock();
        let st = guard.get_or_insert_with(SerialKernelState::new);
        if st.inspected_instances.contains(&instance_id) {
            continue;
        }
        st.inspected_instances.push(instance_id);
        if let Ok(cfg) = resolved {
            for port in cfg.ports {
                let coding = LineCoding::default();
                let lease_id = st
                    .leases
                    .open(
                        KERNEL_SERIAL_DRIVER_ID,
                        KERNEL_SERIAL_CLIENT_ID,
                        instance_id,
                        port.data_interface,
                        SERIAL_DEFAULT_RING_BYTES,
                        coding,
                    )
                    .ok();
                kprintln!(
                    "[usb-serial] Bound {} {:04x}:{:04x} instance={} port={} ctrl_if={} data_if={} in={:#04x}({}) out={:#04x}({}) union_verified={}",
                    port.chipset.as_str(),
                    vendor_id,
                    product_id,
                    instance_id,
                    port.port_index,
                    port.control_interface,
                    port.data_interface,
                    port.bulk_in.ep_addr,
                    port.bulk_in.max_packet_size,
                    port.bulk_out.ep_addr,
                    port.bulk_out.max_packet_size,
                    port.union_verified,
                );
                st.bindings.push(BoundSerialPort {
                    instance_id,
                    vendor_id,
                    product_id,
                    speed,
                    port,
                    line_coding: coding,
                    lease_id,
                });
            }
        }
    }
}

/// Returns structured JSON status for attached mediated USB serial bridges (`GET /drivers/serial/status`).
pub fn status_json() -> String {
    sync_from_xhci();
    let mut guard = SERIAL_STATE.lock();
    let st = guard.get_or_insert_with(SerialKernelState::new);
    let pool = UsbSerialLeasePoolView {
        slots: st.leases.capacity(),
        max_slots: SERIAL_MAX_LEASE_SLOTS,
        ring_capacity_bytes: SERIAL_DEFAULT_RING_BYTES,
        active_leases: st.leases.active_leases(),
        active_buffer_bytes: st.leases.active_buffer_bytes(),
        total_opened: st.leases.total_opened(),
        total_released: st.leases.total_released(),
        total_revoked: st.leases.total_revoked(),
    };
    let mut out = String::with_capacity(
        512 + st.bindings.len() * 512 + if st.last_selftest.is_some() { 256 } else { 0 },
    );
    let _ = write_usb_serial_status_json_into(
        &mut out,
        &pool,
        st.bindings.iter().map(|b| {
            let lease = b
                .lease_id
                .and_then(|id| st.leases.info(id).ok())
                .map(|info| UsbSerialLeaseView {
                    id: info.id.0,
                    capacity: info.capacity,
                    rx_len: info.rx_len,
                    tx_len: info.tx_len,
                    tx_bytes: info.tx_bytes,
                    rx_bytes: info.rx_bytes,
                    tx_backpressure: info.tx_backpressure,
                    rx_backpressure: info.rx_backpressure,
                });
            UsbSerialDeviceView {
                instance_id: b.instance_id,
                vendor_id: b.vendor_id,
                product_id: b.product_id,
                speed: b.speed,
                port_index: b.port.port_index,
                chipset: b.port.chipset.as_str(),
                control_interface: b.port.control_interface,
                data_interface: b.port.data_interface,
                device_interface_count: b.port.device_interface_count,
                bulk_in_ep: b.port.bulk_in.ep_addr,
                bulk_in_mps: b.port.bulk_in.max_packet_size,
                bulk_out_ep: b.port.bulk_out.ep_addr,
                bulk_out_mps: b.port.bulk_out.max_packet_size,
                union_verified: b.port.union_verified,
                line_coding: b.line_coding,
                lease,
            }
        }),
        st.last_selftest.as_ref(),
    );
    out
}

/// Runs the bounded mediated USB serial isolation + fault-recovery replay self-test
/// (`POST /drivers/serial/selftest`).
pub fn selftest_json() -> String {
    match run_serial_selftest(1000, 100) {
        Ok(report) => {
            let mut out = String::with_capacity(320);
            let _ = write_usb_serial_selftest_json_into(&mut out, &report);
            let mut guard = SERIAL_STATE.lock();
            let st = guard.get_or_insert_with(SerialKernelState::new);
            st.last_selftest = Some(report);
            out
        }
        Err(err) => {
            let mut out = String::with_capacity(64);
            write_json_error_debug_strict_into(&mut out, &err);
            out
        }
    }
}
