use alloc::{string::String, vec::Vec};

use crate::driver_sdk::UsbInterfaceDesc;
use crate::usb_generic::is_reserved_usb_interface;

/// USB interface class and subclass identifiers used by supported serial devices.
pub const USB_CLASS_CDC: u8 = 0x02;
pub const CDC_SUBCLASS_ACM: u8 = 0x02;
pub const USB_CLASS_CDC_DATA: u8 = 0x0A;
pub const USB_CLASS_VENDOR_SPEC: u8 = 0xFF;

/// Standard USB descriptor types used by serial descriptor parsing.
pub const SERIAL_DESC_CONFIG: u8 = 0x02;
pub const SERIAL_DESC_INTERFACE: u8 = 0x04;
pub const SERIAL_DESC_ENDPOINT: u8 = 0x05;
pub const SERIAL_DESC_IAD: u8 = 0x0B;
pub const SERIAL_DESC_CS_INTERFACE: u8 = 0x24;

/// CDC class-specific functional descriptor subtypes.
pub const CDC_FD_HEADER: u8 = 0x00;
pub const CDC_FD_CALL_MGMT: u8 = 0x01;
pub const CDC_FD_ACM: u8 = 0x02;
pub const CDC_FD_UNION: u8 = 0x06;

/// Supported vendor IDs and well-known product IDs for FTDI and Silicon Labs CP210x bridges.
pub const USB_VID_FTDI: u16 = 0x0403;
pub const USB_PID_FTDI_FT232R: u16 = 0x6001;
pub const USB_PID_FTDI_FT2232: u16 = 0x6010;
pub const USB_PID_FTDI_FT4232: u16 = 0x6011;
pub const USB_PID_FTDI_FT232H: u16 = 0x6014;

pub const USB_VID_SILABS: u16 = 0x10C4;
pub const USB_PID_CP2102: u16 = 0xEA60;
pub const USB_PID_CP2105: u16 = 0xEA70;
pub const USB_PID_CP2108: u16 = 0xEA71;

/// Structural resource bounds enforced when parsing USB serial descriptors.
pub const SERIAL_MAX_CONFIG_BYTES: usize = 4096;
pub const SERIAL_MAX_INTERFACES: usize = 16;
pub const SERIAL_MAX_PORTS: usize = 8;
pub const SERIAL_MIN_MPS: u16 = 8;
pub const SERIAL_MAX_MPS: u16 = 512;

/// Identified FTDI bridge hardware generation affecting clock base and divisor encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FtdiVariant {
    Ft232r,
    Ft2232,
    Ft4232,
    Ft232h,
    Generic,
}

impl FtdiVariant {
    /// Classifies an FTDI USB PID cleanly.
    pub const fn from_pid(product_id: u16) -> Self {
        match product_id {
            USB_PID_FTDI_FT232R => Self::Ft232r,
            USB_PID_FTDI_FT2232 => Self::Ft2232,
            USB_PID_FTDI_FT4232 => Self::Ft4232,
            USB_PID_FTDI_FT232H => Self::Ft232h,
            _ => Self::Generic,
        }
    }

    /// Returns `true` when the variant uses the 120 MHz H-series base clock divider.
    pub const fn is_high_speed_clock(self) -> bool {
        matches!(self, Self::Ft232h | Self::Ft4232)
    }

    /// Human-readable variant identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ft232r => "ft232r",
            Self::Ft2232 => "ft2232",
            Self::Ft4232 => "ft4232",
            Self::Ft232h => "ft232h",
            Self::Generic => "ftdi_generic",
        }
    }
}

/// Supported USB serial protocol family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SerialChipset {
    CdcAcm,
    Ftdi(FtdiVariant),
    Cp210x,
}

impl SerialChipset {
    /// Stable lowercase protocol tag used in diagnostics and HTTP JSON status.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CdcAcm => "cdc_acm",
            Self::Ftdi(_) => "ftdi",
            Self::Cp210x => "cp210x",
        }
    }

    /// Number of hardware modem/line status prefix bytes stripped from every Bulk IN packet.
    pub const fn rx_status_prefix_bytes(self) -> usize {
        match self {
            Self::Ftdi(_) => 2,
            Self::CdcAcm | Self::Cp210x => 0,
        }
    }
}

/// Typed fail-closed error returned across serial descriptor parsing, control, I/O, leases, and recovery.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SerialError {
    MalformedDescriptor(&'static str),
    UnsupportedDevice,
    MissingBulkEndpoint,
    InvalidEndpointSize(u16),
    InvalidLineCoding(&'static str),
    WouldBlock,
    TransferTooLarge { len: usize, max: usize },
    InvalidPayload(&'static str),
    DeviceDisconnected,
    TransferStalled,
    TransferTimeout,
    Unauthorized,
    LeasePoolExhausted,
    LeaseRevoked,
    ChannelMismatch,
    WatchdogTimeout,
    DriverFault(String),
}

/// Validated USB serial endpoint descriptor (`mps` strictly within `8..=512`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbSerialEndpoint {
    pub ep_addr: u8,
    pub max_packet_size: u16,
    pub interval: u8,
}

impl UsbSerialEndpoint {
    /// Returns `true` when the endpoint address directs data IN toward the host.
    pub const fn is_in(self) -> bool {
        (self.ep_addr & 0x80) != 0
    }
}

/// One validated bidirectional USB serial channel discovered from USB descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbSerialPortDesc {
    pub port_index: u8,
    pub chipset: SerialChipset,
    pub control_interface: u8,
    pub data_interface: u8,
    pub device_interface_count: u8,
    pub bulk_in: UsbSerialEndpoint,
    pub bulk_out: UsbSerialEndpoint,
    pub interrupt_in: Option<UsbSerialEndpoint>,
    pub acm_capabilities: u8,
    pub union_verified: bool,
}

/// Complete, validated USB serial topology parsed from a configuration descriptor or interface list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsbSerialConfigDescriptor {
    pub vendor_id: u16,
    pub product_id: u16,
    pub total_interfaces: u8,
    pub ports: Vec<UsbSerialPortDesc>,
}

impl UsbSerialConfigDescriptor {
    /// Creates an empty descriptor container suitable for reuse with
    /// [`parse_usb_serial_config_into`] or [`discover_serial_ports_from_interfaces_into`].
    pub const fn empty() -> Self {
        Self {
            vendor_id: 0,
            product_id: 0,
            total_interfaces: 0,
            ports: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct RawIface {
    iface_num: u8,
    class: u8,
    subclass: u8,
    acm_caps: u8,
    call_data_iface: Option<u8>,
    union_master: Option<u8>,
    union_first_slave: Option<u8>,
    bulk_in: Option<UsbSerialEndpoint>,
    bulk_out: Option<UsbSerialEndpoint>,
    interrupt_in: Option<UsbSerialEndpoint>,
}

impl RawIface {
    const fn empty() -> Self {
        Self {
            iface_num: 0,
            class: 0,
            subclass: 0,
            acm_caps: 0,
            call_data_iface: None,
            union_master: None,
            union_first_slave: None,
            bulk_in: None,
            bulk_out: None,
            interrupt_in: None,
        }
    }
}

fn validate_bulk_mps(
    ep_addr: u8,
    raw_mps: u16,
    interval: u8,
) -> Result<UsbSerialEndpoint, SerialError> {
    if (ep_addr & 0x0F) == 0 {
        return Err(SerialError::MalformedDescriptor(
            "endpoint zero in endpoint descriptor",
        ));
    }
    if !(SERIAL_MIN_MPS..=SERIAL_MAX_MPS).contains(&raw_mps) {
        return Err(SerialError::InvalidEndpointSize(raw_mps));
    }
    Ok(UsbSerialEndpoint {
        ep_addr,
        max_packet_size: raw_mps,
        interval,
    })
}

/// Zero-allocation reusable-output variant of [`parse_usb_serial_config`] that populates `out`.
pub fn parse_usb_serial_config_into(
    vendor_id: u16,
    product_id: u16,
    cfg: &[u8],
    out: &mut UsbSerialConfigDescriptor,
) -> Result<(), SerialError> {
    out.ports.clear();
    if vendor_id == 0 || product_id == 0 {
        return Err(SerialError::MalformedDescriptor(
            "zero vendor or product ID",
        ));
    }
    if cfg.len() < 9 || cfg.len() > SERIAL_MAX_CONFIG_BYTES {
        return Err(SerialError::MalformedDescriptor(
            "invalid config descriptor length",
        ));
    }
    if cfg[0] != 9 || cfg[1] != SERIAL_DESC_CONFIG {
        return Err(SerialError::MalformedDescriptor(
            "missing configuration header",
        ));
    }
    let total_len = usize::from(u16::from_le_bytes([cfg[2], cfg[3]]));
    if total_len != cfg.len() {
        return Err(SerialError::MalformedDescriptor("wTotalLength mismatch"));
    }
    let b_num_interfaces = cfg[4];
    if b_num_interfaces == 0 || usize::from(b_num_interfaces) > SERIAL_MAX_INTERFACES {
        return Err(SerialError::MalformedDescriptor(
            "invalid bNumInterfaces in configuration descriptor",
        ));
    }

    let mut ifaces = [RawIface::empty(); SERIAL_MAX_INTERFACES];
    let mut iface_len = 0usize;
    let mut active_idx: Option<usize> = None;
    let mut pos = 0usize;

    while pos < cfg.len() {
        if pos + 2 > cfg.len() {
            return Err(SerialError::MalformedDescriptor(
                "truncated descriptor header",
            ));
        }
        let len = usize::from(cfg[pos]);
        let dtype = cfg[pos + 1];
        if len < 2 || pos + len > cfg.len() {
            return Err(SerialError::MalformedDescriptor(
                "descriptor length out of bounds",
            ));
        }
        let desc = &cfg[pos..pos + len];
        match dtype {
            SERIAL_DESC_INTERFACE => {
                if len < 9 {
                    return Err(SerialError::MalformedDescriptor(
                        "short interface descriptor",
                    ));
                }
                let iface_num = desc[2];
                let alt = desc[3];
                let class = desc[5];
                let subclass = desc[6];
                let protocol = desc[7];
                if is_reserved_usb_interface(class, subclass, protocol) {
                    return Err(SerialError::UnsupportedDevice);
                }
                if alt == 0 {
                    if ifaces[..iface_len].iter().any(|i| i.iface_num == iface_num)
                        || iface_len >= SERIAL_MAX_INTERFACES
                    {
                        return Err(SerialError::MalformedDescriptor(
                            "duplicate or excessive alt-0 interface",
                        ));
                    }
                    ifaces[iface_len] = RawIface {
                        iface_num,
                        class,
                        subclass,
                        ..RawIface::empty()
                    };
                    active_idx = Some(iface_len);
                    iface_len += 1;
                } else {
                    active_idx = None;
                }
            }
            SERIAL_DESC_CS_INTERFACE => {
                if len < 3 {
                    return Err(SerialError::MalformedDescriptor(
                        "short class-specific interface descriptor",
                    ));
                }
                if let Some(ii) = active_idx {
                    let iface = &mut ifaces[ii];
                    if iface.class == USB_CLASS_CDC && iface.subclass == CDC_SUBCLASS_ACM {
                        match desc[2] {
                            CDC_FD_HEADER => {
                                if len < 5 {
                                    return Err(SerialError::MalformedDescriptor(
                                        "short CDC header functional descriptor",
                                    ));
                                }
                            }
                            CDC_FD_CALL_MGMT => {
                                if len < 5 {
                                    return Err(SerialError::MalformedDescriptor(
                                        "short CDC call management descriptor",
                                    ));
                                }
                                iface.call_data_iface = Some(desc[4]);
                            }
                            CDC_FD_ACM => {
                                if len < 4 {
                                    return Err(SerialError::MalformedDescriptor(
                                        "short CDC ACM functional descriptor",
                                    ));
                                }
                                iface.acm_caps = desc[3];
                            }
                            CDC_FD_UNION => {
                                if len < 5 {
                                    return Err(SerialError::MalformedDescriptor(
                                        "short CDC union functional descriptor",
                                    ));
                                }
                                let master = desc[3];
                                if master != iface.iface_num {
                                    return Err(SerialError::MalformedDescriptor(
                                        "CDC union master interface mismatch",
                                    ));
                                }
                                iface.union_master = Some(master);
                                iface.union_first_slave = Some(desc[4]);
                            }
                            _ => {}
                        }
                    }
                }
            }
            SERIAL_DESC_ENDPOINT => {
                if len < 7 {
                    return Err(SerialError::MalformedDescriptor(
                        "short endpoint descriptor",
                    ));
                }
                if let Some(ii) = active_idx {
                    let ep_addr = desc[2];
                    let attrs = desc[3] & 0x03;
                    let mps = u16::from_le_bytes([desc[4], desc[5]]) & 0x7FF;
                    let interval = desc[6];
                    if attrs == 2 {
                        let ep = validate_bulk_mps(ep_addr, mps, interval)?;
                        if ep.is_in() {
                            if ifaces[ii].bulk_in.is_none() {
                                ifaces[ii].bulk_in = Some(ep);
                            }
                        } else if ifaces[ii].bulk_out.is_none() {
                            ifaces[ii].bulk_out = Some(ep);
                        }
                    } else if attrs == 3
                        && (ep_addr & 0x80) != 0
                        && (ep_addr & 0x0F) != 0
                        && ifaces[ii].interrupt_in.is_none()
                    {
                        ifaces[ii].interrupt_in = Some(UsbSerialEndpoint {
                            ep_addr,
                            max_packet_size: mps,
                            interval,
                        });
                    }
                }
            }
            _ => {}
        }
        pos += len;
    }

    if iface_len != usize::from(b_num_interfaces) {
        return Err(SerialError::MalformedDescriptor(
            "bNumInterfaces does not match parsed interfaces",
        ));
    }

    build_ports_from_raw_into(
        vendor_id,
        product_id,
        b_num_interfaces,
        &ifaces[..iface_len],
        out,
    )
}

/// Parses and validates a complete USB Configuration Descriptor for CDC-ACM, FTDI, or CP210x.
///
/// Rejects truncated/malformed descriptors, reserved device classes, invalid bulk max packet
/// sizes outside `8..=512`, missing Bulk IN/OUT endpoints, and broken CDC Union linkages.
pub fn parse_usb_serial_config(
    vendor_id: u16,
    product_id: u16,
    cfg: &[u8],
) -> Result<UsbSerialConfigDescriptor, SerialError> {
    let mut out = UsbSerialConfigDescriptor {
        vendor_id,
        product_id,
        total_interfaces: 0,
        ports: Vec::with_capacity(SERIAL_MAX_PORTS.min(4)),
    };
    parse_usb_serial_config_into(vendor_id, product_id, cfg, &mut out)?;
    Ok(out)
}

fn convert_iface_desc(desc: &UsbInterfaceDesc) -> Result<RawIface, SerialError> {
    if is_reserved_usb_interface(desc.class, desc.subclass, desc.protocol) {
        return Err(SerialError::UnsupportedDevice);
    }
    let mut bulk_in = None;
    let mut bulk_out = None;
    for ep in &desc.endpoints {
        if ep.is_bulk() {
            let valid = validate_bulk_mps(ep.ep_addr, ep.mps, ep.interval)?;
            if valid.is_in() && bulk_in.is_none() {
                bulk_in = Some(valid);
            } else if !valid.is_in() && bulk_out.is_none() {
                bulk_out = Some(valid);
            }
        }
    }
    Ok(RawIface {
        iface_num: desc.interface,
        class: desc.class,
        subclass: desc.subclass,
        ..RawIface::empty()
    }
    .with_bulk(bulk_in, bulk_out))
}

impl RawIface {
    const fn with_bulk(
        mut self,
        bulk_in: Option<UsbSerialEndpoint>,
        bulk_out: Option<UsbSerialEndpoint>,
    ) -> Self {
        self.bulk_in = bulk_in;
        self.bulk_out = bulk_out;
        self
    }
}

/// Zero-allocation reusable-output variant of [`discover_serial_ports_from_interfaces`].
pub fn discover_serial_ports_from_interfaces_into(
    vendor_id: u16,
    product_id: u16,
    interfaces: &[UsbInterfaceDesc],
    out: &mut UsbSerialConfigDescriptor,
) -> Result<(), SerialError> {
    out.ports.clear();
    if vendor_id == 0 || product_id == 0 || interfaces.is_empty() {
        return Err(SerialError::UnsupportedDevice);
    }
    let total = interfaces[0].device_interface_count;
    if interfaces.len() <= SERIAL_MAX_INTERFACES {
        let mut raws = [RawIface::empty(); SERIAL_MAX_INTERFACES];
        for (idx, desc) in interfaces.iter().enumerate() {
            raws[idx] = convert_iface_desc(desc)?;
        }
        return build_ports_from_raw_into(
            vendor_id,
            product_id,
            total,
            &raws[..interfaces.len()],
            out,
        );
    }
    let mut raws = Vec::with_capacity(interfaces.len());
    for desc in interfaces {
        raws.push(convert_iface_desc(desc)?);
    }
    build_ports_from_raw_into(vendor_id, product_id, total, &raws, out)
}

/// Discovers USB serial ports directly from mediated [`UsbInterfaceDesc`] slices
/// (such as entries returned by `xhci::generic_usb_devices()`).
pub fn discover_serial_ports_from_interfaces(
    vendor_id: u16,
    product_id: u16,
    interfaces: &[UsbInterfaceDesc],
) -> Result<UsbSerialConfigDescriptor, SerialError> {
    let mut out = UsbSerialConfigDescriptor {
        vendor_id,
        product_id,
        total_interfaces: 0,
        ports: Vec::with_capacity(interfaces.len().min(SERIAL_MAX_PORTS)),
    };
    discover_serial_ports_from_interfaces_into(vendor_id, product_id, interfaces, &mut out)?;
    Ok(out)
}

fn build_ports_from_raw_into(
    vendor_id: u16,
    product_id: u16,
    total_interfaces: u8,
    ifaces: &[RawIface],
    out: &mut UsbSerialConfigDescriptor,
) -> Result<(), SerialError> {
    out.ports.clear();
    let mut claimed_bits = [0u64; 4];

    // 1. CDC-ACM pairs (02/02 communication + linked 0x0A CDC Data interface).
    for (idx, comm) in ifaces.iter().enumerate() {
        if comm.class != USB_CLASS_CDC || comm.subclass != CDC_SUBCLASS_ACM {
            continue;
        }
        let (target_data_iface, union_verified) = if let Some(slave) = comm.union_first_slave {
            (slave, comm.union_master == Some(comm.iface_num))
        } else if let Some(call_data) = comm.call_data_iface {
            (call_data, false)
        } else if let Some(next) = ifaces.get(idx + 1)
            && next.class == USB_CLASS_CDC_DATA
        {
            (next.iface_num, false)
        } else {
            out.ports.clear();
            return Err(SerialError::MalformedDescriptor(
                "CDC-ACM missing linked data interface",
            ));
        };

        let Some(data) = ifaces
            .iter()
            .find(|i| i.iface_num == target_data_iface && i.class == USB_CLASS_CDC_DATA)
        else {
            out.ports.clear();
            return Err(SerialError::MalformedDescriptor(
                "CDC union points to missing or non-CDC-Data interface",
            ));
        };
        let word = usize::from(data.iface_num >> 6);
        let bit = 1u64 << (data.iface_num & 63);
        if (claimed_bits[word] & bit) != 0 {
            out.ports.clear();
            return Err(SerialError::MalformedDescriptor(
                "duplicate CDC data interface binding",
            ));
        }
        let Some(bulk_in) = data.bulk_in else {
            out.ports.clear();
            return Err(SerialError::MissingBulkEndpoint);
        };
        let Some(bulk_out) = data.bulk_out else {
            out.ports.clear();
            return Err(SerialError::MissingBulkEndpoint);
        };
        if out.ports.len() >= SERIAL_MAX_PORTS {
            out.ports.clear();
            return Err(SerialError::MalformedDescriptor("too many serial ports"));
        }
        claimed_bits[word] |= bit;
        out.ports.push(UsbSerialPortDesc {
            port_index: out.ports.len() as u8,
            chipset: SerialChipset::CdcAcm,
            control_interface: comm.iface_num,
            data_interface: data.iface_num,
            device_interface_count: total_interfaces,
            bulk_in,
            bulk_out,
            interrupt_in: comm.interrupt_in,
            acm_capabilities: comm.acm_caps,
            union_verified,
        });
    }

    // 2. Vendor-specific bridges (FTDI VID 0x0403 and Silicon Labs CP210x VID 0x10C4).
    let vendor_chipset = match vendor_id {
        USB_VID_FTDI => Some(SerialChipset::Ftdi(FtdiVariant::from_pid(product_id))),
        USB_VID_SILABS => Some(SerialChipset::Cp210x),
        _ => None,
    };
    if let Some(chipset) = vendor_chipset {
        for iface in ifaces {
            if iface.class != USB_CLASS_VENDOR_SPEC {
                continue;
            }
            let Some(bulk_in) = iface.bulk_in else {
                out.ports.clear();
                return Err(SerialError::MissingBulkEndpoint);
            };
            let Some(bulk_out) = iface.bulk_out else {
                out.ports.clear();
                return Err(SerialError::MissingBulkEndpoint);
            };
            if out.ports.len() >= SERIAL_MAX_PORTS {
                out.ports.clear();
                return Err(SerialError::MalformedDescriptor("too many serial ports"));
            }
            out.ports.push(UsbSerialPortDesc {
                port_index: out.ports.len() as u8,
                chipset,
                control_interface: iface.iface_num,
                data_interface: iface.iface_num,
                device_interface_count: total_interfaces,
                bulk_in,
                bulk_out,
                interrupt_in: None,
                acm_capabilities: 0,
                union_verified: false,
            });
        }
    }

    if out.ports.is_empty() {
        return Err(SerialError::UnsupportedDevice);
    }
    out.vendor_id = vendor_id;
    out.product_id = product_id;
    out.total_interfaces = total_interfaces;
    Ok(())
}

/// Zero-allocation reusable-buffer variant of [`build_serial_config_descriptor`].
pub fn build_serial_config_descriptor_into(
    chipset: SerialChipset,
    port_count: u8,
    bulk_in_mps: u16,
    bulk_out_mps: u16,
    out: &mut Vec<u8>,
) {
    let ports = port_count.clamp(1, 4);
    let in_le = bulk_in_mps.to_le_bytes();
    let out_le = bulk_out_mps.to_le_bytes();
    let total_ifaces = match chipset {
        SerialChipset::CdcAcm => ports * 2,
        SerialChipset::Ftdi(_) | SerialChipset::Cp210x => ports,
    };
    let estimated = match chipset {
        SerialChipset::CdcAcm => 9 + usize::from(ports) * 66,
        SerialChipset::Ftdi(_) | SerialChipset::Cp210x => 9 + usize::from(ports) * 23,
    };
    out.clear();
    out.reserve(estimated);
    out.extend_from_slice(&[9, SERIAL_DESC_CONFIG, 0, 0, total_ifaces, 1, 0, 0x80, 50]);

    for p in 0..ports {
        match chipset {
            SerialChipset::CdcAcm => {
                let comm_if = p * 2;
                let data_if = p * 2 + 1;
                let int_ep = 0x81 + p * 2;
                let in_ep = 0x82 + p * 2;
                let out_ep = 0x02 + p * 2;
                if ports > 1 {
                    out.extend_from_slice(&[
                        8,
                        SERIAL_DESC_IAD,
                        comm_if,
                        2,
                        USB_CLASS_CDC,
                        CDC_SUBCLASS_ACM,
                        0x01,
                        0,
                    ]);
                }
                out.extend_from_slice(&[
                    9,
                    SERIAL_DESC_INTERFACE,
                    comm_if,
                    0,
                    1,
                    USB_CLASS_CDC,
                    CDC_SUBCLASS_ACM,
                    0x01,
                    0,
                ]);
                // Header FD (1.10), Call Mgmt FD, ACM FD (caps=0x02), Union FD
                out.extend_from_slice(&[5, SERIAL_DESC_CS_INTERFACE, CDC_FD_HEADER, 0x10, 0x01]);
                out.extend_from_slice(&[
                    5,
                    SERIAL_DESC_CS_INTERFACE,
                    CDC_FD_CALL_MGMT,
                    0x00,
                    data_if,
                ]);
                out.extend_from_slice(&[4, SERIAL_DESC_CS_INTERFACE, CDC_FD_ACM, 0x02]);
                out.extend_from_slice(&[
                    5,
                    SERIAL_DESC_CS_INTERFACE,
                    CDC_FD_UNION,
                    comm_if,
                    data_if,
                ]);
                out.extend_from_slice(&[7, SERIAL_DESC_ENDPOINT, int_ep, 0x03, 16, 0, 16]);
                out.extend_from_slice(&[
                    9,
                    SERIAL_DESC_INTERFACE,
                    data_if,
                    0,
                    2,
                    USB_CLASS_CDC_DATA,
                    0x00,
                    0x00,
                    0,
                ]);
                out.extend_from_slice(&[
                    7,
                    SERIAL_DESC_ENDPOINT,
                    in_ep,
                    0x02,
                    in_le[0],
                    in_le[1],
                    0,
                ]);
                out.extend_from_slice(&[
                    7,
                    SERIAL_DESC_ENDPOINT,
                    out_ep,
                    0x02,
                    out_le[0],
                    out_le[1],
                    0,
                ]);
            }
            SerialChipset::Ftdi(_) | SerialChipset::Cp210x => {
                let in_ep = 0x81 + p * 2;
                let out_ep = 0x02 + p * 2;
                out.extend_from_slice(&[
                    9,
                    SERIAL_DESC_INTERFACE,
                    p,
                    0,
                    2,
                    USB_CLASS_VENDOR_SPEC,
                    0x00,
                    0x00,
                    0,
                ]);
                out.extend_from_slice(&[
                    7,
                    SERIAL_DESC_ENDPOINT,
                    in_ep,
                    0x02,
                    in_le[0],
                    in_le[1],
                    0,
                ]);
                out.extend_from_slice(&[
                    7,
                    SERIAL_DESC_ENDPOINT,
                    out_ep,
                    0x02,
                    out_le[0],
                    out_le[1],
                    0,
                ]);
            }
        }
    }

    let total_le = (out.len() as u16).to_le_bytes();
    out[2] = total_le[0];
    out[3] = total_le[1];
}

/// Builds a standards-compliant USB Configuration Descriptor for CDC-ACM, FTDI, or CP210x serial
/// devices (including CDC Union Functional Descriptor `0x24/0x06` when `CdcAcm` is selected).
pub fn build_serial_config_descriptor(
    chipset: SerialChipset,
    port_count: u8,
    bulk_in_mps: u16,
    bulk_out_mps: u16,
) -> Vec<u8> {
    let mut cfg = Vec::new();
    build_serial_config_descriptor_into(chipset, port_count, bulk_in_mps, bulk_out_mps, &mut cfg);
    cfg
}
