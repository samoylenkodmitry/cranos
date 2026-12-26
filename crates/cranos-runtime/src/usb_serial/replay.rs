use alloc::{collections::VecDeque, string::String, vec, vec::Vec};

use crate::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverLaunchMode, DriverManifest,
    GrantHandle, GrantTable, USB_MAX_BULK_LEN, UsbEndpointDesc, UsbInterfaceDesc,
    validate_usb_control_setup,
};
use crate::worker::{EACCES, EAGAIN, EINVAL, EIO, ENODEV};

use super::descriptor::{
    SERIAL_DESC_CONFIG, SerialChipset, SerialError, USB_CLASS_CDC_DATA, USB_CLASS_VENDOR_SPEC,
    USB_PID_CP2102, USB_PID_FTDI_FT232R, USB_VID_FTDI, USB_VID_SILABS, UsbSerialConfigDescriptor,
    UsbSerialPortDesc, build_serial_config_descriptor, parse_usb_serial_config,
};
use super::driver::{
    MediatedSerialHost, SerialDriver, SerialDriverSupervisor, SerialWatchdogOutcome,
    SupervisedSerialDevice,
};
use super::lease::{SERIAL_DEFAULT_LEASE_SLOTS, SERIAL_DEFAULT_RING_BYTES, SerialLeasePool};
use super::protocol::{
    CDC_REQ_GET_LINE_CODING, CDC_REQ_SET_CONTROL_LINE_STATE, CDC_REQ_SET_LINE_CODING,
    CP210X_REQ_IFC_ENABLE, CP210X_REQ_SET_BAUDRATE, CP210X_REQ_SET_LINE_CTL, CP210X_REQ_SET_MHS,
    FTDI_REQ_RESET, FTDI_REQ_SET_BAUD_RATE, FTDI_REQ_SET_DATA, FTDI_REQ_SET_MODEM_CTRL, LineCoding,
    ModemLines, Parity, StopBits, cdc_decode_line_coding, cp210x_decode_line_ctl,
    ftdi_decode_baud_rate,
};

/// One deterministic event in a recorded USB serial transfer replay script.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SerialReplayStep {
    RxPayload(Vec<u8>),
    RxRawWire(Vec<u8>),
    Disconnect,
    StallIn,
    StallOut,
    TimeoutIn,
    TimeoutOut,
    ControlStall,
}

/// Recorded mediated EP0 control transaction observed by [`SerialReplayDevice`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SerialControlRecord {
    pub setup: [u8; 8],
    pub data_out: Vec<u8>,
}

/// Deterministic recorded-transfer USB serial replay device enforcing the real `GrantTable` and
/// `validate_usb_control_setup` security boundary.
#[derive(Clone, Debug)]
pub struct SerialReplayDevice {
    pub vendor_id: u16,
    pub product_id: u16,
    pub instance_id: u64,
    pub raw_config_desc: Vec<u8>,
    pub parsed: UsbSerialConfigDescriptor,
    pub port: UsbSerialPortDesc,
    pub grants: GrantTable,
    pub connected: bool,
    pub in_halted: bool,
    pub out_halted: bool,
    pub loopback_enabled: bool,
    pub ftdi_modem_status: u8,
    pub ftdi_line_status: u8,
    pub configured_baud: Option<u32>,
    pub cp210x_enabled: bool,
    pub cdc_line_coding_raw: Option<[u8; 7]>,
    pub control_line_state: u16,
    steps_in: VecDeque<SerialReplayStep>,
    steps_out: VecDeque<SerialReplayStep>,
    spare_rx: Vec<Vec<u8>>,
    control_stall_next: bool,
    pub recorded_controls: Vec<SerialControlRecord>,
    pub recorded_tx: Vec<u8>,
    pub recorded_rx: Vec<u8>,
    pub control_transfers: u64,
    pub bulk_out_transfers: u64,
    pub bulk_in_transfers: u64,
    pub ep_resets: u64,
    pub disconnects: u64,
    pub stalls: u64,
    pub timeouts: u64,
    pub quiesce_calls: u64,
}

impl SerialReplayDevice {
    /// Builds a replay serial device from a USB configuration descriptor and mints least-privilege
    /// `GrantTable` handles scoped exclusively to the selected port.
    ///
    /// Returns `(device, ctrl_handle, data_handle, manifest)`.
    pub fn new(
        vendor_id: u16,
        product_id: u16,
        instance_id: u64,
        raw_config_desc: Vec<u8>,
        port_index: u8,
    ) -> Result<(Self, GrantHandle, GrantHandle, DriverManifest), SerialError> {
        let mut grants = GrantTable::default();
        let (dev, ctrl_h, data_h, manifest) = Self::mint_into_table(
            &mut grants,
            vendor_id,
            product_id,
            instance_id,
            raw_config_desc,
            port_index,
        )?;
        Ok((Self { grants, ..dev }, ctrl_h, data_h, manifest))
    }

    /// Binds a replay device into a caller-supplied shared `GrantTable` so tests can verify
    /// cross-device handle isolation across multiple concurrent attached USB serial bridges.
    pub fn mint_into_table(
        grants: &mut GrantTable,
        vendor_id: u16,
        product_id: u16,
        instance_id: u64,
        raw_config_desc: Vec<u8>,
        port_index: u8,
    ) -> Result<(Self, GrantHandle, GrantHandle, DriverManifest), SerialError> {
        let parsed = parse_usb_serial_config(vendor_id, product_id, &raw_config_desc)?;
        let port = parsed
            .ports
            .iter()
            .copied()
            .find(|p| p.port_index == port_index)
            .ok_or(SerialError::UnsupportedDevice)?;

        let (ctrl_h, data_h) =
            Self::grant_port_handles(grants, vendor_id, product_id, instance_id, &port)?;

        let manifest = DriverManifest {
            name: String::from(match port.chipset {
                SerialChipset::CdcAcm => "usb-serial-cdc",
                SerialChipset::Ftdi(_) => "usb-serial-ftdi",
                SerialChipset::Cp210x => "usb-serial-cp210x",
            }),
            abi_version: DRIVER_ABI_VERSION,
            revision: 1,
            rollback_revision: None,
            source_sha256: Some([0x51; 32]),
            elf_sha256: [0x62; 32],
            device: DeviceMatch::UsbInterface {
                vendor_id,
                product_id,
                interface: port.data_interface,
            },
            capabilities: vec![DriverCapability::UsbInterface {
                vendor_id,
                product_id,
                interface: port.data_interface,
                allow_control: port.control_interface == port.data_interface,
                allow_bulk: true,
            }],
            dma_budget_bytes: 0,
            launch_mode: DriverLaunchMode::Service,
        };

        let dev = Self {
            vendor_id,
            product_id,
            instance_id,
            raw_config_desc,
            parsed,
            port,
            grants: GrantTable::default(),
            connected: true,
            in_halted: false,
            out_halted: false,
            loopback_enabled: false,
            ftdi_modem_status: 0x01,
            ftdi_line_status: 0x60,
            configured_baud: None,
            cp210x_enabled: false,
            cdc_line_coding_raw: None,
            control_line_state: 0,
            steps_in: VecDeque::new(),
            steps_out: VecDeque::new(),
            spare_rx: Vec::new(),
            control_stall_next: false,
            recorded_controls: Vec::new(),
            recorded_tx: Vec::new(),
            recorded_rx: Vec::new(),
            control_transfers: 0,
            bulk_out_transfers: 0,
            bulk_in_transfers: 0,
            ep_resets: 0,
            disconnects: 0,
            stalls: 0,
            timeouts: 0,
            quiesce_calls: 0,
        };
        Ok((dev, ctrl_h, data_h, manifest))
    }

    fn grant_port_handles(
        grants: &mut GrantTable,
        vendor_id: u16,
        product_id: u16,
        instance_id: u64,
        port: &UsbSerialPortDesc,
    ) -> Result<(GrantHandle, GrantHandle), SerialError> {
        if port.control_interface == port.data_interface {
            let h = grants
                .grant_with_instance(
                    DriverCapability::UsbInterface {
                        vendor_id,
                        product_id,
                        interface: port.data_interface,
                        allow_control: true,
                        allow_bulk: true,
                    },
                    Some(instance_id),
                )
                .map_err(|_| SerialError::Unauthorized)?;
            Ok((h, h))
        } else {
            let ctrl_h = grants
                .grant_with_instance(
                    DriverCapability::UsbInterface {
                        vendor_id,
                        product_id,
                        interface: port.control_interface,
                        allow_control: true,
                        allow_bulk: false,
                    },
                    Some(instance_id),
                )
                .map_err(|_| SerialError::Unauthorized)?;
            let data_h = grants
                .grant_with_instance(
                    DriverCapability::UsbInterface {
                        vendor_id,
                        product_id,
                        interface: port.data_interface,
                        allow_control: false,
                        allow_bulk: true,
                    },
                    Some(instance_id),
                )
                .map_err(|_| SerialError::Unauthorized)?;
            Ok((ctrl_h, data_h))
        }
    }

    pub fn enqueue_in(&mut self, step: SerialReplayStep) {
        self.steps_in.push_back(step);
    }

    pub fn enqueue_out(&mut self, step: SerialReplayStep) {
        self.steps_out.push_back(step);
    }

    pub fn inject_control_stall(&mut self) {
        self.control_stall_next = true;
    }

    /// Pre-allocates recorded replay logs and RX scratch buffers so steady-state I/O cycles
    /// perform zero heap allocations.
    pub fn reserve_replay_capacity(
        &mut self,
        controls: usize,
        tx_bytes: usize,
        rx_bytes: usize,
        rx_chunks: usize,
        chunk_bytes: usize,
    ) {
        self.recorded_controls
            .reserve(controls.saturating_sub(self.recorded_controls.len()));
        self.recorded_tx
            .reserve(tx_bytes.saturating_sub(self.recorded_tx.len()));
        self.recorded_rx
            .reserve(rx_bytes.saturating_sub(self.recorded_rx.len()));
        self.steps_in
            .reserve(rx_chunks.saturating_sub(self.steps_in.len()));
        self.steps_out
            .reserve(rx_chunks.saturating_sub(self.steps_out.len()));
        while self.spare_rx.len() < rx_chunks {
            self.spare_rx.push(Vec::with_capacity(chunk_bytes));
        }
    }

    pub fn inject_disconnect(&mut self) {
        self.connected = false;
        self.disconnects = self.disconnects.saturating_add(1);
    }

    fn iface_endpoints(&self, iface_num: u8) -> Vec<UsbEndpointDesc> {
        let mut eps = Vec::new();
        if iface_num == self.port.control_interface
            && let Some(ep) = self.port.interrupt_in
        {
            eps.push(UsbEndpointDesc {
                ep_addr: ep.ep_addr,
                attrs: 3,
                mps: ep.max_packet_size,
                burst: 0,
                interval: ep.interval,
            });
        }
        if iface_num == self.port.data_interface {
            eps.push(UsbEndpointDesc {
                ep_addr: self.port.bulk_in.ep_addr,
                attrs: 2,
                mps: self.port.bulk_in.max_packet_size,
                burst: 0,
                interval: self.port.bulk_in.interval,
            });
            eps.push(UsbEndpointDesc {
                ep_addr: self.port.bulk_out.ep_addr,
                attrs: 2,
                mps: self.port.bulk_out.max_packet_size,
                burst: 0,
                interval: self.port.bulk_out.interval,
            });
        }
        eps
    }

    fn owned_ep_addrs_buf(&self, iface_num: u8) -> ([u8; 4], usize) {
        let mut eps = [0u8; 4];
        let mut count = 0usize;
        if iface_num == self.port.control_interface
            && let Some(ep) = self.port.interrupt_in
        {
            eps[count] = ep.ep_addr;
            count += 1;
        }
        if iface_num == self.port.data_interface {
            eps[count] = self.port.bulk_in.ep_addr;
            eps[count + 1] = self.port.bulk_out.ep_addr;
            count += 2;
        }
        (eps, count)
    }

    fn take_rx_buf(&mut self, min_cap: usize) -> Vec<u8> {
        if let Some(pos) = self.spare_rx.iter().position(|b| b.capacity() >= min_cap) {
            let mut b = self.spare_rx.swap_remove(pos);
            b.clear();
            b
        } else {
            self.spare_rx.pop().unwrap_or_default()
        }
    }

    fn recycle_rx_buf(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() > 0 && self.spare_rx.len() < 32 {
            buf.clear();
            self.spare_rx.push(buf);
        }
    }
}

impl SupervisedSerialDevice for SerialReplayDevice {
    fn quiesce_and_revoke(&mut self) -> usize {
        self.quiesce_calls = self.quiesce_calls.saturating_add(1);
        self.in_halted = false;
        self.out_halted = false;
        self.cp210x_enabled = false;
        self.grants.revoke_all()
    }

    fn reconnect_and_grant(
        &mut self,
        new_instance_id: u64,
    ) -> Result<(GrantHandle, GrantHandle), SerialError> {
        self.instance_id = new_instance_id;
        self.connected = true;
        self.in_halted = false;
        self.out_halted = false;
        self.control_stall_next = false;
        self.steps_in.clear();
        self.steps_out.clear();
        Self::grant_port_handles(
            &mut self.grants,
            self.vendor_id,
            self.product_id,
            new_instance_id,
            &self.port,
        )
    }
}

impl MediatedSerialHost for SerialReplayDevice {
    fn usb_desc(&mut self, handle: GrantHandle) -> Result<UsbInterfaceDesc, i64> {
        let (pinned, vid, pid, iface) = self.grants.check_usb_desc(handle)?;
        if !self.connected
            || pinned != Some(self.instance_id)
            || vid != self.vendor_id
            || pid != self.product_id
            || (iface != self.port.control_interface && iface != self.port.data_interface)
        {
            return Err(ENODEV);
        }
        let class = match (self.port.chipset, iface == self.port.control_interface) {
            (SerialChipset::CdcAcm, true) => super::descriptor::USB_CLASS_CDC,
            (SerialChipset::CdcAcm, false) => USB_CLASS_CDC_DATA,
            _ => USB_CLASS_VENDOR_SPEC,
        };
        let subclass = match (self.port.chipset, iface == self.port.control_interface) {
            (SerialChipset::CdcAcm, true) => super::descriptor::CDC_SUBCLASS_ACM,
            _ => 0,
        };
        let endpoints = self.iface_endpoints(iface);
        self.grants.record_granted();
        Ok(UsbInterfaceDesc {
            vendor_id: vid,
            product_id: pid,
            interface: iface,
            class,
            subclass,
            protocol: 0,
            speed: 3,
            device_interface_count: self.parsed.total_interfaces,
            endpoints,
        })
    }

    fn usb_control(
        &mut self,
        handle: GrantHandle,
        setup: [u8; 8],
        data_out: &[u8],
        data_in: &mut [u8],
    ) -> Result<usize, i64> {
        let (pinned, vid, pid, iface) = self.grants.check_usb_control(handle)?;
        if !self.connected
            || pinned != Some(self.instance_id)
            || vid != self.vendor_id
            || pid != self.product_id
        {
            return Err(ENODEV);
        }
        let (eps_buf, eps_len) = self.owned_ep_addrs_buf(iface);
        let validated = match validate_usb_control_setup(
            setup,
            iface,
            &eps_buf[..eps_len],
            self.parsed.total_interfaces,
        ) {
            Ok(v) => v,
            Err(EACCES) => {
                self.grants.record_unauthorized();
                return Err(EACCES);
            }
            Err(e) => return Err(e),
        };
        if validated.dir_in {
            if data_in.len() < validated.w_length {
                return Err(EINVAL);
            }
        } else if data_out.len() != validated.w_length {
            return Err(EINVAL);
        }
        if self.control_stall_next {
            self.control_stall_next = false;
            self.stalls = self.stalls.saturating_add(1);
            return Err(EIO);
        }
        self.control_transfers = self.control_transfers.saturating_add(1);
        self.recorded_controls.push(SerialControlRecord {
            setup,
            data_out: data_out.to_vec(),
        });

        let bm_req = setup[0];
        let b_req = setup[1];
        let w_val = u16::from_le_bytes([setup[2], setup[3]]);
        let w_idx = u16::from_le_bytes([setup[4], setup[5]]);

        // Standard GET_DESCRIPTOR(CONFIGURATION)
        if bm_req == 0x80 && b_req == 6 && (w_val >> 8) == SERIAL_DESC_CONFIG as u16 {
            let n = self.raw_config_desc.len().min(validated.w_length);
            data_in[..n].copy_from_slice(&self.raw_config_desc[..n]);
            self.grants.record_granted();
            return Ok(n);
        }

        match self.port.chipset {
            SerialChipset::CdcAcm => {
                if bm_req == 0x21 && b_req == CDC_REQ_SET_LINE_CODING {
                    let parsed = cdc_decode_line_coding(data_out, ModemLines::default())
                        .map_err(|_| EINVAL)?;
                    let mut raw = [0u8; 7];
                    raw.copy_from_slice(data_out);
                    self.cdc_line_coding_raw = Some(raw);
                    self.configured_baud = Some(parsed.baud_rate);
                    self.grants.record_granted();
                    return Ok(data_out.len());
                }
                if bm_req == 0xA1 && b_req == CDC_REQ_GET_LINE_CODING {
                    let raw = self.cdc_line_coding_raw.ok_or(EIO)?;
                    let n = raw.len().min(validated.w_length);
                    data_in[..n].copy_from_slice(&raw[..n]);
                    self.grants.record_granted();
                    return Ok(n);
                }
                if bm_req == 0x21 && b_req == CDC_REQ_SET_CONTROL_LINE_STATE {
                    self.control_line_state = w_val;
                    self.grants.record_granted();
                    return Ok(0);
                }
            }
            SerialChipset::Ftdi(variant) => {
                if bm_req == 0x40 {
                    match b_req {
                        FTDI_REQ_RESET | FTDI_REQ_SET_DATA => {
                            self.grants.record_granted();
                            return Ok(0);
                        }
                        FTDI_REQ_SET_MODEM_CTRL => {
                            self.control_line_state = w_val & 0x03;
                            self.grants.record_granted();
                            return Ok(0);
                        }
                        FTDI_REQ_SET_BAUD_RATE => {
                            let ch = if self.parsed.total_interfaces <= 1 {
                                0
                            } else {
                                self.port.control_interface + 1
                            };
                            self.configured_baud =
                                Some(ftdi_decode_baud_rate(variant, w_val, w_idx, ch));
                            self.grants.record_granted();
                            return Ok(0);
                        }
                        _ => {}
                    }
                }
            }
            SerialChipset::Cp210x => {
                if bm_req == 0x41 {
                    match b_req {
                        CP210X_REQ_IFC_ENABLE => {
                            self.cp210x_enabled = w_val != 0;
                            self.grants.record_granted();
                            return Ok(0);
                        }
                        CP210X_REQ_SET_LINE_CTL => {
                            let _ = cp210x_decode_line_ctl(w_val).map_err(|_| EINVAL)?;
                            self.grants.record_granted();
                            return Ok(0);
                        }
                        CP210X_REQ_SET_MHS => {
                            self.control_line_state = w_val & 0x03;
                            self.grants.record_granted();
                            return Ok(0);
                        }
                        CP210X_REQ_SET_BAUDRATE => {
                            if data_out.len() != 4 {
                                return Err(EINVAL);
                            }
                            let baud = u32::from_le_bytes([
                                data_out[0],
                                data_out[1],
                                data_out[2],
                                data_out[3],
                            ]);
                            self.configured_baud = Some(baud);
                            self.grants.record_granted();
                            return Ok(4);
                        }
                        _ => {}
                    }
                }
            }
        }
        Err(EIO)
    }

    fn usb_bulk_out(
        &mut self,
        handle: GrantHandle,
        ep_addr: u8,
        data: &[u8],
    ) -> Result<usize, i64> {
        let (pinned, vid, pid, iface) = self.grants.check_usb_bulk(handle)?;
        if !self.connected
            || pinned != Some(self.instance_id)
            || vid != self.vendor_id
            || pid != self.product_id
            || iface != self.port.data_interface
        {
            return Err(ENODEV);
        }
        if data.is_empty() || data.len() > USB_MAX_BULK_LEN {
            return Err(EINVAL);
        }
        if ep_addr != self.port.bulk_out.ep_addr {
            self.grants.record_unauthorized();
            return Err(EACCES);
        }
        if self.out_halted {
            return Err(EIO);
        }
        self.bulk_out_transfers = self.bulk_out_transfers.saturating_add(1);
        match self.steps_out.pop_front() {
            Some(SerialReplayStep::Disconnect) => {
                self.connected = false;
                self.disconnects = self.disconnects.saturating_add(1);
                Err(ENODEV)
            }
            Some(SerialReplayStep::StallOut) => {
                self.out_halted = true;
                self.stalls = self.stalls.saturating_add(1);
                Err(EIO)
            }
            Some(SerialReplayStep::TimeoutOut) => {
                self.timeouts = self.timeouts.saturating_add(1);
                Err(EAGAIN)
            }
            Some(SerialReplayStep::ControlStall) => {
                self.control_stall_next = true;
                Err(EIO)
            }
            Some(_) | None => {
                self.recorded_tx.extend_from_slice(data);
                if self.loopback_enabled {
                    let max_uart = usize::from(self.port.bulk_in.max_packet_size)
                        .saturating_sub(self.port.chipset.rx_status_prefix_bytes())
                        .max(1);
                    for chunk in data.chunks(max_uart) {
                        let mut buf = self.take_rx_buf(chunk.len());
                        buf.extend_from_slice(chunk);
                        self.steps_in.push_back(SerialReplayStep::RxPayload(buf));
                    }
                }
                self.grants.record_granted();
                Ok(data.len())
            }
        }
    }

    fn usb_bulk_in(
        &mut self,
        handle: GrantHandle,
        ep_addr: u8,
        dst: &mut [u8],
    ) -> Result<usize, i64> {
        let (pinned, vid, pid, iface) = self.grants.check_usb_bulk(handle)?;
        if !self.connected
            || pinned != Some(self.instance_id)
            || vid != self.vendor_id
            || pid != self.product_id
            || iface != self.port.data_interface
        {
            return Err(ENODEV);
        }
        if dst.is_empty() || dst.len() > USB_MAX_BULK_LEN {
            return Err(EINVAL);
        }
        if ep_addr != self.port.bulk_in.ep_addr {
            self.grants.record_unauthorized();
            return Err(EACCES);
        }
        if self.in_halted {
            return Err(EIO);
        }
        self.bulk_in_transfers = self.bulk_in_transfers.saturating_add(1);
        match self.steps_in.pop_front() {
            Some(SerialReplayStep::RxPayload(payload)) => {
                let wire_len = match self.port.chipset {
                    SerialChipset::Ftdi(_) => {
                        let needed = payload.len() + 2;
                        if needed > dst.len() {
                            self.recycle_rx_buf(payload);
                            return Err(EIO);
                        }
                        dst[0] = self.ftdi_modem_status;
                        dst[1] = self.ftdi_line_status;
                        dst[2..needed].copy_from_slice(&payload);
                        needed
                    }
                    SerialChipset::CdcAcm | SerialChipset::Cp210x => {
                        let needed = payload.len();
                        if needed > dst.len() {
                            self.recycle_rx_buf(payload);
                            return Err(EIO);
                        }
                        dst[..needed].copy_from_slice(&payload);
                        needed
                    }
                };
                self.recorded_rx.extend_from_slice(&dst[..wire_len]);
                self.recycle_rx_buf(payload);
                self.grants.record_granted();
                Ok(wire_len)
            }
            Some(SerialReplayStep::RxRawWire(wire)) => {
                if wire.len() > dst.len() {
                    return Err(EIO);
                }
                dst[..wire.len()].copy_from_slice(&wire);
                self.recorded_rx.extend_from_slice(&wire);
                self.grants.record_granted();
                Ok(wire.len())
            }
            Some(SerialReplayStep::Disconnect) => {
                self.connected = false;
                self.disconnects = self.disconnects.saturating_add(1);
                Err(ENODEV)
            }
            Some(SerialReplayStep::StallIn) => {
                self.in_halted = true;
                self.stalls = self.stalls.saturating_add(1);
                Err(EIO)
            }
            Some(SerialReplayStep::TimeoutIn) | None => {
                self.timeouts = self.timeouts.saturating_add(1);
                Err(EAGAIN)
            }
            Some(SerialReplayStep::ControlStall) => {
                self.control_stall_next = true;
                self.timeouts = self.timeouts.saturating_add(1);
                Err(EAGAIN)
            }
            Some(_) => Err(EIO),
        }
    }

    fn usb_reset_ep(&mut self, handle: GrantHandle, ep_addr: u8) -> Result<(), i64> {
        let (pinned, vid, pid, iface) = self.grants.check_usb_bulk(handle)?;
        if !self.connected
            || pinned != Some(self.instance_id)
            || vid != self.vendor_id
            || pid != self.product_id
            || iface != self.port.data_interface
        {
            return Err(ENODEV);
        }
        if ep_addr == self.port.bulk_in.ep_addr {
            self.in_halted = false;
        } else if ep_addr == self.port.bulk_out.ep_addr {
            self.out_halted = false;
        } else {
            self.grants.record_unauthorized();
            return Err(EACCES);
        }
        self.ep_resets = self.ep_resets.saturating_add(1);
        self.grants.record_granted();
        Ok(())
    }
}

/// Summary report produced by [`run_serial_selftest`] for both kernel HTTP diagnostics and host tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SerialSelftestReport {
    pub passed: bool,
    pub cdc_acm_passed: bool,
    pub ftdi_passed: bool,
    pub cp210x_passed: bool,
    pub isolation_checks: usize,
    pub unauthorized_blocked: usize,
    pub recovery_cycles: usize,
    pub leaked_grants: usize,
    pub leaked_leases: usize,
    pub leaked_buffer_bytes: usize,
}

/// Executes a bounded deterministic self-test across CDC-ACM, FTDI, and CP210x loopback,
/// invalid/forged isolation checks, and multi-cycle fault recovery.
pub fn run_serial_selftest(
    isolation_iterations: usize,
    recovery_cycles: usize,
) -> Result<SerialSelftestReport, SerialError> {
    let mut pool = SerialLeasePool::new(SERIAL_DEFAULT_LEASE_SLOTS)?;

    // 1. CDC-ACM + FTDI + CP210x end-to-end loopback checks
    let verify_chipset = |pool: &mut SerialLeasePool,
                          vid: u16,
                          pid: u16,
                          chipset: SerialChipset,
                          instance_id: u64,
                          payload: &[u8]|
     -> Result<bool, SerialError> {
        let cfg = build_serial_config_descriptor(chipset, 1, 64, 64);
        let (mut dev, ctrl_h, data_h, _) = SerialReplayDevice::new(vid, pid, instance_id, cfg, 0)?;
        dev.loopback_enabled = true;
        let mut drv = SerialDriver::new(instance_id, ctrl_h, data_h, instance_id);
        let coding = LineCoding::default();
        drv.start(&mut dev, coding, 0)?;
        let lid = pool.open(
            instance_id,
            instance_id + 1,
            instance_id,
            dev.port.data_interface,
            SERIAL_DEFAULT_RING_BYTES,
            coding,
        )?;
        pool.write_tx_exact(lid, instance_id + 1, payload)?;
        let io = drv.pump_io(&mut dev, pool, lid, 4, 4)?;
        let mut rx_stack = [0u8; 64];
        let (got, rx_match) = if payload.len() <= rx_stack.len() {
            let got = pool.read_rx(lid, instance_id + 1, &mut rx_stack[..payload.len()])?;
            (got, &rx_stack[..payload.len()] == payload)
        } else {
            let mut rx = vec![0u8; payload.len()];
            let got = pool.read_rx(lid, instance_id + 1, &mut rx)?;
            (got, rx.as_slice() == payload)
        };
        pool.release(lid, instance_id + 1)?;
        let ok = io.tx_sent == payload.len()
            && io.rx_received == payload.len()
            && got == payload.len()
            && rx_match;
        Ok(ok)
    };

    let cdc_acm_passed = verify_chipset(
        &mut pool,
        0x2341,
        0x0043,
        SerialChipset::CdcAcm,
        10,
        b"CDC_ACM_LOOPBACK",
    )?;
    let ftdi_passed = verify_chipset(
        &mut pool,
        USB_VID_FTDI,
        USB_PID_FTDI_FT232R,
        SerialChipset::Ftdi(super::descriptor::FtdiVariant::Ft232r),
        20,
        b"FTDI_SIO_LOOPBACK",
    )?;
    let cp210x_passed = verify_chipset(
        &mut pool,
        USB_VID_SILABS,
        USB_PID_CP2102,
        SerialChipset::Cp210x,
        30,
        b"CP210X_LOOPBACK",
    )?;

    // 2. Bounded isolation sweep (bad handles, revoked grants, cross-device handle, out-of-bounds,
    //    wrong direction, forbidden EP0 SETUP, and invalid line coding).
    let cfg_a = build_serial_config_descriptor(SerialChipset::Cp210x, 1, 64, 64);
    let cfg_b = build_serial_config_descriptor(SerialChipset::CdcAcm, 1, 64, 64);
    let mut shared_grants = GrantTable::default();
    let (mut dev_a, ah_ctrl, ah_data, _) = SerialReplayDevice::mint_into_table(
        &mut shared_grants,
        USB_VID_SILABS,
        USB_PID_CP2102,
        100,
        cfg_a,
        0,
    )?;
    let (_dev_b, bh_ctrl, bh_data, _) =
        SerialReplayDevice::mint_into_table(&mut shared_grants, 0x2341, 0x0043, 200, cfg_b, 0)?;
    dev_a.grants = shared_grants;

    let mut checks = 0usize;
    let mut blocked = 0usize;
    let mut scratch = [0u8; 64];
    let mut huge_buf = vec![0u8; USB_MAX_BULK_LEN + 1];
    for step in 0..isolation_iterations {
        checks += 1;
        let denied = match step % 8 {
            0 => dev_a
                .usb_bulk_in(GrantHandle::new(9, 99), 0x81, &mut scratch)
                .is_err(),
            1 => dev_a.usb_bulk_out(bh_data, 0x02, b"x").is_err(),
            2 => dev_a
                .usb_control(ah_ctrl, [0x00, 9, 1, 0, 0, 0, 0, 0], &[], &mut [])
                .is_err(),
            3 => dev_a
                .usb_control(bh_ctrl, [0x21, 0x20, 0, 0, 0, 0, 7, 0], &[0; 7], &mut [])
                .is_err(),
            4 => dev_a.usb_bulk_out(ah_data, 0x81, b"wrongdir").is_err(),
            5 => dev_a.usb_bulk_in(ah_data, 0x81, &mut huge_buf).is_err(),
            6 => dev_a.usb_bulk_out(ah_data, 0x02, &[]).is_err(),
            _ => LineCoding {
                baud_rate: 9_999_999,
                data_bits: 8,
                parity: Parity::None,
                stop_bits: StopBits::One,
                modem: ModemLines::default(),
            }
            .validate()
            .is_err(),
        };
        if denied {
            blocked += 1;
        }
    }

    // 3. Multi-cycle fault recovery verifying 0 leaked grants, leases, or ring bytes.
    let cfg_rec = build_serial_config_descriptor(SerialChipset::Cp210x, 1, 64, 64);
    let (mut rec_dev, rec_ctrl, rec_data, _) =
        SerialReplayDevice::new(USB_VID_SILABS, USB_PID_CP2102, 1000, cfg_rec, 0)?;
    rec_dev.loopback_enabled = true;
    let mut sup =
        SerialDriverSupervisor::new("usb-serial-selftest", 2, recovery_cycles as u32 + 16);
    sup.policy
        .on_manual_start()
        .map_err(|e| SerialError::DriverFault(String::from(e)))?;
    let mut rec_drv = SerialDriver::new(1, rec_ctrl, rec_data, 1000);
    rec_drv.start(&mut rec_dev, LineCoding::default(), 0)?;
    let mut now_ns = 1_000_000_000u64;
    let mut leaked_grants = 0usize;
    let mut leaked_leases = 0usize;
    let mut leaked_buffer_bytes = 0usize;

    for c in 0..recovery_cycles {
        let cid = 9000 + c as u64;
        let lid = pool.open(
            rec_drv.driver_id(),
            cid,
            rec_drv.instance_id(),
            rec_dev.port.data_interface,
            SERIAL_DEFAULT_RING_BYTES,
            LineCoding::default(),
        )?;
        let fault = match c % 3 {
            0 => {
                rec_dev.enqueue_in(SerialReplayStep::Disconnect);
                rec_drv
                    .pump_io(&mut rec_dev, &mut pool, lid, 1, 1)
                    .err()
                    .ok_or(SerialError::DriverFault(String::from(
                        "expected disconnect error",
                    )))?
            }
            1 => {
                rec_dev.enqueue_in(SerialReplayStep::StallIn);
                rec_drv
                    .pump_io(&mut rec_dev, &mut pool, lid, 1, 1)
                    .err()
                    .ok_or(SerialError::DriverFault(String::from(
                        "expected stall error",
                    )))?
            }
            _ => {
                rec_dev.enqueue_in(SerialReplayStep::TimeoutIn);
                if sup.handle_fault(
                    rec_drv.driver_id(),
                    &SerialError::TransferTimeout,
                    now_ns,
                    false,
                    &mut rec_dev,
                    &mut pool,
                ) != SerialWatchdogOutcome::Healthy
                {
                    return Err(SerialError::DriverFault(String::from(
                        "unexpected premature watchdog trip",
                    )));
                }
                SerialError::TransferTimeout
            }
        };
        let outcome = sup.handle_fault(
            rec_drv.driver_id(),
            &fault,
            now_ns,
            false,
            &mut rec_dev,
            &mut pool,
        );
        let restart_at = match outcome {
            SerialWatchdogOutcome::RecoveredAfterFault {
                revoked_grants,
                revoked_leases,
                restart_decision:
                    crate::driver_service::RestartDecision::ScheduleRestartAt { restart_at_ns, .. },
                ..
            } => {
                if revoked_grants == 0 || revoked_leases != 1 {
                    return Err(SerialError::DriverFault(String::from(
                        "lease/grant revocation mismatch",
                    )));
                }
                restart_at_ns
            }
            _ => {
                return Err(SerialError::DriverFault(String::from(
                    "unexpected watchdog outcome",
                )));
            }
        };
        leaked_grants += rec_dev.grants.active_count();
        leaked_leases += pool.active_leases();
        leaked_buffer_bytes += pool.active_buffer_bytes();

        now_ns = restart_at;
        rec_drv = sup.restart_driver(now_ns, 2 + c as u64, 1001 + c as u64, &mut rec_dev)?;
        rec_drv.start(&mut rec_dev, LineCoding::default(), 0)?;

        // Prove bidirectional loopback still functions immediately after recovery.
        let post_lid = pool.open(
            rec_drv.driver_id(),
            cid + 100_000,
            rec_drv.instance_id(),
            rec_dev.port.data_interface,
            SERIAL_DEFAULT_RING_BYTES,
            LineCoding::default(),
        )?;
        pool.write_tx_exact(post_lid, cid + 100_000, b"PING")?;
        let batch = rec_drv.pump_io(&mut rec_dev, &mut pool, post_lid, 1, 1)?;
        let mut ack = [0u8; 4];
        let got = pool.read_rx(post_lid, cid + 100_000, &mut ack)?;
        pool.release(post_lid, cid + 100_000)?;
        if batch.tx_sent != 4 || batch.rx_received != 4 || got != 4 || &ack != b"PING" {
            return Err(SerialError::DriverFault(String::from(
                "post-recovery loopback mismatch",
            )));
        }

        sup.policy
            .on_manual_start()
            .map_err(|e| SerialError::DriverFault(String::from(e)))?;
        now_ns += 500_000_000;
    }

    let _ = rec_dev.quiesce_and_revoke();
    leaked_grants += rec_dev.grants.active_count();
    leaked_leases += pool.active_leases();
    leaked_buffer_bytes += pool.active_buffer_bytes();
    let passed = cdc_acm_passed
        && ftdi_passed
        && cp210x_passed
        && blocked == checks
        && leaked_grants == 0
        && leaked_leases == 0
        && leaked_buffer_bytes == 0;

    Ok(SerialSelftestReport {
        passed,
        cdc_acm_passed,
        ftdi_passed,
        cp210x_passed,
        isolation_checks: checks,
        unauthorized_blocked: blocked,
        recovery_cycles,
        leaked_grants,
        leaked_leases,
        leaked_buffer_bytes,
    })
}
