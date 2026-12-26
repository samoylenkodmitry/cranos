use alloc::{string::String, vec, vec::Vec};

use crate::driver_sdk::{
    DriverRegistry, GrantHandle, USB_MAX_BULK_LEN, USB_MAX_CONTROL_LEN, UsbInterfaceDesc,
};
use crate::driver_service::{RestartDecision, ServiceRestartPolicy, ServiceRunState};
use crate::worker::{EACCES, EAGAIN, EINVAL, ENODEV, ENOENT};

use super::descriptor::{
    SERIAL_DESC_CONFIG, SERIAL_MAX_CONFIG_BYTES, SerialChipset, SerialError, UsbSerialPortDesc,
    parse_usb_serial_config,
};
use super::lease::{SerialLeaseId, SerialLeasePool};
use super::protocol::{LineCoding, build_line_config_sequence, ftdi_decode_rx_packet};

/// Mediated kernel <-> Ring-3 USB interface transport matching `DRV_OP_USB_*` syscalls.
pub trait MediatedSerialHost {
    fn usb_desc(&mut self, handle: GrantHandle) -> Result<UsbInterfaceDesc, i64>;
    fn usb_control(
        &mut self,
        handle: GrantHandle,
        setup: [u8; 8],
        data_out: &[u8],
        data_in: &mut [u8],
    ) -> Result<usize, i64>;
    fn usb_bulk_out(&mut self, handle: GrantHandle, ep_addr: u8, data: &[u8])
    -> Result<usize, i64>;
    fn usb_bulk_in(
        &mut self,
        handle: GrantHandle,
        ep_addr: u8,
        dst: &mut [u8],
    ) -> Result<usize, i64>;
    fn usb_reset_ep(&mut self, handle: GrantHandle, ep_addr: u8) -> Result<(), i64>;
}

/// Byte counts transferred during one mediated serial driver I/O pump pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SerialIoBatch {
    pub tx_sent: usize,
    pub rx_received: usize,
}

/// Isolated Ring-3 USB serial driver operating strictly through revocable [`GrantHandle`]s and
/// [`MediatedSerialHost`].
#[derive(Clone, Debug)]
pub struct SerialDriver {
    driver_id: u64,
    ctrl_handle: GrantHandle,
    data_handle: GrantHandle,
    instance_id: u64,
    port: Option<UsbSerialPortDesc>,
    line_coding: LineCoding,
    last_modem_status: u8,
    last_line_status: u8,
    tx_scratch: Vec<u8>,
    rx_scratch: Vec<u8>,
    pub tx_chunks_sent: u64,
    pub rx_packets_received: u64,
}

impl SerialDriver {
    /// Creates an isolated serial driver instance bound to its capability grant handles.
    ///
    /// For single-interface bridges (FTDI, CP210x), pass the same handle for both `ctrl_handle`
    /// and `data_handle`. For CDC-ACM, pass the Communication Interface control handle and CDC Data
    /// bulk handle respectively.
    pub fn new(
        driver_id: u64,
        ctrl_handle: GrantHandle,
        data_handle: GrantHandle,
        instance_id: u64,
    ) -> Self {
        Self {
            driver_id,
            ctrl_handle,
            data_handle,
            instance_id,
            port: None,
            line_coding: LineCoding::default(),
            last_modem_status: 0,
            last_line_status: 0,
            tx_scratch: vec![0u8; USB_MAX_BULK_LEN],
            rx_scratch: vec![0u8; USB_MAX_BULK_LEN],
            tx_chunks_sent: 0,
            rx_packets_received: 0,
        }
    }

    pub const fn driver_id(&self) -> u64 {
        self.driver_id
    }

    pub const fn ctrl_handle(&self) -> GrantHandle {
        self.ctrl_handle
    }

    pub const fn data_handle(&self) -> GrantHandle {
        self.data_handle
    }

    pub const fn instance_id(&self) -> u64 {
        self.instance_id
    }

    pub const fn active_port(&self) -> Option<UsbSerialPortDesc> {
        self.port
    }

    pub const fn line_coding(&self) -> LineCoding {
        self.line_coding
    }

    pub const fn hardware_status(&self) -> (u8, u8) {
        (self.last_modem_status, self.last_line_status)
    }

    /// Discovers descriptors, verifies grant scope, selects `desired_port_index`, and programs
    /// initial UART line coding and modem signals.
    pub fn start(
        &mut self,
        host: &mut impl MediatedSerialHost,
        coding: LineCoding,
        desired_port_index: u8,
    ) -> Result<UsbSerialPortDesc, SerialError> {
        let ctrl_desc = host.usb_desc(self.ctrl_handle).map_err(map_usb_errno)?;
        let (data_vid, data_pid, data_interface) = if self.data_handle == self.ctrl_handle {
            (
                ctrl_desc.vendor_id,
                ctrl_desc.product_id,
                ctrl_desc.interface,
            )
        } else {
            let d = host.usb_desc(self.data_handle).map_err(map_usb_errno)?;
            (d.vendor_id, d.product_id, d.interface)
        };
        if ctrl_desc.vendor_id != data_vid || ctrl_desc.product_id != data_pid {
            return Err(SerialError::ChannelMismatch);
        }

        // Two-step standard GET_DESCRIPTOR(CONFIGURATION) via mediated EP0 control.
        let mut hdr = [0u8; 9];
        let hdr_setup = [0x80, 6, 0, SERIAL_DESC_CONFIG, 0, 0, 9, 0];
        let got_hdr = host
            .usb_control(self.ctrl_handle, hdr_setup, &[], &mut hdr)
            .map_err(map_usb_errno)?;
        if got_hdr != 9 || hdr[0] != 9 || hdr[1] != SERIAL_DESC_CONFIG {
            return Err(SerialError::MalformedDescriptor(
                "short config header reply",
            ));
        }
        let total_len = usize::from(u16::from_le_bytes([hdr[2], hdr[3]]));
        let cfg_cap = SERIAL_MAX_CONFIG_BYTES
            .min(USB_MAX_CONTROL_LEN)
            .min(self.rx_scratch.len());
        if !(9..=cfg_cap).contains(&total_len) {
            return Err(SerialError::MalformedDescriptor(
                "config descriptor exceeds mediated EP0 cap",
            ));
        }
        let cfg_buf = &mut self.rx_scratch[..total_len];
        cfg_buf.fill(0);
        let len_le = (total_len as u16).to_le_bytes();
        let full_setup = [0x80, 6, 0, SERIAL_DESC_CONFIG, 0, 0, len_le[0], len_le[1]];
        let got_full = host
            .usb_control(self.ctrl_handle, full_setup, &[], cfg_buf)
            .map_err(map_usb_errno)?;
        if got_full != total_len {
            return Err(SerialError::MalformedDescriptor(
                "truncated config descriptor",
            ));
        }

        let parsed = parse_usb_serial_config(ctrl_desc.vendor_id, ctrl_desc.product_id, cfg_buf)?;
        let port = parsed
            .ports
            .into_iter()
            .find(|p| p.port_index == desired_port_index)
            .ok_or(SerialError::UnsupportedDevice)?;
        if port.control_interface != ctrl_desc.interface || port.data_interface != data_interface {
            return Err(SerialError::ChannelMismatch);
        }

        let ops = build_line_config_sequence(&port, &coding, true)?;
        for op in ops {
            host.usb_control(self.ctrl_handle, op.setup, &op.data_out, &mut [])
                .map_err(map_usb_errno)?;
        }

        self.port = Some(port);
        self.line_coding = coding;
        Ok(port)
    }

    /// Validates and updates UART baud rate, framing, and DTR/RTS over the mediated control grant.
    pub fn set_line_coding(
        &mut self,
        host: &mut impl MediatedSerialHost,
        pool: &mut SerialLeasePool,
        lease_id: SerialLeaseId,
        coding: LineCoding,
    ) -> Result<(), SerialError> {
        let port = self.port.ok_or(SerialError::UnsupportedDevice)?;
        let ops = build_line_config_sequence(&port, &coding, false)?;
        for op in ops {
            host.usb_control(self.ctrl_handle, op.setup, &op.data_out, &mut [])
                .map_err(map_usb_errno)?;
        }
        pool.update_line_coding(lease_id, self.driver_id, self.instance_id, coding)?;
        self.line_coding = coding;
        Ok(())
    }

    /// Recovers from a transient IN or OUT endpoint stall via mediated `DRV_OP_USB_RESET_EP`.
    pub fn reset_endpoints(
        &mut self,
        host: &mut impl MediatedSerialHost,
    ) -> Result<(), SerialError> {
        let port = self.port.ok_or(SerialError::UnsupportedDevice)?;
        host.usb_reset_ep(self.data_handle, port.bulk_in.ep_addr)
            .map_err(map_usb_errno)?;
        host.usb_reset_ep(self.data_handle, port.bulk_out.ep_addr)
            .map_err(map_usb_errno)?;
        Ok(())
    }

    /// Pumps up to `max_tx_chunks` outgoing packets and `max_rx_packets` incoming packets between
    /// the mediated USB endpoints and the caller's bounded [`SerialRingLease`](crate::usb_serial::SerialLeasePool).
    ///
    /// Never pops TX bytes until `usb_bulk_out` succeeds, and halts RX polling cleanly (backpressure)
    /// when free space in the RX ring drops below one endpoint `max_packet_size`.
    pub fn pump_io(
        &mut self,
        host: &mut impl MediatedSerialHost,
        pool: &mut SerialLeasePool,
        lease_id: SerialLeaseId,
        max_tx_chunks: usize,
        max_rx_packets: usize,
    ) -> Result<SerialIoBatch, SerialError> {
        let port = self.port.ok_or(SerialError::UnsupportedDevice)?;
        let mut batch = SerialIoBatch::default();

        let out_mps = usize::from(port.bulk_out.max_packet_size).min(USB_MAX_BULK_LEN);
        for _ in 0..max_tx_chunks {
            let chunk_len = pool.peek_tx_chunk(
                lease_id,
                self.driver_id,
                self.instance_id,
                &mut self.tx_scratch[..out_mps],
            )?;
            if chunk_len == 0 {
                break;
            }
            let sent = match host.usb_bulk_out(
                self.data_handle,
                port.bulk_out.ep_addr,
                &self.tx_scratch[..chunk_len],
            ) {
                Ok(n) => n,
                Err(errno) => {
                    let mapped = map_usb_errno(errno);
                    if mapped == SerialError::TransferTimeout && batch.tx_sent > 0 {
                        break;
                    }
                    return Err(mapped);
                }
            };
            let acked = sent.min(chunk_len);
            if acked == 0 {
                break;
            }
            pool.advance_tx(lease_id, self.driver_id, self.instance_id, acked)?;
            batch.tx_sent = batch.tx_sent.saturating_add(acked);
            self.tx_chunks_sent = self.tx_chunks_sent.saturating_add(1);
        }

        let in_mps = usize::from(port.bulk_in.max_packet_size).min(USB_MAX_BULK_LEN);
        for _ in 0..max_rx_packets {
            let free = pool.rx_free(lease_id, self.driver_id, self.instance_id)?;
            if free < in_mps {
                pool.note_rx_backpressure(lease_id, self.driver_id, self.instance_id)?;
                break;
            }
            let n = match host.usb_bulk_in(
                self.data_handle,
                port.bulk_in.ep_addr,
                &mut self.rx_scratch[..in_mps],
            ) {
                Ok(n) => n,
                Err(errno) => {
                    let mapped = map_usb_errno(errno);
                    if mapped == SerialError::TransferTimeout
                        && (batch.rx_received > 0 || batch.tx_sent > 0)
                    {
                        break;
                    }
                    return Err(mapped);
                }
            };
            let payload = match port.chipset {
                SerialChipset::Ftdi(_) => {
                    let ((modem, line), uart) = ftdi_decode_rx_packet(&self.rx_scratch[..n])?;
                    self.last_modem_status = modem;
                    self.last_line_status = line;
                    uart
                }
                SerialChipset::CdcAcm | SerialChipset::Cp210x => &self.rx_scratch[..n],
            };
            self.rx_packets_received = self.rx_packets_received.saturating_add(1);
            if !payload.is_empty() {
                let staged = pool.stage_rx(lease_id, self.driver_id, self.instance_id, payload)?;
                batch.rx_received = batch.rx_received.saturating_add(staged);
            }
        }

        Ok(batch)
    }
}

pub(crate) fn map_usb_errno(errno: i64) -> SerialError {
    match errno {
        ENODEV | ENOENT => SerialError::DeviceDisconnected,
        EAGAIN => SerialError::TransferTimeout,
        EACCES => SerialError::Unauthorized,
        EINVAL => SerialError::InvalidPayload("invalid USB transfer argument"),
        _ => SerialError::TransferStalled,
    }
}

/// Recovery outcome returned by [`SerialDriverSupervisor::handle_fault`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SerialWatchdogOutcome {
    Healthy,
    RecoveredAfterFault {
        revoked_grants: usize,
        revoked_leases: usize,
        rolled_back_to_revision: Option<u32>,
        restart_decision: RestartDecision,
    },
}

/// Re-attachable hardware target supervised by [`SerialDriverSupervisor`].
pub trait SupervisedSerialDevice {
    fn quiesce_and_revoke(&mut self) -> usize;
    fn reconnect_and_grant(
        &mut self,
        new_instance_id: u64,
    ) -> Result<(GrantHandle, GrantHandle), SerialError>;
}

/// Kernel-side watchdog, zero-leak grant/lease teardown, and rollback supervisor for an isolated
/// Ring-3 USB serial driver.
#[derive(Clone, Debug)]
pub struct SerialDriverSupervisor {
    pub driver_name: String,
    pub max_consecutive_timeouts: u32,
    pub consecutive_timeouts: u32,
    pub watchdog_trips: u64,
    pub clean_recoveries: u64,
    pub rollbacks: u64,
    pub policy: ServiceRestartPolicy,
    pub registry: DriverRegistry,
}

impl SerialDriverSupervisor {
    /// Creates a watchdog supervisor bounding consecutive transfer timeouts before forced teardown.
    pub fn new(driver_name: &str, max_consecutive_timeouts: u32, max_restarts: u32) -> Self {
        Self {
            driver_name: String::from(driver_name),
            max_consecutive_timeouts: max_consecutive_timeouts.max(1),
            consecutive_timeouts: 0,
            watchdog_trips: 0,
            clean_recoveries: 0,
            rollbacks: 0,
            policy: ServiceRestartPolicy::new(max_restarts),
            registry: DriverRegistry::default(),
        }
    }

    /// Resets the consecutive-timeout watchdog counter after healthy bidirectional progress.
    pub fn on_io_progress(&mut self) {
        self.consecutive_timeouts = 0;
    }

    /// Evaluates a driver error against the watchdog threshold, enforcing unconditional grant
    /// revocation, ring-lease revocation, optional rollback, and restart scheduling.
    pub fn handle_fault(
        &mut self,
        driver_id: u64,
        err: &SerialError,
        now_ns: u64,
        rollback_on_fault: bool,
        dev: &mut impl SupervisedSerialDevice,
        pool: &mut SerialLeasePool,
    ) -> SerialWatchdogOutcome {
        if *err == SerialError::TransferTimeout {
            self.consecutive_timeouts = self.consecutive_timeouts.saturating_add(1);
            if self.consecutive_timeouts < self.max_consecutive_timeouts {
                return SerialWatchdogOutcome::Healthy;
            }
            self.watchdog_trips = self.watchdog_trips.saturating_add(1);
        }
        self.consecutive_timeouts = 0;
        let revoked_grants = dev.quiesce_and_revoke();
        let revoked_leases = pool.revoke_driver(driver_id);
        let rolled_back_to_revision = if rollback_on_fault {
            match self.registry.rollback(&self.driver_name) {
                Ok(rev) => {
                    self.rollbacks = self.rollbacks.saturating_add(1);
                    Some(rev)
                }
                Err(_) => None,
            }
        } else {
            None
        };
        let restart_decision = self.policy.on_unexpected_exit(now_ns, false);
        SerialWatchdogOutcome::RecoveredAfterFault {
            revoked_grants,
            revoked_leases,
            rolled_back_to_revision,
            restart_decision,
        }
    }

    /// Relaunches a fresh isolated [`SerialDriver`] with newly minted capability grants once
    /// restart backoff has elapsed.
    pub fn restart_driver(
        &mut self,
        now_ns: u64,
        new_driver_id: u64,
        new_instance_id: u64,
        dev: &mut impl SupervisedSerialDevice,
    ) -> Result<SerialDriver, SerialError> {
        if self.policy.state == ServiceRunState::Backoff && self.policy.restart_due(now_ns) {
            self.policy.on_restart_launched();
        } else {
            self.policy
                .on_manual_start()
                .map_err(|e| SerialError::DriverFault(String::from(e)))?;
        }
        let (ctrl_handle, data_handle) = dev.reconnect_and_grant(new_instance_id)?;
        self.clean_recoveries = self.clean_recoveries.saturating_add(1);
        Ok(SerialDriver::new(
            new_driver_id,
            ctrl_handle,
            data_handle,
            new_instance_id,
        ))
    }
}
