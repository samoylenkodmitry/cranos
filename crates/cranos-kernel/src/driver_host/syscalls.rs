use alloc::vec::Vec;

use cranos_runtime::driver_sdk::{
    DRV_OP_DMA_REQUEST, DRV_OP_HID_POLL, DRV_OP_INFO, DRV_OP_IRQ_POLL, DRV_OP_PCI_CFG_READ,
    DRV_OP_PCI_DMA_INFO, DRV_OP_PCI_DMA_READ, DRV_OP_PCI_DMA_WRITE, DRV_OP_PCI_MMIO_READ,
    DRV_OP_PCI_MMIO_WRITE, DRV_OP_REG_READ, DRV_OP_REG_WRITE, DRV_OP_SVC_POLL_REQ,
    DRV_OP_SVC_REPLY, DRV_OP_USB_BULK_IN, DRV_OP_USB_BULK_OUT, DRV_OP_USB_CONTROL, DRV_OP_USB_DESC,
    DRV_OP_USB_RESET_EP, GRANT_INFO_WIRE_LEN, GrantHandle, GrantTable, HID_REPORT_WIRE_LEN,
    IrqGrantTarget, MAX_DRIVER_GRANTS, PCI_DMA_BUF_HDR_LEN, PCI_MMIO_REQ_WIRE_LEN, PciDmaBufHeader,
    PciMmioReq, USB_BULK_HDR_LEN, USB_CONTROL_HDR_LEN, USB_EP_DESC_WIRE_LEN,
    USB_IFACE_DESC_HDR_LEN, USB_MAX_BULK_LEN, USB_MAX_CONTROL_LEN, USB_MAX_IFACE_EPS,
    USB_MAX_SYSCALL_TIMEOUT_MS, UsbBulkReqHeader, UsbControlReqHeader,
};
use cranos_runtime::driver_service::{
    SVC_IPC_HDR_LEN, SVC_MAX_PAYLOAD_LEN, ServiceChannel, ServiceIpcHeader,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    DriverIoScratchBuf, driver_usb_clamp_timeout_ms, driver_usb_validate_bulk_in_req,
    driver_usb_validate_bulk_out_req, driver_usb_validate_control_req,
};
use cranos_runtime::worker::{EACCES, EAGAIN, EFAULT, EINVAL, ENOENT, ENOSPC};

use crate::process::Space;
use crate::xhci;

use super::pci_binding::*;
use super::state::*;

/// Handles `INT 0x81` `SYS_DRV_OP` for an isolated Ring-3 driver process.
#[allow(clippy::too_many_arguments)]
pub fn handle_syscall(
    grants: &mut GrantTable,
    pci_binding: Option<&mut PciDriverBinding>,
    service_ipc: Option<&mut ServiceChannel>,
    yield_slice: &mut bool,
    space: &mut Space,
    handle_raw: u64,
    op: u64,
    arg0: u64,
    arg1: u64,
) -> i64 {
    match op {
        DRV_OP_INFO => {
            if handle_raw != 0 {
                grants.record_unauthorized();
                return EACCES;
            }
            let mut scratch = [0u8; MAX_DRIVER_GRANTS * GRANT_INFO_WIRE_LEN];
            let len = grants.encode_active_grants_into(&mut scratch).unwrap_or(0);
            let reply = crate::worker::write_sized_reply(space, &scratch[..len], arg0, arg1);
            if reply == EFAULT {
                grants.record_unauthorized();
            }
            reply
        }
        DRV_OP_REG_READ => {
            let Ok(reg) = u16::try_from(arg0) else {
                grants.record_unauthorized();
                return EACCES;
            };
            let dev_id = match grants.authorize_sim_read(GrantHandle(handle_raw), reg) {
                Ok(id) => id,
                Err(e) => return e,
            };
            let mut host = HOST.lock();
            host.ensure_default_sim();
            match host.sim_devices.get_mut(&dev_id) {
                Some(dev) => match dev.read_reg(reg) {
                    Ok(v) => i64::from(v),
                    Err(e) => e,
                },
                None => ENOENT,
            }
        }
        DRV_OP_REG_WRITE => {
            let (Ok(reg), Ok(val)) = (u16::try_from(arg0), u32::try_from(arg1)) else {
                grants.record_unauthorized();
                return EACCES;
            };
            let dev_id = match grants.authorize_sim_write(GrantHandle(handle_raw), reg) {
                Ok(id) => id,
                Err(e) => return e,
            };
            let mut host = HOST.lock();
            host.ensure_default_sim();
            match host.sim_devices.get_mut(&dev_id) {
                Some(dev) => match dev.write_reg(reg, val) {
                    Ok(()) => 0,
                    Err(EACCES) => {
                        grants.granted_ops = grants.granted_ops.saturating_sub(1);
                        grants.record_unauthorized();
                        EACCES
                    }
                    Err(e) => e,
                },
                None => ENOENT,
            }
        }
        DRV_OP_IRQ_POLL => match grants.authorize_irq_target(GrantHandle(handle_raw)) {
            Ok(IrqGrantTarget::Sim(dev_id)) => {
                let mut host = HOST.lock();
                host.ensure_default_sim();
                match host.sim_devices.get_mut(&dev_id) {
                    Some(dev) => i64::from(dev.poll_irq()),
                    None => ENOENT,
                }
            }
            Ok(IrqGrantTarget::Pci { bus, dev, func }) => {
                let Some(binding) = pci_binding.as_deref() else {
                    grants.record_unauthorized();
                    return EACCES;
                };
                match binding.poll_pci_irq(bus, dev, func) {
                    Ok(count) => i64::from(count),
                    Err(e) => {
                        grants.record_unauthorized();
                        e
                    }
                }
            }
            Err(e) => e,
        },
        DRV_OP_DMA_REQUEST => {
            let Ok(bytes) = usize::try_from(arg0) else {
                grants.record_unauthorized();
                return EACCES;
            };
            let active_bdf = pci_binding
                .as_deref()
                .and_then(PciDriverBinding::active_iommu_bdf);
            match grants.authorize_dma_for_bdf(GrantHandle(handle_raw), bytes, active_bdf) {
                Ok(_) => 0,
                Err(e) => e,
            }
        }
        DRV_OP_HID_POLL => {
            let (vid, pid, iface) = match grants.authorize_hid_poll(GrantHandle(handle_raw)) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let Ok(cap) = usize::try_from(arg1) else {
                grants.record_unauthorized();
                return EINVAL;
            };
            if cap < HID_REPORT_WIRE_LEN {
                return ENOSPC;
            }
            // Peek first so a faulting user pointer never drops a hardware report.
            let peeked = {
                let host = HOST.lock();
                host.hid_queue.peek_matching(vid, pid, iface)
            };
            let Some(rep) = peeked else {
                return 0;
            };
            if !space.write_user(arg0, &rep.encode()) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let _ = HOST.lock().hid_queue.pop_matching(vid, pid, iface);
            HID_REPORT_WIRE_LEN as i64
        }
        DRV_OP_USB_DESC => {
            let (instance_id, _vid, _pid, iface) =
                match grants.check_usb_desc(GrantHandle(handle_raw)) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Some(instance_id) = instance_id else {
                return ENOENT;
            };
            let Some(desc) = xhci::generic_usb_desc(instance_id, iface) else {
                return ENOENT;
            };
            let mut scratch =
                [0u8; USB_IFACE_DESC_HDR_LEN + USB_MAX_IFACE_EPS * USB_EP_DESC_WIRE_LEN];
            let len = desc.encode_into(&mut scratch).unwrap_or(0);
            let reply = crate::worker::write_sized_reply(space, &scratch[..len], arg0, arg1);
            if reply >= 0 {
                grants.record_granted();
            } else if reply == EFAULT {
                grants.record_unauthorized();
            }
            reply
        }
        DRV_OP_USB_CONTROL => {
            let (instance_id, _vid, _pid, iface) =
                match grants.check_usb_control(GrantHandle(handle_raw)) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Some(req_len) =
                driver_usb_validate_control_req(arg1, USB_CONTROL_HDR_LEN, USB_MAX_CONTROL_LEN)
            else {
                grants.record_unauthorized();
                return EINVAL;
            };
            let mut rx = SyscallRxScratch::take();
            if !space.read_user_into(arg0, USB_CONTROL_HDR_LEN, &mut rx.0) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some(hdr) = UsbControlReqHeader::decode(&rx.0) else {
                grants.record_unauthorized();
                return EINVAL;
            };
            let w_len = usize::from(hdr.w_length());
            if w_len > USB_MAX_CONTROL_LEN || req_len != USB_CONTROL_HDR_LEN + w_len {
                grants.record_unauthorized();
                return EINVAL;
            }
            let Some(data_va) = arg0.checked_add(USB_CONTROL_HDR_LEN as u64) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            let mut data_in_buf = [0u8; USB_MAX_CONTROL_LEN];
            let data_in_len = if hdr.dir_in() {
                rx.0.clear();
                if !space.user_writable(data_va, w_len) {
                    grants.record_unauthorized();
                    return EFAULT;
                }
                w_len
            } else {
                if w_len > 0 {
                    if !space.read_user_into(data_va, w_len, &mut rx.0) {
                        grants.record_unauthorized();
                        return EFAULT;
                    }
                } else {
                    rx.0.clear();
                }
                0
            };
            let Some(instance_id) = instance_id else {
                return ENOENT;
            };
            let timeout_ms = driver_usb_clamp_timeout_ms(
                hdr.timeout_ms,
                USB_MAX_SYSCALL_TIMEOUT_MS,
                USB_MAX_SYSCALL_TIMEOUT_MS,
            );
            match xhci::generic_usb_control(
                instance_id,
                iface,
                hdr.setup,
                &rx.0,
                &mut data_in_buf[..data_in_len],
                timeout_ms,
            ) {
                Ok(n) => {
                    if hdr.dir_in() && n > 0 && !space.write_user(data_va, &data_in_buf[..n]) {
                        grants.record_unauthorized();
                        return EFAULT;
                    }
                    grants.record_granted();
                    n as i64
                }
                Err(EACCES) => {
                    grants.record_unauthorized();
                    EACCES
                }
                Err(e) => e,
            }
        }
        DRV_OP_USB_BULK_OUT => {
            let (instance_id, _vid, _pid, iface) =
                match grants.check_usb_bulk(GrantHandle(handle_raw)) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Some(payload_len) =
                driver_usb_validate_bulk_out_req(arg1, USB_BULK_HDR_LEN, USB_MAX_BULK_LEN)
            else {
                grants.record_unauthorized();
                return EINVAL;
            };
            let mut rx = SyscallRxScratch::take();
            if !space.read_user_into(arg0, USB_BULK_HDR_LEN, &mut rx.0) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some(hdr) = UsbBulkReqHeader::decode(&rx.0) else {
                grants.record_unauthorized();
                return EINVAL;
            };
            let Some(data_va) = arg0.checked_add(USB_BULK_HDR_LEN as u64) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            if payload_len > 0 {
                if !space.read_user_into(data_va, payload_len, &mut rx.0) {
                    grants.record_unauthorized();
                    return EFAULT;
                }
            } else {
                rx.0.clear();
            }
            let Some(instance_id) = instance_id else {
                return ENOENT;
            };
            let timeout_ms =
                driver_usb_clamp_timeout_ms(hdr.timeout_ms, 20, USB_MAX_SYSCALL_TIMEOUT_MS);
            match xhci::generic_usb_bulk_out(instance_id, iface, hdr.ep_addr, &rx.0, timeout_ms) {
                Ok(n) => {
                    grants.record_granted();
                    n as i64
                }
                Err(EACCES) => {
                    grants.record_unauthorized();
                    EACCES
                }
                Err(e) => e,
            }
        }
        DRV_OP_USB_BULK_IN => {
            let (instance_id, _vid, _pid, iface) =
                match grants.check_usb_bulk(GrantHandle(handle_raw)) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Some(payload_len) =
                driver_usb_validate_bulk_in_req(arg1, USB_BULK_HDR_LEN, USB_MAX_BULK_LEN)
            else {
                grants.record_unauthorized();
                return EINVAL;
            };
            let mut rx = SyscallRxScratch::take();
            if !space.read_user_into(arg0, USB_BULK_HDR_LEN, &mut rx.0) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some(hdr) = UsbBulkReqHeader::decode(&rx.0) else {
                grants.record_unauthorized();
                return EINVAL;
            };
            drop(rx);
            let Some(data_va) = arg0.checked_add(USB_BULK_HDR_LEN as u64) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            if !space.user_writable(data_va, payload_len) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some(instance_id) = instance_id else {
                return ENOENT;
            };
            let timeout_ms =
                driver_usb_clamp_timeout_ms(hdr.timeout_ms, 0, USB_MAX_SYSCALL_TIMEOUT_MS);
            let mut scratch = DriverIoScratchBuf::new();
            let dst = scratch.as_mut_slice(payload_len);
            match xhci::generic_usb_bulk_in(instance_id, iface, hdr.ep_addr, dst, timeout_ms) {
                Ok(n) => {
                    if n > 0 && !space.write_user(data_va, &dst[..n]) {
                        grants.record_unauthorized();
                        return EFAULT;
                    }
                    grants.record_granted();
                    n as i64
                }
                Err(EACCES) => {
                    grants.record_unauthorized();
                    EACCES
                }
                Err(e) => e,
            }
        }
        DRV_OP_USB_RESET_EP => {
            let (instance_id, _vid, _pid, iface) =
                match grants.check_usb_bulk(GrantHandle(handle_raw)) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Ok(ep_addr) = u8::try_from(arg0) else {
                grants.record_unauthorized();
                return EINVAL;
            };
            if arg1 != 0 {
                grants.record_unauthorized();
                return EINVAL;
            }
            let Some(instance_id) = instance_id else {
                return ENOENT;
            };
            match xhci::generic_usb_reset_ep(instance_id, iface, ep_addr) {
                Ok(()) => {
                    grants.record_granted();
                    0
                }
                Err(EACCES) => {
                    grants.record_unauthorized();
                    EACCES
                }
                Err(e) => e,
            }
        }
        DRV_OP_PCI_CFG_READ => {
            if arg1 != 0 {
                grants.record_unauthorized();
                return EINVAL;
            }
            let Ok(offset) = u32::try_from(arg0) else {
                grants.record_unauthorized();
                return EINVAL;
            };
            let (bus, dev, func) = match grants.check_pci_cfg_read(GrantHandle(handle_raw), offset)
            {
                Ok(v) => v,
                Err(e) => return e,
            };
            let Some(pci) = pci_binding else {
                grants.record_unauthorized();
                return EACCES;
            };
            match pci.cfg_read32(bus, dev, func, offset) {
                Ok(val) => {
                    grants.record_granted();
                    i64::from(val)
                }
                Err(e) => {
                    if e == EACCES {
                        grants.record_unauthorized();
                    }
                    e
                }
            }
        }
        DRV_OP_PCI_MMIO_READ => {
            if arg1 != PCI_MMIO_REQ_WIRE_LEN as u64 {
                grants.record_unauthorized();
                return EINVAL;
            }
            let mut rx = SyscallRxScratch::take();
            if !space.read_user_into(arg0, PCI_MMIO_REQ_WIRE_LEN, &mut rx.0) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some(mut req) = PciMmioReq::decode(&rx.0) else {
                grants.record_unauthorized();
                return EINVAL;
            };
            drop(rx);
            let (bus, dev, func, bar_index) =
                match grants.check_pci_mmio_read(GrantHandle(handle_raw), req) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Some(pci) = pci_binding else {
                grants.record_unauthorized();
                return EACCES;
            };
            let val = match pci.mmio_read(bus, dev, func, bar_index, req) {
                Ok(v) => v,
                Err(e) => {
                    if e == EACCES {
                        grants.record_unauthorized();
                    }
                    return e;
                }
            };
            req.value = val;
            if !space.write_user(arg0, &req.encode()) {
                grants.record_unauthorized();
                return EFAULT;
            }
            grants.record_granted();
            0
        }
        DRV_OP_PCI_MMIO_WRITE => {
            if arg1 != PCI_MMIO_REQ_WIRE_LEN as u64 {
                grants.record_unauthorized();
                return EINVAL;
            }
            let mut rx = SyscallRxScratch::take();
            if !space.read_user_into(arg0, PCI_MMIO_REQ_WIRE_LEN, &mut rx.0) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some(req) = PciMmioReq::decode(&rx.0) else {
                grants.record_unauthorized();
                return EINVAL;
            };
            drop(rx);
            let (bus, dev, func, bar_index) =
                match grants.check_pci_mmio_write(GrantHandle(handle_raw), req) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Some(pci) = pci_binding else {
                grants.record_unauthorized();
                return EACCES;
            };
            match pci.mmio_write(bus, dev, func, bar_index, req) {
                Ok(()) => {
                    grants.record_granted();
                    0
                }
                Err(e) => {
                    if e == EACCES {
                        grants.record_unauthorized();
                    }
                    e
                }
            }
        }
        DRV_OP_PCI_DMA_INFO => {
            let active_bdf = pci_binding
                .as_deref()
                .and_then(PciDriverBinding::active_iommu_bdf);
            let (bus, dev, func, _) =
                match grants.check_pci_dma_info(GrantHandle(handle_raw), active_bdf) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
            let Some(pci) = pci_binding else {
                grants.record_unauthorized();
                return EACCES;
            };
            let info = match pci.dma_info(bus, dev, func) {
                Ok(v) => v,
                Err(e) => {
                    if e == EACCES {
                        grants.record_unauthorized();
                    }
                    return e;
                }
            };
            let encoded = info.encode();
            let reply = crate::worker::write_sized_reply(space, &encoded, arg0, arg1);
            if reply >= 0 {
                grants.record_granted();
            } else if reply == EFAULT {
                grants.record_unauthorized();
            }
            reply
        }
        DRV_OP_PCI_DMA_WRITE => {
            let Ok(req_len) = usize::try_from(arg1) else {
                grants.record_unauthorized();
                return EINVAL;
            };
            let mut rx = SyscallRxScratch::take();
            if !space.read_user_into(arg0, PCI_DMA_BUF_HDR_LEN, &mut rx.0) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some((dma_offset, payload_len)) =
                PciDmaBufHeader::validate_copy_request(req_len, &rx.0)
            else {
                grants.record_unauthorized();
                return EINVAL;
            };
            let active_bdf = pci_binding
                .as_deref()
                .and_then(PciDriverBinding::active_iommu_bdf);
            let (bus, dev, func) = match grants.check_pci_dma_copy(
                GrantHandle(handle_raw),
                dma_offset,
                payload_len,
                active_bdf,
            ) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let Some(data_va) = arg0.checked_add(PCI_DMA_BUF_HDR_LEN as u64) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            if !space.read_user_into(data_va, payload_len, &mut rx.0) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some(pci) = pci_binding else {
                grants.record_unauthorized();
                return EACCES;
            };
            match pci.dma_write(bus, dev, func, dma_offset, &rx.0) {
                Ok(n) => {
                    grants.record_granted();
                    n as i64
                }
                Err(e) => {
                    if e == EACCES {
                        grants.record_unauthorized();
                    }
                    e
                }
            }
        }
        DRV_OP_PCI_DMA_READ => {
            let Ok(req_len) = usize::try_from(arg1) else {
                grants.record_unauthorized();
                return EINVAL;
            };
            let mut rx = SyscallRxScratch::take();
            if !space.read_user_into(arg0, PCI_DMA_BUF_HDR_LEN, &mut rx.0) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some((dma_offset, payload_len)) =
                PciDmaBufHeader::validate_copy_request(req_len, &rx.0)
            else {
                grants.record_unauthorized();
                return EINVAL;
            };
            drop(rx);
            let active_bdf = pci_binding
                .as_deref()
                .and_then(PciDriverBinding::active_iommu_bdf);
            let (bus, dev, func) = match grants.check_pci_dma_copy(
                GrantHandle(handle_raw),
                dma_offset,
                payload_len,
                active_bdf,
            ) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let Some(data_va) = arg0.checked_add(PCI_DMA_BUF_HDR_LEN as u64) else {
                grants.record_unauthorized();
                return EFAULT;
            };
            if !space.user_writable(data_va, payload_len) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some(pci) = pci_binding else {
                grants.record_unauthorized();
                return EACCES;
            };
            // Stream DMA reads through a 512-byte stack scratch buffer so high-frequency Ring-3
            // virtqueue/IGB polling and sector reads execute with zero kernel heap allocations.
            let mut scratch = [0u8; 512];
            let mut copied = 0usize;
            while copied < payload_len {
                let chunk = (payload_len - copied).min(scratch.len());
                match pci.dma_read(bus, dev, func, dma_offset + copied, &mut scratch[..chunk]) {
                    Ok(n) => {
                        if !space.write_user(data_va + copied as u64, &scratch[..n]) {
                            grants.record_unauthorized();
                            return EFAULT;
                        }
                        copied += n;
                    }
                    Err(e) => {
                        if e == EACCES {
                            grants.record_unauthorized();
                        }
                        return e;
                    }
                }
            }
            grants.record_granted();
            copied as i64
        }
        DRV_OP_SVC_POLL_REQ => {
            if handle_raw != 0 {
                grants.record_unauthorized();
                return EACCES;
            }
            let Some(ch) = service_ipc else {
                grants.record_unauthorized();
                return EACCES;
            };
            let Ok(cap) = usize::try_from(arg1) else {
                return EINVAL;
            };
            let Some((req_id, payload)) = ch.peek_next_request() else {
                *yield_slice = true;
                return EAGAIN;
            };
            let total = SVC_IPC_HDR_LEN + payload.len();
            if cap < total {
                return ENOSPC;
            }
            if !space.user_writable(arg0, total) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let hdr = ServiceIpcHeader {
                req_id,
                status: 0,
                payload_len: payload.len() as u32,
            }
            .encode();
            if !space.write_user(arg0, &hdr)
                || (!payload.is_empty()
                    && !space.write_user(arg0 + SVC_IPC_HDR_LEN as u64, payload))
            {
                grants.record_unauthorized();
                return EFAULT;
            }
            let _ = ch.commit_in_flight(req_id);
            grants.record_granted();
            total as i64
        }
        DRV_OP_SVC_REPLY => {
            if handle_raw != 0 {
                grants.record_unauthorized();
                return EACCES;
            }
            let Some(ch) = service_ipc else {
                grants.record_unauthorized();
                return EACCES;
            };
            let Ok(frame_len) = usize::try_from(arg1) else {
                return EINVAL;
            };
            if !(SVC_IPC_HDR_LEN..=SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN).contains(&frame_len) {
                return EINVAL;
            }
            let mut rx = SyscallRxScratch::take();
            if !space.read_user_into(arg0, SVC_IPC_HDR_LEN, &mut rx.0) {
                grants.record_unauthorized();
                return EFAULT;
            }
            let Some(hdr) = ServiceIpcHeader::decode(&rx.0) else {
                return EINVAL;
            };
            drop(rx);
            let payload_len = hdr.payload_len as usize;
            if frame_len != SVC_IPC_HDR_LEN + payload_len {
                return EINVAL;
            }
            let payload = if payload_len > 0 {
                let Some(data_va) = arg0.checked_add(SVC_IPC_HDR_LEN as u64) else {
                    grants.record_unauthorized();
                    return EFAULT;
                };
                let Some(bytes) = space.read_user(data_va, payload_len) else {
                    grants.record_unauthorized();
                    return EFAULT;
                };
                bytes
            } else {
                Vec::new()
            };
            match ch.submit_reply(hdr.req_id, hdr.status, payload) {
                Ok(()) => {
                    grants.record_granted();
                    0
                }
                Err(e) => e,
            }
        }
        _ => {
            grants.record_unauthorized();
            EACCES
        }
    }
}
