use cranos_runtime::driver_sdk::{
    GrantHandle, GrantTable, USB_BULK_HDR_LEN, USB_CONTROL_HDR_LEN, USB_EP_DESC_WIRE_LEN,
    USB_IFACE_DESC_HDR_LEN, USB_MAX_BULK_LEN, USB_MAX_CONTROL_LEN, USB_MAX_IFACE_EPS,
    USB_MAX_SYSCALL_TIMEOUT_MS, UsbBulkReqHeader, UsbControlReqHeader,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    DriverIoScratchBuf, driver_usb_clamp_timeout_ms, driver_usb_validate_bulk_in_req,
    driver_usb_validate_bulk_out_req, driver_usb_validate_control_req,
};
use cranos_runtime::worker::{EACCES, EFAULT, EINVAL, ENOENT};

use crate::process::Space;
use crate::xhci;

use super::super::state::SyscallRxScratch;
use super::dispatch::SyscallArgs;

pub(super) fn handle_usb_desc(
    grants: &mut GrantTable,
    space: &mut Space,
    args: SyscallArgs,
) -> i64 {
    let (instance_id, _vid, _pid, iface) = match grants.check_usb_desc(GrantHandle(args.handle_raw))
    {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Some(instance_id) = instance_id else {
        return ENOENT;
    };
    let Some(desc) = xhci::generic_usb_desc(instance_id, iface) else {
        return ENOENT;
    };
    let mut scratch = [0u8; USB_IFACE_DESC_HDR_LEN + USB_MAX_IFACE_EPS * USB_EP_DESC_WIRE_LEN];
    let len = desc.encode_into(&mut scratch).unwrap_or(0);
    let reply = crate::worker::write_sized_reply(space, &scratch[..len], args.arg0, args.arg1);
    if reply >= 0 {
        grants.record_granted();
    } else if reply == EFAULT {
        grants.record_unauthorized();
    }
    reply
}

pub(super) fn handle_usb_control(
    grants: &mut GrantTable,
    space: &mut Space,
    args: SyscallArgs,
) -> i64 {
    let (instance_id, _vid, _pid, iface) =
        match grants.check_usb_control(GrantHandle(args.handle_raw)) {
            Ok(v) => v,
            Err(e) => return e,
        };
    let Some(req_len) =
        driver_usb_validate_control_req(args.arg1, USB_CONTROL_HDR_LEN, USB_MAX_CONTROL_LEN)
    else {
        grants.record_unauthorized();
        return EINVAL;
    };
    let mut rx = SyscallRxScratch::take();
    if !space.read_user_into(args.arg0, USB_CONTROL_HDR_LEN, &mut rx.0) {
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
    let Some(data_va) = args.arg0.checked_add(USB_CONTROL_HDR_LEN as u64) else {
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

pub(super) fn handle_usb_bulk_out(
    grants: &mut GrantTable,
    space: &mut Space,
    args: SyscallArgs,
) -> i64 {
    let (instance_id, _vid, _pid, iface) = match grants.check_usb_bulk(GrantHandle(args.handle_raw))
    {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Some(payload_len) =
        driver_usb_validate_bulk_out_req(args.arg1, USB_BULK_HDR_LEN, USB_MAX_BULK_LEN)
    else {
        grants.record_unauthorized();
        return EINVAL;
    };
    let mut rx = SyscallRxScratch::take();
    if !space.read_user_into(args.arg0, USB_BULK_HDR_LEN, &mut rx.0) {
        grants.record_unauthorized();
        return EFAULT;
    }
    let Some(hdr) = UsbBulkReqHeader::decode(&rx.0) else {
        grants.record_unauthorized();
        return EINVAL;
    };
    let Some(data_va) = args.arg0.checked_add(USB_BULK_HDR_LEN as u64) else {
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
    let timeout_ms = driver_usb_clamp_timeout_ms(hdr.timeout_ms, 20, USB_MAX_SYSCALL_TIMEOUT_MS);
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

pub(super) fn handle_usb_bulk_in(
    grants: &mut GrantTable,
    space: &mut Space,
    args: SyscallArgs,
) -> i64 {
    let (instance_id, _vid, _pid, iface) = match grants.check_usb_bulk(GrantHandle(args.handle_raw))
    {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Some(payload_len) =
        driver_usb_validate_bulk_in_req(args.arg1, USB_BULK_HDR_LEN, USB_MAX_BULK_LEN)
    else {
        grants.record_unauthorized();
        return EINVAL;
    };
    let mut rx = SyscallRxScratch::take();
    if !space.read_user_into(args.arg0, USB_BULK_HDR_LEN, &mut rx.0) {
        grants.record_unauthorized();
        return EFAULT;
    }
    let Some(hdr) = UsbBulkReqHeader::decode(&rx.0) else {
        grants.record_unauthorized();
        return EINVAL;
    };
    drop(rx);
    let Some(data_va) = args.arg0.checked_add(USB_BULK_HDR_LEN as u64) else {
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
    let timeout_ms = driver_usb_clamp_timeout_ms(hdr.timeout_ms, 0, USB_MAX_SYSCALL_TIMEOUT_MS);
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

pub(super) fn handle_usb_reset_ep(grants: &mut GrantTable, args: SyscallArgs) -> i64 {
    let (instance_id, _vid, _pid, iface) = match grants.check_usb_bulk(GrantHandle(args.handle_raw))
    {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Ok(ep_addr) = u8::try_from(args.arg0) else {
        grants.record_unauthorized();
        return EINVAL;
    };
    if args.arg1 != 0 {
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
