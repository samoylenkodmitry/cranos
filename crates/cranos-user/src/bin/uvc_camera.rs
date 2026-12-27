#![no_main]
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;
#[path = "../worker_abi.rs"]
mod sys;

use core::arch::asm;

use cranos_runtime::driver_sdk::{
    GRANT_INFO_WIRE_LEN, GRANT_KIND_USB_INTERFACE, GrantHandle, GrantInfoEntry, MAX_DRIVER_GRANTS,
    USB_BULK_HDR_LEN, USB_CONTROL_HDR_LEN, USB_EP_DESC_WIRE_LEN, USB_IFACE_DESC_HDR_LEN,
    USB_MAX_BULK_LEN, USB_MAX_CONTROL_LEN, USB_MAX_IFACE_EPS, UsbBulkReqHeader,
    UsbControlReqHeader, UsbInterfaceDesc,
};
use cranos_runtime::driver_service::{SVC_IPC_HDR_LEN, SVC_MAX_PAYLOAD_LEN};
use cranos_runtime::usb_uvc::{
    FrameLeaseId, FrameLeasePool, MediatedUsbHost, UVC_DEFAULT_LEASE_SLOTS, UVC_MAX_FRAME_BYTES,
    UvcCameraDriver, UvcError, UvcPixelFormat, frame_fnv1a64,
};

struct Ring3SyscallUsbHost {
    ctrl_buf: Vec<u8>,
    bulk_buf: Vec<u8>,
}

impl Ring3SyscallUsbHost {
    fn new() -> Self {
        Self {
            ctrl_buf: vec![0u8; USB_CONTROL_HDR_LEN + USB_MAX_CONTROL_LEN],
            bulk_buf: vec![0u8; USB_BULK_HDR_LEN + USB_MAX_BULK_LEN],
        }
    }
}

impl MediatedUsbHost for Ring3SyscallUsbHost {
    fn usb_desc(&mut self, handle: GrantHandle) -> Result<UsbInterfaceDesc, i64> {
        let mut raw = [0u8; USB_IFACE_DESC_HDR_LEN + USB_MAX_IFACE_EPS * USB_EP_DESC_WIRE_LEN];
        let n = sys::drv_usb_desc(handle.0, &mut raw);
        if n < 0 {
            return Err(n);
        }
        UsbInterfaceDesc::decode(&raw[..n as usize]).ok_or(sys::EIO)
    }

    fn usb_control(
        &mut self,
        handle: GrantHandle,
        setup: [u8; 8],
        data_out: &[u8],
        data_in: &mut [u8],
    ) -> Result<usize, i64> {
        let dir_in = (setup[0] & 0x80) != 0;
        let w_len = usize::from(u16::from_le_bytes([setup[6], setup[7]]));
        if w_len > USB_MAX_CONTROL_LEN {
            return Err(sys::EINVAL);
        }
        if dir_in {
            if data_in.len() < w_len {
                return Err(sys::EINVAL);
            }
        } else if data_out.len() != w_len {
            return Err(sys::EINVAL);
        }
        let total = USB_CONTROL_HDR_LEN + w_len;
        let hdr = UsbControlReqHeader {
            setup,
            timeout_ms: 1_000,
        };
        self.ctrl_buf[..USB_CONTROL_HDR_LEN].copy_from_slice(&hdr.encode());
        if !dir_in && w_len > 0 {
            self.ctrl_buf[USB_CONTROL_HDR_LEN..total].copy_from_slice(data_out);
        }
        let n = sys::drv_usb_control(handle.0, &mut self.ctrl_buf[..total]);
        if n < 0 {
            return Err(n);
        }
        let got = n as usize;
        if dir_in && got > 0 {
            if got > data_in.len() {
                return Err(sys::EIO);
            }
            data_in[..got]
                .copy_from_slice(&self.ctrl_buf[USB_CONTROL_HDR_LEN..USB_CONTROL_HDR_LEN + got]);
        }
        Ok(got)
    }

    fn usb_bulk_in(
        &mut self,
        handle: GrantHandle,
        ep_addr: u8,
        dst: &mut [u8],
    ) -> Result<usize, i64> {
        if dst.is_empty() || dst.len() > USB_MAX_BULK_LEN {
            return Err(sys::EINVAL);
        }
        let total = USB_BULK_HDR_LEN + dst.len();
        let hdr = UsbBulkReqHeader {
            ep_addr,
            timeout_ms: 500,
        };
        self.bulk_buf[..USB_BULK_HDR_LEN].copy_from_slice(&hdr.encode());
        let n = sys::drv_usb_bulk_in(handle.0, &mut self.bulk_buf[..total]);
        if n < 0 {
            return Err(n);
        }
        let got = n as usize;
        if got > dst.len() {
            return Err(sys::EIO);
        }
        dst[..got].copy_from_slice(&self.bulk_buf[USB_BULK_HDR_LEN..USB_BULK_HDR_LEN + got]);
        Ok(got)
    }

    fn usb_reset_ep(&mut self, handle: GrantHandle, ep_addr: u8) -> Result<(), i64> {
        let rc = sys::drv_usb_reset_ep(handle.0, ep_addr);
        if rc < 0 { Err(rc) } else { Ok(()) }
    }
}

fn find_usb_grant() -> Result<GrantHandle, i32> {
    let mut buf = [0u8; GRANT_INFO_WIRE_LEN * MAX_DRIVER_GRANTS];
    let n = sys::drv_info(&mut buf);
    if n <= 0 || !(n as usize).is_multiple_of(GRANT_INFO_WIRE_LEN) {
        eprintln!("uvc_camera: drv_info failed: {n}");
        return Err(10);
    }
    for chunk in buf[..n as usize].as_chunks::<GRANT_INFO_WIRE_LEN>().0 {
        let Some(entry) = GrantInfoEntry::decode(chunk) else {
            return Err(11);
        };
        if entry.kind == GRANT_KIND_USB_INTERFACE {
            return Ok(entry.handle);
        }
    }
    eprintln!("uvc_camera: missing USB_INTERFACE grant");
    Err(12)
}

fn run_grant_isolation_audit(
    host: &mut Ring3SyscallUsbHost,
    handle: GrantHandle,
) -> Result<(), i32> {
    let mut scratch = [0u8; 64];
    // 1. Ungranted bulk endpoint must be rejected (EACCES).
    if host.usb_bulk_in(handle, 0x8F, &mut scratch).is_ok() {
        eprintln!("uvc_camera: ungranted endpoint 0x8F unexpectedly succeeded");
        return Err(20);
    }
    // 2. Spoofed grant handle must be rejected.
    if host.usb_desc(GrantHandle(0xDEAD_BEEF)).is_ok() {
        eprintln!("uvc_camera: spoofed handle unexpectedly succeeded");
        return Err(21);
    }
    // 3. Forbidden device-wide SET_ADDRESS control setup must be rejected (EACCES).
    let set_addr = [0x00, 5, 2, 0, 0, 0, 0, 0];
    if host.usb_control(handle, set_addr, &[], &mut []).is_ok() {
        eprintln!("uvc_camera: forbidden SET_ADDRESS unexpectedly succeeded");
        return Err(22);
    }
    Ok(())
}

fn parse_format_mode(spec: &str) -> (UvcPixelFormat, u16, u16) {
    match spec {
        "mjpeg" | "mjpeg:160x120" => (UvcPixelFormat::Mjpeg, 160, 120),
        _ => (UvcPixelFormat::Yuy2, 32, 16),
    }
}

fn poll_one_frame_with_stall_recovery(
    driver: &mut UvcCameraDriver,
    host: &mut Ring3SyscallUsbHost,
    pool: &mut FrameLeasePool,
    client_id: u64,
    resets: &mut u32,
) -> Result<cranos_runtime::usb_uvc::FrameLease, UvcError> {
    for _ in 0..8 {
        match driver.poll_frame(host, pool, client_id, 64) {
            Ok(Some(lease)) => return Ok(lease),
            Ok(None) => return Err(UvcError::TransferTimeout),
            Err(UvcError::TransferStalled) => {
                driver.reset_endpoint(host)?;
                *resets = resets.saturating_add(1);
            }
            Err(err) => return Err(err),
        }
    }
    Err(UvcError::TransferTimeout)
}

fn run_trial(do_audit: bool, format_spec: &str, want_frames: usize) -> i32 {
    let handle = match find_usb_grant() {
        Ok(h) => h,
        Err(rc) => return rc,
    };
    let mut host = Ring3SyscallUsbHost::new();
    if do_audit && let Err(rc) = run_grant_isolation_audit(&mut host, handle) {
        return rc;
    }
    let (fmt, w, h) = parse_format_mode(format_spec);
    let mut driver = UvcCameraDriver::new(1, handle);
    let stream = match driver.start(&mut host, fmt, w, h) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("uvc_camera: start failed: {err:?}");
            return 30;
        }
    };
    let mut pool = match FrameLeasePool::new(
        UVC_DEFAULT_LEASE_SLOTS,
        stream.max_frame_bytes.min(UVC_MAX_FRAME_BYTES),
    ) {
        Ok(p) => p,
        Err(_) => return 31,
    };
    let mut resets = 0u32;
    let mut checksums = String::new();
    for idx in 0..want_frames {
        let lease = match poll_one_frame_with_stall_recovery(
            &mut driver,
            &mut host,
            &mut pool,
            1,
            &mut resets,
        ) {
            Ok(l) => l,
            Err(err) => {
                let _ = pool.revoke_all();
                eprintln!("uvc_camera: frame {idx} failed: {err:?}");
                return 32;
            }
        };
        let Ok((_meta, data)) = pool.read(lease.id) else {
            return 33;
        };
        let csum = frame_fnv1a64(data);
        if idx > 0 {
            checksums.push(',');
        }
        use core::fmt::Write as _;
        let _ = write!(checksums, "{csum:016x}");
        if pool.release(lease.id).is_err() {
            return 34;
        }
    }
    if pool.active_leases() != 0 || pool.active_bytes() != 0 {
        eprintln!("uvc_camera: frame lease leak after trial");
        return 35;
    }
    println!(
        "UVC_TRIAL_OK format={} {}x{} frames={} resets={} active_leases=0 checksums={}",
        stream.pixel_format.as_str(),
        stream.width,
        stream.height,
        want_frames,
        resets,
        checksums
    );
    0
}

fn send_svc_reply(req_id: u64, status: i32, payload: &[u8]) -> bool {
    let len = payload.len().min(SVC_MAX_PAYLOAD_LEN);
    let mut frame = [0u8; SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN];
    frame[0..8].copy_from_slice(&req_id.to_le_bytes());
    frame[8..12].copy_from_slice(&status.to_le_bytes());
    frame[12..16].copy_from_slice(&(len as u32).to_le_bytes());
    frame[SVC_IPC_HDR_LEN..SVC_IPC_HDR_LEN + len].copy_from_slice(&payload[..len]);
    sys::drv_svc_reply(&frame[..SVC_IPC_HDR_LEN + len]) == 0
}

fn run_service() -> i32 {
    let handle = match find_usb_grant() {
        Ok(h) => h,
        Err(rc) => return rc,
    };
    let mut host = Ring3SyscallUsbHost::new();
    let mut driver = UvcCameraDriver::new(1, handle);
    let mut pool: Option<FrameLeasePool> = None;
    let mut held_leases: Vec<FrameLeaseId> = Vec::new();
    let mut frames_served = 0u64;
    let mut resets = 0u32;

    let mut req_buf = [0u8; SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN];
    loop {
        let got = sys::drv_svc_poll_req(&mut req_buf);
        if got == sys::EAGAIN {
            core::hint::spin_loop();
            continue;
        }
        if got < SVC_IPC_HDR_LEN as i64 {
            if let Some(p) = pool.as_mut() {
                let _ = p.revoke_all();
            }
            return 40;
        }
        let req_id = u64::from_le_bytes(req_buf[0..8].try_into().unwrap());
        let plen = u32::from_le_bytes(req_buf[12..16].try_into().unwrap()) as usize;
        if SVC_IPC_HDR_LEN + plen != got as usize {
            let _ = send_svc_reply(req_id, -1, b"UVC_BAD_FRAME");
            continue;
        }
        let cmd =
            core::str::from_utf8(&req_buf[SVC_IPC_HDR_LEN..SVC_IPC_HDR_LEN + plen]).unwrap_or("");

        if cmd == "status" {
            let active_l = pool.as_ref().map_or(0, FrameLeasePool::active_leases);
            let active_b = pool.as_ref().map_or(0, FrameLeasePool::active_bytes);
            let msg = format!(
                "UVC_SVC_OK frames={frames_served} active_leases={active_l} active_bytes={active_b} resets={resets}"
            );
            let _ = send_svc_reply(req_id, 0, msg.as_bytes());
        } else if cmd == "hang" {
            // Intentional hang for Ring-0 watchdog rollback verification.
            let mut spin = 0u64;
            loop {
                spin = spin.wrapping_add(1);
                core::hint::black_box(spin);
            }
        } else if cmd == "crash" {
            // Intentional Ring-3 #UD fault for automated crash rollback verification.
            unsafe {
                asm!("ud2", options(noreturn));
            }
        } else if cmd == "frame" || cmd == "lease_hold" || cmd.starts_with("frame:") {
            let hold_lease = cmd == "lease_hold";
            let fmt_spec = cmd.strip_prefix("frame:").unwrap_or("yuy2");
            let (fmt, w, h) = parse_format_mode(fmt_spec);
            let need_start = driver
                .active_stream()
                .is_none_or(|s| s.pixel_format != fmt || s.width != w || s.height != h);
            if need_start {
                if let Some(p) = pool.as_mut() {
                    let _ = p.revoke_all();
                    held_leases.clear();
                }
                match driver.start(&mut host, fmt, w, h) {
                    Ok(stream) => {
                        match FrameLeasePool::new(
                            UVC_DEFAULT_LEASE_SLOTS,
                            stream.max_frame_bytes.min(UVC_MAX_FRAME_BYTES),
                        ) {
                            Ok(p) => pool = Some(p),
                            Err(_) => {
                                let _ = send_svc_reply(req_id, -1, b"UVC_POOL_ERR");
                                continue;
                            }
                        }
                    }
                    Err(UvcError::DeviceDisconnected) => {
                        let revoked = pool.as_mut().map_or(0, FrameLeasePool::revoke_all);
                        held_leases.clear();
                        let msg =
                            format!("UVC_DISCONNECTED revoked_leases={revoked} active_leases=0");
                        let _ = send_svc_reply(req_id, 0, msg.as_bytes());
                        return 0;
                    }
                    Err(err) => {
                        let msg = format!("UVC_START_ERR {err:?}");
                        let _ = send_svc_reply(req_id, -1, msg.as_bytes());
                        continue;
                    }
                }
            }
            let Some(p) = pool.as_mut() else {
                let _ = send_svc_reply(req_id, -1, b"UVC_NO_POOL");
                continue;
            };
            match poll_one_frame_with_stall_recovery(&mut driver, &mut host, p, 1, &mut resets) {
                Ok(lease) => {
                    let Ok((meta, data)) = p.read(lease.id) else {
                        let _ = send_svc_reply(req_id, -1, b"UVC_LEASE_READ_ERR");
                        continue;
                    };
                    let csum = frame_fnv1a64(data);
                    let (seq, fmt_s, fw, fh, blen) = (
                        meta.seq,
                        meta.format.as_str(),
                        meta.width,
                        meta.height,
                        meta.byte_len,
                    );
                    if hold_lease {
                        held_leases.push(lease.id);
                    } else {
                        let _ = p.release(lease.id);
                    }
                    frames_served = frames_served.saturating_add(1);
                    let msg = format!(
                        "UVC_FRAME_OK seq={seq} fmt={fmt_s} w={fw} h={fh} bytes={blen} fnv1a={csum:016x} active_leases={} resets={resets}",
                        p.active_leases()
                    );
                    let _ = send_svc_reply(req_id, 0, msg.as_bytes());
                }
                Err(UvcError::DeviceDisconnected) => {
                    let revoked = p.revoke_all();
                    held_leases.clear();
                    let active_after = p.active_leases();
                    let msg = format!(
                        "UVC_DISCONNECTED revoked_leases={revoked} active_leases={active_after}"
                    );
                    let _ = send_svc_reply(req_id, 0, msg.as_bytes());
                    return 0;
                }
                Err(err) => {
                    let msg = format!("UVC_FRAME_ERR {err:?}");
                    let _ = send_svc_reply(req_id, -1, msg.as_bytes());
                }
            }
        } else {
            let _ = send_svc_reply(req_id, -1, b"UVC_UNKNOWN_CMD");
        }
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
unsafe extern "C" fn _start(version: u64) -> ! {
    if version != sys::WORKER_ABI_VERSION {
        sys::exit(2);
    }
    unsafe { mem::init() };
    pal::enable_headless();

    let mut mode_buf = [0u8; 64];
    let mut arg2_buf = [0u8; 64];
    let mut arg3_buf = [0u8; 64];
    let mode = sys::argv_str(1, &mut mode_buf).unwrap_or("trial");
    let code = match mode {
        "service" => run_service(),
        "trial" | "autostart" => {
            let arg2 = sys::argv_str(2, &mut arg2_buf).unwrap_or("");
            let do_audit = arg2 == "audit";
            let fmt = if do_audit {
                sys::argv_str(3, &mut arg3_buf).unwrap_or("yuy2")
            } else if !arg2.is_empty() {
                arg2
            } else {
                "yuy2"
            };
            let frames = if do_audit { 3 } else { 1 };
            run_trial(do_audit, fmt, frames)
        }
        "noop" => 0,
        _ => 3,
    };
    sys::exit(code);
}
