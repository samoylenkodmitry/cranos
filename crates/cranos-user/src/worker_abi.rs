//! Thin Ring-3 `INT 0x81` syscall wrappers for hosted CranOS workers (`x86_64-unknown-cranos`).
#![allow(dead_code)]

use core::arch::asm;

pub use cranos_runtime::worker::*;

#[inline(never)]
pub unsafe fn syscall0(nr: u64) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") nr => ret,
            clobber_abi("C"),
        );
    }
    ret
}

#[inline(never)]
pub unsafe fn syscall1(nr: u64, a0: u64) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") nr => ret,
            in("rdi") a0,
            clobber_abi("C"),
        );
    }
    ret
}

#[inline(never)]
pub unsafe fn syscall2(nr: u64, a0: u64, a1: u64) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") nr => ret,
            in("rdi") a0,
            in("rsi") a1,
            clobber_abi("C"),
        );
    }
    ret
}

#[inline(never)]
pub unsafe fn syscall3(nr: u64, a0: u64, a1: u64, a2: u64) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") nr => ret,
            in("rdi") a0,
            in("rsi") a1,
            in("rdx") a2,
            clobber_abi("C"),
        );
    }
    ret
}

#[inline(never)]
pub unsafe fn syscall4(nr: u64, a0: u64, a1: u64, a2: u64, a3: u64) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") nr => ret,
            in("rdi") a0,
            in("rsi") a1,
            in("rdx") a2,
            in("r10") a3,
            clobber_abi("C"),
        );
    }
    ret
}

#[inline(never)]
pub fn exit(code: i32) -> ! {
    unsafe {
        let _ = syscall1(SYS_EXIT, (code & 0xff) as u64);
        asm!("ud2", options(noreturn));
    }
}

pub fn write(fd: u64, data: &[u8]) -> i64 {
    unsafe { syscall3(SYS_WRITE, fd, data.as_ptr() as u64, data.len() as u64) }
}

pub fn read(fd: u64, buf: &mut [u8]) -> i64 {
    unsafe { syscall3(SYS_READ, fd, buf.as_mut_ptr() as u64, buf.len() as u64) }
}

pub fn open(path: &str, flags: u64) -> i64 {
    unsafe { syscall3(SYS_OPEN, path.as_ptr() as u64, path.len() as u64, flags) }
}

pub fn close(fd: u64) -> i64 {
    unsafe { syscall1(SYS_CLOSE, fd) }
}

pub fn seek(fd: u64, offset: i64, whence: u64) -> i64 {
    unsafe { syscall3(SYS_SEEK, fd, offset as u64, whence) }
}

pub fn stat(path: &str) -> i64 {
    unsafe { syscall2(SYS_STAT, path.as_ptr() as u64, path.len() as u64) }
}

pub fn remove(path: &str) -> i64 {
    unsafe { syscall2(SYS_REMOVE, path.as_ptr() as u64, path.len() as u64) }
}

pub fn list(prefix: &str, buf: &mut [u8]) -> i64 {
    unsafe {
        syscall4(
            SYS_LIST,
            prefix.as_ptr() as u64,
            prefix.len() as u64,
            buf.as_mut_ptr() as u64,
            buf.len() as u64,
        )
    }
}

pub fn argc() -> i64 {
    unsafe { syscall0(SYS_ARGC) }
}

pub fn argv(index: usize, buf: &mut [u8]) -> i64 {
    unsafe {
        syscall3(
            SYS_ARGV,
            index as u64,
            buf.as_mut_ptr() as u64,
            buf.len() as u64,
        )
    }
}

pub fn getenv(key: &str, buf: &mut [u8]) -> i64 {
    unsafe {
        syscall4(
            SYS_GETENV,
            key.as_ptr() as u64,
            key.len() as u64,
            buf.as_mut_ptr() as u64,
            buf.len() as u64,
        )
    }
}

/// Reads CLI argument `index` as UTF-8 `&str` into caller stack scratch without heap allocation.
pub fn argv_str(index: usize, buf: &mut [u8]) -> Option<&str> {
    let n = argv(index, buf);
    let len = usize::try_from(n).ok()?;
    let slice = buf.get(..len)?;
    core::str::from_utf8(slice).ok()
}

/// Reads environment variable `key` as UTF-8 `&str` into caller stack scratch without heap allocation.
pub fn getenv_str<'a>(key: &str, buf: &'a mut [u8]) -> Option<&'a str> {
    let n = getenv(key, buf);
    let len = usize::try_from(n).ok()?;
    let slice = buf.get(..len)?;
    core::str::from_utf8(slice).ok()
}

pub fn clock_nanos() -> u64 {
    unsafe { syscall0(SYS_CLOCK_NANOS) as u64 }
}

pub fn mmap(pages: usize) -> i64 {
    unsafe { syscall1(SYS_MMAP, pages as u64) }
}

pub fn munmap(va: u64, pages: usize) -> i64 {
    unsafe { syscall2(SYS_MUNMAP, va, pages as u64) }
}

pub fn set_tls(va: u64) -> i64 {
    unsafe { syscall1(SYS_SET_TLS, va) }
}

pub fn spawn_wait(req: &[u8], out: &mut [u8]) -> i64 {
    unsafe {
        syscall4(
            SYS_SPAWN_WAIT,
            req.as_ptr() as u64,
            req.len() as u64,
            out.as_mut_ptr() as u64,
            out.len() as u64,
        )
    }
}

pub fn drv_op(handle: u64, op: u64, arg0: u64, arg1: u64) -> i64 {
    unsafe { syscall4(SYS_DRV_OP, handle, op, arg0, arg1) }
}

pub fn drv_info(out: &mut [u8]) -> i64 {
    drv_op(
        0,
        cranos_runtime::driver_sdk::DRV_OP_INFO,
        out.as_mut_ptr() as u64,
        out.len() as u64,
    )
}

pub fn drv_reg_read(handle: u64, reg: u16) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_REG_READ,
        u64::from(reg),
        0,
    )
}

pub fn drv_reg_write(handle: u64, reg: u16, value: u32) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_REG_WRITE,
        u64::from(reg),
        u64::from(value),
    )
}

pub fn drv_irq_poll(handle: u64) -> i64 {
    drv_op(handle, cranos_runtime::driver_sdk::DRV_OP_IRQ_POLL, 0, 0)
}

pub fn drv_dma_request(handle: u64, bytes: usize) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_DMA_REQUEST,
        bytes as u64,
        0,
    )
}

pub fn drv_hid_poll(handle: u64, out: &mut [u8]) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_HID_POLL,
        out.as_mut_ptr() as u64,
        out.len() as u64,
    )
}

pub fn drv_usb_desc(handle: u64, out: &mut [u8]) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_USB_DESC,
        out.as_mut_ptr() as u64,
        out.len() as u64,
    )
}

pub fn drv_usb_control(handle: u64, req_buf: &mut [u8]) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_USB_CONTROL,
        req_buf.as_mut_ptr() as u64,
        req_buf.len() as u64,
    )
}

pub fn drv_usb_bulk_out(handle: u64, req_buf: &[u8]) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_USB_BULK_OUT,
        req_buf.as_ptr() as u64,
        req_buf.len() as u64,
    )
}

pub fn drv_usb_bulk_in(handle: u64, req_buf: &mut [u8]) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_USB_BULK_IN,
        req_buf.as_mut_ptr() as u64,
        req_buf.len() as u64,
    )
}

pub fn drv_usb_reset_ep(handle: u64, ep_addr: u8) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_USB_RESET_EP,
        u64::from(ep_addr),
        0,
    )
}

pub fn drv_pci_cfg_read(handle: u64, offset: u32) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_PCI_CFG_READ,
        u64::from(offset),
        0,
    )
}

pub fn drv_pci_mmio_read(handle: u64, req_buf: &mut [u8]) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_PCI_MMIO_READ,
        req_buf.as_mut_ptr() as u64,
        req_buf.len() as u64,
    )
}

pub fn drv_pci_mmio_write(handle: u64, req_buf: &[u8]) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_PCI_MMIO_WRITE,
        req_buf.as_ptr() as u64,
        req_buf.len() as u64,
    )
}

pub fn drv_pci_dma_info(handle: u64, out: &mut [u8]) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_PCI_DMA_INFO,
        out.as_mut_ptr() as u64,
        out.len() as u64,
    )
}

pub fn drv_pci_dma_write(handle: u64, req_buf: &[u8]) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_PCI_DMA_WRITE,
        req_buf.as_ptr() as u64,
        req_buf.len() as u64,
    )
}

pub fn drv_pci_dma_read(handle: u64, req_buf: &mut [u8]) -> i64 {
    drv_op(
        handle,
        cranos_runtime::driver_sdk::DRV_OP_PCI_DMA_READ,
        req_buf.as_mut_ptr() as u64,
        req_buf.len() as u64,
    )
}

pub fn drv_svc_poll_req(out: &mut [u8]) -> i64 {
    drv_op(
        0,
        cranos_runtime::driver_sdk::DRV_OP_SVC_POLL_REQ,
        out.as_mut_ptr() as u64,
        out.len() as u64,
    )
}

pub fn drv_svc_reply(frame: &[u8]) -> i64 {
    drv_op(
        0,
        cranos_runtime::driver_sdk::DRV_OP_SVC_REPLY,
        frame.as_ptr() as u64,
        frame.len() as u64,
    )
}

/// Sends a raw framed `cranos-abi` service IPC request via `INT 0x81` `SYS_SERVICE_IPC`.
pub fn service_ipc(req: &[u8], out: &mut [u8]) -> i64 {
    unsafe {
        syscall4(
            SYS_SERVICE_IPC,
            req.as_ptr() as u64,
            req.len() as u64,
            out.as_mut_ptr() as u64,
            out.len() as u64,
        )
    }
}

fn service_ipc_exchange<'a>(
    req_id: u64,
    expected_kind: cranos_runtime::service_ipc::ServiceKind,
    expected_op: u16,
    req_bytes: &[u8],
    rx_scratch: &'a mut [u8],
) -> core::result::Result<
    core::result::Result<cranos_runtime::service_ipc::ServiceResponseRef<'a>, i64>,
    i64,
> {
    let n = service_ipc(req_bytes, rx_scratch);
    if n < 0 {
        return Err(n);
    }
    let Ok(reply_len) = usize::try_from(n) else {
        return Err(EINVAL);
    };
    let Some(reply_slice) = rx_scratch.get(..reply_len) else {
        return Err(EINVAL);
    };
    let (reply_req_id, kind, op, outcome) =
        cranos_runtime::service_ipc::decode_response_ref(reply_slice)
            .map_err(cranos_runtime::service_ipc::IpcCodecError::as_errno)?;
    if reply_req_id != req_id || kind != expected_kind || op != expected_op {
        return Err(EINVAL);
    }
    Ok(outcome)
}

/// Encodes borrowed `req`, performs a synchronous `SYS_SERVICE_IPC` round-trip into caller
/// scratch buffers, and returns a zero-allocation borrowed response view bound to `rx_scratch`.
pub fn service_ipc_call_ref<'a>(
    req_id: u64,
    req: &cranos_runtime::service_ipc::ServiceRequestRef<'_>,
    tx_scratch: &mut [u8],
    rx_scratch: &'a mut [u8],
) -> core::result::Result<
    core::result::Result<cranos_runtime::service_ipc::ServiceResponseRef<'a>, i64>,
    i64,
> {
    let req_len = cranos_runtime::service_ipc::encode_request_ref_into(req_id, req, tx_scratch)
        .map_err(cranos_runtime::service_ipc::IpcCodecError::as_errno)?;
    service_ipc_exchange(
        req_id,
        req.kind(),
        req.op(),
        &tx_scratch[..req_len],
        rx_scratch,
    )
}

/// Encodes `req` into `tx_scratch`, performs a synchronous `SYS_SERVICE_IPC` round-trip, and
/// returns a zero-allocation borrowed response view bound to `rx_scratch`.
pub fn service_ipc_call_borrowed<'a>(
    req_id: u64,
    req: &cranos_runtime::service_ipc::ServiceRequest,
    tx_scratch: &mut [u8],
    rx_scratch: &'a mut [u8],
) -> core::result::Result<
    core::result::Result<cranos_runtime::service_ipc::ServiceResponseRef<'a>, i64>,
    i64,
> {
    let req_len = cranos_runtime::service_ipc::encode_request_into(req_id, req, tx_scratch)
        .map_err(cranos_runtime::service_ipc::IpcCodecError::as_errno)?;
    service_ipc_exchange(
        req_id,
        req.kind(),
        req.op(),
        &tx_scratch[..req_len],
        rx_scratch,
    )
}

/// Encodes `req`, performs a synchronous `SYS_SERVICE_IPC` round-trip into caller scratch buffers,
/// and strictly verifies the returned `req_id`, `kind`, and `op`.
pub fn service_ipc_call(
    req_id: u64,
    req: &cranos_runtime::service_ipc::ServiceRequest,
    tx_scratch: &mut [u8],
    rx_scratch: &mut [u8],
) -> core::result::Result<
    core::result::Result<cranos_runtime::service_ipc::ServiceResponse, i64>,
    i64,
> {
    service_ipc_call_borrowed(req_id, req, tx_scratch, rx_scratch)
        .map(|outcome| outcome.map(|resp| resp.to_owned()))
}

/// Sends one versioned `cranos-abi` Ring-3 UI/shader session IPC frame over `SYS_UI_IPC`.
pub fn ui_ipc(req: &[u8], out: &mut [u8]) -> i64 {
    unsafe {
        syscall4(
            SYS_UI_IPC,
            req.as_ptr() as u64,
            req.len() as u64,
            out.as_mut_ptr() as u64,
            out.len() as u64,
        )
    }
}
