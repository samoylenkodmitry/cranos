use alloc::vec::Vec;

use crate::storage_bridge::Service;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_user::{self, CopyError};
use cranos_runtime::vfs_bridge::{HEADER_BYTES, MAX_VFS_BULK_BUF_BYTES};

pub(crate) unsafe fn handle_storage_svc_hello(
    service: &Service,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Result<u64, CopyError> {
    if len > 4096 {
        return Err(CopyError::Address);
    }
    let mut stack = [0u8; 512];
    let mut heap = Vec::new();
    let buf: &mut [u8] = if len <= stack.len() {
        &mut stack[..len]
    } else {
        heap.resize(len, 0);
        &mut heap
    };
    unsafe { guest_user::read(mem, cr3, gva, buf)? };
    Ok(service.handle_hello(buf))
}

pub(crate) unsafe fn handle_storage_svc_recv(
    service: &Service,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    cap: usize,
) -> Result<u64, CopyError> {
    if cap == 0 {
        return Ok(u64::from(!service.may_sleep()));
    }
    if !(HEADER_BYTES..=MAX_VFS_BULK_BUF_BYTES).contains(&cap) {
        return Err(CopyError::Address);
    }
    let len = service.handle_recv(cap, |hdr, payload| unsafe {
        guest_user::write(mem, cr3, gva, hdr)?;
        guest_user::write(mem, cr3, gva + HEADER_BYTES as u64, payload)
    })?;
    Ok(len as u64)
}

pub(crate) unsafe fn handle_storage_svc_send(
    service: &Service,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Result<u64, CopyError> {
    let reply = match unsafe { read_storage_svc_reply(mem, cr3, gva, len) } {
        // The program sends the same reply again, so the request stays open.
        Err(fault @ CopyError::Page(_)) => return Err(fault),
        Err(CopyError::Address) => None,
        Ok(reply) => Some(reply),
    };
    if service.handle_send(reply) {
        Ok(0)
    } else {
        Err(CopyError::Address)
    }
}

unsafe fn read_storage_svc_reply(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Result<([u8; HEADER_BYTES], Vec<u8>), CopyError> {
    if !(HEADER_BYTES..=MAX_VFS_BULK_BUF_BYTES).contains(&len) {
        return Err(CopyError::Address);
    }
    let mut hdr = [0u8; HEADER_BYTES];
    unsafe { guest_user::read(mem, cr3, gva, &mut hdr)? };
    let pay_len = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]) as usize;
    if pay_len > len - HEADER_BYTES {
        return Err(CopyError::Address);
    }
    let mut payload = alloc::vec![0u8; pay_len];
    unsafe { guest_user::read(mem, cr3, gva + HEADER_BYTES as u64, &mut payload)? };
    Ok((hdr, payload))
}
