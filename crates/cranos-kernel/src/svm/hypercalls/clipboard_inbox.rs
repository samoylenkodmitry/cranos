use alloc::vec::Vec;

use cranos_runtime::guest_mem::GuestMemTable;

use super::guest_io::{read_guest_user_bytes, write_guest_user_bytes};

pub(crate) unsafe fn handle_open_inbox_poll(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    cap: usize,
    caps: u64,
) -> Option<u64> {
    let Some((name, total_len)) = crate::live_window::poll_open_inbox_meta(id, caps) else {
        return Some(0);
    };
    let name_bytes = name.as_bytes();
    if name_bytes.is_empty() || name_bytes.len() > 255 || name_bytes.len() >= cap {
        return None;
    }
    let mut buf = [0u8; 256];
    buf[..name_bytes.len()].copy_from_slice(name_bytes);
    buf[name_bytes.len()] = 0;
    unsafe {
        write_guest_user_bytes(mem, cr3, gva, &buf[..=name_bytes.len()])?;
    }
    Some(((total_len as u64) << 32) | (name_bytes.len() as u64))
}

pub(crate) unsafe fn handle_open_inbox_read(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    offset: u64,
    want: u64,
) -> Option<u64> {
    if offset == u64::MAX {
        let _ = crate::live_window::read_open_inbox_chunk(id, usize::MAX, 0);
        return Some(0);
    }
    let max_len = (want as usize).min(65_536);
    if max_len == 0 {
        return Some(0);
    }
    let (chunk, _) = crate::live_window::read_open_inbox_chunk(id, offset as usize, max_len)?;
    unsafe {
        write_guest_user_bytes(mem, cr3, gva, &chunk)?;
    }
    Some(chunk.len() as u64)
}

pub(crate) unsafe fn handle_clipboard_put(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Option<u64> {
    if len == 0 || len > cranos_runtime::clipboard::MAX_ENTRY_BYTES {
        return None;
    }
    let mut stack = [0u8; 512];
    let mut heap = Vec::new();
    let buf: &mut [u8] = if len <= stack.len() {
        &mut stack[..len]
    } else {
        heap.resize(len, 0);
        &mut heap
    };
    unsafe {
        read_guest_user_bytes(mem, cr3, gva, buf)?;
    }
    if cranos_runtime::guest_request::is_frame(buf) {
        return Some(crate::guest_requests::receive(id, buf));
    }
    crate::clipboard::guest_put_bundle(id, buf).ok()
}

pub(crate) fn handle_clipboard_poll(id: cranos_runtime::surface::Binding) -> u64 {
    match crate::clipboard::guest_poll(id) {
        Some((generation, len)) => ((len as u64) << 32) | (generation & 0xFFFF_FFFF),
        None => 0,
    }
}

pub(crate) unsafe fn handle_clipboard_get(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    offset: u64,
    want: u64,
) -> Option<u64> {
    if offset == u64::MAX {
        let _ = crate::clipboard::guest_read_chunk(id, usize::MAX, 0);
        return Some(0);
    }
    let max_len = (want as usize).min(65_536);
    if max_len == 0 {
        return Some(0);
    }
    let chunk = crate::clipboard::guest_read_chunk(id, offset as usize, max_len)?;
    if !chunk.is_empty() {
        unsafe {
            write_guest_user_bytes(mem, cr3, gva, &chunk)?;
        }
    }
    Some(chunk.len() as u64)
}
