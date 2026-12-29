use alloc::vec::Vec;

use cranos_runtime::guest_mem::GuestMemTable;

use super::guest_io::{read_guest_user_bytes, write_guest_user_bytes};

pub(crate) fn handle_zygote_hello(binding: cranos_runtime::surface::Binding, caps: u32) -> u64 {
    crate::zygote_bridge::handle_hello(binding, caps)
}

pub(crate) unsafe fn handle_zygote_recv(
    binding: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    cap: usize,
) -> Option<u64> {
    if !(cranos_runtime::zygote::ZYGOTE_HEADER_BYTES..=cranos_runtime::zygote::MAX_ZYGOTE_MSG_BYTES)
        .contains(&cap)
    {
        return None;
    }
    let Some(bytes) = crate::zygote_bridge::handle_recv(binding, cap) else {
        return Some(0);
    };
    unsafe { write_guest_user_bytes(mem, cr3, gva, &bytes)? };
    Some(bytes.len() as u64)
}

pub(crate) unsafe fn handle_zygote_event(
    binding: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Option<u64> {
    if !(cranos_runtime::zygote::ZYGOTE_HEADER_BYTES..=cranos_runtime::zygote::MAX_ZYGOTE_MSG_BYTES)
        .contains(&len)
    {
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
    unsafe { read_guest_user_bytes(mem, cr3, gva, buf)? };
    Some(crate::zygote_bridge::handle_event(binding, buf))
}
